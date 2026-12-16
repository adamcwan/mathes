"""Read-only assessment of an isolated asset candidate."""

from __future__ import annotations

import base64
import json
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.asset_tool_schemas import ASSET_VERIFIER_TOOL_SCHEMAS
from agents.llm_model import LLMDecisionModel
from assets.contracts import AssetJob, VisualVerificationReport
from state.atomic_io import atomic_write_json


VERIFIER_SYSTEM = """You are AssetVerifier for Mathes.
You independently judge whether a candidate asset matches the target object in the reference image.
You have NO Blender write tools. Call exactly one tool: submit_asset_verdict.

Scoring guidance (0-5):
- sofa_identity: object identity/class match (for non-sofa assets: cabinet/nightstand/etc. identity — keep this field name)
- part_completeness: key parts exist and are not missing/merged incorrectly
  (for cabinets: frame, two drawers, legs, knobs should read as separate pieces)
- proportion_and_layout: relative sizes and arrangement are plausible
- reference_similarity: matches the reference object's look
- material_and_style: colors/materials/style fit the reference
- multi_view_consistency: views agree and are not contradictory
- render_legibility: renders are clear enough to judge

If the job requests sim-ready articulated furniture, still score visually, but call out in
blocking_findings / edit_suggestions when drawers look fused into the carcass or knobs/legs are missing.

If the job description asks for decorations to be co-generated, treat clear total
absence as revise. Also revise when co-generated decorations are present but clearly
rearranged or restyled relative to the reference (wrong side of the top, wrong
count/identity), not only when missing. If the task excludes objects, do not suggest
adding them; flag them if they dominate the mesh. Compare against the reference image
for the subject region, not only against a generic product look.

Verdict:
- pass: good enough to publish — identity AND reference silhouette/materials are clearly
  close (reference_similarity should usually be >= 3.5). Blocky proxy geometry that only
  vaguely matches must be revise, not pass.
- revise: recognizable but needs concrete edits that materially change identity/parts/layout
  or silhouette (provide edit_suggestions). Use blocking_findings for must-fix issues
  (wrong proportions, missing parts, fused drawers, floating handles).
- fail: wrong object, unusable, or too degenerate
 Accept small non-material differences under pass. Compare identity, silhouette,
 texture and visible relationships equally for generated and procedural assets.
 Do not demand tiny detail edits when replacing the complex geometry/texture
 with procedural primitives would reduce fidelity. Major missing members,
 wrong identity and unusable geometry remain revise/fail.
"""


@dataclass
class AssetVerifierConfig:
    delivery_policy: str = 'legacy'
    reject_reference_below: float = 2.5
    reject_identity_below: float = 3.0
    confidence_min: float = 0.6
    identity_min: float = 4.0
    parts_min: float = 4.0
    proportion_min: float = 3.0
    average_min: float = 3.5
    allow_soft_pass: bool = False
    soft_pass_average_min: float = 4.0
    soft_pass_identity_min: float = 4.5
    soft_pass_parts_min: float = 4.5
    review_mode: str = 'full'


class AssetVerifier:
    def __init__(
        self,
        backend: LLMDecisionModel,
        *,
        config: AssetVerifierConfig | None = None,
        log_dir: Path | None = None,
    ):
        self.backend = backend
        self.config = config or AssetVerifierConfig()
        if self.config.delivery_policy not in {'legacy','binary_v1'}:
            raise ValueError('Unknown Creator delivery policy')
        if not all(0<=v<=5 for v in [self.config.reject_reference_below,self.config.reject_identity_below]):
            raise ValueError('Creator rejection score floors must lie within0..5')
        self.log_dir = Path(log_dir) if log_dir else None

    @property
    def system_prompt(self):
        if self.config.delivery_policy == 'binary_v1':
            from native3d.creator.review.delivery import SYSTEM
            return SYSTEM.replace('below2.5/5',f'below{self.config.reject_reference_below:g}/5').replace('below3/5',f'below{self.config.reject_identity_below:g}/5')
        return VERIFIER_SYSTEM

    def verdict_tool_schema(self):
        tool=ASSET_VERIFIER_TOOL_SCHEMAS[0]
        if self.config.delivery_policy == 'binary_v1':
            from native3d.creator.review.delivery import tool_schema
            return tool_schema(tool)
        return tool

    def _image_part(self, uri: str) -> dict[str, Any] | None:
        path = Path(uri)
        if not path.is_file():
            return None
        mime = mimetypes.guess_type(str(path))[0] or "image/png"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
        }

    def verify(
        self,
        job: AssetJob,
        *,
        render_paths: list[str],
        structural_summary: dict[str, Any] | None = None,
        focus_notes: str = "",
        round_index: int = 0,
    ) -> VisualVerificationReport:
        user_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Target asset_id={job.asset_id}, display_name={job.display_name}\n"
                    f"Description: {job.description}\n"
                    f"Internal plan: {json.dumps(job.internal_plan.model_dump() if job.internal_plan else {}, ensure_ascii=False)}\n"
                    f"Structural summary: {json.dumps(structural_summary or {}, ensure_ascii=False)}\n"
                    f"Focus notes: {focus_notes or '(none)'}\n"
                    "Compare the full reference scene image with the candidate multi-view renders."
                ),
            }
        ]
        if job.reference_images:
            user_parts.append({"type": "text", "text": "Reference scene image:"})
            img = self._image_part(job.reference_images[0].uri)
            if img:
                user_parts.append(img)
        user_parts.append({"type": "text", "text": "Candidate renders:"})
        for p in render_paths:
            user_parts.append({"type": "text", "text": Path(p).name})
            img = self._image_part(p)
            if img:
                user_parts.append(img)

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_parts},
        ]
        decision = self.backend.decide(messages=messages, tools=[self.verdict_tool_schema()])
        return self.report_from_decision(job,decision,round_index=round_index)

    def report_from_decision(self,job,decision,*,round_index=0):
        if self.config.review_mode=='quick_three_v1' and isinstance(decision.arguments,dict) and decision.arguments.get('review_protocol')=='quick_three_v1':
            from native3d.creator.review.quick import report
            result=report(decision.arguments)
            if self.log_dir is not None:
                safe=''.join(c if c.isalnum() or c in '-_' else '_' for c in str(job.asset_id))
                atomic_write_json(self.log_dir/f'{safe}_round_{round_index:02d}_verdict.json',result)
            return result
        """Apply the unchanged numerical gates to one independent verdict."""
        if decision.tool != "submit_asset_verdict":
            report = VisualVerificationReport(
                verdict="revise",
                confidence=0.0,
                edit_suggestions=f"Verifier returned unexpected tool {decision.tool}",
                blocking_findings=["invalid_verifier_tool"],
            )
        else:
            args = dict(decision.arguments)
            report = VisualVerificationReport(
                verdict=args.get("verdict") or "revise",
                sofa_identity=float(args.get("sofa_identity") or 0),
                part_completeness=float(args.get("part_completeness") or 0),
                proportion_and_layout=float(args.get("proportion_and_layout") or 0),
                reference_similarity=float(args.get("reference_similarity") or 0),
                material_and_style=float(args.get("material_and_style") or 0),
                multi_view_consistency=float(args.get("multi_view_consistency") or 0),
                render_legibility=float(args.get("render_legibility") or 0),
                confidence=float(args.get("confidence") or 0),
                blocking_findings=list(args.get("blocking_findings") or []),
                edit_suggestions=str(args.get("edit_suggestions") or ""),
                raw=args,
            )
            report.compute_average()

        # Gate: even if model says pass, enforce numeric thresholds
        if self.config.delivery_policy == 'legacy' and report.verdict == "pass":
            if (
                report.confidence < self.config.confidence_min
                or report.sofa_identity < self.config.identity_min
                or report.part_completeness < self.config.parts_min
                or report.proportion_and_layout < self.config.proportion_min
                or report.average_score < self.config.average_min
                or report.blocking_findings
            ):
                report.verdict = "revise"
                if not report.edit_suggestions:
                    report.edit_suggestions = (
                        "Scores below acceptance thresholds; improve identity/parts/proportions."
                    )

        if (
            self.config.allow_soft_pass
            and self.config.delivery_policy == 'legacy'
            and report.verdict == "revise"
            and report.confidence >= self.config.confidence_min
            and report.sofa_identity >= self.config.soft_pass_identity_min
            and report.part_completeness >= self.config.soft_pass_parts_min
            and report.proportion_and_layout >= self.config.proportion_min
            and report.average_score >= self.config.soft_pass_average_min
        ):
            polish = "; ".join(report.blocking_findings[:4])
            if polish:
                extra = f" Soft-accepted with remaining polish: {polish}"
                report.edit_suggestions = (report.edit_suggestions or "") + extra
            report.blocking_findings = []
            report.verdict = "pass"

        report.delivery_decision = 'keep' if report.verdict == 'pass' else 'reject' if report.verdict == 'fail' else 'review'
        if self.config.delivery_policy == 'binary_v1':
            from native3d.creator.review.delivery import classify
            outcome=classify(dict(decision.arguments) if decision.tool=='submit_asset_verdict' else {},
                confidence_min=self.config.confidence_min,
                reference_min=self.config.reject_reference_below,identity_min=self.config.reject_identity_below)
            for name,value in outcome.items():setattr(report,name,value)
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            safe_asset_id = "".join(
                ch if ch.isalnum() or ch in {"-", "_"} else "_"
                for ch in str(job.asset_id)
            )
            atomic_write_json(
                self.log_dir
                / f"{safe_asset_id}_round_{round_index:02d}_verdict.json",
                report,
            )
        return report
