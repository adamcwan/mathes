"""Read-only VLM gate for a provider-independent clean-view anchor."""

from __future__ import annotations

import base64
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agents.llm_model import LLMDecisionModel
from state.atomic_io import atomic_write_json


CLEAN_VIEW_VERIFIER_SYSTEM = """You are CleanViewAnchorVerifier for Mathes.
You receive an original scene reference image and one isolated candidate anchor view for a named target asset.
Judge whether the candidate is a reliable identity and geometry anchor for generating additional views and a 3D asset.

Compare the target asset across different viewpoints; do not require pixel alignment or the same camera angle.
Use only visible evidence from the original reference. Do not invent or require hidden back-side structure.
Evaluate:
- object identity and asset class;
- major topology and silhouette;
- count and arrangement of major parts and requested attached/displayed decorations;
- material and distinctive visible appearance;
- asset boundary: reject missing target parts, neighboring furniture, duplicated subjects, or added cabinet/support structure not evidenced by the reference.

Explicitly count visually independent main bodies in both images before scoring asset boundary. Adjacent, touching, or visually joined bodies remain duplicates when each has its own structural frame, support set, or repeated main body.
Ignore harmless differences in white background, crop, lighting, and perspective.
Return pass only when the candidate is reliable enough to constrain the remaining views.
Return fail for wrong identity/topology, major missing or invented parts, substantial layout drift, or asset-boundary leakage.
Hard blockers are limited to wrong object class, grossly wrong topology, missing main body, duplicate subjects, neighboring-furniture leakage, or clearly invented cabinet/support structure.
Treat small decoration-count differences, fine material or text differences, lighting, occlusion, and mild proportion drift as soft findings, not hard blockers.
Identity means the visible asset class and dominant shape, not an unobservable manufacturer or exact product model.
Different or invented logos/badges alone are soft appearance differences. If scoring identity low, cite visible class or major silhouette evidence; do not infer a required brand from a tiny or occluded reference.
When returning fail, provide one concise correction_prompt that describes only evidence-backed changes needed for a single regeneration attempt.
Do not include scene-specific examples or propose hidden geometry.
Call exactly one tool: submit_clean_view_verdict.
"""


CLEAN_VIEW_VERIFIER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "submit_clean_view_verdict",
            "description": "Submit the clean-view anchor quality verdict.",
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": ["pass", "fail"]},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "identity_score": {"type": "number", "minimum": 0, "maximum": 5},
                    "topology_score": {"type": "number", "minimum": 0, "maximum": 5},
                    "parts_layout_score": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 5,
                    },
                    "asset_boundary_score": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 5,
                        "description": (
                            "Boundary fidelity after explicitly comparing the number "
                            "of independent main bodies and checking for leakage."
                        ),
                    },
                    "candidate_has_duplicate_main_body": {
                        "type": "boolean",
                        "description": (
                            "True when Image 2 contains more than one independently "
                            "framed or supported copy/body of the requested subject."
                        ),
                    },
                    "has_asset_boundary_leakage": {
                        "type": "boolean",
                        "description": (
                            "True when Image 2 includes neighboring furniture or room "
                            "structure outside the requested asset boundary."
                        ),
                    },
                    "hard_blocking_findings": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "soft_findings": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "correction_prompt": {"type": "string"},
                },
                "required": [
                    "verdict",
                    "confidence",
                    "identity_score",
                    "topology_score",
                    "parts_layout_score",
                    "asset_boundary_score",
                    "candidate_has_duplicate_main_body",
                    "has_asset_boundary_leakage",
                    "hard_blocking_findings",
                    "soft_findings",
                    "correction_prompt",
                ],
                "additionalProperties": False,
            },
        },
    }
]


class CleanViewVerificationReport(BaseModel):
    verdict: Literal["pass", "fail"] = "fail"
    classification: Literal["pass", "borderline", "hard_fail"] = "hard_fail"
    confidence: float = 0.0
    identity_score: float = 0.0
    topology_score: float = 0.0
    parts_layout_score: float = 0.0
    asset_boundary_score: float = 0.0
    candidate_has_duplicate_main_body: bool = False
    has_asset_boundary_leakage: bool = False
    hard_blocking_findings: list[str] = Field(default_factory=list)
    soft_findings: list[str] = Field(default_factory=list)
    correction_prompt: str = ""
    score_total: float = 0.0
    usage: dict[str, Any] = Field(default_factory=dict)
    raw: dict[str, Any] = Field(default_factory=dict)


@dataclass
class CleanViewVerifierConfig:
    confidence_pass_min: float = 0.55
    identity_pass_min: float = 3.5
    topology_pass_min: float = 3.5
    parts_pass_min: float = 3.0
    boundary_pass_min: float = 3.5
    confidence_borderline_min: float = 0.45
    identity_borderline_min: float = 3.0
    topology_borderline_min: float = 3.0
    parts_borderline_min: float = 2.5
    boundary_borderline_min: float = 3.0
    correction_max_chars: int = 600


def _bounded(value: Any, low: float, high: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return low
    return max(low, min(high, parsed))


def _trim_findings(value: Any, *, limit: int = 8) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip()[:500] for item in value if str(item).strip()][:limit]


class CleanViewVerifier:
    def __init__(
        self,
        backend: LLMDecisionModel,
        *,
        config: CleanViewVerifierConfig | None = None,
        log_dir: Path | None = None,
    ):
        self.backend = backend
        self.config = config or CleanViewVerifierConfig()
        self.log_dir = Path(log_dir) if log_dir else None

    @staticmethod
    def _image_part(uri: str) -> dict[str, Any] | None:
        value = str(uri or "").strip()
        if value.lower().startswith(("http://", "https://", "data:")):
            return {"type": "image_url", "image_url": {"url": value}}
        path = Path(value)
        if not path.is_file():
            return None
        mime = mimetypes.guess_type(str(path))[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{encoded}"},
        }

    def _classify(
        self,
        *,
        confidence: float,
        identity: float,
        topology: float,
        parts: float,
        boundary: float,
        hard_findings: list[str],
    ) -> Literal["pass", "borderline", "hard_fail"]:
        cfg = self.config
        if (
            hard_findings
            or identity < cfg.identity_borderline_min
            or topology < cfg.topology_borderline_min
            or parts < cfg.parts_borderline_min
            or boundary < cfg.boundary_borderline_min
        ):
            return "hard_fail"
        if (
            confidence >= cfg.confidence_pass_min
            and identity >= cfg.identity_pass_min
            and topology >= cfg.topology_pass_min
            and parts >= cfg.parts_pass_min
            and boundary >= cfg.boundary_pass_min
        ):
            return "pass"
        return "borderline"

    def verify(
        self,
        *,
        asset_id: str,
        display_name: str,
        target_description: str,
        base_prompt: str,
        anchor_view: str,
        reference_image_uri: str,
        candidate_image_uri: str,
        attempt_index: int,
    ) -> CleanViewVerificationReport:
        reference_part = self._image_part(reference_image_uri)
        candidate_part = self._image_part(candidate_image_uri)
        if reference_part is None:
            raise ValueError("clean-view verifier reference image is unavailable")
        if candidate_part is None:
            raise ValueError("clean-view verifier candidate image is unavailable")

        user_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Target asset_id: {asset_id}\n"
                    f"Display name: {display_name}\n"
                    f"Target description: {target_description}\n"
                    f"Original asset image-generation prompt: {base_prompt}\n"
                    f"Expected anchor view: {anchor_view}\n\n"
                    "Image 1 is the original ground-truth scene reference. "
                    "Locate and judge only the named target asset.\n"
                    "Image 2 is the isolated clean-view anchor candidate.\n\n"
                    "Decide whether Image 2 is a sufficiently faithful anchor for "
                    "the same asset.\n"
                    "Do not penalize the intended viewpoint change or white studio "
                    "background.\n"
                    "Base every blocking finding and correction on visible evidence "
                    "in Image 1."
                ),
            },
            {"type": "text", "text": "Image 1 — original ground-truth scene:"},
            reference_part,
            {"type": "text", "text": "Image 2 — isolated anchor candidate:"},
            candidate_part,
        ]
        decision = self.backend.decide(
            messages=[
                {"role": "system", "content": CLEAN_VIEW_VERIFIER_SYSTEM},
                {"role": "user", "content": user_parts},
            ],
            tools=CLEAN_VIEW_VERIFIER_TOOLS,
        )
        args = dict(decision.arguments) if decision.tool == "submit_clean_view_verdict" else {}
        confidence = _bounded(args.get("confidence"), 0.0, 1.0)
        identity = _bounded(args.get("identity_score"), 0.0, 5.0)
        topology = _bounded(args.get("topology_score"), 0.0, 5.0)
        parts = _bounded(args.get("parts_layout_score"), 0.0, 5.0)
        boundary = _bounded(args.get("asset_boundary_score"), 0.0, 5.0)
        has_duplicate = bool(args.get("candidate_has_duplicate_main_body", False))
        has_leakage = bool(args.get("has_asset_boundary_leakage", False))
        hard_findings = _trim_findings(args.get("hard_blocking_findings"))
        if has_duplicate and "duplicate independent main body" not in hard_findings:
            hard_findings.append("duplicate independent main body")
        if has_leakage and "asset-boundary leakage" not in hard_findings:
            hard_findings.append("asset-boundary leakage")
        soft_findings = _trim_findings(args.get("soft_findings"))
        correction = " ".join(str(args.get("correction_prompt") or "").split())
        correction = correction[: max(0, int(self.config.correction_max_chars))]
        classification = self._classify(
            confidence=confidence,
            identity=identity,
            topology=topology,
            parts=parts,
            boundary=boundary,
            hard_findings=hard_findings,
        )
        raw_verdict = str(args.get("verdict") or "fail").strip().lower()
        verdict: Literal["pass", "fail"] = "pass" if raw_verdict == "pass" else "fail"
        last_record = self.backend.last_record()
        usage = dict(last_record.usage or {}) if last_record is not None else {}
        report = CleanViewVerificationReport(
            verdict=verdict,
            classification=classification,
            confidence=confidence,
            identity_score=identity,
            topology_score=topology,
            parts_layout_score=parts,
            asset_boundary_score=boundary,
            candidate_has_duplicate_main_body=has_duplicate,
            has_asset_boundary_leakage=has_leakage,
            hard_blocking_findings=hard_findings,
            soft_findings=soft_findings,
            correction_prompt=correction,
            score_total=identity + topology + parts + boundary,
            usage=usage,
            raw=args,
        )
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            safe_id = "".join(
                ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in asset_id
            )
            atomic_write_json(
                self.log_dir
                / f"{safe_id}_anchor_attempt_{int(attempt_index):02d}_verdict.json",
                report.model_dump(mode="json"),
            )
        return report
