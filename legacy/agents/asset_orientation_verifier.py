"""Compare candidate views to estimate the semantic front."""

from __future__ import annotations

import base64
import json
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.asset_tool_schemas import ASSET_ORIENTATION_VERIFIER_TOOL_SCHEMAS
from agents.llm_model import LLMDecisionModel
from assets.canonical_pose import CANONICAL_REFERENCE_CAMERA_DOC
from assets.orientation_yaw import quantize_yaw_deg
from assets.contracts import AssetJob, OrientationVerificationReport
from state.atomic_io import atomic_write_json


ORIENTATION_VERIFIER_SYSTEM = f"""You are AssetOrientationVerifier for Mathes.
You judge ONLY canonical orientation — NOT materials, parts, textures, or drawer counts.
You have NO Blender write tools. Call exactly one tool: submit_orientation_verdict.

Canonical frame (canonical_v1):
{CANONICAL_REFERENCE_CAMERA_DOC}

You receive three labeled renders with world axes (X red, Y green, Z blue):
- canonical_front: camera on world +Y looking toward -Y (semantic FRONT should face camera)
- canonical_top: near top-down; footprint edges should align with world X/Y (not a skewed diamond)
- canonical_back: camera on world -Y looking toward +Y (semantic BACK)

Judge strictly — do NOT soft-pass:
1) front_toward_plus_y: semantic front (drawers, screen, painting face, bag opening) fills the main face
   toward +Y. If you see strong three-quarter / diagonal perspective in front view → revise.
   If back faces the front camera → front_toward_plus_y=false, suggest yaw≈180°.
2) footprint_axis_aligned: in top view, outer silhouette edges are approximately parallel to image axes
   (world X/Y). A skewed rhombus / ~30° rotated rectangle → revise.
3) up_ok: asset upright with +Z up (not on side or upside down).
   Rugs/mats flat in XY → up_ok=true, suggested_up_fix=lay_flat_xy if needed.
   Posters/wall art thin along Y → stand_up_z / face_plus_y as needed.

suggested_delta_yaw_deg: rotation around world +Z to fix semantic yaw ONLY.
MUST be exactly one of: 0, 90, -90, 180 (discrete canonical yaws — no fractional degrees).
Pick the smallest rotation that would bring semantic front toward +Y.

suggested_up_fix: none | lay_flat_xy | stand_up_z | face_plus_y

Verdict:
- pass: front faces +Y, footprint aligned in top view, upright — ALL must hold
- revise: wrong yaw, skewed footprint, swapped front/back, or wrong up
- fail: cannot determine orientation from images
"""


@dataclass
class AssetOrientationVerifierConfig:
    confidence_min: float = 0.45


class AssetOrientationVerifier:
    def __init__(
        self,
        backend: LLMDecisionModel,
        *,
        config: AssetOrientationVerifierConfig | None = None,
        log_dir: Path | None = None,
    ):
        self.backend = backend
        self.config = config or AssetOrientationVerifierConfig()
        self.log_dir = Path(log_dir) if log_dir else None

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
        front_render_path: str,
        back_render_path: str,
        top_render_path: str = "",
        focus_notes: str = "",
        round_index: int = 0,
    ) -> OrientationVerificationReport:
        user_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Target asset_id={job.asset_id}, display_name={job.display_name}\n"
                    f"Description: {job.description}\n"
                    f"Focus notes: {focus_notes or '(none)'}\n"
                    "Judge orientation only using the three labeled renders below."
                ),
            },
        ]
        for label, path in (
            ("canonical_front", front_render_path),
            ("canonical_top", top_render_path or front_render_path),
            ("canonical_back", back_render_path),
        ):
            user_parts.append({"type": "text", "text": f"{label} render:"})
            img = self._image_part(path)
            if img:
                user_parts.append(img)

        messages = [
            {"role": "system", "content": ORIENTATION_VERIFIER_SYSTEM},
            {"role": "user", "content": user_parts},
        ]
        decision = self.backend.decide(
            messages=messages,
            tools=ASSET_ORIENTATION_VERIFIER_TOOL_SCHEMAS,
        )
        if decision.tool != "submit_orientation_verdict":
            report = OrientationVerificationReport(
                verdict="revise",
                confidence=0.0,
                evidence=f"unexpected tool {decision.tool}",
                blocking_findings=["invalid_orientation_verifier_tool"],
            )
        else:
            args = dict(decision.arguments)
            raw_yaw = float(args.get("suggested_delta_yaw_deg") or 0.0)
            report = OrientationVerificationReport(
                verdict=args.get("verdict") or "revise",
                front_toward_plus_y=bool(args.get("front_toward_plus_y")),
                up_ok=bool(args.get("up_ok", True)),
                suggested_delta_yaw_deg=quantize_yaw_deg(raw_yaw),
                suggested_up_fix=args.get("suggested_up_fix") or "none",
                confidence=float(args.get("confidence") or 0.0),
                evidence=str(args.get("evidence") or ""),
                blocking_findings=list(args.get("blocking_findings") or []),
                raw=args,
            )

        if report.verdict == "pass":
            if report.confidence < self.config.confidence_min:
                report.verdict = "revise"
                if not report.evidence:
                    report.evidence = "confidence below threshold"
            if not report.front_toward_plus_y or not report.up_ok:
                report.verdict = "revise"
                if not report.blocking_findings:
                    report.blocking_findings = ["orientation_not_canonical"]

        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                self.log_dir / f"round_{round_index:02d}_orientation_verdict.json",
                report,
            )
        return report
