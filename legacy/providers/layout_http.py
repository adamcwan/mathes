"""HTTP client for the local layout perception service (schema v2.1)."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest

from providers.contracts import (
    CapabilityStatus,
    EvidenceBundle,
    PerceivedEntity,
    PerceptionProvider,
    PerceptionRequest,
)


DEFAULT_LAYOUT_URL = "http://127.0.0.1:8765"
EXPECTED_POSE_CONVENTION = "canonical_v1"


class LayoutHttpPerceptionProvider(PerceptionProvider):
    """Calls POST /v1/perceive_layout on the 3d_perception FastAPI service."""

    def __init__(self, base_url: str | None = None, *, timeout_s: float = 600.0):
        self.base_url = (
            base_url or os.environ.get("LAYOUT_PERCEPTION_URL") or DEFAULT_LAYOUT_URL
        ).rstrip("/")
        self.timeout_s = timeout_s

    def capabilities(self) -> list[CapabilityStatus]:
        ok = False
        reason = None
        try:
            req = urlrequest.Request(f"{self.base_url}/health", method="GET")
            with urlrequest.urlopen(req, timeout=5) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
                ok = bool(payload.get("ok"))
                if not payload.get("cuda"):
                    reason = "service up but CUDA unavailable"
        except Exception as e:  # noqa: BLE001
            reason = str(e)
        return [
            CapabilityStatus(
                name="layout",
                available=ok,
                provider="layout_http",
                reason=reason,
            )
        ]

    def analyze(self, req: PerceptionRequest) -> EvidenceBundle:
        prompts = req.prompts or {}
        prompt_list = [
            v
            for k, v in sorted(prompts.items())
            if v and k not in ("text", "caption")
        ]
        text_prompt = prompts.get("text") or prompts.get("caption")
        body: dict[str, Any] = {
            "image_uri": req.image_uri,
            "prompts": prompt_list,
            "text_prompt": text_prompt,
            "asset_ids": list(req.asset_ids or []),
        }
        if req.targets:
            body["targets"] = [t.model_dump() for t in req.targets]
        if req.anchor_instance_id:
            body["anchor_instance_id"] = req.anchor_instance_id
        if req.measurements:
            body["measurements"] = list(req.measurements)
        if req.scale_reference is not None:
            body["scale_reference"] = req.scale_reference.model_dump()

        data = json.dumps(body).encode("utf-8")
        http_req = urlrequest.Request(
            f"{self.base_url}/v1/perceive_layout",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlrequest.urlopen(http_req, timeout=self.timeout_s) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
        except urlerror.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            return EvidenceBundle(
                evidence_id=f"layout_err_{uuid.uuid4().hex[:8]}",
                provider="layout_http",
                provider_version="v2.1",
                schema_version="2.1.0",
                requested_tasks=list(req.tasks),
                completed_tasks=[],
                skipped_tasks={"layout": f"HTTP {e.code}: {detail[:400]}"},
            )
        except Exception as e:  # noqa: BLE001
            return EvidenceBundle(
                evidence_id=f"layout_err_{uuid.uuid4().hex[:8]}",
                provider="layout_http",
                provider_version="v2.1",
                schema_version="2.1.0",
                requested_tasks=list(req.tasks),
                completed_tasks=[],
                skipped_tasks={"layout": str(e)},
            )

        bundle_raw = payload.get("bundle") or {}
        pose_conv = bundle_raw.get("pose_convention") or {}
        schema_ver = str(
            payload.get("schema_version")
            or bundle_raw.get("schema_version")
            or "2.0.0"
        )
        # Soft-validate convention: mismatch → mark skipped note, do not present as canonical
        convention_ok = True
        if pose_conv:
            cid = str(pose_conv.get("id") or "")
            if cid and cid != EXPECTED_POSE_CONVENTION:
                convention_ok = False
        elif schema_ver.startswith("2.0"):
            # Legacy 2.0.0: visible-center evidence only
            convention_ok = False

        entities: list[PerceivedEntity] = []
        for ent in bundle_raw.get("entities") or []:
            bb = ent.get("bbox_anchor_relative") or {}
            cod = ent.get("canonical_origin_delta") or {}
            # legacy fallback
            ne = ent.get("numeric_estimate") or {}
            center = bb.get("center_dxyz") or ne.get("position_xyz")
            size = bb.get("size_wdh") or ne.get("size_wdh")
            entities.append(
                PerceivedEntity(
                    entity_id=str(ent.get("instance_id") or ent.get("label")),
                    label=str(ent.get("label") or ""),
                    mask_uri=ent.get("mask_uri"),
                    bbox_2d=ent.get("bbox_2d_xyxy"),
                    match_status=ent.get("match_status"),
                    pose={
                        "canonical_origin_delta": cod.get("dxyz"),
                        "canonical_origin_status": cod.get("estimation_status"),
                        "canonical_origin_confidence": cod.get("confidence"),
                        "center_dxyz": center,  # debug only
                        "size_wdh": size,
                        "min_xyz": bb.get("min_xyz"),
                        "max_xyz": bb.get("max_xyz"),
                        "median_depth_m": ent.get("median_depth_m"),
                        "confidence": ent.get("confidence"),
                        "warnings": ent.get("warnings") or [],
                        "alternatives": ent.get("alternatives") or [],
                        "dominant_color": ent.get("dominant_color"),
                    },
                    confidence=float(
                        (ent.get("confidence") or {}).get("canonical_origin")
                        or (ent.get("confidence") or {}).get("position")
                        or (ent.get("confidence") or {}).get("match")
                        or 0.0
                    ),
                )
            )

        evidence_id = str(
            payload.get("evidence_id") or bundle_raw.get("evidence_id") or uuid.uuid4().hex[:10]
        )
        artifacts: list[str] = []
        image_artifacts: dict[str, str] = {}
        bev_path: str | None = None
        detection_path: str | None = None
        depth_path: str | None = None
        out_dir = payload.get("out_dir")
        if out_dir:
            artifacts.append(str(Path(out_dir) / "layout_evidence.json"))
            for name in ("agent_report.txt", "compact_summary.txt"):
                p = Path(out_dir) / name
                if p.is_file():
                    artifacts.append(str(p))
            for name, key in (
                ("detection_overlay.png", "detection_overlay"),
                ("layout_projection.png", "layout_projection"),
                ("bev_layout.png", "bev_layout"),
                ("depth_heatmap.png", "depth_heatmap"),
            ):
                p = Path(out_dir) / name
                if p.is_file():
                    artifacts.append(str(p))
                    image_artifacts.setdefault(key, str(p))
            # Also pick from bundle artifacts list
            for art in bundle_raw.get("artifacts") or []:
                if not isinstance(art, dict):
                    continue
                path = art.get("path")
                kind = str(art.get("kind") or "")
                if path and path not in artifacts:
                    artifacts.append(str(path))
                if path and kind in (
                    "detection_overlay",
                    "layout_projection",
                    "bev_layout",
                    "depth_heatmap",
                ):
                    image_artifacts[kind] = str(path)
            bev_path = (
                image_artifacts.get("layout_projection")
                or image_artifacts.get("bev_layout")
            )
            detection_path = image_artifacts.get("detection_overlay")
            depth_path = image_artifacts.get("depth_heatmap")

        summary = (
            payload.get("agent_report")
            or payload.get("compact_summary")
            or ""
        )
        if not convention_ok and summary:
            summary = (
                "[LEGACY/non-canonical evidence — treat as approximate hint only]\n"
                + summary
            )
        frame = bundle_raw.get("coordinate_frame") or {}
        scale = bundle_raw.get("scale") or {}
        layout_quality = bundle_raw.get("layout_quality") or {}
        conf = {
            "layout_entities": float(len(entities)),
            "frame": float(frame.get("confidence") or 0.0),
            "scale": float(scale.get("confidence") or 0.0),
            "layout_quality": float(layout_quality.get("score") or 0.0),
            "pose_convention_ok": 1.0 if convention_ok else 0.0,
        }
        skipped = dict(bundle_raw.get("skipped_tasks") or {})
        if not convention_ok:
            skipped["pose_convention"] = (
                f"expected {EXPECTED_POSE_CONVENTION}; "
                f"got {pose_conv.get('id') or 'missing'} (schema={schema_ver})"
            )

        if out_dir:
            qb = Path(out_dir) / "quality_breakdown.json"
            if qb.is_file() and str(qb) not in artifacts:
                artifacts.append(str(qb))

        return EvidenceBundle(
            evidence_id=evidence_id,
            provider="layout_http",
            provider_version="v2.2",
            schema_version=schema_ver,
            requested_tasks=list(req.tasks) or ["layout"],
            completed_tasks=list(bundle_raw.get("completed_tasks") or ["layout"]),
            skipped_tasks=skipped,
            artifacts=artifacts,
            entities=entities,
            camera=bundle_raw.get("camera"),
            planes=list(bundle_raw.get("planes") or []),
            confidence_summary=conf,
            anchor_instance_id=bundle_raw.get("anchor_instance_id"),
            coordinate_frame=frame,
            scale=scale,
            compact_summary=summary or None,
            pose_convention=pose_conv or None,
            agent_report=summary or None,
            bev_image_path=bev_path,
            detection_overlay_path=detection_path,
            depth_heatmap_path=depth_path,
            image_artifacts=image_artifacts,
            layout_quality=layout_quality or None,
        )

    @staticmethod
    def compact_summary_from_bundle_file(path: Path) -> str | None:
        for sibling_name in ("agent_report.txt", "compact_summary.txt"):
            sibling = path.with_name(sibling_name)
            if sibling.is_file():
                return sibling.read_text(encoding="utf-8")
        summary_sibling = path.with_suffix(".summary.txt")
        if summary_sibling.is_file():
            return summary_sibling.read_text(encoding="utf-8")
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
        if data.get("agent_report"):
            return str(data["agent_report"])
        if data.get("compact_summary"):
            return str(data["compact_summary"])
        if "entities" in data:
            # Prefer regenerating agent-like text if possible
            lines = [
                f"Layout evidence {data.get('evidence_id')}",
                f"anchor={data.get('anchor_instance_id')}",
                "Offsets are anchor-relative; NOT Blender world placement.",
            ]
            for e in data.get("entities") or []:
                pose = e.get("pose") or {}
                cod = e.get("canonical_origin_delta") or {}
                delta = cod.get("dxyz") or pose.get("canonical_origin_delta")
                size = (e.get("bbox_anchor_relative") or {}).get("size_wdh") or pose.get(
                    "size_wdh"
                )
                lines.append(
                    f"- {e.get('entity_id') or e.get('instance_id')} "
                    f"({e.get('label')}): status={e.get('match_status')} "
                    f"canonical_delta={delta} visible_size={size}"
                )
            return "\n".join(lines)
        return None
