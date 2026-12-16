"""Outdoor VGGT adapter. Reuses Harmony depth cache; does not call indoor room lift."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from providers.contracts import (
    CapabilityStatus,
    EvidenceBundle,
    PerceivedEntity,
    PerceptionProvider,
    PerceptionRequest,
)
from providers.harmony_vggt import (
    DEFAULT_RESULTS,
    EXPECTED_POSE_CONVENTION,
    HarmonyVggtPerceptionProvider,
    _attach_la,
    _det_mode,
    _run_openvocab_detector,
    _target_dicts,
    _wants_layout_detect,
)
from tools.perception.vggt_lift import (
    load_vggt_depth_camera,
    photo_delta_from_canonical,
    resolve_layout_detections,
)
from tools.perception.vggt_outdoor_lift import lift_outdoor_scene, plaza_size_wdh


def _tasks(request: PerceptionRequest) -> list[str]:
    return list(request.tasks) or ["layout", "camera", "pose"]


def bundle_from_outdoor(result: dict[str, Any], request: PerceptionRequest) -> EvidenceBundle:
    prompts = dict(request.prompts or {})
    plaza = plaza_size_wdh(prompts.get("room_size_wdh"))
    vggt_cam = load_vggt_depth_camera(result)
    detection_source = str(result.get("detection_source") or "none")
    entities: list[PerceivedEntity] = []
    lifted: dict[str, Any] = {
        "poses": {},
        "scale": 1.0,
        "plaza_wdh": plaza,
        "ground_points": 0,
    }
    if request.targets:
        matches, detection_source = resolve_layout_detections(result, _target_dicts(request.targets))
        lifted = lift_outdoor_scene(matches, vggt_cam, plaza)
        poses = dict(lifted.get("poses") or {})
        by_id = {str(row.get("instance_id")): row for row in matches}
        for target in request.targets:
            match = by_id.get(target.instance_id) or {
                "instance_id": target.instance_id,
                "query": target.query,
                "match_status": "not_found",
                "detection": None,
                "match_score": 0.0,
            }
            pose_row = poses.get(target.instance_id)
            detection = match.get("detection") if isinstance(match.get("detection"), dict) else {}
            box = detection.get("bbox_xyxy") if isinstance(detection, dict) else None
            bbox_2d = [float(v) for v in box[:4]] if isinstance(box, (list, tuple)) and len(box) >= 4 else None
            if pose_row is None:
                entities.append(
                    PerceivedEntity(
                        entity_id=target.instance_id,
                        label=str(match.get("query") or target.query or target.instance_id),
                        match_status="not_found",
                        pose=None,
                        bbox_2d=bbox_2d,
                        confidence=0.0,
                    )
                )
                continue
            pos = list(pose_row["position_xyz"])
            entities.append(
                PerceivedEntity(
                    entity_id=target.instance_id,
                    label=str(detection.get("label") or match.get("query") or target.query),
                    bbox_2d=bbox_2d,
                    match_status="ok",
                    confidence=float(match.get("match_score") or detection.get("score") or 0.5),
                    pose={
                        "canonical_origin_delta": photo_delta_from_canonical(pos),
                        "canonical_origin_status": "absolute_aligned",
                        "size_wdh": list(pose_row["size_wdh"]),
                        "yaw_deg": float(pose_row.get("yaw_deg") or 0.0),
                        "position_xyz": pos,
                        "frame_in": "vggt_opencv",
                        "frame_out": EXPECTED_POSE_CONVENTION,
                    },
                )
            )
        if request.anchor_instance_id:
            anchor = next((e for e in entities if e.entity_id == request.anchor_instance_id), None)
            origin = [0.0, 0.0, 0.0]
            if anchor and isinstance(anchor.pose, dict):
                origin = list(anchor.pose.get("position_xyz") or origin)
            for ent in entities:
                if not isinstance(ent.pose, dict):
                    continue
                pos = list(ent.pose.get("position_xyz") or [0.0, 0.0, 0.0])
                ent.pose["canonical_origin_delta"] = photo_delta_from_canonical(
                    [pos[0] - origin[0], pos[1] - origin[1], pos[2] - origin[2]]
                )
                if ent.entity_id == request.anchor_instance_id:
                    ent.pose["canonical_origin_delta"] = [0.0, 0.0, 0.0]

    tasks = _tasks(request)
    completed = [t for t in tasks if t != "reconstruct"]
    ok_n = sum(1 for e in entities if e.match_status == "ok")
    out_dir = result.get("out_dir")
    artifacts: list[str] = []
    if out_dir:
        cached = Path(str(out_dir)) / "perception.json"
        if cached.is_file():
            artifacts.append(str(cached))
    det_art = result.get("detector_out_dir")
    if det_art:
        artifacts.append(str(det_art))
    scale = float(lifted.get("scale") or 1.0)
    return EvidenceBundle(
        evidence_id=f"vggt_outdoor_{uuid.uuid4().hex[:10]}",
        provider="vggt_outdoor",
        provider_version="vggt_outdoor_ground_v1",
        schema_version="canonical_v1",
        requested_tasks=tasks,
        completed_tasks=completed,
        skipped_tasks={"reconstruct": "outdoor adapter does not emit meshes"} if "reconstruct" in tasks else {},
        artifacts=artifacts,
        entities=entities,
        camera=dict(result.get("camera") or {}),
        planes=[
            {
                "instance_id": "floor",
                "point": [0.0, 0.0, 0.0],
                "inward_normal": [0.0, 0.0, 1.0],
                "kind": "floor",
            }
        ],
        confidence_summary={"entities": float(len(entities)), "pose_convention_ok": 1.0},
        anchor_instance_id=request.anchor_instance_id,
        coordinate_frame={
            "id": EXPECTED_POSE_CONVENTION,
            "up": "+Z",
            "projection_type": "outdoor_street",
            "source_frame": "vggt_opencv",
            "room_size_wdh": list(lifted.get("plaza_wdh") or plaza),
            "detection_source": detection_source,
            "note": "VGGT depth on a fitted ground plane, one uniform street scale, no room clamp",
        },
        scale={
            "status": "uniform_plaza_depth",
            "confidence": 0.55 if vggt_cam is not None else 0.2,
            "uniform": scale,
            "ground_points": int(lifted.get("ground_points") or 0),
        },
        compact_summary=(
            f"VGGT outdoor: {ok_n}/{len(entities)} matched via {detection_source}; "
            f"plaza={list(lifted.get('plaza_wdh') or plaza)} scale={scale:.3f}."
        ),
        pose_convention={
            "id": EXPECTED_POSE_CONVENTION,
            "mapped_from": "vggt_opencv",
            "room_aligned": False,
        },
        agent_report=(
            "[VGGT outdoor ground]\n"
            f"source={detection_source} matched={ok_n}/{len(entities)} scale={scale:.3f}"
        ),
        layout_quality={
            "recommended_use": "outdoor_street_layout",
            "projection_type": "outdoor_street",
            "detection_source": detection_source,
            "score": 0.55,
        },
    )


class OutdoorVggtPerceptionProvider(PerceptionProvider):
    """Same geometry cache as indoor VGGT, outdoor lift only."""

    def __init__(self, inner: HarmonyVggtPerceptionProvider | None = None):
        self._inner = inner or HarmonyVggtPerceptionProvider()

    def capabilities(self) -> list[CapabilityStatus]:
        out: list[CapabilityStatus] = []
        for cap in self._inner.capabilities():
            out.append(cap.model_copy(update={"provider": "vggt_outdoor"}))
        return out

    def _skip(self, request: PerceptionRequest, reason: str) -> EvidenceBundle:
        tasks = _tasks(request)
        skipped = {t: str(reason) for t in tasks if t != "reconstruct"}
        if "reconstruct" in tasks:
            skipped["reconstruct"] = "outdoor adapter does not emit meshes"
        return EvidenceBundle(
            evidence_id=f"vggt_outdoor_err_{uuid.uuid4().hex[:8]}",
            provider="vggt_outdoor",
            requested_tasks=tasks,
            completed_tasks=[],
            skipped_tasks=skipped,
        )

    def _with_detections(
        self,
        geom: dict[str, Any],
        request: PerceptionRequest,
        image: Path,
    ) -> dict[str, Any] | EvidenceBundle:
        if not _wants_layout_detect(request):
            return dict(geom)
        mode = _det_mode()
        if mode in {"la", "locateanything", "harmony"}:
            return _attach_la(geom)
        if mode in {"0", "off", "none", "skip"}:
            return self._skip(request, f"CA3D_VGGT_DET={mode}")
        out_dir = Path(str(geom.get("out_dir") or (DEFAULT_RESULTS / image.stem)))
        try:
            worker = _run_openvocab_detector(request, image, out_dir)
        except Exception as exc:  # noqa: BLE001
            return self._skip(request, f"vggt detector failed: {exc}")
        payload = dict(geom)
        payload["detections"] = list(worker.get("detections") or [])
        payload["detection_source"] = "grounding_dino"
        payload["detector_timings"] = worker.get("timings") or {}
        payload["detector_out_dir"] = worker.get("out_dir")
        payload["dino_prompt"] = worker.get("prompt")
        return payload

    def analyze(self, request: PerceptionRequest) -> EvidenceBundle:
        caps = self.capabilities()
        if not any(c.available and c.name == "layout" for c in caps):
            reason = next((c.reason for c in caps if c.reason), "vggt unavailable")
            return self._skip(request, str(reason))
        image = Path(request.image_uri).expanduser()
        if not image.is_file():
            return self._skip(request, f"image not found: {image}")
        loaded = self._inner._load_geometry(image, request)
        if isinstance(loaded, EvidenceBundle):
            return loaded.model_copy(update={"provider": "vggt_outdoor"})
        payload = self._with_detections(loaded, request, image)
        if isinstance(payload, EvidenceBundle):
            return payload
        return bundle_from_outdoor(payload, request)
