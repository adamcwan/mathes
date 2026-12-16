"""VGGT perception adapter matching the layout_http EvidenceBundle contract.

Harmony perceive.py is only the GPU cache for vggt/ camera+depth. Open-vocab
2D matching and canonical-room lift live here — not Harmony LA classes.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any

from providers.contracts import (
    CapabilityStatus,
    EvidenceBundle,
    LayoutTargetSpec,
    PerceivedEntity,
    PerceptionProvider,
    PerceptionRequest,
)
from tools.perception.bbox_refine import canonical_wall_planes
from tools.perception.vggt_lift import (
    align_point,
    dino_prompt_from_targets,
    heuristic_size_wdh,
    is_hanging_target,
    load_vggt_depth_camera,
    lift_floor_contact,
    lift_wall_contact,
    opencv_xyz_to_canonical,
    parse_room_size,
    photo_delta_from_canonical,
    resolve_layout_detections,
    room_alignment,
    yaw_toward_nearest_wall,
)

EXPECTED_POSE_CONVENTION = "canonical_v1"

_FILE = Path(__file__).resolve()
import sys
DEFAULT_VGGT_ROOT = _FILE.parents[2] / ".runtime/models/harmony"
DEFAULT_VGGT_PYTHON = Path(sys.executable)
DEFAULT_RESULTS = Path(os.getenv("NATIVE3D_RUNS_ROOT", _FILE.parents[2] / ".runtime/runs")) / "vggt"


def resolve_vggt_root() -> Path:
    raw = os.environ.get("CA3D_VGGT_ROOT") or os.environ.get("MATHES_HARMONY") or os.environ.get("HARMONY_ROOT")
    return Path(raw).expanduser() if raw else DEFAULT_VGGT_ROOT


def resolve_vggt_python() -> Path:
    raw = os.environ.get("CA3D_VGGT_PYTHON") or os.environ.get("NATIVE3D_VGGT_PYTHON") or os.environ.get("SCENEWEAVE_PYTHON")
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_VGGT_PYTHON


def _as_xyz(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    return [float(value[0]), float(value[1]), float(value[2])]


def _target_dicts(targets: list[LayoutTargetSpec]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for target in targets:
        inst = str(target.instance_id)
        query = str(target.query or inst).replace("_", " ").strip() or inst
        rows.append(
            {
                "instance_id": inst,
                "query": query,
                "asset_id": target.asset_id,
            }
        )
    return rows


def _lift_detection(
    detection: dict[str, Any],
    *,
    vggt_cam: dict[str, Any] | None,
    alignment: dict[str, list[float]],
    shell_layout: str,
    room_size: list[float],
    instance_id: str,
    query: str,
) -> tuple[list[float], list[float], float | None]:
    size = heuristic_size_wdh(query, instance_id)
    hanging = is_hanging_target(instance_id, query)
    yaw: float | None = None
    if vggt_cam is not None:
        if hanging:
            wall = lift_wall_contact(
                detection, vggt_cam, alignment, shell_layout, room_size, size
            )
            if wall is not None:
                pos, yaw = wall
                return pos, size, yaw
        else:
            pos = lift_floor_contact(detection, vggt_cam, alignment, room_size)
            if pos is not None:
                return pos, size, yaw
    asset = detection.get("_asset") if isinstance(detection.get("_asset"), dict) else {}
    raw = _as_xyz((asset or {}).get("position_m") or (asset or {}).get("position"))
    if raw is None:
        raw = [0.0, 0.0, 1.0]
    pos = align_point(raw, alignment)
    if hanging:
        pos[2] = min(max(pos[2], 0.15), float(room_size[2]) - 0.15)
    else:
        pos[2] = 0.0
    return pos, size, yaw


def _requested_tasks(request: PerceptionRequest) -> list[str]:
    return list(request.tasks) or ["layout", "camera", "pose"]


def _wants_layout_detect(request: PerceptionRequest) -> bool:
    return "layout" in _requested_tasks(request) and bool(request.targets)


def _det_mode() -> str:
    return (os.environ.get("CA3D_VGGT_DET") or "gdino").strip().lower()


def _geometry_only(result: dict[str, Any]) -> dict[str, Any]:
    payload = dict(result)
    payload.pop("detections", None)
    payload.pop("match_results", None)
    payload.pop("detection_source", None)
    payload.pop("detector_timings", None)
    return payload


def _attach_la(result: dict[str, Any]) -> dict[str, Any]:
    payload = _geometry_only(result)
    payload["detection_source"] = "la"
    return payload


def _run_openvocab_detector(
    request: PerceptionRequest,
    image: Path,
    out_dir: Path,
) -> dict[str, Any]:
    from providers.vggt_grounding_worker import run_detector_worker

    targets = _target_dicts(request.targets)
    prompt = dino_prompt_from_targets(targets)
    digest = hashlib.sha1(f"{prompt}|sam2v1".encode("utf-8")).hexdigest()[:10]
    det_dir = out_dir / "dino" / digest
    cached = det_dir / "detections_raw.json"
    reuse = os.environ.get("CA3D_VGGT_DET_REUSE", "1") != "0"
    if reuse and cached.is_file():
        detections = json.loads(cached.read_text(encoding="utf-8"))
        timings: dict[str, Any] = {"reused": True}
        tpath = det_dir / "timings.json"
        if tpath.is_file():
            timings.update(json.loads(tpath.read_text(encoding="utf-8")))
        return {"detections": detections, "timings": timings, "prompt": prompt, "out_dir": str(det_dir)}
    worker = run_detector_worker(image=image, prompt=prompt, out_dir=det_dir)
    return {
        "detections": list(worker.get("detections") or []),
        "timings": dict(worker.get("timings") or {}),
        "prompt": prompt,
        "out_dir": str(det_dir),
    }


def _entity_from_match(
    match: dict[str, Any],
    *,
    origin: list[float],
    alignment: dict[str, list[float]],
    vggt_cam: dict[str, Any] | None,
    shell_layout: str,
    room_size: list[float],
) -> PerceivedEntity:
    status = str(match.get("match_status") or "not_found")
    inst = str(match.get("instance_id") or "")
    query = str(match.get("query") or inst)
    detection = match.get("detection")
    if status == "not_found" or not isinstance(detection, dict):
        return PerceivedEntity(
            entity_id=inst,
            label=query,
            match_status="not_found",
            pose=None,
            bbox_2d=None,
            confidence=0.0,
        )
    pos, size, yaw = _lift_detection(
        detection,
        vggt_cam=vggt_cam,
        alignment=alignment,
        shell_layout=shell_layout,
        room_size=room_size,
        instance_id=inst,
        query=query,
    )
    if yaw is None:
        yaw = yaw_toward_nearest_wall(pos, shell_layout, room_size)
    delta = photo_delta_from_canonical(
        [pos[0] - origin[0], pos[1] - origin[1], pos[2] - origin[2]]
    )
    box = detection.get("bbox_xyxy")
    bbox_2d = [float(v) for v in box[:4]] if isinstance(box, (list, tuple)) and len(box) >= 4 else None
    pose: dict[str, Any] = {
        "canonical_origin_delta": delta,
        "canonical_origin_status": "absolute_aligned",
        "size_wdh": size,
        "yaw_deg": yaw,
        "position_xyz": pos,
        "frame_in": "vggt_opencv",
        "frame_out": EXPECTED_POSE_CONVENTION,
    }
    return PerceivedEntity(
        entity_id=inst,
        label=str(detection.get("label") or query),
        bbox_2d=bbox_2d,
        match_status="ok",
        pose=pose,
        confidence=float(match.get("match_score") or detection.get("score") or 0.5),
    )


def bundle_from_harmony_result(
    result: dict[str, Any],
    request: PerceptionRequest,
) -> EvidenceBundle:
    walls = dict(result.get("walls") or {})
    requested_size = parse_room_size((request.prompts or {}).get("room_size_wdh"))
    alignment = room_alignment(list(walls.get("corners_m") or []), requested_size)
    room_size = alignment["room_size_wdh"]
    shell_layout = str((request.prompts or {}).get("shell_layout") or "three_walls")
    planes = [
        {
            "instance_id": plane.instance_id,
            "point": plane.point,
            "inward_normal": plane.inward_normal,
            "kind": "wall",
        }
        for plane in canonical_wall_planes(shell_layout, room_size).values()
    ]
    vggt_cam = load_vggt_depth_camera(result)
    detection_source = str(result.get("detection_source") or "none")

    origin = [0.0, 0.0, 0.0]
    entities: list[PerceivedEntity] = []
    if request.targets:
        matches, detection_source = resolve_layout_detections(
            result, _target_dicts(request.targets)
        )
        by_id = {str(row.get("instance_id")): row for row in matches}
        for target in request.targets:
            match = by_id.get(target.instance_id) or {
                "instance_id": target.instance_id,
                "query": target.query,
                "match_status": "not_found",
                "detection": None,
            }
            entities.append(
                _entity_from_match(
                    match,
                    origin=origin,
                    alignment=alignment,
                    vggt_cam=vggt_cam,
                    shell_layout=shell_layout,
                    room_size=room_size,
                )
            )
        if request.anchor_instance_id:
            anchor = next((e for e in entities if e.entity_id == request.anchor_instance_id), None)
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

    cam = dict(result.get("camera") or {})
    cam["pose_mapped"] = EXPECTED_POSE_CONVENTION
    out_dir = result.get("out_dir")
    artifacts = []
    if out_dir:
        p = Path(out_dir) / "perception.json"
        if p.is_file():
            artifacts.append(str(p))
    det_art = result.get("detector_out_dir")
    if det_art:
        artifacts.append(str(det_art))

    tasks = list(request.tasks) or ["layout", "camera", "pose"]
    completed = [t for t in tasks if t != "reconstruct"]
    ok_n = sum(1 for e in entities if e.match_status == "ok")
    return EvidenceBundle(
        evidence_id=f"vggt_{uuid.uuid4().hex[:10]}",
        provider="vggt",
        provider_version="vggt_openvocab_adapter",
        schema_version="canonical_v1",
        requested_tasks=tasks,
        completed_tasks=completed,
        skipped_tasks={"reconstruct": "vggt adapter does not emit meshes"} if "reconstruct" in tasks else {},
        artifacts=artifacts,
        entities=entities,
        camera=cam,
        planes=planes,
        confidence_summary={"entities": float(len(entities)), "pose_convention_ok": 1.0},
        anchor_instance_id=request.anchor_instance_id,
        coordinate_frame={
            "id": EXPECTED_POSE_CONVENTION,
            "up": "+Z",
            "projection_type": "standing_indoor",
            "source_frame": "vggt_opencv",
            "room_size_wdh": room_size,
            "detection_source": detection_source,
            "note": "open-vocab 2D + VGGT depth, aligned to the canonical room shell",
        },
        scale={
            "status": "selected_shell_aligned" if requested_size else "room_height_prior",
            "confidence": 0.6 if requested_size else 0.3,
            "scale_xyz": alignment["scale_xyz"],
        },
        compact_summary=(
            f"VGGT open-vocab adapter: {ok_n}/{len(entities)} matched via {detection_source}; "
            f"canonical room={room_size}."
        ),
        pose_convention={
            "id": EXPECTED_POSE_CONVENTION,
            "mapped_from": "vggt_opencv",
            "room_aligned": True,
        },
        agent_report=(
            "[VGGT open-vocab + canonical-room]\n"
            f"source={detection_source} matched={ok_n}/{len(entities)} artifacts={artifacts[:2]}"
        ),
        layout_quality={
            "recommended_use": "canonical_room_layout",
            "projection_type": "standing_indoor",
            "detection_source": detection_source,
            "score": 0.6 if requested_size else 0.4,
        },
    )


class HarmonyVggtPerceptionProvider(PerceptionProvider):
    def __init__(
        self,
        *,
        root: Path | None = None,
        python_exe: Path | None = None,
        timeout_s: float = 900.0,
    ):
        self.root = Path(root) if root else resolve_vggt_root()
        self.python_exe = Path(python_exe) if python_exe else resolve_vggt_python()
        self.timeout_s = timeout_s
        self._mem_results: dict[str, dict[str, Any]] = {}

    def _perceive_py(self) -> Path:
        return self.root / "perception" / "perceive.py"

    def capabilities(self) -> list[CapabilityStatus]:
        script = self._perceive_py()
        ok = script.is_file()
        reason = None if ok else f"Harmony perceive.py missing: {script}"
        if ok and not self.python_exe.is_file():
            ok = False
            reason = f"Harmony python missing: {self.python_exe}"
        return [
            CapabilityStatus(name="layout", available=ok, provider="vggt", reason=reason),
            CapabilityStatus(name="camera", available=ok, provider="vggt", reason=reason),
            CapabilityStatus(name="pose", available=ok, provider="vggt", reason=reason),
            CapabilityStatus(
                name="reconstruct",
                available=False,
                provider="vggt",
                reason="no mesh from VGGT adapter",
            ),
        ]

    def _skip(self, request: PerceptionRequest, reason: str) -> EvidenceBundle:
        tasks = _requested_tasks(request)
        skipped = {t: str(reason) for t in tasks if t != "reconstruct"}
        if "reconstruct" in tasks:
            skipped["reconstruct"] = "vggt adapter does not emit meshes"
        return EvidenceBundle(
            evidence_id=f"vggt_err_{uuid.uuid4().hex[:8]}",
            provider="vggt",
            requested_tasks=tasks,
            completed_tasks=[],
            skipped_tasks=skipped,
        )

    def _skip_layout_keep_shell(
        self,
        geom: dict[str, Any],
        request: PerceptionRequest,
        reason: str,
    ) -> EvidenceBundle:
        shell_req = request.model_copy(update={"targets": []})
        bundle = bundle_from_harmony_result(geom, shell_req)
        skipped = dict(bundle.skipped_tasks or {})
        skipped["layout"] = str(reason)
        completed = [t for t in bundle.completed_tasks if t != "layout"]
        return bundle.model_copy(
            update={
                "requested_tasks": _requested_tasks(request),
                "completed_tasks": completed,
                "skipped_tasks": skipped,
                "entities": [],
                "anchor_instance_id": request.anchor_instance_id,
            }
        )

    def _load_geometry(
        self, image: Path, request: PerceptionRequest
    ) -> dict[str, Any] | EvidenceBundle:
        image_key = str(image.resolve())
        mem = self._mem_results.get(image_key)
        if mem is not None:
            return _geometry_only(mem)
        out_dir = DEFAULT_RESULTS / image.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        cached = out_dir / "perception.json"
        reuse = os.environ.get("CA3D_VGGT_REUSE", "1") != "0"
        if reuse and cached.is_file():
            result = json.loads(cached.read_text(encoding="utf-8"))
            result.setdefault("out_dir", str(out_dir))
            geom = _geometry_only(result)
            self._mem_results[image_key] = geom
            return geom

        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [str(self.root), str(self.root / "vggt"), env.get("PYTHONPATH") or ""]
        )
        cmd = [
            str(self.python_exe),
            str(self._perceive_py()),
            "--image",
            str(image),
            "--out",
            str(out_dir),
            "--no-segment",
        ]
        if not reuse:
            cmd.append("--no-reuse-vggt")
        log_path = out_dir / "perceive_run.log"

        def _write_log(text: str) -> None:
            log_path.write_text(text or "", encoding="utf-8", errors="replace")

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.root),
                env=env,
                timeout=self.timeout_s,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except subprocess.TimeoutExpired as exc:
            _write_log(
                f"{exc.stdout or ''}\n{exc.stderr or ''}\nTIMEOUT after {self.timeout_s}s\n"
            )
            return self._skip(request, str(exc))
        except Exception as exc:  # noqa: BLE001
            _write_log(str(exc))
            return self._skip(request, str(exc))
        _write_log(f"{proc.stdout or ''}\n{proc.stderr or ''}")
        if proc.returncode != 0 or not cached.is_file():
            tail = (proc.stderr or proc.stdout or "")[-600:]
            return self._skip(request, f"perceive failed code={proc.returncode}: {tail}")
        result = json.loads(cached.read_text(encoding="utf-8"))
        result.setdefault("out_dir", str(out_dir))
        geom = _geometry_only(result)
        self._mem_results[image_key] = geom
        return geom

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
            return self._skip_layout_keep_shell(geom, request, f"CA3D_VGGT_DET={mode}")
        out_dir = Path(str(geom.get("out_dir") or (DEFAULT_RESULTS / image.stem)))
        try:
            worker = _run_openvocab_detector(request, image, out_dir)
        except Exception as exc:  # noqa: BLE001
            return self._skip_layout_keep_shell(geom, request, f"vggt detector failed: {exc}")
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
        loaded = self._load_geometry(image, request)
        if isinstance(loaded, EvidenceBundle):
            return loaded
        payload = self._with_detections(loaded, request, image)
        if isinstance(payload, EvidenceBundle):
            return payload
        return bundle_from_harmony_result(payload, request)
