"""Front yaw picker: after footprint snap, pick semantic front among A/B/C/D in one VLM call."""

from __future__ import annotations

import base64
import json
import math
import mimetypes
import shutil
import subprocess
from native3d.creator.local import managed_run
from contextlib import nullcontext
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from assets.apply_yaw import build_apply_yaw_z_code
from assets.pose_descriptor import AxisCandidate, load_pose_descriptor
from state.atomic_io import atomic_write_json
from tools.blender.candidate_exec import execute_candidate
from tools.scene.axis_overlay import annotate_orientation_image

# Camera on +Y / +X / -Y / -X → apply this yaw so the shown face moves to +Y
LABEL_TO_YAW = {
    "A": 0.0,
    "B": 90.0,
    "C": 180.0,
    "D": -90.0,
}
LABEL_ORDER = ("A", "B", "C", "D")
# orbit theta (rad): +Y, +X, -Y, -X
LABEL_THETA = {
    "A": math.radians(90.0),
    "B": math.radians(0.0),
    "C": math.radians(-90.0),
    "D": math.radians(180.0),
}

FRONT_PICK_SYSTEM = """You are a lightweight front-view picker for 3D assets.

You see four labeled studio photos of the SAME object: Image A, Image B, Image C, Image D.
Each photo is taken from a different side (same height). Pick which photo shows the
semantic FRONT of the object most clearly facing the camera.

Semantic FRONT = the face a person would call the front when using the object:
- drawers / doors / knobs → that face
- screen / TV / monitor → display
- painting / poster → pictured side
- bag / open shelf → opening toward camera
- sofa / chair → approach side (not the backrest rear)

If NONE of the four looks like a clear front (all backs/sides/unclear), choose none.

Call exactly one tool: submit_front_pick.
Keep reason to one short sentence. Do not score or classify every view.
"""

FRONT_PICK_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "submit_front_pick",
            "description": "Pick which labeled image shows the semantic front, or none.",
            "parameters": {
                "type": "object",
                "properties": {
                    "choice": {
                        "type": "string",
                        "enum": ["A", "B", "C", "D", "none"],
                    },
                    "reason": {
                        "type": "string",
                        "description": "One short sentence.",
                    },
                },
                "required": ["choice", "reason"],
            },
        },
    }
]

RENDER_OK = "CA3D_FRONT_PICK_RENDER_OK"

_RENDER_SCRIPT = r'''
import bpy, json, math
from mathutils import Vector
from pathlib import Path

out_dir = Path(r"""__OUT__""")
out_dir.mkdir(parents=True, exist_ok=True)
res_x, res_y = __RES_X__, __RES_Y__
elevation_deg = __ELEVATION__
views = json.loads(r"""__VIEWS_JSON__""")

for obj in list(bpy.data.objects):
    if obj.type in {"CAMERA", "LIGHT"}:
        bpy.data.objects.remove(obj, do_unlink=True)

scene = bpy.context.scene
engines = {i.identifier for i in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
if "BLENDER_EEVEE_NEXT" in engines:
    scene.render.engine = "BLENDER_EEVEE_NEXT"
elif "BLENDER_EEVEE" in engines:
    scene.render.engine = "BLENDER_EEVEE"
scene.render.image_settings.file_format = "PNG"
scene.render.resolution_x = res_x
scene.render.resolution_y = res_y
scene.render.film_transparent = False
scene.view_settings.exposure = 0.0

if scene.world is None:
    scene.world = bpy.data.worlds.new("FrontPickWorld")
scene.world.use_nodes = True
bg = scene.world.node_tree.nodes.get("Background")
if bg is not None:
    bg.inputs[0].default_value = (0.55, 0.55, 0.58, 1.0)
    bg.inputs[1].default_value = 1.0

meshes = [o for o in bpy.data.objects if o.type == "MESH"]
if not meshes:
    raise RuntimeError("no mesh")

mins = Vector((1e9, 1e9, 1e9))
maxs = Vector((-1e9, -1e9, -1e9))
for obj in meshes:
    for corner in obj.bound_box:
        w = obj.matrix_world @ Vector(corner)
        mins.x = min(mins.x, w.x); mins.y = min(mins.y, w.y); mins.z = min(mins.z, w.z)
        maxs.x = max(maxs.x, w.x); maxs.y = max(maxs.y, w.y); maxs.z = max(maxs.z, w.z)
center = (mins + maxs) * 0.5
size = maxs - mins
radius = max(size.length * 0.55, 0.15)
dist = max(radius * 3.2, 0.9)
scale = max(radius, 0.2)

def add_area(name, loc, energy):
    data = bpy.data.lights.new(name=name, type="AREA")
    data.energy = energy
    data.size = max(0.35, min(1.5, scale * 0.8))
    obj = bpy.data.objects.new(name, data)
    obj.location = loc
    bpy.context.scene.collection.objects.link(obj)

add_area("Key", center + Vector((dist, -dist, dist * 0.9)), 400 * scale)
add_area("Fill", center + Vector((-dist * 0.8, -dist * 0.5, dist * 0.5)), 180 * scale)
add_area("Rim", center + Vector((0.0, dist, dist * 0.7)), 120 * scale)

cam_data = bpy.data.cameras.new("FrontPickCam")
cam = bpy.data.objects.new("FrontPickCam", cam_data)
bpy.context.scene.collection.objects.link(cam)
scene.camera = cam

phi = math.radians(float(elevation_deg))
paths = []
for view in views:
    label = str(view["label"])
    theta = float(view["theta"])
    x = dist * math.cos(phi) * math.cos(theta)
    y = dist * math.cos(phi) * math.sin(theta)
    z = dist * math.sin(phi)
    eye = center + Vector((x, y, z))
    cam.location = eye
    cam.rotation_euler = (center - eye).to_track_quat("-Z", "Y").to_euler()
    if hasattr(cam.data, "lens"):
        cam.data.lens = 50.0
    out_path = out_dir / f"{label}.png"
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    paths.append(str(out_path))

print("CA3D_FRONT_PICK_RENDER_OK")
for p in paths:
    print("CA3D_FRONT_PICK_PATH", p)
'''


class _DecisionBackend(Protocol):
    def decide(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> Any: ...


@dataclass
class FrontYawPickerConfig:
    enabled: bool = True
    elevation_deg: float = 22.0
    resolution: tuple[int, int] = (512, 512)
    timeout_seconds: int = 240


@dataclass
class FrontYawPickResult:
    ok: bool
    choice: str = "none"
    apply_yaw_deg: float = 0.0
    pending_yaw_deg: float = 0.0
    reason: str = ""
    image_paths: dict[str, str] = field(default_factory=dict)
    applied: bool = False
    skip_reason: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    exec_log: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "choice": self.choice,
            "apply_yaw_deg": self.apply_yaw_deg,
            "pending_yaw_deg": self.pending_yaw_deg,
            "reason": self.reason,
            "image_paths": self.image_paths,
            "applied": self.applied,
            "skip_reason": self.skip_reason,
            "raw": self.raw,
            "exec_log": self.exec_log,
        }


def pending_front_yaw_deg(pick: dict[str, Any] | FrontYawPickResult | None) -> float:
    """Yaw still needed at import when bake did not land on the mesh."""
    if pick is None:
        return 0.0
    data = pick.to_dict() if isinstance(pick, FrontYawPickResult) else dict(pick)
    if bool(data.get("applied")):
        return 0.0
    if data.get("pending_yaw_deg") is not None:
        try:
            pending = float(data.get("pending_yaw_deg") or 0.0)
        except (TypeError, ValueError):
            pending = 0.0
        if abs(pending) > 1e-6:
            return pending
    try:
        yaw = float(data.get("apply_yaw_deg") or 0.0)
    except (TypeError, ValueError):
        yaw = 0.0
    return yaw if abs(yaw) > 1e-6 else 0.0


def is_verified_front_pick(
    pick: dict[str, Any] | FrontYawPickResult | None,
) -> bool:
    """True when the picker identified a concrete front and it is baked or already +Y."""
    if pick is None:
        return False
    data = pick.to_dict() if isinstance(pick, FrontYawPickResult) else dict(pick)
    choice = str(data.get("choice") or "none").strip().upper()
    if not bool(data.get("ok")) or choice not in LABEL_ORDER:
        return False
    if bool(data.get("applied")):
        return True
    pending = pending_front_yaw_deg(data)
    return choice == "A" and abs(pending) <= 1e-6


def load_job_front_pick(job_dir: Path) -> dict[str, Any] | None:
    """Newest front_pick.json under an asset job directory."""
    root = Path(job_dir)
    if not root.is_dir():
        return None
    matches = sorted(
        root.glob("generator/candidates/*/normalize/front_pick/front_pick.json"),
        key=lambda p: p.stat().st_mtime,
    )
    matches = sorted(set(matches) | set(root.glob('j/*/front_pick.json')),
                     key=lambda p:p.stat().st_mtime)
    if not matches:
        matches = sorted(root.glob("**/front_pick.json"), key=lambda p: p.stat().st_mtime)
    # A later normalization makes every older front pick stale, including a
    # fallback match from another candidate. Never double-bake a stale yaw.
    markers = list(root.glob('**/normalization.json'))
    latest_normalization = max((p.stat().st_mtime_ns for p in markers), default=0)
    matches = [p for p in matches if p.stat().st_mtime_ns >= latest_normalization]
    if not matches:
        return None
    try:
        loaded = json.loads(matches[-1].read_text(encoding="utf-8"))
    except Exception:
        return None
    return loaded if isinstance(loaded, dict) else None


def _write_front_applied_pose(blend_path: Path, out_dir: Path) -> None:
    payload = {
        "up_axis": "+Z",
        "front_axis_candidates": [
            {
                "axis": "+Y",
                "confidence": 0.85,
                "evidence": "front_yaw_picker_applied",
            }
        ],
        "notes": "front_yaw_applied",
        "front_applied": True,
    }
    atomic_write_json(out_dir / "pose_front.json", payload)
    desc_path = Path(blend_path).parent / "pose_descriptor.json"
    existing: dict[str, Any] = {}
    if desc_path.is_file():
        try:
            loaded = json.loads(desc_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}
    desc = load_pose_descriptor(existing) or load_pose_descriptor(payload)
    if desc is None:
        atomic_write_json(desc_path, payload)
        return
    desc.up_axis = "+Z"
    desc.front_axis_candidates = [
        AxisCandidate(axis="+Y", confidence=0.85, evidence="front_yaw_picker_applied")
    ]
    note = (desc.notes or "").strip()
    if "front_yaw_applied" not in note:
        desc.notes = f"{note} front_yaw_applied".strip()
    atomic_write_json(desc_path, desc.model_dump(mode="json"))


def _exec_log_payload(exec_res: Any) -> dict[str, Any]:
    return {
        "ok": bool(getattr(exec_res, "ok", False)),
        "error_code": getattr(exec_res, "error_code", None),
        "error_message": str(getattr(exec_res, "error_message", "") or "")[:600],
        "stdout_tail": str(getattr(exec_res, "stdout", "") or "")[-1200:],
        "stderr_tail": str(getattr(exec_res, "stderr", "") or "")[-1200:],
    }


class FrontYawPicker:
    def __init__(
        self,
        backend: _DecisionBackend,
        *,
        blender_command: Path,
        config: FrontYawPickerConfig | None = None,
    ):
        self.backend = backend
        self.blender_command = Path(blender_command)
        self.config = config or FrontYawPickerConfig()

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

    def build_render_script(self, out_dir: Path, *, views=None, resolution=None) -> str:
        out_dir = Path(out_dir)
        views = views or [
            {"label": lab, "theta": LABEL_THETA[lab]} for lab in LABEL_ORDER
        ]
        views_json = json.dumps(views).replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
        return (
            _RENDER_SCRIPT.replace("__OUT__", str(out_dir.resolve()).replace("\\", "\\\\"))
            .replace("__RES_X__", str(int((resolution or self.config.resolution)[0])))
            .replace("__RES_Y__", str(int((resolution or self.config.resolution)[1])))
            .replace("__ELEVATION__", str(float(self.config.elevation_deg)))
            .replace("__VIEWS_JSON__", views_json)
        )

    @staticmethod
    def collect_rendered_views(out_dir: Path) -> dict[str, Path]:
        paths: dict[str, Path] = {}
        for lab in LABEL_ORDER:
            p = Path(out_dir) / f"{lab}.png"
            if not p.is_file():
                raise RuntimeError(f"missing front pick image: {p}")
            annotate_orientation_image(p, f"Image {lab}")
            paths[lab] = p
        return paths

    def render_four_views(self, blend: Path, out_dir: Path) -> dict[str, Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        script = self.build_render_script(out_dir)
        with tempfile.TemporaryDirectory(prefix="ca3d_front_pick_") as td:
            script_path = Path(td) / "front_pick_render.py"
            script_path.write_text(script, encoding="utf-8")
            proc = managed_run(
                [
                    str(self.blender_command),
                    "--background",
                    str(Path(blend).resolve()),
                    "--python",
                    str(script_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.config.timeout_seconds,
             stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if RENDER_OK not in out:
            raise RuntimeError(
                f"front pick render failed: {(proc.stderr or '')[-800:]}"
            )
        return self.collect_rendered_views(out_dir)

    def pick(
        self,
        *,
        display_name: str,
        description: str,
        image_paths: dict[str, Path],
    ) -> tuple[str, str, dict[str, Any]]:
        user_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Asset: {display_name}\n"
                    f"Description: {description}\n"
                    "Below are Image A, Image B, Image C, Image D of the same object.\n"
                    "Pick which one shows the semantic FRONT facing the camera, or none."
                ),
            }
        ]
        for lab in LABEL_ORDER:
            user_parts.append({"type": "text", "text": f"Image {lab}:"})
            img = self._image_part(str(image_paths[lab]))
            if img:
                user_parts.append(img)
        messages = [
            {"role": "system", "content": FRONT_PICK_SYSTEM},
            {"role": "user", "content": user_parts},
        ]
        decision = self.backend.decide(messages=messages, tools=FRONT_PICK_TOOL_SCHEMAS)
        if getattr(decision, "tool", None) != "submit_front_pick":
            return "none", f"unexpected tool {getattr(decision, 'tool', None)}", {}
        args = dict(getattr(decision, "arguments", None) or {})
        choice = str(args.get("choice") or "none").strip().upper()
        if choice not in {"A", "B", "C", "D", "NONE"}:
            choice = "none"
        if choice == "NONE":
            choice = "none"
        reason = str(args.get("reason") or "")[:300]
        return choice, reason, args

    def run(
        self,
        *,
        blend_path: Path,
        out_dir: Path,
        display_name: str,
        description: str,
        empty_scene: Path | None = None,
        blender_guard=None,
    ) -> FrontYawPickResult:
        """Render A–D, VLM pick once, optionally apply yaw in-place on blend_path."""
        _ = empty_scene  # reserved; apply uses blend as source/dest
        if not self.config.enabled:
            return FrontYawPickResult(ok=True, skip_reason="disabled")

        blend_path = Path(blend_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        guard = blender_guard or nullcontext
        try:
            with guard():
                paths = self.render_four_views(blend_path, out_dir / "views")
        except Exception as e:  # noqa: BLE001
            result = FrontYawPickResult(
                ok=False,
                skip_reason=f"render_failed: {e}",
            )
            atomic_write_json(out_dir / "front_pick.json", result.to_dict())
            return result

        choice, reason, raw = self.pick(
            display_name=display_name,
            description=description,
            image_paths=paths,
        )
        return self.finish_choice(blend_path=blend_path,out_dir=out_dir,choice=choice,
            reason=reason,raw=raw,paths=paths,blender_guard=guard)

    def finish_choice(self,*,blend_path,out_dir,choice,reason,raw,paths,blender_guard=None,capture_manifest=False):
        """Apply a reported discrete choice; no additional model request."""
        blend_path=Path(blend_path);out_dir=Path(out_dir)
        guard=blender_guard or nullcontext
        apply_yaw = LABEL_TO_YAW.get(choice, 0.0) if choice != "none" else 0.0
        result = FrontYawPickResult(
            ok=True,
            choice=choice,
            apply_yaw_deg=apply_yaw,
            reason=reason,
            image_paths={k: str(v) for k, v in paths.items()},
            raw=raw,
        )

        if choice != "none" and abs(apply_yaw) > 1e-6:
            code = build_apply_yaw_z_code(apply_yaw)
            # Keep Blender's save target short. Blender appends "@" while saving,
            # so the old nested name crossed Windows MAX_PATH in deep job dirs.
            tmp_out = blend_path.with_name(".front.blend")
            last_res = None
            for _attempt in range(1 if capture_manifest else 2):
                with guard():
                    if capture_manifest:
                        from native3d.creator.generation.normalization import apply_with_inspection
                        exec_res=apply_with_inspection(self.blender_command,blend_path,out_dir,code,
                            timeout_seconds=self.config.timeout_seconds)
                    else:
                        exec_res = execute_candidate(
                            self.blender_command,
                            blend_path,
                            tmp_out,
                            code,
                            timeout_seconds=self.config.timeout_seconds,
                        )
                last_res = exec_res
                result.exec_log = _exec_log_payload(exec_res)
                if exec_res.ok and (capture_manifest or tmp_out.is_file()):
                    if not capture_manifest:shutil.copy2(tmp_out, blend_path)
                    result.applied = True
                    result.pending_yaw_deg = 0.0
                    try:
                        _write_front_applied_pose(blend_path, out_dir)
                    except Exception:
                        pass
                    break
            if not capture_manifest and tmp_out.is_file():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass
            if not result.applied:
                result.ok = False
                result.pending_yaw_deg = apply_yaw
                err = ""
                if last_res is not None:
                    err = str(last_res.error_message or last_res.error_code or "")
                result.skip_reason = f"apply_yaw_failed: {err or 'unknown'}"
        elif choice == "none":
            result.skip_reason = "vlm_chose_none"
        else:
            result.applied = False
            result.pending_yaw_deg = 0.0
            result.skip_reason = "already_front_A"
            try:
                _write_front_applied_pose(blend_path, out_dir)
            except Exception:
                pass

        atomic_write_json(out_dir / "front_pick.json", result.to_dict())
        return result
