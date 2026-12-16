"""Asset studio rendering: EEVEE product turntable on an isolated working copy."""

from __future__ import annotations

import json
import shutil
import subprocess
from native3d.creator.local import managed_run
import tempfile
from pathlib import Path
from typing import Any

from state.atomic_io import file_sha256
from state.tool_result import ImageRef, ToolFailure
from tools.scene.axis_overlay import WORLD_AXIS_BPY_BLOCK

RENDER_OK = "CA3D_ASSET_RENDER_OK"

ASSET_STUDIO_SCRIPT = r'''
import bpy
import json
from mathutils import Vector
from pathlib import Path

out_dir = Path(r"""__OUT__""")
out_dir.mkdir(parents=True, exist_ok=True)
res_x, res_y = __RES_X__, __RES_Y__
exposure = __EXPOSURE__
film_transparent = __FILM_TRANSPARENT__
views = json.loads(r"""__VIEWS_JSON__""")
subdir_mode = __SUBDIR_MODE__

for obj in list(bpy.data.objects):
    if obj.type in {"CAMERA", "LIGHT"}:
        bpy.data.objects.remove(obj, do_unlink=True)

scene = bpy.context.scene
engine_items = {item.identifier for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
if "BLENDER_EEVEE_NEXT" in engine_items:
    scene.render.engine = "BLENDER_EEVEE_NEXT"
elif "BLENDER_EEVEE" in engine_items:
    scene.render.engine = "BLENDER_EEVEE"
scene.render.image_settings.file_format = "PNG"
scene.render.resolution_x = res_x
scene.render.resolution_y = res_y
scene.render.film_transparent = bool(film_transparent)
scene.render.resolution_percentage = 100
scene.view_settings.exposure = float(exposure)

if scene.world is None:
    scene.world = bpy.data.worlds.new("AssetStudioWorld")
scene.world.use_nodes = True
bg = scene.world.node_tree.nodes.get("Background")
if bg is not None:
    bg.inputs[0].default_value = (0.55, 0.55, 0.58, 1.0)
    bg.inputs[1].default_value = 1.0

meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render and not o.get("ca3d_axis_overlay")]
if not meshes:
    raise RuntimeError("No mesh objects to render")

__AXIS_BLOCK__

mins = Vector((1e9, 1e9, 1e9))
maxs = Vector((-1e9, -1e9, -1e9))
for obj in meshes:
    for corner in obj.bound_box:
        w = obj.matrix_world @ Vector(corner)
        mins.x = min(mins.x, w.x); mins.y = min(mins.y, w.y); mins.z = min(mins.z, w.z)
        maxs.x = max(maxs.x, w.x); maxs.y = max(maxs.y, w.y); maxs.z = max(maxs.z, w.z)
center = (mins + maxs) * 0.5
size = maxs - mins
radius = max(size.length * 0.5, 0.05)
dist = max(radius * 3.2, 0.8)
scale = max(radius, 0.2)

def add_area(name, loc, energy):
    data = bpy.data.lights.new(name=name, type="AREA")
    data.energy = energy
    data.size = max(0.35, min(1.5, scale * 0.8))
    obj = bpy.data.objects.new(name, data)
    obj.location = loc
    bpy.context.scene.collection.objects.link(obj)

add_area("StudioKey", center + Vector((dist, -dist, dist * 0.9)), 400 * scale)
add_area("StudioFill", center + Vector((-dist * 0.8, -dist * 0.5, dist * 0.5)), 180 * scale)
add_area("StudioRim", center + Vector((0.0, dist, dist * 0.7)), 120 * scale)

cam_data = bpy.data.cameras.new("StudioCam")
cam = bpy.data.objects.new("StudioCam", cam_data)
bpy.context.scene.collection.objects.link(cam)
scene.camera = cam

if not views:
    views = [
        {"name": "front", "location": list(center + Vector((0.0, -dist, dist * 0.35))), "rotation_euler": None, "lens_mm": 50},
        {"name": "front_left", "location": list(center + Vector((-dist * 0.7, -dist * 0.7, dist * 0.35))), "rotation_euler": None, "lens_mm": 50},
        {"name": "side", "location": list(center + Vector((-dist, 0.0, dist * 0.35))), "rotation_euler": None, "lens_mm": 50},
        {"name": "back", "location": list(center + Vector((0.0, dist, dist * 0.35))), "rotation_euler": None, "lens_mm": 50},
    ]

paths = []
for idx, view in enumerate(views):
    loc = view.get("location") or [float(center.x), float(center.y + dist), float(center.z + dist * 0.35)]
    cam.location = (float(loc[0]), float(loc[1]), float(loc[2]))
    rot = view.get("rotation_euler")
    if rot and len(rot) >= 3:
        cam.rotation_euler = (float(rot[0]), float(rot[1]), float(rot[2]))
    else:
        direction_to = center - cam.location
        cam.rotation_euler = direction_to.to_track_quat("-Z", "Y").to_euler()
    lens = view.get("lens_mm", 50)
    if hasattr(cam.data, "lens"):
        cam.data.lens = float(lens)
    name = str(view.get("name") or f"v{idx:02d}")
    if subdir_mode:
        sub = out_dir / f"v{idx:02d}"
        sub.mkdir(parents=True, exist_ok=True)
        out_path = sub / "beauty.png"
    else:
        out_path = out_dir / f"{name}.png"
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    paths.append(str(out_path))

print("CA3D_ASSET_RENDER_OK")
for p in paths:
    print("CA3D_ASSET_RENDER_PATH", p)
'''


def _views_payload(views: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not views:
        return []
    out: list[dict[str, Any]] = []
    for idx, view in enumerate(views):
        item = dict(view)
        item.setdefault("name", f"v{idx:02d}")
        out.append(item)
    return out


def build_studio_script(out_dir, *, resolution=None, views=None, exposure=0.0,
                        film_transparent=False, include_world_axes=False):
    """One source of truth for ordinary and bundled studio renders."""
    res = resolution or [512, 512]
    view_payload = _views_payload(views)
    views_json = json.dumps(view_payload).replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    return (
        ASSET_STUDIO_SCRIPT.replace("__OUT__", str(Path(out_dir).resolve()).replace("\\", "\\\\"))
        .replace("__RES_X__", str(int(res[0])))
        .replace("__RES_Y__", str(int(res[1])))
        .replace("__EXPOSURE__", str(float(exposure)))
        .replace("__FILM_TRANSPARENT__", "True" if film_transparent else "False")
        .replace("__VIEWS_JSON__", views_json)
        .replace("__SUBDIR_MODE__", "True" if view_payload else "False")
        .replace("__AXIS_BLOCK__", WORLD_AXIS_BPY_BLOCK if include_world_axes else "")
    )


def collect_studio_images(out_dir, views=None):
    out_dir = Path(out_dir)
    view_payload = _views_payload(views)
    images: list[ImageRef] = []
    if view_payload:
        for idx in range(len(view_payload)):
            p = out_dir / f"v{idx:02d}" / "beauty.png"
            if not p.is_file() or p.stat().st_size < 64:
                raise ToolFailure.of("E_BLENDER_EXEC", f"missing/empty render: {p}")
            images.append(ImageRef(path=str(p), camera_id=f"v{idx:02d}", pass_name="beauty"))
    else:
        for name in ("front", "front_left", "side", "back"):
            p = out_dir / f"{name}.png"
            if not p.is_file() or p.stat().st_size < 64:
                raise ToolFailure.of("E_BLENDER_EXEC", f"missing/empty render: {p.name}")
            images.append(ImageRef(path=str(p), camera_id=name, pass_name="beauty"))
    return images


def render_asset_studio(
    blender_command: Path,
    source_blend: Path,
    working_copy: Path,
    out_dir: Path,
    *,
    resolution: list[int] | None = None,
    views: list[dict[str, Any]] | None = None,
    exposure: float = 0.0,
    film_transparent: bool = False,
    include_world_axes: bool = False,
    timeout_seconds: int = 240,
) -> list[ImageRef]:
    """Render asset candidate in a neutral studio (single Blender invocation)."""
    blender_command = Path(blender_command)
    source_blend = Path(source_blend).resolve()
    working_copy = Path(working_copy).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not source_blend.is_file():
        raise ToolFailure.of("E_INVALID_ARGUMENT", f"source blend missing: {source_blend}")

    before = file_sha256(source_blend)
    working_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_blend, working_copy)
    with tempfile.TemporaryDirectory(prefix="ca3d_studio_render_") as td:
        script = build_studio_script(out_dir, resolution=resolution, views=views, exposure=exposure,
            film_transparent=film_transparent, include_world_axes=include_world_axes)
        script_path = Path(td) / "asset_studio_render.py"
        script_path.write_text(script, encoding="utf-8")
        cmd = [
            str(blender_command),
            "--background",
            str(working_copy),
            "--python",
            str(script_path),
        ]
        try:
            proc = managed_run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
             stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired as e:
            raise ToolFailure.of("E_BLENDER_TIMEOUT", str(e)) from e

        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if RENDER_OK not in out:
            raise ToolFailure.of(
                "E_BLENDER_EXEC",
                "Asset studio render failed or missing CA3D_ASSET_RENDER_OK",
                stdout_tail=(proc.stdout or "")[-2000:],
                stderr_tail=(proc.stderr or "")[-2000:],
            )

    after = file_sha256(source_blend)
    if after != before:
        raise ToolFailure.of("E_BLEND_PROMOTE", "asset studio render mutated source blend")

    return collect_studio_images(out_dir, views)
