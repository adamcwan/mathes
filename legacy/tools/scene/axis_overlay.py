"""World-axis helpers for orientation renders (working copy only)."""

from __future__ import annotations

from pathlib import Path

WORLD_AXIS_BPY_BLOCK = r'''
# --- CA3D world axis overlay (render-only helpers) ---
import bpy
from mathutils import Vector

def _ca3d_add_axis_arrow(name, direction, color, origin, length):
    shaft_len = length * 0.82
    head_len = length * 0.18
    bpy.ops.mesh.primitive_cylinder_add(
        radius=length * 0.025,
        depth=shaft_len,
        location=origin + direction * (shaft_len * 0.5),
    )
    shaft = bpy.context.active_object
    shaft.name = name + "_shaft"
    shaft.rotation_mode = "QUATERNION"
    shaft.rotation_quaternion = direction.to_track_quat("Z", "Y")
    mat = bpy.data.materials.new(name=name + "_mat")
    mat.diffuse_color = (*color, 0.85)
    if hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    shaft.data.materials.append(mat)
    shaft["ca3d_axis_overlay"] = True
    bpy.ops.mesh.primitive_cone_add(
        radius1=length * 0.07,
        depth=head_len,
        location=origin + direction * (shaft_len + head_len * 0.5),
    )
    head = bpy.context.active_object
    head.name = name + "_head"
    head.rotation_mode = "QUATERNION"
    head.rotation_quaternion = direction.to_track_quat("Z", "Y")
    head.data.materials.append(mat)
    head["ca3d_axis_overlay"] = True

_axis_meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.get("ca3d_axis_overlay")]
if _axis_meshes:
    _mn = Vector((1e9, 1e9, 1e9))
    _mx = Vector((-1e9, -1e9, -1e9))
    for obj in _axis_meshes:
        for corner in obj.bound_box:
            w = obj.matrix_world @ Vector(corner)
            _mn.x = min(_mn.x, w.x); _mn.y = min(_mn.y, w.y); _mn.z = min(_mn.z, w.z)
            _mx.x = max(_mx.x, w.x); _mx.y = max(_mx.y, w.y); _mx.z = max(_mx.z, w.z)
    _origin = Vector(((_mn.x + _mx.x) * 0.5, (_mn.y + _mx.y) * 0.5, _mn.z))
    _scale = max((_mx - _mn).length * 0.5, 0.15)
    _alen = max(_scale * 0.55, 0.12)
    _ca3d_add_axis_arrow("CA3D_AXIS_X", Vector((1, 0, 0)), (0.92, 0.18, 0.18), _origin, _alen)
    _ca3d_add_axis_arrow("CA3D_AXIS_Y", Vector((0, 1, 0)), (0.18, 0.82, 0.22), _origin, _alen)
    _ca3d_add_axis_arrow("CA3D_AXIS_Z", Vector((0, 0, 1)), (0.22, 0.42, 0.95), _origin, _alen)
# --- end CA3D world axis overlay ---
'''


def annotate_orientation_image(path: str | Path, label: str) -> None:
    """Add a small caption to orientation renders."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return
    p = Path(path)
    if not p.is_file():
        return
    img = Image.open(p).convert("RGBA")
    draw = ImageDraw.Draw(img)
    text = str(label or "").strip()
    if not text:
        return
    pad = 6
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    box = (pad, pad, pad + tw + 8, pad + th + 6)
    draw.rectangle(box, fill=(0, 0, 0, 170))
    draw.text((pad + 4, pad + 2), text, fill=(255, 255, 255, 255), font=font)
    img.convert("RGB").save(p)
