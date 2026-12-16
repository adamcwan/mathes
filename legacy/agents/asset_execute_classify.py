"""Classify asset execute_code scripts that only read the scene."""

from __future__ import annotations

_WRITE_MARKERS = (
    ".location =",
    ".location+=",
    ".scale =",
    ".rotation_euler =",
    ".rotation_quaternion =",
    "bpy.ops.mesh",
    "bpy.ops.object.delete",
    "bpy.ops.object.join",
    "bpy.ops.object.duplicate",
    "bpy.ops.object.transform",
    "primitive_",
    "bmesh",
    "data.transform",
    ".co =",
    "extrude",
    "bevel",
    "subdivide",
    "modifiers.new",
    "bpy.data.objects.remove",
    "bpy.data.meshes.remove",
)


def script_mutates_geometry(code: str) -> bool:
    text = code or ""
    return any(marker in text for marker in _WRITE_MARKERS)
