"""Deterministic world-Z yaw rotation for generated mesh objects."""

from __future__ import annotations

import textwrap


def build_apply_yaw_z_code(delta_yaw_deg: float) -> str:
    """Blender code: rotate mesh objects around world +Z, bake, then re-seat."""
    yaw = float(delta_yaw_deg)
    return textwrap.dedent(
        f"""
        import bpy
        import math
        import mathutils

        delta_rad = math.radians({yaw:.6f})
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        if not meshes:
            raise RuntimeError("apply_yaw_z: no mesh objects")
        rot = mathutils.Matrix.Rotation(delta_rad, 4, "Z")
        for obj in meshes:
            obj.matrix_world = rot @ obj.matrix_world
        bpy.context.view_layer.update()
        ident = mathutils.Matrix.Identity(4)
        for obj in meshes:
            obj.data.transform(obj.matrix_world)
            obj.data.update()
            obj.matrix_world = ident
        bpy.context.view_layer.update()
        _mn = [1e18, 1e18, 1e18]
        _mx = [-1e18, -1e18, -1e18]
        _found = False
        for obj in meshes:
            for _c in obj.bound_box:
                _w = obj.matrix_world @ mathutils.Vector(_c)
                _mn[0] = min(_mn[0], _w.x)
                _mn[1] = min(_mn[1], _w.y)
                _mn[2] = min(_mn[2], _w.z)
                _mx[0] = max(_mx[0], _w.x)
                _mx[1] = max(_mx[1], _w.y)
                _mx[2] = max(_mx[2], _w.z)
                _found = True
        if _found:
            _offset = mathutils.Vector((
                -(_mn[0] + _mx[0]) / 2.0,
                -(_mn[1] + _mx[1]) / 2.0,
                -_mn[2],
            ))
            for obj in meshes:
                obj.matrix_world.translation += _offset
            bpy.context.view_layer.update()
        print("CA3D_APPLY_YAW_OK", {yaw:.4f})
        """
    )
