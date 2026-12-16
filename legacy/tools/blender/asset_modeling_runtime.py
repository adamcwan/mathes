"""Asset Subagent runtime modeling vocabulary (host-side source of truth).

These helpers are injected into Blender execute namespaces for execute_asset_code.
They do NOT get written into .blend files. Main-scene execute_blender_code is unchanged.
"""

from __future__ import annotations

import json
import textwrap
from typing import Any


API_SIGNATURES_DOC = textwrap.dedent(
    """
    # Runtime modeling API (pre-injected — do NOT redefine)

    Units: meters. Axis: Blender Z-up. Rotations: radians euler XYZ.
    Object names become `{asset_id}__{part_id}`. Collection: `ASSET__{asset_id}`.
    Escape hatch: raw bpy / bmesh always allowed on returned Objects.

    ## Signatures

    # After name (and color for mat), all args are keyword-only (*).
    # Do NOT pass loc/size/material/radius/depth as positional.

    mat(name, color, *, metallic=0.0, roughness=0.45,
        emission=None, emission_strength=1.0) -> Material

    cube(name, *, loc, size, material, bevel=0.04,
         rot=(0, 0, 0), col=None, role=None,
         bevel_segments=3, shade_smooth=False) -> Object
        # size = full extents (X,Y,Z), not half-extents

    cyl(name, *, loc, radius, depth, material,
        rot=(0, 0, 0), vertices=48, col=None, role=None,
        bevel=0.0, bevel_segments=3, shade_smooth=True) -> Object
        # depth along local Z; rotate for horizontal bearings/wheels

    uv_sphere(name, *, loc, radii, material,
              rot=(0, 0, 0), segments=32, ring_count=16,
              col=None, role=None, shade_smooth=True) -> Object
        # radii = (rx, ry, rz)

    cable(name, *, points, radius, material,
          col=None, role="cable", cyclic=False,
          resolution_u=6, bevel_resolution=4,
          handle_type="AUTO", to_mesh=True) -> Object
        # points: list[(x,y,z)] describing path states (start/sag/bend/end)

    CA3D_TEXTURE_IMAGE -> stable clean-view path selected for image-to-3D
    ca3d_load_texture_image() -> bpy.types.Image
        # Raises FileNotFoundError when no clean-view is staged. Never falls back
        # to the full-scene reference image.

    ## Hard rules
    - Prefer these helpers for manufactured primitives; do NOT `def mat/cube/cyl/...`.
    - Call with keywords: cube(name, loc=..., size=..., material=...); never positional mix.
    - Helpers auto: apply scale, optional bevel, materials, ASSET__ collection, ca3d_* tags.
    - Same part name upserts (rebuild geometry, preserve ca3d_uuid).
    - Never create a mesh named exactly `{asset_id}` (reserved for import root).
    """
).strip()


def build_asset_modeling_preamble(
    asset_id: str,
    *,
    texture_image: str | Any | None = None,
) -> str:
    """Return Blender-executable preamble defining mat/cube/cyl/uv_sphere/cable."""
    if not asset_id or not str(asset_id).strip():
        raise ValueError("asset_id required for modeling runtime preamble")
    aid = str(asset_id).strip()
    aid_lit = json.dumps(aid)
    texture_lit = json.dumps(str(texture_image)) if texture_image else "None"
    return textwrap.dedent(
        f"""
        # === CA3D asset modeling runtime (auto-injected) ===
        import os as _ca3d_os
        import uuid as _ca3d_uuid
        import bpy as _bpy

        CA3D_ASSET_ID = {aid_lit}
        CA3D_TEXTURE_IMAGE = {texture_lit}

        def ca3d_load_texture_image():
            if not CA3D_TEXTURE_IMAGE or not _ca3d_os.path.isfile(CA3D_TEXTURE_IMAGE):
                raise FileNotFoundError(
                    "No staged clean-view texture. Generate/select a clean view first; "
                    "full-scene reference fallback is forbidden."
                )
            return _bpy.data.images.load(CA3D_TEXTURE_IMAGE, check_existing=True)

        def _ca3d_vec3(v, name="value"):
            if v is None:
                raise ValueError(f"{{name}} required")
            if len(v) != 3:
                raise ValueError(f"{{name}} must have 3 components, got {{v!r}}")
            return (float(v[0]), float(v[1]), float(v[2]))

        def _ca3d_color(color):
            if color is None:
                raise ValueError("color required")
            vals = list(color)
            if len(vals) == 3:
                vals = vals + [1.0]
            if len(vals) != 4:
                raise ValueError(f"color must be RGB or RGBA, got {{color!r}}")
            return (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))

        def _ca3d_sanitize_part(part_id):
            pid = str(part_id or "").strip()
            if not pid:
                raise ValueError("part name/part_id required")
            if pid == CA3D_ASSET_ID:
                raise ValueError(
                    f"part name '{{pid}}' equals asset_id; reserved for import root"
                )
            prefix = CA3D_ASSET_ID + "__"
            if pid.startswith(prefix):
                pid = pid[len(prefix):]
            if not pid:
                raise ValueError("empty part_id after stripping asset prefix")
            return pid

        def _ca3d_object_name(part_id):
            return f"{{CA3D_ASSET_ID}}__{{_ca3d_sanitize_part(part_id)}}"

        def _ca3d_mat_name(key):
            key = str(key or "").strip()
            if not key:
                raise ValueError("material name required")
            prefix = CA3D_ASSET_ID + "__"
            if key.startswith(prefix):
                return key
            return prefix + key

        def _ca3d_collection(create=True):
            name = f"ASSET__{{CA3D_ASSET_ID}}"
            col = _bpy.data.collections.get(name)
            if col is None and create:
                col = _bpy.data.collections.new(name)
                _bpy.context.scene.collection.children.link(col)
            return col

        def _ca3d_resolve_material(material):
            if isinstance(material, str):
                m = _bpy.data.materials.get(_ca3d_mat_name(material))
                if m is None:
                    m = _bpy.data.materials.get(material)
                if m is None:
                    raise ValueError(f"unknown material '{{material}}'; create with mat() first")
                return m
            if material is None:
                raise ValueError("material required")
            return material

        def _ca3d_link_asset(obj, col=None):
            target = col if col is not None else _ca3d_collection(create=True)
            for c in list(obj.users_collection):
                c.objects.unlink(obj)
            if obj.name not in target.objects:
                target.objects.link(obj)
            sc = _bpy.context.scene.collection
            if obj.name in sc.objects and target != sc:
                sc.objects.unlink(obj)

        def _ca3d_tag(obj, part_id, role=None, preserve_uuid=None):
            pid = _ca3d_sanitize_part(part_id)
            obj["ca3d_asset_id"] = CA3D_ASSET_ID
            obj["ca3d_part_id"] = pid
            obj["ca3d_semantic_role"] = str(role or pid)
            obj["ca3d_uuid"] = preserve_uuid or str(_ca3d_uuid.uuid4())

        def _ca3d_upsert_prepare(part_id):
            oname = _ca3d_object_name(part_id)
            old = _bpy.data.objects.get(oname)
            preserved = None
            if old is not None:
                preserved = old.get("ca3d_uuid")
                _bpy.data.objects.remove(old, do_unlink=True)
            return oname, preserved

        def _ca3d_activate(obj):
            _bpy.context.view_layer.objects.active = obj
            for o in _bpy.context.view_layer.objects:
                o.select_set(o == obj)

        def _ca3d_apply_scale(obj):
            _ca3d_activate(obj)
            _bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

        def _ca3d_add_bevel(obj, width, segments=3, apply_mod=False):
            if not width or float(width) <= 0:
                return
            mod = obj.modifiers.new("Soft manufactured edges", "BEVEL")
            mod.width = float(width)
            mod.segments = int(segments)
            if apply_mod:
                _ca3d_activate(obj)
                _bpy.ops.object.modifier_apply(modifier=mod.name)

        def _ca3d_shade_smooth(obj, enable=True):
            if obj.type != "MESH" or obj.data is None:
                return
            for poly in obj.data.polygons:
                poly.use_smooth = bool(enable)

        def mat(name, color, *, metallic=0.0, roughness=0.45,
                emission=None, emission_strength=1.0):
            mname = _ca3d_mat_name(name)
            m = _bpy.data.materials.get(mname)
            if m is None:
                m = _bpy.data.materials.new(mname)
            m.use_nodes = True
            rgba = _ca3d_color(color)
            m.diffuse_color = rgba
            bsdf = ca3d_bsdf(m) if "ca3d_bsdf" in globals() else None
            if bsdf is None:
                nodes = m.node_tree.nodes
                bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
                if bsdf is None:
                    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.inputs["Base Color"].default_value = rgba
            bsdf.inputs["Metallic"].default_value = float(metallic)
            bsdf.inputs["Roughness"].default_value = float(roughness)
            if emission is not None:
                ergba = _ca3d_color(emission)
                if "Emission Color" in bsdf.inputs:
                    bsdf.inputs["Emission Color"].default_value = ergba
                elif "Emission" in bsdf.inputs:
                    bsdf.inputs["Emission"].default_value = ergba
                if "Emission Strength" in bsdf.inputs:
                    bsdf.inputs["Emission Strength"].default_value = float(emission_strength)
            return m

        def cube(name, *, loc, size, material, bevel=0.04, rot=(0, 0, 0), col=None,
                 role=None, bevel_segments=3, shade_smooth=False):
            part = _ca3d_sanitize_part(name)
            oname, uuid_keep = _ca3d_upsert_prepare(part)
            loc = _ca3d_vec3(loc, "loc")
            size = _ca3d_vec3(size, "size")
            rot = _ca3d_vec3(rot, "rot")
            mat_obj = _ca3d_resolve_material(material)
            # Default cube is 2m (-1..1); scale by half-extents so `size` is full dims.
            _bpy.ops.mesh.primitive_cube_add(location=loc, rotation=rot)
            o = _bpy.context.object
            o.name = oname
            o.scale = (float(size[0]) / 2.0, float(size[1]) / 2.0, float(size[2]) / 2.0)
            _ca3d_apply_scale(o)
            _ca3d_add_bevel(o, bevel, segments=bevel_segments, apply_mod=False)
            if o.data.materials:
                o.data.materials.clear()
            o.data.materials.append(mat_obj)
            _ca3d_shade_smooth(o, shade_smooth)
            _ca3d_tag(o, part, role=role, preserve_uuid=uuid_keep)
            _ca3d_link_asset(o, col=col)
            return o

        def cyl(name, *, loc, radius, depth, material, rot=(0, 0, 0), vertices=48,
                col=None, role=None, bevel=0.0, bevel_segments=3, shade_smooth=True):
            part = _ca3d_sanitize_part(name)
            oname, uuid_keep = _ca3d_upsert_prepare(part)
            loc = _ca3d_vec3(loc, "loc")
            rot = _ca3d_vec3(rot, "rot")
            mat_obj = _ca3d_resolve_material(material)
            _bpy.ops.mesh.primitive_cylinder_add(
                vertices=int(vertices),
                radius=float(radius),
                depth=float(depth),
                location=loc,
                rotation=rot,
            )
            o = _bpy.context.object
            o.name = oname
            _ca3d_add_bevel(o, bevel, segments=bevel_segments, apply_mod=False)
            if o.data.materials:
                o.data.materials.clear()
            o.data.materials.append(mat_obj)
            _ca3d_shade_smooth(o, shade_smooth)
            _ca3d_tag(o, part, role=role, preserve_uuid=uuid_keep)
            _ca3d_link_asset(o, col=col)
            return o

        def uv_sphere(name, *, loc, radii, material, rot=(0, 0, 0), segments=32,
                      ring_count=16, col=None, role=None, shade_smooth=True):
            part = _ca3d_sanitize_part(name)
            oname, uuid_keep = _ca3d_upsert_prepare(part)
            loc = _ca3d_vec3(loc, "loc")
            radii = _ca3d_vec3(radii, "radii")
            rot = _ca3d_vec3(rot, "rot")
            mat_obj = _ca3d_resolve_material(material)
            _bpy.ops.mesh.primitive_uv_sphere_add(
                segments=int(segments),
                ring_count=int(ring_count),
                radius=1.0,
                location=loc,
                rotation=rot,
            )
            o = _bpy.context.object
            o.name = oname
            o.scale = (float(radii[0]), float(radii[1]), float(radii[2]))
            _ca3d_apply_scale(o)
            if o.data.materials:
                o.data.materials.clear()
            o.data.materials.append(mat_obj)
            _ca3d_shade_smooth(o, shade_smooth)
            _ca3d_tag(o, part, role=role, preserve_uuid=uuid_keep)
            _ca3d_link_asset(o, col=col)
            return o

        def cable(name, *, points, radius, material, col=None, role="cable",
                  cyclic=False, resolution_u=6, bevel_resolution=4,
                  handle_type="AUTO", to_mesh=True):
            part = _ca3d_sanitize_part(name)
            oname, uuid_keep = _ca3d_upsert_prepare(part)
            if points is None or len(points) < 2:
                raise ValueError("cable points need at least 2 positions")
            pts = [_ca3d_vec3(p, f"points[{{i}}]") for i, p in enumerate(points)]
            mat_obj = _ca3d_resolve_material(material)
            curve_data = _bpy.data.curves.new(oname + "Curve", type="CURVE")
            curve_data.dimensions = "3D"
            curve_data.resolution_u = int(resolution_u)
            curve_data.bevel_depth = float(radius)
            curve_data.bevel_resolution = int(bevel_resolution)
            spline = curve_data.splines.new("BEZIER")
            spline.bezier_points.add(len(pts) - 1)
            ht = str(handle_type or "AUTO").upper()
            if ht not in {{"AUTO", "VECTOR", "ALIGNED", "FREE"}}:
                ht = "AUTO"
            for bp, co in zip(spline.bezier_points, pts):
                bp.co = (float(co[0]), float(co[1]), float(co[2]))
                bp.handle_left_type = ht
                bp.handle_right_type = ht
            spline.use_cyclic_u = bool(cyclic)
            if curve_data.materials:
                curve_data.materials.clear()
            curve_data.materials.append(mat_obj)
            existing = _bpy.data.objects.get(oname)
            if existing is not None:
                _bpy.data.objects.remove(existing, do_unlink=True)
            obj = _bpy.data.objects.new(oname, curve_data)
            _bpy.context.scene.collection.objects.link(obj)
            _ca3d_tag(obj, part, role=role, preserve_uuid=uuid_keep)
            _ca3d_link_asset(obj, col=col)
            if to_mesh:
                _ca3d_activate(obj)
                _bpy.ops.object.convert(target="MESH")
                obj = _bpy.context.object
                obj.name = oname
                _ca3d_tag(obj, part, role=role, preserve_uuid=uuid_keep)
                _ca3d_link_asset(obj, col=col)
            return obj
        # === end CA3D asset modeling runtime ===
        """
    ).strip() + "\n"


def runtime_api_inspect_payload(asset_id: str | None = None) -> dict[str, Any]:
    """Payload for inspect_asset(query=runtime_api)."""
    return {
        "doc": API_SIGNATURES_DOC,
        "functions": [
            "mat",
            "cube",
            "cyl",
            "uv_sphere",
            "cable",
            "ca3d_load_texture_image",
        ],
        "asset_id": asset_id,
        "source_module": "tools/blender/asset_modeling_runtime.py",
        "notes": [
            "Helpers are auto-injected before execute_asset_code runs.",
            "Do not redefine them in submitted code.",
            "Raw bpy remains available as an escape hatch.",
        ],
    }
