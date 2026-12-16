---
name: curve_modeling
audience: asset_generator
description: Bezier/curve-based shapes for organic handles, leaves, fluting, arched silhouettes
always: false
on_demand_triggers: [curve, bezier, handle, leaf, plant, flute, arch, organic]
max_chars: 2800
---

# Curve / Bezier modeling (Blender 5.0)

Use curves when primitives look too blocky: kettle handles, plant leaves, fluted walls,
arched sofa backs, lampshade profiles.

## Prefer when

- Organic silhouettes (leaves, C-handles)
- Path extrusion (tube along a curve)
- Profile sweep (circle bevel object along a path)

## Bezier path + bevel (tube / handle)

```python
import bpy
from mathutils import Vector

# Path
bpy.ops.curve.primitive_bezier_curve_add(location=(0, 0, 0.4))
path = bpy.context.active_object
path.name = "handle_path"
path.data.dimensions = "3D"
path.data.resolution_u = 12
# Edit endpoint handles as needed via path.data.splines[0].bezier_points

# Circular bevel profile
bpy.ops.curve.primitive_bezier_circle_add(radius=0.02, location=(0, 0, 0))
profile = bpy.context.active_object
profile.name = "handle_profile"
path.data.bevel_mode = "OBJECT"
path.data.bevel_object = profile
path.data.use_fill_caps = True

# Convert to mesh for asset tagging / rigid body
bpy.ops.object.select_all(action="DESELECT")
path.select_set(True)
bpy.context.view_layer.objects.active = path
bpy.ops.object.convert(target="MESH")
mesh_obj = bpy.context.active_object
# delete leftover profile if unused
```

## Bezier circle extruded to leaf-like disk

```python
bpy.ops.curve.primitive_bezier_circle_add(radius=0.08, location=(0, 0, 0.5))
leaf = bpy.context.active_object
leaf.data.dimensions = "2D"
leaf.data.extrude = 0.002
leaf.data.bevel_depth = 0.001
bpy.ops.object.convert(target="MESH")
```

## Fluted cylinder (cream kettle body)

Prefer many thin cylinders or a cylinder + array of shallow grooves; full curve fluting
is optional. If using curves, keep poly count reasonable (poly_budget).

## Hard rules

- After convert to MESH, set `ca3d_uuid`, `ca3d_asset_id`, `ca3d_part_id`, `ca3d_semantic_role`
  and link under `ASSET__{asset_id}`.
- Delete leftover curve helpers / bevel objects not needed in the published asset.
- Do not leave CURVE objects as the only representation if validation expects MESH parts.
- Still allowed: cube / cylinder / uv_sphere / plane for boxes, pots, drawer carcasses.
- Forbidden API: `primitive_round_cube_add`, `bpy.ops.camera.add`, `bpy.ops.light.add`.
