---
name: sim_ready_articulated
audience: asset_generator
description: 可动家具 sim-ready：分件 mesh、rigid body、抽屉滑动关节（Blender 5）
always: false
max_chars: 3200
---

# Sim-ready articulated furniture (Blender 5.0)

Use this when `constraints.physics_hint` asks for sim-ready / movable drawers / joints.

## Geometry rules

- Separate meshes for: frame/carcass, each drawer (at least drawer front; prefer drawer as one rigid body), each leg, each knob.
- Do NOT merge drawers into the carcass. Drawers must be able to move without deforming the frame.
- Prefer primitives + bevel modifiers. Avoid fragile hand-written bmesh / crease layers.
- Tags: `ca3d_asset_id`, `ca3d_part_id`, `ca3d_semantic_role`, `ca3d_uuid`.
- Suggested part_ids: `frame`, `drawer_top`, `drawer_bottom`, `leg_fl`, `leg_fr`, `leg_bl`, `leg_br`, `knob_top`, `knob_bottom`.
- Parent knobs to their drawer objects (or keep separate with clear part_ids).

## Rigid body (Blender 5)

```python
import bpy

# Ensure world
if bpy.context.scene.rigidbody_world is None:
    bpy.ops.rigidbody.world_add()

def make_rb(obj, rb_type="ACTIVE", shape="BOX", mass=1.0):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    if obj.rigid_body is None:
        bpy.ops.rigidbody.object_add()
    obj.rigid_body.type = rb_type  # ACTIVE / PASSIVE
    obj.rigid_body.collision_shape = shape
    obj.rigid_body.mass = mass
    obj.select_set(False)

# Frame/legs: PASSIVE (static furniture)
# Drawers: ACTIVE
```

## Drawer prismatic joint (slider along local +Y pull-out)

Create an empty parented/aligned as constraint owner, or add constraint on drawer:

```python
# Drawer ACTIVE, Frame PASSIVE
drawer = bpy.data.objects["...drawer_top..."]
frame = bpy.data.objects["...frame..."]

bpy.context.view_layer.objects.active = drawer
if drawer.rigid_body_constraint is None:
    bpy.ops.rigidbody.constraint_add(type="GENERIC")
con = drawer.rigid_body_constraint
con.object1 = drawer
con.object2 = frame
# Lock rotations and lateral translations; allow pull-out axis only
for axis in ("x", "y", "z"):
    setattr(con, f"use_limit_lin_{axis}", True)
    setattr(con, f"use_limit_ang_{axis}", True)
# Example: allow local Y slide ~0..0.35 m (tune to depth)
con.limit_lin_y_lower = 0.0
con.limit_lin_y_upper = 0.35
con.limit_lin_x_lower = con.limit_lin_x_upper = 0.0
con.limit_lin_z_lower = con.limit_lin_z_upper = 0.0
for axis in ("x", "y", "z"):
    setattr(con, f"limit_ang_{axis}_lower", 0.0)
    setattr(con, f"limit_ang_{axis}_upper", 0.0)

drawer["ca3d_joint_type"] = "prismatic"
drawer["ca3d_joint_parent"] = frame.name
drawer["ca3d_joint_axis"] = "Y"
drawer["ca3d_joint_limit_m"] = 0.35
```

If `constraint_add(type="GENERIC")` fails in your build, try `type="GENERIC_SPRING"` or create an Empty with rigid body constraint linking drawer↔frame. Keep metadata custom props even if constraint setup is partial.

## Materials

Wood brown Base Color via locale-safe BSDF type lookup (`BSDF_PRINCIPLED`). Metal knobs: higher metallic, low roughness, brass-ish color.

## Finish criteria for sim-ready cabinet

- Distinct drawer meshes + frame + 4 legs (+ knobs)
- Rigid body on frame/drawers
- Prismatic-like limits (or documented ca3d_joint_* props) for both drawers
- Visual verify pass still required
