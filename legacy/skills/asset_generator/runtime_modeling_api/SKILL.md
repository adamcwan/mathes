---
name: runtime_modeling_api
audience: asset_generator
description: Pre-injected mat/cube/cyl/uv_sphere/cable helpers for manufactured parts
always: true
max_chars: 2400
---

# Runtime modeling API (pre-injected)

`execute_asset_code` injects helpers before your script. **Do not redefine** `mat` / `cube` / `cyl` / `uv_sphere` / `cable`.
Raw `bpy` / `bmesh` remain available as an escape hatch on returned Objects.
For exact signatures call `inspect_asset(query="runtime_api")`.

## Units & naming

- Meters, Z-up, euler XYZ radians.
- Part name `body` → object `{asset_id}__body`, collection `ASSET__{asset_id}`.
- Same part name **upserts** (rebuilds mesh, keeps `ca3d_uuid`).
- Never create a mesh named exactly `{asset_id}` (import root).

## Prefer these helpers

**Keyword-only after `name` (and `color` for `mat`):** pass `loc=` / `size=` / `material=` / `radius=` / `depth=` / `radii=` / `points=` as keywords. Do **not** mix positional args (e.g. `cube(name, size, loc)` or `mat(name, color, 0.3, metallic=...)`).

```python
plastic = mat("plastic_black", (0.05, 0.05, 0.05), roughness=0.4)
body = cube("body", loc=(0, 0, 0.05), size=(0.12, 0.08, 0.1), material=plastic)
wheel = cyl("wheel_L", loc=(-0.05, 0, 0.02), radius=0.02, depth=0.01,
            material=plastic, rot=(1.5708, 0, 0))
knob = uv_sphere("knob", loc=(0, 0.04, 0.08), radii=(0.01, 0.01, 0.01), material=plastic)
cord = cable("power_cord",
             points=[(0, -0.04, 0.02), (0, -0.1, -0.02), (0, -0.18, -0.05)],
             radius=0.003, material=plastic)
```

- `cube(..., size=)` = **full** extents (X,Y,Z), not half-extents; default `bevel=0.04`.
- `cyl` depth along local Z — rotate for horizontal wheels/bearings.
- `cable` default `to_mesh=True` (asset-friendly); points describe path states.

## Hard rules

- Prefer helpers for boxes / cylinders / spheres / cords; use raw bpy only for true custom topology.
- Helpers already set materials, bevel (when asked), ASSET collection, and `ca3d_*` tags.
- Do not keep unused cameras/lights/helper curves in the final asset.
