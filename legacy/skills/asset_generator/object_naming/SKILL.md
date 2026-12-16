---
name: object_naming
audience: asset_generator
description: 用 inspect 返回的真名改物体；创建时统一命名与 ca3d_part_id
always: true
max_chars: 1800
---

# Object naming and edits

## Before editing existing geometry

1. Call `inspect_asset` with `query=objects` or `parts`.
2. Use **exact** `object` names from the result in `bpy.data.objects.get(...)`.
3. Do **not** guess short names like `backrest`, `armrest_L`, `button_0` if inspect shows `sofa_backrest`, `sofa_armrest_left`, `sofa_button_0`.

Silent no-ops (`if obj:` false) waste blender-exec budget and leave Verifier issues unfixed.

## When creating new parts

- Prefer `{asset_id}__{part_id}` or a consistent prefix such as `sofa_{part_id}`.
- Set `ca3d_asset_id`, `ca3d_part_id`, `ca3d_semantic_role`, `ca3d_uuid` on every mesh.
- Link objects into collection `ASSET__{asset_id}` only.

## After rename or rebuild

Re-`inspect_asset` before the next incremental edit so names stay grounded.
