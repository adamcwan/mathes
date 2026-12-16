---
name: blender_materials
audience: asset_generator
description: Blender 5 材质节点 API（locale-safe）与后续复杂材质扩展约定
always: true
max_chars: 2500
---

# Blender materials (locale-safe)

## Hard rules (Blender 5.0)

- After `mat.use_nodes = True`, get Principled BSDF by **node type**, never by English display name.
- Chinese UI names the node `原理 BSDF`; `nodes.get("Principled BSDF")` returns `None` and color changes silently no-op.

```python
bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
bsdf.inputs["Roughness"].default_value = 0.8
```

## Forbidden

```python
# BAD — locale-dependent, often fails silently
bsdf = mat.node_tree.nodes.get("Principled BSDF")
bsdf = mat.node_tree.nodes["Principled BSDF"]
```

## Existing materials

If `bpy.data.materials.get(name)` already exists, **still** set Base Color / Roughness (do not skip the color block). Then assign to every mesh in `ASSET__{asset_id}`.

```python
col = bpy.data.collections.get(f"ASSET__{asset_id}")
for obj in col.objects:
    if obj.type != "MESH":
        continue
    if not obj.data.materials:
        obj.data.materials.append(mat)
    else:
        obj.data.materials[0] = mat
```

## Evolution (do not hardcode only flat color forever)

- Prefer clear solid Base Color first for cartoon assets.
- Later: image textures, more node graphs, or binding outputs from a future `generate_asset_material` / 3D-gen tool — keep using type-safe BSDF lookup when touching Principled inputs.
- Never rely on scaffolding rewriting your material code; write correct bpy yourself.
