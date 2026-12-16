"""Deterministic asset blend normalization: meshes belong in ASSET__{asset_id}."""

from __future__ import annotations

from pathlib import Path

from tools.blender.candidate_exec import execute_candidate
from state.sync_coordinator import ExecutionResult


def build_canonicalize_bpy(*, asset_id: str) -> str:
    """Return bpy body that links orphan meshes into ASSET__{asset_id}."""
    key = asset_id.replace("\\", "\\\\").replace('"', '\\"')
    coll_name = f"ASSET__{key}"
    return f'''
import bpy

key = "{key}"
coll_name = "{coll_name}"
root_name = key
mesh_rename = f"{{key}}__imported_mesh"

coll = bpy.data.collections.get(coll_name)
if coll is None:
    coll = bpy.data.collections.new(coll_name)
    if coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)

def _meshes_in_coll(c):
    return [o for o in c.objects if o.type == "MESH"]

picked = []
for obj in list(bpy.data.objects):
    if obj.type != "MESH":
        continue
    aid = obj.get("ca3d_asset_id")
    if aid == key:
        picked.append(obj)
    elif obj.name in (key, mesh_rename):
        picked.append(obj)

if not picked:
    all_meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if len(all_meshes) == 1:
        picked = all_meshes

for obj in picked:
    if obj.name == root_name:
        obj.name = mesh_rename
    for uc in list(obj.users_collection):
        if uc != coll:
            uc.objects.unlink(obj)
    if obj.name not in coll.objects:
        coll.objects.link(obj)
    obj["ca3d_asset_id"] = key
    if "ca3d_part_id" not in obj:
        obj["ca3d_part_id"] = "whole_asset"

if not _meshes_in_coll(coll):
    raise RuntimeError("E_CANONICALIZE_NO_MESH")
print("CA3D_CANONICALIZE_OK")
'''


def canonicalize_blend_in_place(
    blender_command: Path,
    blend_path: Path,
    asset_id: str,
    *,
    timeout_seconds: int = 180,
) -> ExecutionResult:
    """Run canonicalize on blend_path and overwrite in place."""
    blend_path = Path(blend_path).resolve()
    code = build_canonicalize_bpy(asset_id=asset_id)
    return execute_candidate(
        blender_command,
        blend_path,
        blend_path,
        code,
        timeout_seconds=timeout_seconds,
    )
