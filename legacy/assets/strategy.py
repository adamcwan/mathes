from __future__ import annotations

import hashlib
import json
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from assets.contracts import AssetJob
from assets.footprint_axis_snap import (
    FootprintAxisSnapConfig,
    build_footprint_axis_snap_bpy_snippet,
)
from assets.validator import sanitize_part_id


@dataclass
class StrategyBuildResult:
    ok: bool
    candidate_blend: Path | None = None
    preview_paths: list[Path] | None = None
    notes: str = ""
    error_code: str | None = None
    error_message: str | None = None
    metadata: dict[str, Any] | None = None


def _glb_digest(path: Path) -> str:
    """Check the GLB container and hash the exact bytes used for normalization."""
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(0)
        header = stream.read(12)
        if len(header) != 12:
            raise ValueError("truncated GLB header")
        magic, version, declared_size = struct.unpack("<4sII", header)
        if magic != b"glTF" or version != 2 or declared_size != size or size < 64:
            raise ValueError("invalid GLB header or file length")
        digest = hashlib.sha256(header)
        while stream.tell() < size:
            first = stream.tell() == 12
            chunk = stream.read(8)
            if len(chunk) != 8:
                raise ValueError("incomplete GLB chunk header")
            remaining, kind = struct.unpack("<I4s", chunk)
            if first and (kind != b"JSON" or not remaining):
                raise ValueError("missing GLB JSON chunk")
            if remaining % 4 or remaining > size - stream.tell():
                raise ValueError("invalid GLB chunk length")
            digest.update(chunk)
            while remaining:
                block = stream.read(min(remaining, 1024 * 1024))
                if not block:
                    raise ValueError("truncated GLB chunk")
                digest.update(block)
                remaining -= len(block)
        return digest.hexdigest()


def build_normalize_glb_code(
    *,
    asset_id: str,
    glb_path: Path,
    part_id: str = "whole_asset",
    role: str = "mesh",
    source: str = "3d_gen",
    footprint_axis_snap: FootprintAxisSnapConfig | None = None,
) -> str:
    """Blender code: import GLB, tag ca3d_*, footprint axis snap, put under ASSET__{asset_id}."""
    glb = Path(glb_path).resolve().as_posix()
    part = sanitize_part_id(part_id) or "whole_asset"
    snap_cfg = footprint_axis_snap or FootprintAxisSnapConfig()
    snap_snippet = build_footprint_axis_snap_bpy_snippet(mesh_var="meshes", config=snap_cfg)
    return f"""
import bpy, uuid
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
glb = r"{glb}"
if 'FINISHED' not in bpy.ops.import_scene.gltf(filepath=glb):
    raise RuntimeError("GLB import failed")
col = bpy.data.collections.new("ASSET__{asset_id}")
bpy.context.scene.collection.children.link(col)
meshes = [obj for obj in list(bpy.context.scene.objects) if obj.type == 'MESH']
if not any(len(obj.data.vertices) for obj in meshes):
    raise RuntimeError("GLB contains no mesh geometry")
bpy.context.view_layer.update()
_world = {{obj: obj.matrix_world.copy() for obj in meshes}}
for obj in meshes:
    obj.data = obj.data.copy()
    obj.data.transform(_world[obj])
    obj.parent = None
    obj.matrix_parent_inverse.identity()
    obj.matrix_world = __import__('mathutils').Matrix.Identity(4)
    obj.data.update()
bpy.context.view_layer.update()
for i, obj in enumerate(meshes):
    obj['ca3d_uuid'] = str(uuid.uuid4())
    obj['ca3d_asset_id'] = "{asset_id}"
    obj['ca3d_part_id'] = "{part}" if len(meshes) == 1 else f"{part}_{{i+1:02d}}"
    obj['ca3d_semantic_role'] = "{role}"
    obj['ca3d_source'] = "{source}"
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
{snap_snippet}
# canonical_v1: move support_center to origin (bottom-center, XY centered)
import mathutils
bpy.context.view_layer.update()
_mn = [1e18, 1e18, 1e18]
_mx = [-1e18, -1e18, -1e18]
_found = False
for obj in meshes:
    for _c in obj.bound_box:
        _w = obj.matrix_world @ mathutils.Vector(_c)
        _mn[0] = min(_mn[0], _w.x); _mn[1] = min(_mn[1], _w.y); _mn[2] = min(_mn[2], _w.z)
        _mx[0] = max(_mx[0], _w.x); _mx[1] = max(_mx[1], _w.y); _mx[2] = max(_mx[2], _w.z)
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
"""


def normalize_generated_glb(
    *,
    job: AssetJob,
    generated_glb: Path,
    work_dir: Path,
    empty_scene: Path,
    blender_command: Path,
    provider_name: str = "unknown",
    part_id: str = "whole_asset",
    timeout_seconds: int = 300,
    footprint_axis_snap: FootprintAxisSnapConfig | None = None,
    capture_manifest: bool = False,
) -> StrategyBuildResult:
    """Import a generated mesh and normalize it into a tagged Blender asset."""
    from tools.blender.candidate_exec import execute_candidate

    glb_path = Path(generated_glb)
    try:
        source_sha256 = _glb_digest(glb_path)
    except (OSError, ValueError) as exc:
        return StrategyBuildResult(
            ok=False,
            error_code="E_PROVIDER_FAILED",
            error_message=f"Invalid GLB from {provider_name}: {exc}",
            metadata={"provider": provider_name, "blender_started": False},
        )

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    candidate = work_dir / "candidate.blend"
    normalization_marker = {
        "revision": "world_xy_v2",
        "created_at_ns": time.time_ns(),
        "source_sha256": source_sha256,
    }
    for stale in list((work_dir / 'front_pick').glob('*.json')) + list(work_dir.glob('*pose*.json')):
        stale.rename(stale.with_name(stale.name + '.stale.' + str(normalization_marker['created_at_ns'])))
    (work_dir / 'normalization.json').write_text(json.dumps(normalization_marker), encoding='utf-8')
    code = build_normalize_glb_code(
        asset_id=job.asset_id,
        glb_path=glb_path,
        part_id=part_id,
        source="3d_gen",
        footprint_axis_snap=footprint_axis_snap,
    )
    notes = f"3d_gen via {provider_name}"
    (work_dir / "normalize_code.py").write_text(code, encoding="utf-8")
    if capture_manifest:
        from native3d.creator.generation.normalization import normalize_with_inspection
        result=normalize_with_inspection(blender_command,empty_scene,candidate,code,timeout_seconds=timeout_seconds)
    else:
        result = execute_candidate(blender_command, empty_scene, candidate, code, timeout_seconds=timeout_seconds)
    if not result.ok:
        return StrategyBuildResult(
            ok=False,
            error_code=result.error_code or "E_BLENDER_EXEC",
            error_message=result.error_message or "glb normalize failed",
            metadata={
                "stdout_tail": (result.stdout or "")[-2000:],
                "stderr_tail": (result.stderr or "")[-2000:],
                "provider": provider_name,
            },
        )
    return StrategyBuildResult(
        ok=True,
        candidate_blend=candidate,
        notes=notes,
        metadata={
            "provider": provider_name,
            "glb_path": str(glb_path),
        },
    )
