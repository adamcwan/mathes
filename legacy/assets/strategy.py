from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from assets.contracts import AssetJob, AssetStrategyName
from assets.footprint_axis_snap import (
    FootprintAxisSnapConfig,
    build_footprint_axis_snap_bpy_snippet,
)
from assets.validator import sanitize_part_id
from providers.contracts import GenerationProvider, GenerationRequest
from providers.unavailable import ProviderUnavailableError
from state.tool_result import ToolFailure


@dataclass
class StrategyDecision:
    strategy: AssetStrategyName
    reason: str


@dataclass
class StrategyBuildResult:
    ok: bool
    candidate_blend: Path | None = None
    preview_paths: list[Path] | None = None
    notes: str = ""
    error_code: str | None = None
    error_message: str | None = None
    metadata: dict[str, Any] | None = None


class AssetBuildStrategy(ABC):
    name: AssetStrategyName

    @abstractmethod
    def build(self, job: AssetJob, *, work_dir: Path, empty_scene: Path, blender_command: Path) -> StrategyBuildResult:
        raise NotImplementedError


def decide_strategy(
    job: AssetJob,
    *,
    allowed: list[AssetStrategyName],
    generation_available: bool,
) -> StrategyDecision:
    requested = job.strategy_requested
    if requested == "auto":
        if generation_available and "3d_gen" in allowed:
            desc = (job.description or "").lower()
            complex_hints = ("organic", "character", "sculpture", "detailed", "scan")
            if any(h in desc for h in complex_hints):
                return StrategyDecision("3d_gen", "auto: description suggests complex geometry")
            if "hybrid" in allowed:
                return StrategyDecision("hybrid", "auto: prefer hybrid when generation available")
            return StrategyDecision("3d_gen", "auto: generation available")
        if "procedural" in allowed:
            return StrategyDecision(
                "procedural",
                "auto: generation unavailable; use procedural Blender code",
            )
        raise ToolFailure.of("E_INVALID_ARGUMENT", f"no allowed strategies: {allowed}")

    if requested not in allowed:
        raise ToolFailure.of(
            "E_INVALID_ARGUMENT",
            f"strategy '{requested}' not allowed (allowed={allowed})",
        )
    if requested in {"3d_gen", "hybrid"} and not generation_available:
        if "procedural" in allowed:
            return StrategyDecision(
                "procedural",
                f"requested {requested} but generation unavailable; fallback procedural",
            )
        raise ToolFailure.of("E_PROVIDER_UNAVAILABLE", f"{requested} requires generation provider")
    return StrategyDecision(requested, f"explicit strategy={requested}")


def build_fixture_procedural_code(job: AssetJob) -> str:
    if job.seed_procedural_code:
        return job.seed_procedural_code

    parts = list(job.constraints.required_parts or [])
    if not parts:
        parts = ["body"]
    parts = [sanitize_part_id(p) for p in parts]
    dims = job.constraints.target_dimensions_m or [0.4, 0.3, 0.2]
    sx, sy, sz = float(dims[0]), float(dims[1]), float(dims[2])
    asset_id = job.asset_id

    lines = [
        "import bpy, uuid",
        "# clear default objects",
        "for o in list(bpy.data.objects):",
        "    bpy.data.objects.remove(o, do_unlink=True)",
        f"col = bpy.data.collections.new('ASSET__{asset_id}')",
        "bpy.context.scene.collection.children.link(col)",
        "created = []",
    ]
    n = max(len(parts), 1)
    for i, part in enumerate(parts):
        z = (i + 0.5) * (sz / n)
        scale_z = max(sz / n * 0.45, 0.01)
        lines += [
            f"bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, {z:.4f}))",
            "obj = bpy.context.active_object",
            f"obj.name = '{asset_id}__{part}'",
            f"obj.scale = ({sx:.4f}, {sy:.4f}, {scale_z:.4f})",
            "obj['ca3d_uuid'] = str(uuid.uuid4())",
            f"obj['ca3d_asset_id'] = '{asset_id}'",
            f"obj['ca3d_part_id'] = '{part}'",
            f"obj['ca3d_semantic_role'] = '{part}'",
            "for c in list(obj.users_collection):",
            "    c.objects.unlink(obj)",
            "col.objects.link(obj)",
            "created.append(obj)",
        ]
    lines += [
        "# parent subsequent parts to first",
        "if len(created) > 1:",
        "    root = created[0]",
        "    for child in created[1:]:",
        "        child.parent = root",
    ]
    return "\n".join(lines) + "\n"


class ProceduralStrategy(AssetBuildStrategy):
    name: AssetStrategyName = "procedural"

    def build(self, job: AssetJob, *, work_dir: Path, empty_scene: Path, blender_command: Path) -> StrategyBuildResult:
        from tools.blender.candidate_exec import execute_candidate

        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        candidate = work_dir / "candidate.blend"
        code = build_fixture_procedural_code(job)
        (work_dir / "procedural_code.py").write_text(code, encoding="utf-8")
        result = execute_candidate(
            blender_command,
            empty_scene,
            candidate,
            code,
            timeout_seconds=300,
        )
        if not result.ok:
            return StrategyBuildResult(
                ok=False,
                error_code=result.error_code or "E_BLENDER_EXEC",
                error_message=result.error_message or "procedural build failed",
                metadata={"stdout_tail": (result.stdout or "")[-2000:], "stderr_tail": (result.stderr or "")[-2000:]},
            )
        return StrategyBuildResult(
            ok=True,
            candidate_blend=candidate,
            notes="procedural fixture/seed build",
        )


def _is_fixture_placeholder_glb(glb_path: Path) -> bool:
    try:
        raw = Path(glb_path).read_bytes()
    except OSError:
        return False
    return raw.startswith(b"FIXTURE_GLB_PLACEHOLDER") or len(raw) < 64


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
bpy.ops.import_scene.gltf(filepath=glb)
col = bpy.data.collections.new("ASSET__{asset_id}")
bpy.context.scene.collection.children.link(col)
meshes = [obj for obj in list(bpy.context.scene.objects) if obj.type == 'MESH']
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


def build_fixture_gen_proxy_code(job: AssetJob, *, part_id: str = "whole_asset") -> str:
    """Offline stand-in when FixtureGenerationProvider returns a placeholder GLB."""
    dims = job.constraints.target_dimensions_m or [0.4, 0.3, 0.2]
    sx, sy, sz = float(dims[0]), float(dims[1]), float(dims[2])
    asset_id = job.asset_id
    part = sanitize_part_id(part_id) or "whole_asset"
    return f"""
import bpy, uuid
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
col = bpy.data.collections.new("ASSET__{asset_id}")
bpy.context.scene.collection.children.link(col)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
obj = bpy.context.active_object
obj.name = "{asset_id}__{part}"
obj.scale = ({sx:.4f}, {sy:.4f}, {sz:.4f})
obj['ca3d_uuid'] = str(uuid.uuid4())
obj['ca3d_asset_id'] = "{asset_id}"
obj['ca3d_part_id'] = "{part}"
obj['ca3d_semantic_role'] = "mesh"
obj['ca3d_source'] = "3d_gen_fixture"
for c in list(obj.users_collection):
    c.objects.unlink(obj)
col.objects.link(obj)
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
    """Shared GLB → tagged candidate.blend normalization used by fixture worker and Subagent."""
    from tools.blender.candidate_exec import execute_candidate

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    candidate = work_dir / "candidate.blend"
    import hashlib, time
    normalization_marker = {"revision": "world_xy_v2", "created_at_ns": time.time_ns(),
        "source_sha256": hashlib.sha256(Path(generated_glb).read_bytes()).hexdigest()}
    for stale in list((work_dir / 'front_pick').glob('*.json')) + list(work_dir.glob('*pose*.json')):
        stale.rename(stale.with_name(stale.name + '.stale.' + str(normalization_marker['created_at_ns'])))
    (work_dir / 'normalization.json').write_text(json.dumps(normalization_marker), encoding='utf-8')
    glb_path = Path(generated_glb)
    if _is_fixture_placeholder_glb(glb_path):
        code = build_fixture_gen_proxy_code(job, part_id=part_id)
        notes = f"3d_gen fixture proxy via {provider_name}"
    else:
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
        from native3d.creator_normalization import normalize_with_inspection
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


class ThreeDGenStrategy(AssetBuildStrategy):
    name: AssetStrategyName = "3d_gen"

    def __init__(self, provider: GenerationProvider | None = None):
        self.provider = provider

    def build(self, job: AssetJob, *, work_dir: Path, empty_scene: Path, blender_command: Path) -> StrategyBuildResult:
        if self.provider is None:
            return StrategyBuildResult(
                ok=False,
                error_code="E_PROVIDER_UNAVAILABLE",
                error_message="no generation provider configured",
            )
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        ref = job.reference_images[0].uri if job.reference_images else None
        try:
            generated = self.provider.generate(
                GenerationRequest(
                    asset_id=job.asset_id,
                    display_name=job.display_name,
                    description=job.description,
                    reference_type="image" if ref else "text",
                    reference_image_uri=ref,
                    target_dimensions_m=job.constraints.target_dimensions_m,
                )
            )
        except ProviderUnavailableError as e:
            return StrategyBuildResult(
                ok=False,
                error_code="E_PROVIDER_UNAVAILABLE",
                error_message=str(e),
            )
        except Exception as e:  # noqa: BLE001
            return StrategyBuildResult(
                ok=False,
                error_code="E_PROVIDER_FAILED",
                error_message=str(e),
            )

        if not generated.glb_path:
            return StrategyBuildResult(
                ok=False,
                error_code="E_PROVIDER_FAILED",
                error_message="generation returned no glb_path",
                metadata=generated.model_dump(),
            )
        normalized = normalize_generated_glb(
            job=job,
            generated_glb=Path(generated.glb_path),
            work_dir=work_dir,
            empty_scene=empty_scene,
            blender_command=blender_command,
            provider_name=generated.provider,
        )
        if not normalized.ok:
            normalized.metadata = {
                **(normalized.metadata or {}),
                **generated.model_dump(),
            }
            return normalized
        return StrategyBuildResult(
            ok=True,
            candidate_blend=normalized.candidate_blend,
            preview_paths=[Path(generated.preview_path)] if generated.preview_path else [],
            notes=normalized.notes or f"3d_gen via {generated.provider}",
            metadata=generated.model_dump(),
        )


class HybridStrategy(AssetBuildStrategy):
    name: AssetStrategyName = "hybrid"

    def __init__(self, generation: ThreeDGenStrategy, procedural: ProceduralStrategy):
        self.generation = generation
        self.procedural = procedural

    def build(self, job: AssetJob, *, work_dir: Path, empty_scene: Path, blender_command: Path) -> StrategyBuildResult:
        gen = self.generation.build(
            job, work_dir=work_dir / "gen", empty_scene=empty_scene, blender_command=blender_command
        )
        if not gen.ok:
            # fallback procedural
            proc = self.procedural.build(
                job, work_dir=work_dir / "proc", empty_scene=empty_scene, blender_command=blender_command
            )
            if proc.ok:
                proc.notes = f"hybrid fallback procedural after gen fail: {gen.error_message}"
            return proc
        return StrategyBuildResult(
            ok=True,
            candidate_blend=gen.candidate_blend,
            preview_paths=gen.preview_paths or [],
            notes="hybrid: generation + normalize",
            metadata=gen.metadata,
        )
