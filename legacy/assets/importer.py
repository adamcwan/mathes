from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from assets.canonical_pose import normalize_size_wdh, semantic_axis_to_canonical
from assets.contracts import PublishRecord
from assets.library import AssetLibrary
from assets.pose_descriptor import TransformProvenance, load_pose_descriptor
from assets.wall_axis_fallback import build_import_wall_fallback_bpy
from state.tool_result import ToolFailure, ToolResult

FIT_MODE_UNIFORM = "uniform_width"
FIT_MODE_AXIS = "axis_wdh"


def _normalize_fit_mode(fit_mode: str | None) -> str:
    mode = str(fit_mode or FIT_MODE_AXIS).strip().lower()
    if mode not in {FIT_MODE_UNIFORM, FIT_MODE_AXIS}:
        return FIT_MODE_AXIS
    return mode


def normalize_placement_hint(
    placement_hint: dict[str, Any] | None,
    *,
    staging: bool = False,
) -> dict[str, Any]:
    hint = dict(placement_hint or {})
    if staging:
        loc = hint.get("location") or [0.0, 0.0, 0.0]
        rot = hint.get("rotation_euler") or [0.0, 0.0, 0.0]
        scale = hint.get("scale") or [1.0, 1.0, 1.0]
        return {
            "location": [float(loc[0]), float(loc[1]), float(loc[2])],
            "rotation_euler": [float(rot[0]), float(rot[1]), float(rot[2])],
            "scale": [float(scale[0]), float(scale[1]), float(scale[2])],
            "staging": True,
        }
    loc = hint.get("location")
    if loc is None or not isinstance(loc, (list, tuple)) or len(loc) < 3:
        raise ToolFailure.of(
            "E_PLACEMENT_REQUIRED",
            (
                "import_asset requires explicit placement_hint.location=[x,y,z] "
                "(plan is advisory only). Pass staging=true only for temporary origin staging."
            ),
        )
    rot = hint.get("rotation_euler") or [0.0, 0.0, 0.0]
    scale = hint.get("scale") or [1.0, 1.0, 1.0]
    if not isinstance(rot, (list, tuple)) or len(rot) < 3:
        rot = [0.0, 0.0, 0.0]
    if not isinstance(scale, (list, tuple)) or len(scale) < 3:
        scale = [1.0, 1.0, 1.0]
    return {
        "location": [float(loc[0]), float(loc[1]), float(loc[2])],
        "rotation_euler": [float(rot[0]), float(rot[1]), float(rot[2])],
        "scale": [float(scale[0]), float(scale[1]), float(scale[2])],
        "staging": False,
    }


def build_import_bpy(
    *,
    publish: PublishRecord,
    placement_hint: dict[str, Any] | None = None,
    staging: bool = False,
    transform_provenance: TransformProvenance | dict[str, Any] | None = None,
    target_size_wdh: list[float] | None = None,
    fit_to_plan_size: bool = True,
    fit_mode: str = FIT_MODE_AXIS,
    pending_front_yaw_deg: float = 0.0,
) -> str:
    """Append a published collection beneath one movable root."""
    hint = normalize_placement_hint(placement_hint, staging=staging)
    blend = Path(publish.blend_path).resolve().as_posix()
    key = publish.asset_key
    coll_name = f"ASSET__{key}"
    loc = hint["location"]
    rot = hint["rotation_euler"]
    scale = hint["scale"]
    mode = _normalize_fit_mode(fit_mode)
    pending_requested = float(pending_front_yaw_deg or 0.0)
    pose = load_pose_descriptor(publish.pose_descriptor)
    verified_front = pose.verified_front() if pose else "unknown"
    semantic_matrix, semantic_align = semantic_axis_to_canonical(
        pose.semantic_dimensions if pose else None,
        up_axis=pose.up_axis if pose else None,
        local_bbox_size=pose.local_bbox_size if pose else None,
        target_size_wdh=list(target_size_wdh) if target_size_wdh else None,
        verified_front_axis=verified_front,
    )
    if pose is not None and semantic_align.get('front_descriptor_reconciled'):
        pose.semantic_dimensions.width_axis='X';pose.semantic_dimensions.depth_axis='Y';pose.semantic_dimensions.height_axis='Z'
    pose_json = json.dumps(pose.model_dump() if pose else {}, ensure_ascii=False)
    front_locked = bool(semantic_align.get('verified_front_locked'))
    pending = pending_requested
    pending_skip_reason: str | None = None
    pending_mod = abs(pending_requested) % 180.0
    if semantic_align.get("applied") and abs(pending_mod - 90.0) < 1e-6:
        # A quarter-turn would swap the canonical width/depth axes we just
        # established and can make a thin wall asset enormous during width fit.
        pending = 0.0
        pending_skip_reason = "semantic_axis_align_preserves_width_depth"
    pending_rad = math.radians(pending)
    if transform_provenance is None:
        transform_provenance = TransformProvenance(
            asset_id=key,
            asset_version_id=publish.version_id,
            pose_descriptor_version=pose.version if pose else None,
            source="import",
            placement={
                "location": loc,
                "rotation_euler": [float(rot[0]), float(rot[1]), float(rot[2])],
                "scale": scale,
                "fit_mode": mode,
                "pending_front_yaw_deg": pending,
                "pending_baked": abs(pending) > 1e-6,
            },
            staging=bool(hint.get("staging")),
            reason="import_asset",
        )
    if isinstance(transform_provenance, TransformProvenance):
        prov_dump = transform_provenance.model_dump()
    else:
        prov_dump = dict(transform_provenance)
    fit_size: list[float] | None = None
    if fit_to_plan_size and target_size_wdh:
        fit_size = normalize_size_wdh(list(target_size_wdh))
    if fit_size is None and semantic_align.get("applied"):
        semantic_align = {
            **semantic_align,
            "applied": False,
            "reason": "fit_disabled",
        }
    placement_meta = dict(prov_dump.get("placement") or {})
    placement_meta["fit_mode"] = mode
    placement_meta["pending_front_yaw_requested_deg"] = pending_requested
    placement_meta["pending_front_yaw_deg"] = pending
    placement_meta["pending_front_yaw_skip_reason"] = pending_skip_reason
    placement_meta["rotation_euler"] = [float(rot[0]), float(rot[1]), float(rot[2])]
    placement_meta["pending_baked"] = abs(pending) > 1e-6
    placement_meta["semantic_axis_align"] = semantic_align
    prov_dump["placement"] = placement_meta
    prov_json = json.dumps(prov_dump, ensure_ascii=False)
    if fit_size is not None:
        tw, td, th = float(fit_size[0]), float(fit_size[1]), float(fit_size[2])
        tgt_line = f"_tgt = [{tw:.8f}, {td:.8f}, {th:.8f}]"
        # Only explicit architectural shell provenance can opt into this repair.
        # Never override an evidence-backed front or a uniform scale contract.
        shell_role = prov_dump.get('placement', {}).get('structural_role') or prov_dump.get('structural_role')
        wall_fallback_code = (build_import_wall_fallback_bpy()
            if shell_role == 'wall' and mode == FIT_MODE_AXIS and not front_locked else '')
        if mode == FIT_MODE_AXIS:
            scale_line = (
                "import_scale = tuple((_tgt[i] / _obs[i]) if _tgt[i] > 0 else 1.0 for i in range(3))"
            )
        else:
            scale_line = (
                "_s = (_tgt[0] / _obs[0]) if _tgt[0] > 0 else 1.0\n"
                "import_scale = (_s, _s, _s)"
            )
        pending_bake = f"""
import math
import mathutils
_ident = mathutils.Matrix.Identity(4)
_pend = {pending_rad}

def _reset_part(_o):
    _o.matrix_world = _ident
    _o.location = (0.0, 0.0, 0.0)
    _o.rotation_euler = (0.0, 0.0, 0.0)
    _o.scale = (1.0, 1.0, 1.0)
    _o.matrix_parent_inverse.identity()

def _apply_to_meshes(_mat):
    for _o in parts:
        if _o.type == "MESH":
            _o.data.transform(_mat)
            _o.data.update()
        _reset_part(_o)
    bpy.context.view_layer.update()

def _aabb_xyz():
    _mn = [1e18, 1e18, 1e18]
    _mx = [-1e18, -1e18, -1e18]
    _ok = False
    for _o in parts:
        if _o.type != "MESH":
            continue
        for _c in _o.bound_box:
            _w = _o.matrix_world @ mathutils.Vector(_c)
            _mn[0] = min(_mn[0], _w.x); _mn[1] = min(_mn[1], _w.y); _mn[2] = min(_mn[2], _w.z)
            _mx[0] = max(_mx[0], _w.x); _mx[1] = max(_mx[1], _w.y); _mx[2] = max(_mx[2], _w.z)
            _ok = True
    if not _ok:
        raise RuntimeError("E_IMPORT_FIT_NO_MESH")
    return (
        [max(1e-9, _mx[0] - _mn[0]), max(1e-9, _mx[1] - _mn[1]), max(1e-9, _mx[2] - _mn[2])],
        [(_mn[0] + _mx[0]) / 2.0, (_mn[1] + _mx[1]) / 2.0, _mn[2]],
    )

for _obj in parts:
    _mw = _obj.matrix_world.copy()
    _obj.parent = None
    _obj.matrix_world = _mw
bpy.context.view_layer.update()
for _obj in parts:
    if _obj.type == "MESH":
        _obj.data = _obj.data.copy()
        _obj.data.transform(_obj.matrix_world)
        _obj.data.update()
    _reset_part(_obj)
bpy.context.view_layer.update()
_semantic_axis_align = json.loads({json.dumps(semantic_align, ensure_ascii=False)!r})
if _semantic_axis_align.get("applied"):
    _apply_to_meshes(mathutils.Matrix({semantic_matrix!r}))
    pose_descriptor["semantic_dimensions"] = {{
        "width_axis": "X",
        "depth_axis": "Y",
        "height_axis": "Z",
    }}
    pose_descriptor["up_axis"] = "+Z"
    pose_descriptor.setdefault("evidence", []).append("semantic_axis_align_applied")
if abs(_pend) > 1e-8:
    _apply_to_meshes(mathutils.Matrix.Rotation(_pend, 4, "Z"))
_pts = []
for _o in parts:
    if _o.type != "MESH":
        continue
    for _v in _o.data.vertices:
        _w = _o.matrix_world @ _v.co
        _pts.append((_w.x, _w.y))
_snap = {{"applied": False, "delta_yaw_deg": 0.0, "skip_reason": "too_few_points"}}
if len(_pts) >= 32:
    _n = len(_pts)
    _cx = sum(p[0] for p in _pts) / _n
    _cy = sum(p[1] for p in _pts) / _n
    _sxx = sum((p[0] - _cx) ** 2 for p in _pts) / _n
    _syy = sum((p[1] - _cy) ** 2 for p in _pts) / _n
    _sxy = sum((p[0] - _cx) * (p[1] - _cy) for p in _pts) / _n
    _tr = _sxx + _syy
    _disc = max(0.0, _tr * _tr / 4.0 - (_sxx * _syy - _sxy * _sxy))
    _lam1 = _tr / 2.0 + math.sqrt(_disc)
    if abs(_sxy) > 1e-12:
        _vx, _vy = _sxy, _lam1 - _sxx
    elif abs(_lam1 - _sxx) > 1e-12:
        _vx, _vy = _lam1 - _sxx, _sxy
    else:
        _vx, _vy = 1.0, 0.0
    _norm = math.hypot(_vx, _vy) or 1.0
    _vx /= _norm
    _vy /= _norm
    _major = math.degrees(math.atan2(_vy, _vx))
    _best_delta = 0.0
    _best_abs = 1e9
    for _target in (0.0, 90.0, -90.0, 180.0, -180.0):
        _d = _target - _major
        while _d > 180.0:
            _d -= 360.0
        while _d < -180.0:
            _d += 360.0
        if abs(_d) < _best_abs:
            _best_abs = abs(_d)
            _best_delta = _d
    _snap = {{
        "pca_major_deg": _major,
        "delta_yaw_deg": _best_delta,
        "applied": False,
        "skip_reason": None,
        "vertex_count": _n,
    }}
    if {front_locked!r}:
        _snap['skip_reason'] = 'front_verified'
    elif _best_abs < 3.0:
        _snap["skip_reason"] = "already_aligned"
    else:
        _apply_to_meshes(mathutils.Matrix.Rotation(math.radians(_best_delta), 4, "Z"))
        _snap["applied"] = True
transform_provenance.setdefault("placement", {{}})["footprint_axis_snap"] = _snap
_obs, _ctr = _aabb_xyz()
_apply_to_meshes(mathutils.Matrix.Translation(mathutils.Vector((-_ctr[0], -_ctr[1], -_ctr[2]))))
_obs, _ctr = _aabb_xyz()
{tgt_line}
{scale_line}
_apply_to_meshes(mathutils.Matrix.Diagonal((import_scale[0], import_scale[1], import_scale[2], 1.0)))
_obs, _ctr = _aabb_xyz()
transform_provenance.setdefault("placement", {{}})["scale"] = list(import_scale)
transform_provenance.setdefault("placement", {{}})["fit_mode"] = {mode!r}
transform_provenance.setdefault("placement", {{}})["pending_front_yaw_deg"] = {pending:.6f}
transform_provenance.setdefault("placement", {{}})["fit_size_wdh"] = list(_tgt)
transform_provenance.setdefault("placement", {{}})["observed_bbox_xyz"] = list(_obs)
{wall_fallback_code}
pose_descriptor["local_bbox_size"] = list(_obs)
root["ca3d_pose_descriptor"] = json.dumps(pose_descriptor)
root["ca3d_transform_provenance"] = json.dumps(transform_provenance)
for obj in parts:
    obj.parent = root
    obj.matrix_parent_inverse.identity()
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
"""
        scale_assign = "root.scale = (1.0, 1.0, 1.0)\n"
    else:
        pending_bake = """
for obj in parts:
    obj.parent = root
"""
        scale_assign = f"root.scale = ({float(scale[0])}, {float(scale[1])}, {float(scale[2])})\n"
    final_rot_assign = (
        f"root.rotation_euler = ({float(rot[0])}, {float(rot[1])}, {float(rot[2])})\n"
    )
    return f'''
import bpy
import json

src = r"{blend}"
coll_name = "{coll_name}"
key = "{key}"
root_name = key
legacy_root_name = f"{{key}}__ROOT"
mesh_rename = f"{{key}}__imported_mesh"
pose_descriptor = json.loads({pose_json!r})
transform_provenance = json.loads({prov_json!r})
require_fit = {str(fit_size is not None)}

def _meshes_in_coll(c):
    return [o for o in c.objects if o.type == "MESH"]

# remove existing imported instance with same collection / root
existing = bpy.data.collections.get(coll_name)
if existing is not None:
    for obj in list(existing.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.collections.remove(existing)
for _rn in (root_name, legacy_root_name):
    old_root = bpy.data.objects.get(_rn)
    if old_root is not None:
        bpy.data.objects.remove(old_root, do_unlink=True)

with bpy.data.libraries.load(src, link=False) as (data_from, data_to):
    names = [n for n in data_from.collections if n == coll_name]
    if not names:
        names = [n for n in data_from.collections if n.startswith("ASSET__")]
    data_to.collections = names

coll = bpy.data.collections.get(coll_name)
for _c in list(bpy.data.collections):
    if _c.name == coll_name:
        coll = _c
        break
if coll is not None and coll.name not in bpy.context.scene.collection.children:
    bpy.context.scene.collection.children.link(coll)
if coll is None:
    coll = bpy.data.collections.new(coll_name)
    bpy.context.scene.collection.children.link(coll)

if not _meshes_in_coll(coll):
    with bpy.data.libraries.load(src, link=False) as (data_from, data_to):
        data_to.objects = list(data_from.objects)
    picked = []
    for obj in data_to.objects:
        if obj is None or obj.type != "MESH":
            continue
        aid = obj.get("ca3d_asset_id") if "ca3d_asset_id" in obj else None
        if aid == key:
            picked.append(obj)
        elif obj.name in (key, mesh_rename):
            picked.append(obj)
    if not picked:
        meshes = [o for o in data_to.objects if o is not None and o.type == "MESH"]
        if len(meshes) == 1:
            picked = meshes
    for obj in picked:
        if obj.name == root_name:
            obj.name = mesh_rename
        for uc in list(obj.users_collection):
            uc.objects.unlink(obj)
        coll.objects.link(obj)
        obj["ca3d_library_asset_key"] = key

if not _meshes_in_coll(coll):
    raise RuntimeError("E_IMPORT_NO_MESH")

clash = bpy.data.objects.get(root_name)
if clash is not None and clash.type == "MESH":
    clash.name = mesh_rename

root = bpy.data.objects.new(root_name, None)
root.empty_display_type = "PLAIN_AXES"
root.empty_display_size = 0.15
root.location = (0.0, 0.0, 0.0)
root.rotation_euler = (0.0, 0.0, 0.0)
root.scale = (1.0, 1.0, 1.0)
root["ca3d_scene_root"] = True
root["ca3d_pose_descriptor"] = json.dumps(pose_descriptor)
root["ca3d_transform_provenance"] = json.dumps(transform_provenance)
root["ca3d_pose_source"] = str(transform_provenance.get("source") or "import")
coll.objects.link(root)

# Library append restores quaternion/delta transforms before Blender evaluates
# matrix_world. Refresh first or the bake below can read a stale identity matrix
# and silently swap Y/Z for generated GLBs.
bpy.context.view_layer.update()
parts = [o for o in list(coll.objects) if o != root and o.parent is None and o.type == "MESH"]
if not parts:
    parts = [o for o in list(coll.objects) if o != root and o.type == "MESH"]

{pending_bake}
{scale_assign}root.location = ({float(loc[0])}, {float(loc[1])}, {float(loc[2])})
{final_rot_assign}

for obj in list(coll.objects):
    obj["ca3d_library_asset_key"] = key
    obj["ca3d_library_version_id"] = "{publish.version_id}"
    obj["ca3d_library_sha256"] = "{publish.sha256}"

if not _meshes_in_coll(coll):
    raise RuntimeError("E_IMPORT_NO_MESH")
'''


class AssetImporter:
    def __init__(self, library: AssetLibrary):
        self.library = library

    def resolve(self, asset_key: str, version_id: str) -> PublishRecord:
        try:
            return self.library.get(asset_key, version_id)
        except KeyError as e:
            raise ToolFailure.of("E_ASSET_NOT_FOUND", str(e)) from e
