"""Deterministic XY footprint axis snap (PCA → nearest 0°/90°). No semantic front guess."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass
class FootprintAxisSnapConfig:
    enabled: bool = True
    min_aspect: float = 1.25
    min_aabb_obb_area_ratio: float = 1.12
    min_abs_delta_deg: float = 8.0
    max_abs_delta_deg: float = 45.0


def footprint_stats_xy(points: list[tuple[float, float]]) -> dict[str, Any]:
    if len(points) < 4:
        return {"error": "too_few_points", "vertex_count": len(points)}
    n = len(points)
    cx = sum(p[0] for p in points) / n
    cy = sum(p[1] for p in points) / n
    sxx = sum((p[0] - cx) ** 2 for p in points) / n
    syy = sum((p[1] - cy) ** 2 for p in points) / n
    sxy = sum((p[0] - cx) * (p[1] - cy) for p in points) / n
    tr = sxx + syy
    disc = max(0.0, tr * tr / 4.0 - (sxx * syy - sxy * sxy))
    lam1 = tr / 2.0 + math.sqrt(disc)
    if abs(sxy) > 1e-12:
        vx, vy = sxy, lam1 - sxx
    elif abs(lam1 - sxx) > 1e-12:
        vx, vy = lam1 - sxx, sxy
    else:
        vx, vy = 1.0, 0.0
    norm = math.hypot(vx, vy) or 1.0
    vx /= norm
    vy /= norm
    major = math.degrees(math.atan2(vy, vx))
    mnx, mny = -vy, vx
    maj = [((p[0] - cx) * vx + (p[1] - cy) * vy) for p in points]
    minr = [((p[0] - cx) * mnx + (p[1] - cy) * mny) for p in points]
    obb_w = max(maj) - min(maj)
    obb_h = max(minr) - min(minr)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    aabb_w = max(xs) - min(xs)
    aabb_h = max(ys) - min(ys)
    aspect = obb_w / obb_h if obb_h > 1e-9 else obb_w
    aspect = max(aspect, 1.0 / max(aspect, 1e-9))
    obb_area = max(obb_w * obb_h, 1e-12)
    aabb_area = max(aabb_w * aabb_h, 1e-12)
    ratio = aabb_area / obb_area
    return {
        "pca_major_deg": major,
        "obb_xy": [obb_w, obb_h],
        "aabb_xy": [aabb_w, aabb_h],
        "obb_aspect": aspect,
        "aabb_obb_area_ratio": ratio,
        "vertex_count": n,
    }


def plan_footprint_axis_snap(
    points: list[tuple[float, float]],
    *,
    config: FootprintAxisSnapConfig | None = None,
) -> dict[str, Any]:
    cfg = config or FootprintAxisSnapConfig()
    if not cfg.enabled:
        return {"applied": False, "delta_yaw_deg": 0.0, "skip_reason": "disabled"}
    if len(points) < 32:
        return {"applied": False, "delta_yaw_deg": 0.0, "skip_reason": "too_few_points"}
    stats = footprint_stats_xy(points)
    if stats.get("error"):
        return {
            "applied": False,
            "delta_yaw_deg": 0.0,
            "skip_reason": stats["error"],
            **stats,
        }
    aspect = float(stats["obb_aspect"])
    ratio = float(stats["aabb_obb_area_ratio"])
    major = float(stats["pca_major_deg"])
    if aspect < cfg.min_aspect:
        return {**stats, "applied": False, "delta_yaw_deg": 0.0, "skip_reason": "low_aspect"}
    if ratio < cfg.min_aabb_obb_area_ratio:
        return {**stats, "applied": False, "delta_yaw_deg": 0.0, "skip_reason": "low_skew"}
    best_delta = 0.0
    best_abs = 1e9
    for target in (0.0, 90.0, -90.0, 180.0, -180.0):
        d = target - major
        while d > 180.0:
            d -= 360.0
        while d < -180.0:
            d += 360.0
        if abs(d) < best_abs:
            best_abs = abs(d)
            best_delta = d
    if best_abs < cfg.min_abs_delta_deg:
        return {**stats, "applied": False, "delta_yaw_deg": 0.0, "skip_reason": "already_aligned"}
    if best_abs > cfg.max_abs_delta_deg:
        return {**stats, "applied": False, "delta_yaw_deg": 0.0, "skip_reason": "delta_too_large"}
    return {
        **stats,
        "applied": True,
        "delta_yaw_deg": best_delta,
        "skip_reason": None,
    }


def build_footprint_axis_snap_bpy_snippet(
    *,
    mesh_var: str = "meshes",
    config: FootprintAxisSnapConfig | None = None,
) -> str:
    cfg = config or FootprintAxisSnapConfig()
    return f"""
# footprint_axis_snap (PCA footprint → nearest 0°/90°; no semantic front)
import math, json, mathutils
bpy.context.view_layer.update()
_pts = []
for obj in {mesh_var}:
    for v in obj.data.vertices:
        w = obj.matrix_world @ v.co
        _pts.append((w.x, w.y))
_applied = False
_delta_yaw = 0.0
_pre_align = {{"applied": False, "delta_yaw_deg": 0.0, "skip_reason": "no_points"}}
if len(_pts) >= 32:
    _n = len(_pts)
    _cx = sum(p[0] for p in _pts) / _n
    _cy = sum(p[1] for p in _pts) / _n
    _sxx = sum((p[0]-_cx)**2 for p in _pts) / _n
    _syy = sum((p[1]-_cy)**2 for p in _pts) / _n
    _sxy = sum((p[0]-_cx)*(p[1]-_cy) for p in _pts) / _n
    _tr = _sxx + _syy
    _disc = max(0.0, _tr*_tr/4.0 - (_sxx*_syy - _sxy*_sxy))
    _lam1 = _tr/2.0 + math.sqrt(_disc)
    if abs(_sxy) > 1e-12:
        _vx, _vy = _sxy, _lam1 - _sxx
    elif abs(_lam1 - _sxx) > 1e-12:
        _vx, _vy = _lam1 - _sxx, _sxy
    else:
        _vx, _vy = 1.0, 0.0
    _norm = math.hypot(_vx, _vy) or 1.0
    _vx /= _norm; _vy /= _norm
    _major = math.degrees(math.atan2(_vy, _vx))
    _mnx, _mny = -_vy, _vx
    _maj = [((p[0]-_cx)*_vx + (p[1]-_cy)*_vy) for p in _pts]
    _minr = [((p[0]-_cx)*_mnx + (p[1]-_cy)*_mny) for p in _pts]
    _obb_w = max(_maj) - min(_maj)
    _obb_h = max(_minr) - min(_minr)
    _xs = [p[0] for p in _pts]; _ys = [p[1] for p in _pts]
    _aabb_w = max(_xs) - min(_xs)
    _aabb_h = max(_ys) - min(_ys)
    _aspect = _obb_w / _obb_h if _obb_h > 1e-9 else _obb_w
    _aspect = max(_aspect, 1.0 / max(_aspect, 1e-9))
    _obb_area = max(_obb_w * _obb_h, 1e-12)
    _aabb_area = max(_aabb_w * _aabb_h, 1e-12)
    _ratio = _aabb_area / _obb_area
    _pre_align.update({{
        "pca_major_deg": _major,
        "obb_xy": [_obb_w, _obb_h],
        "aabb_xy": [_aabb_w, _aabb_h],
        "obb_aspect": _aspect,
        "aabb_obb_area_ratio": _ratio,
        "vertex_count": _n,
    }})
    _skip = None
    if not {cfg.enabled!r}:
        _skip = "disabled"
    elif _aspect < {cfg.min_aspect}:
        _skip = "low_aspect"
    elif _ratio < {cfg.min_aabb_obb_area_ratio}:
        _skip = "low_skew"
    else:
        _best_delta = 0.0
        _best_abs = 1e9
        for _target in (0.0, 90.0, -90.0, 180.0, -180.0):
            _d = _target - _major
            while _d > 180.0: _d -= 360.0
            while _d < -180.0: _d += 360.0
            if abs(_d) < _best_abs:
                _best_abs = abs(_d)
                _best_delta = _d
        if _best_abs < {cfg.min_abs_delta_deg}:
            _skip = "already_aligned"
        elif _best_abs > {cfg.max_abs_delta_deg}:
            _skip = "delta_too_large"
        else:
            _applied = True
            _delta_yaw = _best_delta
    if _skip:
        _pre_align["skip_reason"] = _skip
    else:
        _pre_align["skip_reason"] = None
    if _applied:
        _rad = math.radians(_delta_yaw)
        _rot = mathutils.Matrix.Rotation(_rad, 4, 'Z')
        # PCA was measured in WORLD XY. Conjugate the yaw into each mesh's
        # local frame, including parent scale/rotation; never rotate local Z.
        _world_matrices = {{obj: obj.matrix_world.copy() for obj in {mesh_var}}}
        _pre_align["world_z_max_error"] = 0.0
        _pre_align["transforms"] = []
        for obj in {mesh_var}:
            _mw = _world_matrices[obj]
            _local = _mw.inverted() @ _rot @ _mw
            obj.data = obj.data.copy()
            obj.data.transform(_local)
            obj.data.update()
            _world_applied = _mw @ _local @ _mw.inverted()
            _z_error = max(abs(_world_applied[2][i] - (1.0 if i == 2 else 0.0)) for i in range(4))
            _pre_align["world_z_max_error"] = max(_pre_align["world_z_max_error"], _z_error)
            _pre_align["transforms"].append({{"object": obj.name, "local_matrix": [list(r) for r in _local]}})
        if _pre_align["world_z_max_error"] > 1e-5:
            raise RuntimeError("E_NORMALIZATION_WORLD_UP_CHANGED")
        bpy.context.view_layer.update()
        _pre_align["applied"] = True
        _pre_align["delta_yaw_deg"] = _delta_yaw
        _mn = [1e18, 1e18, 1e18]
        _mx = [-1e18, -1e18, -1e18]
        for obj in {mesh_var}:
            for _c in obj.bound_box:
                _w = obj.matrix_world @ mathutils.Vector(_c)
                _mn[0] = min(_mn[0], _w.x); _mn[1] = min(_mn[1], _w.y); _mn[2] = min(_mn[2], _w.z)
                _mx[0] = max(_mx[0], _w.x); _mx[1] = max(_mx[1], _w.y); _mx[2] = max(_mx[2], _w.z)
        _offset = mathutils.Vector((
            -(_mn[0] + _mx[0]) / 2.0,
            -(_mn[1] + _mx[1]) / 2.0,
            -_mn[2],
        ))
        _moves = {{obj: obj.matrix_world.copy() for obj in {mesh_var}}}
        for _mw in _moves.values():
            _mw.translation += _offset
        def _parent_depth(_obj):
            _d = 0
            while _obj.parent is not None:
                _d += 1; _obj = _obj.parent
            return _d
        for obj in sorted({mesh_var}, key=_parent_depth):
            obj.matrix_world = _moves[obj]
            bpy.context.view_layer.update()
        bpy.context.view_layer.update()
print("CA3D_PRE_ALIGN=" + json.dumps(_pre_align))
"""
