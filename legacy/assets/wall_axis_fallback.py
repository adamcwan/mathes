"""Import-time wall check. Runs only after the existing PCA snap and axis scale.

The original snap and scale stay in place. This snippet undoes them only when
long horizontal edges are off-axis or no longer meet at a right angle.
"""

from __future__ import annotations

import math


def axis_deviation_deg(angle: float) -> float:
    """Smallest angle from angle to a cardinal axis, in degrees."""
    folded = abs(float(angle)) % 90.0
    if folded > 45.0:
        folded = 90.0 - folded
    return folded


def walls_aligned(peak_a: float, peak_b: float, *, tol: float = 8.0) -> bool:
    """Two undirected wall directions sit on 0/90 and meet at about 90 degrees."""
    if axis_deviation_deg(peak_a) > tol or axis_deviation_deg(peak_b) > tol:
        return False
    sep = abs(float(peak_a) - float(peak_b)) % 180.0
    sep = min(sep, 180.0 - sep)
    return abs(sep - 90.0) <= tol


def build_import_wall_fallback_bpy() -> str:
    """Blender statements. Expects parts, _apply_to_meshes, _aabb_xyz, _snap, import_scale, _tgt, transform_provenance."""
    return r'''
# wall_axis_fallback: keep the PCA snap and axis scale above; repair only a bad result
_WALL_TOL = 8.0

def _wall_dev(angle):
    folded = abs(float(angle)) % 90.0
    if folded > 45.0:
        folded = 90.0 - folded
    return folded

def _wall_peaks():
    segs = []
    for _o in parts:
        if _o.type != "MESH" or _o.data is None:
            continue
        _mw = _o.matrix_world
        _me = _o.data
        for _e in _me.edges:
            _a = _mw @ _me.vertices[_e.vertices[0]].co
            _b = _mw @ _me.vertices[_e.vertices[1]].co
            _dx, _dy, _dz = _b.x - _a.x, _b.y - _a.y, _b.z - _a.z
            _h = math.hypot(_dx, _dy)
            if _h < 1e-6 or abs(_dz) > 0.35 * _h:
                continue
            segs.append((_h, _dx, _dy))
    if len(segs) < 8:
        return {"reliable": False, "peaks": []}
    segs.sort(reverse=True)
    _longest = segs[0][0]
    segs = [s for s in segs if s[0] >= _longest * 0.15]
    bins = [0.0] * 36
    for _h, _dx, _dy in segs:
        _ang = math.degrees(math.atan2(_dy, _dx)) % 180.0
        bins[min(35, int(_ang / 5.0))] += _h
    smooth = [bins[i] + bins[(i - 1) % 36] + bins[(i + 1) % 36] for i in range(36)]

    def _bin_dist(i, j):
        d = abs(i - j)
        return min(d, 36 - d)

    i0 = max(range(36), key=lambda i: smooth[i])
    i1 = None
    best = 0.0
    for i in range(36):
        if _bin_dist(i, i0) < 4:
            continue
        if smooth[i] > best:
            best = smooth[i]
            i1 = i
    p0 = i0 * 5.0 + 2.5
    if i1 is None or smooth[i1] < 0.15 * max(smooth[i0], 1e-9):
        return {"reliable": False, "peaks": [p0]}
    return {"reliable": True, "peaks": [p0, i1 * 5.0 + 2.5]}

def _walls_ok(info):
    if not info or not info.get("reliable") or len(info.get("peaks") or []) < 2:
        return False
    p0, p1 = info["peaks"]
    if _wall_dev(p0) > _WALL_TOL or _wall_dev(p1) > _WALL_TOL:
        return False
    sep = abs(p0 - p1) % 180.0
    sep = min(sep, 180.0 - sep)
    return abs(sep - 90.0) <= _WALL_TOL

def _recenter():
    _o2, _c2 = _aabb_xyz()
    _apply_to_meshes(mathutils.Matrix.Translation(mathutils.Vector((-_c2[0], -_c2[1], -_c2[2]))))
    return _aabb_xyz()

def _apply_axis_scale():
    global import_scale
    _o2, _c2 = _aabb_xyz()
    import_scale = tuple(((_tgt[i] / _o2[i]) if _o2[i] > 1e-9 and _tgt[i] > 0 else 1.0) for i in range(3))
    _apply_to_meshes(mathutils.Matrix.Diagonal((import_scale[0], import_scale[1], import_scale[2], 1.0)))
    return _aabb_xyz()

def _apply_uniform_xy():
    global import_scale
    _o2, _c2 = _aabb_xyz()
    _sxy = (_tgt[0] / _o2[0]) if _o2[0] > 1e-9 and _tgt[0] > 0 else 1.0
    _sz = (_tgt[2] / _o2[2]) if _o2[2] > 1e-9 and _tgt[2] > 0 else 1.0
    import_scale = (_sxy, _sxy, _sz)
    _apply_to_meshes(mathutils.Matrix.Diagonal((import_scale[0], import_scale[1], import_scale[2], 1.0)))
    return _aabb_xyz()

def _undo_import_align():
    global import_scale
    _sx = import_scale[0] if abs(import_scale[0]) > 1e-9 else 1.0
    _sy = import_scale[1] if abs(import_scale[1]) > 1e-9 else 1.0
    _sz = import_scale[2] if abs(import_scale[2]) > 1e-9 else 1.0
    _apply_to_meshes(mathutils.Matrix.Diagonal((1.0 / _sx, 1.0 / _sy, 1.0 / _sz, 1.0)))
    if _snap.get("applied"):
        _apply_to_meshes(mathutils.Matrix.Rotation(math.radians(-float(_snap.get("delta_yaw_deg") or 0.0)), 4, "Z"))
    _recenter()

def _snap_walls_to_axis(info):
    peaks = list(info.get("peaks") or [])
    if not peaks:
        return False
    p0 = float(peaks[0])
    best_d = 0.0
    best_abs = 1e9
    for _target in (0.0, 90.0, 180.0):
        d = _target - p0
        while d > 90.0:
            d -= 180.0
        while d < -90.0:
            d += 180.0
        if abs(d) < best_abs:
            best_abs = abs(d)
            best_d = d
    if best_abs < 1.0:
        return True
    _apply_to_meshes(mathutils.Matrix.Rotation(math.radians(best_d), 4, "Z"))
    _recenter()
    return True

_info0 = _wall_peaks()
_wall_fb = {"action": "skipped", "ok": _walls_ok(_info0), "peaks": _info0.get("peaks"), "reliable": bool(_info0.get("reliable"))}
if not _wall_fb["ok"]:
    _undo_import_align()
    _info1 = _wall_peaks()
    if _walls_ok(_info1):
        _obs, _ctr = _apply_axis_scale()
        _wall_fb = {"action": "undo_pca_then_axis_scale", "ok": True, "peaks": _info1.get("peaks"), "reliable": True}
    elif _info1.get("reliable"):
        _snap_walls_to_axis(_info1)
        _info2 = _wall_peaks()
        if _walls_ok(_info2):
            _obs, _ctr = _apply_axis_scale()
            _wall_fb = {"action": "wall_edge_snap", "ok": True, "peaks": _info2.get("peaks"), "reliable": True}
        else:
            _obs, _ctr = _apply_uniform_xy()
            _wall_fb = {"action": "uniform_xy", "ok": False, "peaks": _info2.get("peaks"), "reliable": bool(_info2.get("reliable"))}
    else:
        _obs, _ctr = _apply_uniform_xy()
        _wall_fb = {"action": "uniform_xy", "ok": False, "peaks": _info1.get("peaks"), "reliable": False}
_obs, _ctr = _aabb_xyz()
transform_provenance.setdefault("placement", {})["wall_fallback"] = _wall_fb
transform_provenance.setdefault("placement", {})["scale"] = list(import_scale)
transform_provenance.setdefault("placement", {})["observed_bbox_xyz"] = list(_obs)
'''


def nearest_wall_delta_deg(peak: float) -> float:
    """Rotation that takes an undirected wall direction onto 0/90/180."""
    best_d = 0.0
    best_abs = 1e9
    for target in (0.0, 90.0, 180.0):
        delta = target - float(peak)
        while delta > 90.0:
            delta -= 180.0
        while delta < -90.0:
            delta += 180.0
        if abs(delta) < best_abs:
            best_abs = abs(delta)
            best_d = delta
    return best_d
