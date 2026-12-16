"""Zero-hardcoding physics-constrained single-view 3D OBB solver & visual/geometric auditor.

Consumes Camera-0 Z-up calibrated camera + background primitives + SAM2 masks + calibrated depth
+ structured semantic tags/overrides from Stage 2/3 APIs. Supports both indoor/partial support trees
and outdoor three-channel (ground / facade / pole) topologies.
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

from native3d.runtime.storage import write
from native3d.perception.geometry.camera_fit import (
    camera_focal_px,
    camera_rotation_c2w,
    project_world_points,
    ray_plane_intersection,
    unproject_pixel_rays,
    wrap_deg,
)

BOX_SIG = np.array(list(itertools.product([-0.5, 0.5], [-0.5, 0.5], [0.0, 1.0])), dtype=np.float64)
BOX_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if int(np.count_nonzero(BOX_SIG[i] != BOX_SIG[j])) == 1]

# Wide numerical safety envelopes only (no hardcoded depth_ratio or category-specific dimensions).
# True 3D sizes come from calibrated point-cloud extents + optional VLM approx_wdh.
GEOM_PRIORS: dict[str, dict[str, Any]] = {
    'furniture_box': {'min_wdh': [0.15, 0.15, 0.15], 'max_wdh': [5.5, 3.8, 3.5], 'mode': 'directed', 'rotational': False},
    'chair_seat': {'min_wdh': [0.25, 0.25, 0.30], 'max_wdh': [3.8, 1.8, 1.5], 'mode': 'directed', 'rotational': False},
    'rotational': {'min_wdh': [0.03, 0.03, 0.03], 'max_wdh': [1.8, 1.8, 2.2], 'mode': 'isotropic', 'rotational': True},
    'flat_rect': {'min_wdh': [0.06, 0.015, 0.01], 'max_wdh': [6.0, 5.0, 3.5], 'mode': 'axial_180', 'rotational': False},
    'book_upright': {'min_wdh': [0.05, 0.015, 0.10], 'max_wdh': [0.45, 0.20, 0.55], 'mode': 'axial_180', 'rotational': False},
    'book_flat': {'min_wdh': [0.08, 0.08, 0.012], 'max_wdh': [0.55, 0.45, 0.15], 'mode': 'axial_180', 'rotational': False},
    'vehicle': {'min_wdh': [1.0, 1.8, 1.0], 'max_wdh': [3.6, 13.0, 4.4], 'mode': 'directed', 'rotational': False},
    'human': {'min_wdh': [0.30, 0.22, 1.0], 'max_wdh': [1.0, 0.85, 2.2], 'mode': 'directed', 'rotational': False},
    'facade_flat': {'min_wdh': [0.20, 0.06, 0.15], 'max_wdh': [10.0, 0.60, 4.5], 'mode': 'axial_180', 'rotational': False},
    'facade_projecting': {'min_wdh': [0.25, 0.30, 0.12], 'max_wdh': [10.0, 3.0, 3.0], 'mode': 'directed', 'rotational': False},
    'pole_mounted': {'min_wdh': [0.20, 0.12, 0.20], 'max_wdh': [5.0, 1.2, 10.0], 'mode': 'axial_180', 'rotational': False},
}

ROT_PROFILES: dict[str, list[tuple[float, float]]] = {
    'bottle': [(0.0, 0.35), (0.10, 0.49), (0.48, 0.50), (0.65, 0.40), (0.80, 0.18), (1.0, 0.18)],
    'bowl': [(0.0, 0.30), (0.25, 0.40), (0.90, 0.50), (1.0, 0.49)],
    'lamp': [(0.0, 0.35), (0.12, 0.38), (0.40, 0.16), (0.72, 0.50), (1.0, 0.12)],
    'cylinder': [(0.0, 0.50), (0.50, 0.50), (1.0, 0.50)],
}


def obb_corners(bottom_center: np.ndarray, size_wdh: np.ndarray, yaw_deg: float, tilt_roll_deg: float = 0.0) -> np.ndarray:
    az = math.radians(yaw_deg)
    ar = math.radians(tilt_roll_deg)
    Rz = np.array([[math.cos(az), -math.sin(az), 0.0], [math.sin(az), math.cos(az), 0.0], [0.0, 0.0, 1.0]])
    if abs(ar) > 1e-6:
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(ar), -math.sin(ar)], [0.0, math.sin(ar), math.cos(ar)]])
        R = Rz @ Rx
    else:
        R = Rz
    return np.asarray(bottom_center, dtype=np.float64) + (BOX_SIG * np.asarray(size_wdh, dtype=np.float64)) @ R.T


def shape_envelope_points(
    bottom_center: np.ndarray,
    size_wdh: np.ndarray,
    yaw_deg: float,
    geom_kind: str,
    label: str = '',
    tilt_roll_deg: float = 0.0,
) -> np.ndarray:
    if geom_kind != 'rotational':
        return obb_corners(bottom_center, size_wdh, yaw_deg, tilt_roll_deg)
    low = label.lower()
    if any(k in low for k in ('bottle', 'flask', 'jug', 'vase', 'pitcher')):
        prof = ROT_PROFILES['bottle']
    elif any(k in low for k in ('bowl', 'dish', 'plate', 'cup')):
        prof = ROT_PROFILES['bowl']
    elif any(k in low for k in ('lamp', 'candle', 'globe')):
        prof = ROT_PROFILES['lamp']
    else:
        prof = ROT_PROFILES['cylinder']
    ang = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    w, d, h = [float(v) for v in size_wdh]
    pts = []
    for zz, rr in prof:
        pts.append(np.stack([w * rr * np.cos(ang), d * rr * np.sin(ang), np.full(16, zz * h)], axis=1))
    arr = np.concatenate(pts, axis=0)
    az = math.radians(yaw_deg)
    Rz = np.array([[math.cos(az), -math.sin(az), 0.0], [math.sin(az), math.cos(az), 0.0], [0.0, 0.0, 1.0]])
    return np.asarray(bottom_center, dtype=np.float64) + arr @ Rz.T


def bbox_iou_2d(a: np.ndarray, b: np.ndarray, img_wh: tuple[int, int]) -> float:
    w, h = img_wh
    a = np.clip(np.asarray(a, dtype=np.float64), [0, 0, 0, 0], [w, h, w, h])
    b = np.clip(np.asarray(b, dtype=np.float64), [0, 0, 0, 0], [w, h, w, h])
    inter = float(np.prod(np.maximum(0.0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))))
    area_a = float(np.prod(np.maximum(0.0, a[2:] - a[:2])))
    area_b = float(np.prod(np.maximum(0.0, b[2:] - b[:2])))
    return inter / max(1.0, area_a + area_b - inter)


def _estimate_vertical_surface_normal(pts: np.ndarray, cam_pos: np.ndarray) -> dict[str, float] | None:
    """Deterministic 2D line RANSAC on horizontal (x, y) to find dominant vertical front plane normal."""
    n_pts = len(pts)
    if n_pts < 40:
        return None
    if n_pts > 300:
        idx = np.linspace(0, n_pts - 1, 300, dtype=int)
        p2 = pts[idx, :2]
    else:
        p2 = pts[:, :2]
    m = len(p2)
    best_inliers = None
    best_cnt = -1
    step = max(1, m // 24)
    for k in range(0, m, step):
        j = (k + m // 3) % m
        diff = p2[j] - p2[k]
        L = float(np.hypot(diff[0], diff[1]))
        if L < 0.08:
            continue
        n = np.array([-diff[1] / L, diff[0] / L], dtype=np.float64)
        d = float(p2[k] @ n)
        inl = np.abs(p2 @ n - d) < 0.04
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = inl
    if best_inliers is None or best_cnt < max(16, int(0.35 * m)):
        return None
    sub = p2[best_inliers]
    mu = sub.mean(axis=0)
    cov = np.cov((sub - mu).T)
    vals, vecs = np.linalg.eigh(cov)
    n_ref = vecs[:, 0]
    n_norm = float(np.hypot(n_ref[0], n_ref[1]))
    if n_norm < 1e-6:
        return None
    n_ref = n_ref / n_norm
    if float(n_ref @ (cam_pos[:2] - mu)) < 0.0:
        n_ref = -n_ref
    d_ref = float(mu @ n_ref)
    dists = np.abs(p2 @ n_ref - d_ref)
    inlier_ratio = float((dists < 0.04).mean())
    res_p50 = float(np.median(dists))
    yaw = wrap_deg(math.degrees(math.atan2(-n_ref[0], n_ref[1])))
    return {
        'normal_yaw_deg': round(yaw, 2),
        'normal_inlier_ratio': round(inlier_ratio, 3),
        'normal_residual_m': round(res_p50, 4),
    }


def _extract_xy_hull_and_pca(pts: np.ndarray) -> dict[str, Any]:
    """Compute outlier-trimmed 2D horizontal convex hull and PCA major axis of a mask's 3D point cloud."""
    if len(pts) < 12:
        return {}
    p2 = pts[:, :2]
    med = np.median(p2, axis=0)
    rad = np.linalg.norm(p2 - med, axis=1)
    r_cut = float(np.percentile(rad, 93))
    core = p2[rad <= max(r_cut, 0.05)]
    if len(core) < 8:
        core = p2
    out: dict[str, Any] = {}
    mu = core.mean(axis=0)
    cov = np.cov((core - mu).T)
    vals, vecs = np.linalg.eigh(cov)
    maj = vecs[:, 1]
    if float(np.hypot(maj[0], maj[1])) > 1e-6:
        out['pca_yaw_deg'] = round(wrap_deg(math.degrees(math.atan2(-float(maj[0]), float(maj[1])))), 2)
    try:
        hull = ConvexHull(core)
        hpts = core[hull.vertices]
        if len(hpts) > 24:
            idx = np.linspace(0, len(hpts) - 1, 24, dtype=int)
            hpts = hpts[idx]
        out['xy_hull'] = [[round(float(x), 4), round(float(y), 4)] for x, y in hpts]
    except Exception:
        lo2 = np.percentile(core, 5, axis=0)
        hi2 = np.percentile(core, 95, axis=0)
        out['xy_hull'] = [
            [round(float(lo2[0]), 4), round(float(lo2[1]), 4)],
            [round(float(hi2[0]), 4), round(float(lo2[1]), 4)],
            [round(float(hi2[0]), 4), round(float(hi2[1]), 4)],
            [round(float(lo2[0]), 4), round(float(hi2[1]), 4)],
        ]
    return out


def _hull_extents_at_yaw(st: dict[str, Any], yaw_deg: float, scale_adj: float = 1.0) -> tuple[float | None, float | None]:
    """Project measured 2D point-cloud hull onto local X (width) and Y (depth) axes for a candidate yaw."""
    hull = st.get('xy_hull')
    if not hull or len(hull) < 3:
        return None, None
    arr = np.asarray(hull, dtype=np.float64) * scale_adj
    a = math.radians(yaw_deg)
    u = np.array([math.cos(a), math.sin(a)], dtype=np.float64)   # local +X (width)
    v = np.array([-math.sin(a), math.cos(a)], dtype=np.float64)  # local +Y (depth)
    pu = arr @ u
    pv = arr @ v
    return float(pu.max() - pu.min()), float(pv.max() - pv.min())


def extract_mask_depth_stats(
    nodes: list[dict[str, Any]],
    mask_paths: dict[str, str],
    calibrated_depth_path: Path,
    camera: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Fuse SAM2 masks (or fallback bbox) with calibrated_depth.npy using MAD outlier filtering."""
    depth = np.load(calibrated_depth_path).astype(np.float64)
    dh, dw = depth.shape
    img_w, img_h = camera['image_size_wh']
    f_d = camera_focal_px(dw, camera['fov_x_deg'])
    C = np.asarray(camera['position_m'], dtype=np.float64)
    R = camera_rotation_c2w(camera['yaw_deg'], camera['pitch_deg'], camera['roll_deg'])
    yy_all, xx_all = np.mgrid[:dh, :dw]
    rays_w = (
        np.stack([(xx_all + 0.5 - dw * 0.5) / f_d, (yy_all + 0.5 - dh * 0.5) / f_d, np.ones_like(xx_all, dtype=np.float64)], axis=-1)
        @ R.T
    )

    stats: dict[str, dict[str, Any]] = {}
    for node in nodes:
        iid = node['id']
        bx = node.get('bbox_xyxy')
        m = None
        if iid in mask_paths and Path(mask_paths[iid]).is_file():
            raw_m = np.asarray(Image.open(mask_paths[iid]).convert('L').resize((dw, dh), Image.Resampling.NEAREST)) > 127
            eroded = ndimage.binary_erosion(raw_m, iterations=1)
            m = eroded if int(eroded.sum()) >= 20 else raw_m
        if (m is None or int(m.sum()) < 10) and bx is not None:
            ix0 = max(0, min(dw - 1, int(round(bx[0] * dw))))
            ix1 = max(ix0 + 1, min(dw, int(round(bx[2] * dw))))
            iy0 = max(0, min(dh - 1, int(round(bx[1] * dh))))
            iy1 = max(iy0 + 1, min(dh, int(round(bx[3] * dh))))
            m = np.zeros((dh, dw), dtype=bool)
            m[iy0:iy1, ix0:ix1] = True
        if m is None:
            stats[iid] = {'valid': False}
            continue
        good = m & np.isfinite(depth) & (depth > 0.15) & (depth < 200.0)
        if int(good.sum()) < 8:
            stats[iid] = {'valid': False}
            continue
        ys, xs = np.where(good)
        dd = depth[ys, xs]
        med = float(np.median(dd))
        mad = float(np.median(np.abs(dd - med)))
        keep = np.abs(dd - med) <= max(3.5 * mad, 0.10, 0.18 * med)
        if int(keep.sum()) >= 6:
            ys, xs, dd = ys[keep], xs[keep], dd[keep]
        pts = C + rays_w[ys, xs] * dd[:, None]
        norm_info = _estimate_vertical_surface_normal(pts, C)
        hull_info = _extract_xy_hull_and_pca(pts)
        edge_clipped = (
            [bool(bx[0] <= 0.015), bool(bx[1] <= 0.015), bool(bx[2] >= 0.985), bool(bx[3] >= 0.985)]
            if bx is not None
            else [False, False, False, False]
        )
        stats[iid] = {
            'valid': True,
            'count': int(len(dd)),
            'depth_median': float(np.median(dd)),
            'depth_p15': float(np.percentile(dd, 15)),
            'depth_p85': float(np.percentile(dd, 85)),
            'world_median': np.median(pts, axis=0).tolist(),
            'world_p05': np.percentile(pts, 5, axis=0).tolist(),
            'world_p10': np.percentile(pts, 10, axis=0).tolist(),
            'world_p90': np.percentile(pts, 90, axis=0).tolist(),
            'world_p95': np.percentile(pts, 95, axis=0).tolist(),
            'uv_center_px': [float(np.median(xs) * img_w / dw), float(np.median(ys) * img_h / dh)],
            'edge_clipped': edge_clipped,
            **(norm_info or {}),
            **hull_info,
        }
    return stats


def _build_support_table(bg_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build live horizontal support registry from background primitives."""
    supports: dict[str, dict[str, Any]] = {'floor': {'z': 0.0, 'bounds_xy': None}, 'ground': {'z': 0.0, 'bounds_xy': None}}
    for pr in bg_data.get('primitives', []):
        pid = pr['primitive_id']
        role = pr.get('role')
        shape = pr.get('shape')
        if shape == 'sloped_plane' and role == 'ground':
            poly = np.asarray(pr['polygon_xyz'], dtype=np.float64)
            z = float(np.median(poly[:, 2]))
            # Ground/floor/road planes extend behind foreground occluders: lock Z only, never clip XY.
            supports[pid] = {'z': z, 'bounds_xy': None}
        elif shape == 'extruded_box' and role == 'structure':
            bc = np.asarray(pr['bottom_center_m'], dtype=np.float64)
            sz = np.asarray(pr['size_m'], dtype=np.float64)
            pts = obb_corners(bc, sz, pr.get('yaw_deg', 0.0))
            supports[pid] = {
                'z': float(bc[2] + sz[2]),
                'bounds_xy': [float(pts[:, 0].min()), float(pts[:, 0].max()), float(pts[:, 1].min()), float(pts[:, 1].max())],
            }
    return supports


def _nearest_facade(point_w: np.ndarray, wall_planes: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not wall_planes:
        return None

    def score(wp: dict[str, Any]) -> float:
        n = np.asarray(wp['normal_inward'], dtype=np.float64)
        t = np.asarray(wp['tangent'], dtype=np.float64)
        d_perp = abs(float(point_w @ n) - float(wp['plane_d']))
        u = float(point_w @ t)
        u0, u1 = wp['u_range']
        u_out = max(u0 - u, 0.0, u - u1)
        z0, z1 = wp['z_range']
        z_out = max(z0 - point_w[2], 0.0, point_w[2] - z1)
        return d_perp + 1.5 * u_out + 0.5 * z_out

    return min(wall_planes, key=score)


def _clamp_inside_walls(
    bc: np.ndarray,
    size_wdh: np.ndarray,
    yaw_deg: float,
    wall_planes: list[dict[str, Any]],
    *,
    margin: float = 0.005,
) -> tuple[np.ndarray, float]:
    """Clamp movable indoor object inside interior halfspaces (p·n >= plane_d + margin)."""
    bc = np.asarray(bc, dtype=np.float64).copy()
    max_pen = 0.0
    for wp in wall_planes:
        n = np.asarray(wp['normal_inward'], dtype=np.float64)
        t = np.asarray(wp['tangent'], dtype=np.float64)
        d = float(wp['plane_d'])
        u0, u1 = float(wp['u_range'][0]), float(wp['u_range'][1])
        wall_len = max(0.0, u1 - u0)
        pts = obb_corners(bc, size_wdh, yaw_deg)
        u_pts = pts @ t
        # Finite-segment tangent overlap: prevents short alcove reveal walls from capturing adjacent-bay furniture
        slack = 0.02 if wall_len < 1.2 else 0.25
        if float(u_pts.max()) < u0 - slack or float(u_pts.min()) > u1 + slack:
            continue
        # Signed distance on interior side (+ = inside room, - = behind wall halfspace)
        signed = pts @ n - d
        min_s = float(signed.min())
        max_s = float(signed.max())
        if min_s < margin:
            pen = margin - min_s
            # Never teleport an object that lives wholly in an adjacent bay outside a short reveal/partition
            if max_s < 0.0 and (wall_len < 1.2 or pen > 0.65):
                continue
            max_pen = max(max_pen, pen)
            bc += n * pen
    return bc, max_pen


def _parse_scene_constraints(
    scene_graph: list[list[str]] | None,
    fronts: dict[str, dict[str, Any]] | None,
    row_groups: list[list[str]] | None,
    wall_planes: list[dict[str, Any]],
) -> tuple[dict[str, str], dict[str, str], dict[str, tuple[str, str]], list[list[str]]]:
    """Parse canonical scene-graph & front predicates into deterministic solver hints."""
    wall_by_id = {w['primitive_id']: w for w in wall_planes}
    against_map: dict[str, str] = {}
    along_map: dict[str, str] = {}
    facing_map: dict[str, tuple[str, str]] = {}

    for edge in scene_graph or []:
        if not isinstance(edge, (list, tuple)) or len(edge) != 3:
            continue
        s, rel, t = str(edge[0]), str(edge[1]).strip().lower(), str(edge[2])
        if not s or not t or s == t:
            continue
        if rel in ('against', 'mounted_on', 'attached_to') and t in wall_by_id:
            against_map.setdefault(s, t)
        elif rel == 'along':
            along_map.setdefault(s, t)
        elif rel in ('facing', 'faces', 'faces_toward', 'faces_towards'):
            facing_map.setdefault(s, (t, 'roughly_toward'))

    for iid, dec in (fronts or {}).items():
        if not isinstance(dec, dict):
            continue
        al = str(dec.get('alignment') or 'uncertain')
        tgt = dec.get('target_id')
        if al in ('centered', 'roughly_toward') and tgt and tgt != iid:
            facing_map[iid] = (str(tgt), al)

    clean_rows: list[list[str]] = []
    for grp in row_groups or []:
        if not isinstance(grp, (list, tuple)) or len(grp) < 2:
            continue
        uniq = list(dict.fromkeys(str(x) for x in grp if x))
        if len(uniq) >= 2:
            clean_rows.append(uniq)
            # Propagate unambiguous wall binding across visually aligned row members (each still gated by distance).
            walls_in_row = {against_map[m] for m in uniq if m in against_map}
            if len(walls_in_row) == 1:
                wid = next(iter(walls_in_row))
                for m in uniq:
                    against_map.setdefault(m, wid)
    return against_map, along_map, facing_map, clean_rows


def _topological_order(
    nodes: list[dict[str, Any]],
    overrides: dict[str, dict[str, Any]],
    facing_map: dict[str, tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    by_id = {n['id']: n for n in nodes}
    facing_map = facing_map or {}
    tier_priority = {'flat_rect': 0, 'furniture_box': 0, 'vehicle': 0, 'chair_seat': 1, 'human': 1}
    visited: set[str] = set()
    ordered: list[dict[str, Any]] = []

    def visit(iid: str, stack: set[str]) -> None:
        if iid in visited or iid not in by_id or iid in stack:
            return
        stack.add(iid)
        n = by_id[iid]
        ov = overrides.get(iid, {})
        dep = ov.get('parent_id') or ov.get('support_id') or n.get('support_id')
        if dep and dep in by_id and dep != iid:
            visit(dep, stack)
        # Solve facing target host before the facing object (e.g., table/slot machine before chairs)
        f_info = facing_map.get(iid)
        if f_info:
            ftgt = f_info[0]
            if ftgt in by_id and ftgt != iid and by_id[ftgt].get('role', 'object') == 'object':
                visit(ftgt, stack)
        stack.remove(iid)
        visited.add(iid)
        ordered.append(n)

    for n in sorted(nodes, key=lambda x: tier_priority.get(x.get('geom_kind', 'furniture_box'), 2)):
        visit(n['id'], set())
    return ordered


def _circular_median_deg(angles: list[float]) -> float:
    if not angles:
        return 0.0
    best = angles[0]
    best_cost = float('inf')
    for cand in angles:
        cost = sum(abs(wrap_deg(a - cand)) for a in angles)
        if cost < best_cost:
            best_cost = cost
            best = cand
    return wrap_deg(best)


def solve_scene_objects(
    bg_data: dict[str, Any],
    nodes: list[dict[str, Any]],
    mask_stats: dict[str, dict[str, Any]],
    overrides: dict[str, dict[str, Any]] | None = None,
    *,
    scale_adj: float = 1.0,
    scene_graph: list[list[str]] | None = None,
    fronts: dict[str, dict[str, Any]] | None = None,
    row_groups: list[list[str]] | None = None,
) -> dict[str, Any]:
    """Solve physics- & scene-graph-constrained 3D OBBs for all foreground nodes in Camera-0 Z-up world."""
    overrides = overrides or {}
    camera = dict(bg_data['camera'])
    if abs(scale_adj - 1.0) > 1e-4:
        camera['position_m'] = [round(v * scale_adj, 5) for v in camera['position_m']]
    img_w, img_h = camera['image_size_wh']
    f_px = camera_focal_px(img_w, camera['fov_x_deg'])
    C = np.asarray(camera['position_m'], dtype=np.float64)
    R_c2w = camera_rotation_c2w(camera['yaw_deg'], camera['pitch_deg'], camera['roll_deg'])
    fwd_w = R_c2w[:, 2]

    topology = str(bg_data.get('scene_topology', 'enclosed_indoor'))
    is_outdoor = 'outdoor' in topology
    main_yaw = float(bg_data.get('main_yaw_deg', 0.0))
    wall_planes = [dict(wp) for wp in bg_data.get('wall_planes', [])]
    supports = _build_support_table(bg_data)

    # Also keep background primitives scaled if scale_adj != 1
    if abs(scale_adj - 1.0) > 1e-4:
        for k, srow in supports.items():
            srow['z'] *= scale_adj
            if srow['bounds_xy'] is not None:
                srow['bounds_xy'] = [v * scale_adj for v in srow['bounds_xy']]
        for wp in wall_planes:
            wp['plane_d'] *= scale_adj
            wp['u_range'] = [v * scale_adj for v in wp['u_range']]
            wp['z_range'] = [v * scale_adj for v in wp['z_range']]

    wall_by_id = {wp['primitive_id']: wp for wp in wall_planes}
    against_map, along_map, facing_map, clean_rows = _parse_scene_constraints(
        scene_graph, fronts, row_groups, wall_planes
    )

    # Apply explicit Stage 3 overrides targeting background support structures (e.g., grounding a floating counter)
    for pid, ov in overrides.items():
        if pid not in supports or not isinstance(ov, dict):
            continue
        sz_ov = ov.get('size_prior_wdh')
        sup_ov = ov.get('support_id')
        if sz_ov and len(sz_ov) == 3:
            base_z = supports.get(sup_ov, {}).get('z', 0.0) if sup_ov else 0.0
            supports[pid]['z'] = float(base_z) + float(sz_ov[2])
            pr = next((p for p in bg_data.get('primitives', []) if p['primitive_id'] == pid and p.get('shape') == 'extruded_box'), None)
            if pr is not None:
                pr['bottom_center_m'] = [pr['bottom_center_m'][0], pr['bottom_center_m'][1], round(float(base_z), 4)]
                pr['size_m'] = [round(float(v), 4) for v in sz_ov]

    solved: dict[str, dict[str, Any]] = {}
    audit_rows: list[dict[str, Any]] = []
    constraint_audit: list[dict[str, Any]] = []
    active_against_wall: dict[str, dict[str, Any]] = {}
    node_bb_map: dict[str, np.ndarray] = {}
    node_kind_label: dict[str, tuple[str, str]] = {}
    ordered_nodes = _topological_order(nodes, overrides, facing_map)

    for node in ordered_nodes:
        iid = node['id']
        if node.get('role', 'object') != 'object' or node.get('is_bg_surface'):
            continue
        ov = overrides.get(iid, {})
        kind = str(ov.get('geom_kind') or node.get('geom_kind') or 'furniture_box')
        if kind not in GEOM_PRIORS:
            kind = 'furniture_box'
        prior = GEOM_PRIORS[kind]
        label = str(node.get('label', iid))
        bx_norm = node.get('bbox_xyxy')
        if not bx_norm:
            solved[iid] = {'bottom_center_m': None, 'size_wdh': None, 'yaw_deg': None, 'confidence': 0.0}
            continue
        bb = np.array([bx_norm[0] * img_w, bx_norm[1] * img_h, bx_norm[2] * img_w, bx_norm[3] * img_h], dtype=np.float64)
        node_bb_map[iid] = bb
        node_kind_label[iid] = (kind, label)
        bw = max(4.0, float(bb[2] - bb[0]))
        bh = max(4.0, float(bb[3] - bb[1]))
        hidden_base = bool(ov.get('hidden_base', bool(node.get('flags', 0) & 4)))
        st = mask_stats.get(iid, {'valid': False})

        # Determine support plane Z & horizontal bounds
        parent_id = ov.get('parent_id')
        support_id = str(ov.get('support_id') or node.get('support_id') or ('ground' if is_outdoor else 'floor'))
        support_z: float | None = None
        support_bounds: list[float] | None = None

        if parent_id and parent_id in solved and solved[parent_id].get('bottom_center_m') is not None:
            pa = solved[parent_id]
            support_z = float(pa['bottom_center_m'][2] + pa['size_wdh'][2])
            pts_p = obb_corners(np.array(pa['bottom_center_m']), np.array(pa['size_wdh']), pa['yaw_deg'] or 0.0)
            support_bounds = [float(pts_p[:, 0].min()), float(pts_p[:, 0].max()), float(pts_p[:, 1].min()), float(pts_p[:, 1].max())]
        elif support_id in solved and solved[support_id].get('bottom_center_m') is not None:
            pa = solved[support_id]
            support_z = float(pa['bottom_center_m'][2] + pa['size_wdh'][2])
            pts_p = obb_corners(np.array(pa['bottom_center_m']), np.array(pa['size_wdh']), pa['yaw_deg'] or 0.0)
            support_bounds = [float(pts_p[:, 0].min()), float(pts_p[:, 0].max()), float(pts_p[:, 1].min()), float(pts_p[:, 1].max())]
        elif support_id in supports:
            support_z = float(supports[support_id]['z'])
            support_bounds = supports[support_id]['bounds_xy']
        elif kind in ('furniture_box', 'chair_seat', 'vehicle', 'human'):
            support_z = 0.15 if (is_outdoor and kind == 'human') else 0.0
        elif support_id == 'mounted' or kind in ('facade_flat', 'facade_projecting', 'pole_mounted', 'flat_rect'):
            support_z = None

        # Depth estimate from calibrated depth (with scale_adj)
        if st.get('valid'):
            d_front = float(st['depth_median']) * scale_adj
            w_med = np.array(st['world_median'], dtype=np.float64) * scale_adj
        else:
            d_front = 12.0 if is_outdoor else 3.0
            r_mid = unproject_pixel_rays(np.array([0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])]), camera)
            w_med = C + r_mid * d_front

        if ov.get('depth_bias_m'):
            d_front = max(0.3, d_front + float(ov['depth_bias_m']))

        facade = None
        if kind in ('facade_flat', 'facade_projecting') or (kind == 'flat_rect' and support_z is None and wall_planes):
            explicit_w = against_map.get(iid)
            facade = wall_by_id[explicit_w] if (explicit_w and explicit_w in wall_by_id) else _nearest_facade(w_med, wall_planes)

        # Horizontal flat sheets on floor/ground (e.g., rugs/mats) never inflate vertically like wall paintings.
        is_horizontal_flat = (kind == 'flat_rect') and (support_z is not None) and (facade is None)
        edge_clipped = st.get('edge_clipped') or [
            bool(bb[0] <= 0.015 * img_w),
            bool(bb[1] <= 0.015 * img_h),
            bool(bb[2] >= 0.985 * img_w),
            bool(bb[3] >= 0.985 * img_h),
        ]
        clipped_lr = bool(edge_clipped[0] or edge_clipped[2])
        clipped_top = bool(edge_clipped[1])
        clipped_bot = bool(edge_clipped[3])
        is_clipped = bool(clipped_lr or clipped_top or clipped_bot)

        raw_approx = node.get('approx_wdh')
        approx_wdh: list[float] | None = None
        if isinstance(raw_approx, (list, tuple)) and len(raw_approx) == 3:
            try:
                vals_a = [float(v) for v in raw_approx]
                if all(0.01 < v < 50.0 and math.isfinite(v) for v in vals_a):
                    approx_wdh = vals_a
            except (TypeError, ValueError):
                approx_wdh = None

        w_est = bw * d_front / f_px
        h_est = bh * d_front / f_px
        h_pc: float | None = None
        if st.get('valid'):
            if support_z is not None:
                h_pc = float(st['world_p90'][2]) * scale_adj - support_z
            else:
                h_pc = (float(st['world_p90'][2]) - float(st['world_p10'][2])) * scale_adj
            if h_pc is not None and h_pc <= 0.02:
                h_pc = None

        # Coarse initial bottom center (refined per-yaw inside _optimize_one)
        d_coarse = approx_wdh[1] if approx_wdh else (w_est * 0.7)
        if support_z is not None:
            uv_bot = np.array([0.5 * (bb[0] + bb[2]), min(img_h - 2.0, bb[3] - max(2.0, bw * 0.03))])
            hit_pt = ray_plane_intersection(uv_bot, camera, np.array([0.0, 0.0, 1.0]), support_z)
            ray_d = float((hit_pt - C) @ fwd_w)
            max_r = 140.0 if is_outdoor else 16.0
            if np.all(np.isfinite(hit_pt)) and 0.35 < ray_d < max_r and (not st.get('valid') or abs(ray_d - d_front) < max(1.8, 0.45 * d_front)):
                bc0 = hit_pt + np.array([fwd_w[0], fwd_w[1], 0.0]) * (d_coarse * 0.35)
                bc0[2] = support_z
            else:
                bc0 = np.array([w_med[0], w_med[1], support_z], dtype=np.float64) + np.array([fwd_w[0], fwd_w[1], 0.0]) * (d_coarse * 0.35)
            if support_bounds is not None:
                x_lo, x_hi, y_lo, y_hi = support_bounds
                bc0[0] = float(np.clip(bc0[0], x_lo + 0.02, x_hi - 0.02)) if x_hi - x_lo > 0.06 else 0.5 * (x_lo + x_hi)
                bc0[1] = float(np.clip(bc0[1], y_lo + 0.02, y_hi - 0.02)) if y_hi - y_lo > 0.06 else 0.5 * (y_lo + y_hi)
        else:
            h_coarse = approx_wdh[2] if approx_wdh else (h_pc if h_pc else h_est)
            bc0 = np.array([w_med[0], w_med[1], max(0.0, w_med[2] - h_coarse * 0.5)], dtype=np.float64)
            if facade is not None:
                n_f = np.asarray(facade['normal_inward'], dtype=np.float64)
                d_f = float(facade['plane_d'])
                cur_d = float(bc0 @ n_f)
                bc0 += n_f * ((d_f + min(0.35, d_coarse) * 0.5) - cur_d)

        # Resolve semantic Scene Graph & Fronts orientation constraint with geometric distance gate
        against_wp: dict[str, Any] | None = None
        along_wp: dict[str, Any] | None = None
        facing_info: tuple[str, str, float] | None = None  # (target_id, alignment, yaw_look)
        constraint_kind: str | None = None

        if ov.get('yaw_deg') is None and not prior['rotational'] and facade is None:
            # 1) against(obj, wall_id) with geometric distance gate
            wid = against_map.get(iid)
            if wid and wid in wall_by_id:
                wp = wall_by_id[wid]
                n_w = np.asarray(wp['normal_inward'], dtype=np.float64)
                t_w = np.asarray(wp['tangent'], dtype=np.float64)
                d_wall = float(w_med @ n_w) - float(wp['plane_d'])
                u_wall = float(w_med @ t_w)
                u0_w, u1_w = wp['u_range']
                if -0.6 <= d_wall <= 1.8 and (u0_w - 0.8) <= u_wall <= (u1_w + 0.8):
                    against_wp = wp
                    constraint_kind = f'against:{wid}'
                    active_against_wall[iid] = wp
                else:
                    constraint_audit.append({
                        'node': iid, 'relation': 'against', 'target': wid,
                        'status': 'rejected_distance_gate', 'd_wall_m': round(d_wall, 3),
                    })

            # 2) along(obj, road/facade) for outdoor street alignment
            if against_wp is None and iid in along_map and wall_planes:
                aid = along_map[iid]
                wp_al = wall_by_id.get(aid) or _nearest_facade(w_med, wall_planes)
                if wp_al is not None:
                    along_wp = wp_al
                    constraint_kind = f'along:{aid}'

            # 3) facing(obj, target_id) from fronts or scene_graph
            if against_wp is None and iid in facing_map:
                ftgt, align = facing_map[iid]
                if ftgt in solved and solved[ftgt].get('bottom_center_m') is not None:
                    t_bc = np.asarray(solved[ftgt]['bottom_center_m'], dtype=np.float64)
                    dx = float(t_bc[0] - bc0[0])
                    dy = float(t_bc[1] - bc0[1])
                    if math.hypot(dx, dy) > 0.15:
                        yaw_look = wrap_deg(math.degrees(math.atan2(-dx, dy)))
                        facing_info = (ftgt, align, yaw_look)
                        constraint_kind = f'facing:{ftgt}({align})'

        is_movable_indoor = (not is_outdoor) and (facade is None) and (kind not in ('flat_rect',))
        has_room_axis = (not is_outdoor) and (bg_data.get('main_yaw_source', 'camera_default') != 'camera_default' or abs(main_yaw) > 0.5)

        def _optimize_one(use_sem_constraints: bool) -> tuple[np.ndarray, np.ndarray, float, float, float, float, tuple[float | None, float | None]]:
            lo_s, hi_s = prior['min_wdh'], prior['max_wdh']
            z_fixed = support_z is not None
            span_xy = 18.0 if is_outdoor else 2.2
            yaw_weight = 0.4
            yaw_sigma = 18.0
            active_wp_local = against_wp if use_sem_constraints else None
            active_along_local = along_wp if use_sem_constraints else None
            active_facing_local = facing_info if use_sem_constraints else None

            if ov.get('yaw_deg') is not None:
                yaw0_l = wrap_deg(float(ov['yaw_deg']))
                yaw_span_l = 12.0
                yaw_weight = 0.8
            elif facade is not None:
                yaw0_l = wrap_deg(float(facade['yaw_deg']))
                yaw_span_l = 12.0
            elif active_wp_local is not None:
                yaw0_l = wrap_deg(float(active_wp_local['yaw_deg']))
                yaw_span_l = 15.0
                yaw_sigma = 10.0
                yaw_weight = 0.75
            elif active_along_local is not None:
                cand_a = wrap_deg(float(active_along_local['yaw_deg']) + 90.0)
                cand_b = wrap_deg(float(active_along_local['yaw_deg']) - 90.0)
                ref_y = st.get('normal_yaw_deg', main_yaw)
                yaw0_l = cand_a if abs(wrap_deg(cand_a - ref_y)) <= abs(wrap_deg(cand_b - ref_y)) else cand_b
                yaw_span_l = 20.0
                yaw_sigma = 12.0
                yaw_weight = 0.65
            elif active_facing_local is not None:
                _, align_l, yaw_look_l = active_facing_local
                yaw0_l = yaw_look_l
                yaw_span_l = 18.0 if align_l == 'centered' else 40.0
                yaw_sigma = 10.0 if align_l == 'centered' else 22.0
                yaw_weight = 0.75 if align_l == 'centered' else 0.5
            else:
                yaw0_l = wrap_deg(main_yaw)
                if has_room_axis and not prior['rotational'] and kind in ('furniture_box',):
                    # Keep free indoor rectangular furniture aligned to calibrated room axes unless evidence dictates rotation
                    if (
                        float(st.get('normal_inlier_ratio', 0.0)) >= 0.70
                        and float(st.get('normal_residual_m', 1.0)) <= 0.035
                    ):
                        ny = float(st['normal_yaw_deg'])
                        room_cands = [wrap_deg(main_yaw + d) for d in (0.0, 90.0, -90.0, 180.0)]
                        best_rc = min(room_cands, key=lambda rc: abs(wrap_deg(ny - rc)))
                        if abs(wrap_deg(ny - best_rc)) <= 18.0:
                            yaw0_l = best_rc
                    yaw_span_l = 22.0
                    yaw_sigma = 14.0
                    yaw_weight = 0.55
                else:
                    if (
                        not prior['rotational']
                        and kind in ('furniture_box', 'vehicle')
                        and float(st.get('normal_inlier_ratio', 0.0)) >= 0.65
                        and float(st.get('normal_residual_m', 1.0)) <= 0.04
                    ):
                        ny = float(st['normal_yaw_deg'])
                        if abs(wrap_deg(ny - yaw0_l)) > 15.0:
                            yaw0_l = wrap_deg(ny)
                    yaw_span_l = (
                        1.0 if prior['rotational']
                        else (85.0 if kind == 'chair_seat' else (25.0 if kind == 'vehicle' else 45.0))
                    )

            # De-heuristic 3D size initialization along yaw0_l: real point-cloud extents + optional VLM approx_wdh
            w_pc, d_pc = _hull_extents_at_yaw(st, yaw0_l, scale_adj)
            used_pc_height = False
            if ov.get('size_prior_wdh'):
                w0_l, d0_l, h0_l = [float(v) for v in ov['size_prior_wdh']]
            elif is_horizontal_flat:
                h0_l = 0.015
                hit_top = ray_plane_intersection(np.array([0.5 * (bb[0] + bb[2]), max(2.0, bb[1])]), camera, np.array([0.0, 0.0, 1.0]), support_z)
                hit_bot = ray_plane_intersection(np.array([0.5 * (bb[0] + bb[2]), min(img_h - 2.0, bb[3])]), camera, np.array([0.0, 0.0, 1.0]), support_z)
                span_ray = float(np.linalg.norm(hit_top[:2] - hit_bot[:2])) if (np.all(np.isfinite(hit_top)) and np.all(np.isfinite(hit_bot))) else None
                w0_l = float(np.clip(max(w_pc or 0.0, approx_wdh[0] if (approx_wdh and is_clipped) else w_est), 0.30, hi_s[0]))
                d0_l = float(np.clip(max(d_pc or 0.0, span_ray or 0.0, approx_wdh[1] if (approx_wdh and is_clipped) else 0.0) or (w0_l * 0.85), 0.35, hi_s[1]))
            else:
                # 1) Height: trust measured point-cloud elevation above support when unclipped at top
                if support_z is not None and h_pc is not None and not clipped_top and (lo_s[2] * 0.5 <= h_pc <= hi_s[2]):
                    h0_l = float(np.clip(h_pc, lo_s[2], hi_s[2]))
                    used_pc_height = True
                elif approx_wdh is not None:
                    h0_l = float(np.clip(approx_wdh[2], lo_s[2], hi_s[2]))
                elif h_pc is not None and (lo_s[2] * 0.5 <= h_pc <= hi_s[2]):
                    h0_l = float(np.clip(h_pc, lo_s[2], hi_s[2]))
                    used_pc_height = True
                else:
                    h0_l = float(np.clip(h_est, lo_s[2], hi_s[2]))

                # 2) Horizontal W/D: fuse real point-cloud hull extents with optional VLM approx_wdh (no depth_ratio=0.55!)
                if prior['rotational']:
                    diam = max(w_pc or 0.0, d_pc or 0.0) if (w_pc is not None) else (approx_wdh[0] if approx_wdh else w_est)
                    if approx_wdh and (clipped_lr or clipped_bot):
                        diam = max(diam, approx_wdh[0])
                    w0_l = d0_l = float(np.clip(diam, lo_s[0], hi_s[0]))
                elif facade is not None:
                    w0_l = float(np.clip(w_pc if (w_pc and w_pc >= lo_s[0] * 0.6) else (approx_wdh[0] if approx_wdh else w_est), lo_s[0], hi_s[0]))
                    d0_l = float(np.clip(approx_wdh[1] if approx_wdh else min(0.25, max(lo_s[1], (d_pc or 0.12))), lo_s[1], hi_s[1]))
                else:
                    aw, ad = (approx_wdh[0], approx_wdh[1]) if approx_wdh is not None else (None, None)
                    # For freestanding unoriented furniture, align larger approx axis with larger measured point-cloud axis
                    if (
                        aw is not None and ad is not None and w_pc is not None and d_pc is not None
                        and active_wp_local is None and active_facing_local is None
                        and max(w_pc, d_pc) / max(min(w_pc, d_pc), 0.05) >= 1.25
                        and max(aw, ad) / max(min(aw, ad), 0.05) >= 1.25
                    ):
                        if (w_pc > d_pc) != (aw > ad):
                            aw, ad = ad, aw
                    if clipped_lr or clipped_bot:
                        w_cand = max(w_pc or 0.0, aw or 0.0) or w_est
                        d_cand = max(d_pc or 0.0, ad or 0.0) or (w_cand * 0.85)
                    else:
                        w_base = w_pc if (w_pc is not None and w_pc >= lo_s[0] * 0.5) else w_est
                        d_base = d_pc if (d_pc is not None and d_pc >= lo_s[1] * 0.5) else (ad if ad is not None else w_base)
                        if aw is not None and 0.35 * w_base <= aw <= 2.8 * w_base:
                            w_cand = 0.65 * w_base + 0.35 * aw if w_pc is not None else aw
                        else:
                            w_cand = w_base
                        if ad is not None and 0.35 * max(d_base, 0.25) <= ad <= 3.0 * max(d_base, 0.25):
                            # Single-view point-cloud depth is a lower bound (occluded back)
                            d_cand = max(d_base, 0.85 * ad)
                        else:
                            d_cand = d_base
                    w0_l = float(np.clip(w_cand, lo_s[0], hi_s[0]))
                    d0_l = float(np.clip(d_cand, lo_s[1], hi_s[1]))

            # Tight, physically grounded optimization bounds
            w_lo_l = max(lo_s[0], w0_l * (0.80 if (clipped_lr and approx_wdh) else 0.65))
            w_hi_l = min(hi_s[0], max(w0_l * (1.75 if clipped_lr else 1.45), (3.0 if clipped_lr else w0_l * 1.45)))
            d_lo_l = max(lo_s[1], d0_l * (0.78 if kind == 'vehicle' else 0.68))
            if active_wp_local is not None and not ov.get('size_prior_wdh'):
                # Prevent against_pull from inflating furniture depth instead of translating toward the wall
                d_hi_l = min(hi_s[1], max(d_pc or 0.0, d0_l) * 1.15)
            else:
                d_hi_l = min(hi_s[1], d0_l * (1.60 if (clipped_lr or clipped_bot) else 1.35))
            if is_horizontal_flat and not ov.get('size_prior_wdh'):
                h_lo_l, h_hi_l = 0.004, 0.05
            elif used_pc_height and not ov.get('size_prior_wdh'):
                # Lock height close to calibrated point-cloud top height (kills 2D depth-as-height inflation!)
                h_lo_l = max(lo_s[2], h0_l * 0.82)
                h_hi_l = min(hi_s[2], h0_l * 1.18)
            else:
                h_lo_l = max(lo_s[2], h0_l * 0.70)
                h_hi_l = min(hi_s[2], h0_l * 1.40)

            bc_init = bc0.copy()
            if active_wp_local is not None:
                n_w = np.asarray(active_wp_local['normal_inward'], dtype=np.float64)
                cur_n = float(bc_init @ n_w)
                target_n = float(active_wp_local['plane_d']) + d0_l * 0.5 + 0.02
                if cur_n > target_n + 0.05 and cur_n - target_n <= 1.2:
                    bc_init += n_w * ((target_n - cur_n) * 0.5)

            x0_vec = np.array([bc_init[0], bc_init[1], bc_init[2], w0_l, d0_l, h0_l, yaw0_l], dtype=np.float64)
            lo_vec = np.array(
                [
                    bc_init[0] - span_xy,
                    bc_init[1] - span_xy,
                    bc_init[2] - (1e-5 if z_fixed else 2.0),
                    min(w_lo_l, w0_l * 0.95),
                    min(d_lo_l, d0_l * 0.95),
                    min(h_lo_l, h0_l * 0.95),
                    yaw0_l - yaw_span_l,
                ],
                dtype=np.float64,
            )
            hi_vec = np.array(
                [
                    bc_init[0] + span_xy,
                    bc_init[1] + span_xy,
                    bc_init[2] + (1e-5 if z_fixed else 2.0),
                    max(w_hi_l, w0_l * 1.05),
                    max(d_hi_l, d0_l * 1.05),
                    max(h_hi_l, h0_l * 1.05),
                    yaw0_l + yaw_span_l,
                ],
                dtype=np.float64,
            )
            if not z_fixed:
                lo_vec[2] = max(0.0, lo_vec[2])
            x0_vec = np.clip(x0_vec, lo_vec + 1e-6, hi_vec - 1e-6)

            def residual(vec: np.ndarray) -> np.ndarray:
                bc = vec[:3]
                sz = vec[3:6]
                yw = float(vec[6])
                pts = shape_envelope_points(bc, sz, yw, kind, label)
                uvs, zs = project_world_points(pts, camera)
                if float(zs.min()) < 0.08:
                    return np.full(13, 80.0)
                pb = np.array([uvs[:, 0].min(), uvs[:, 1].min(), uvs[:, 0].max(), uvs[:, 1].max()], dtype=np.float64)
                err = (pb - bb) / np.array([max(4.0, bw * 0.09), max(4.0, bh * 0.06), max(4.0, bw * 0.09), max(4.0, bh * 0.07)])
                if bb[0] <= 2.0:
                    err[0] = max(err[0], 0.0)
                if bb[1] <= 2.0:
                    err[1] = max(err[1], 0.0)
                if bb[2] >= img_w - 2.0:
                    err[2] = min(err[2], 0.0)
                if bb[3] >= img_h - 2.0 or hidden_base:
                    err[3] = min(err[3], 0.0) * 0.6

                center = bc + np.array([0.0, 0.0, sz[2] * 0.45])
                apparent_half = 0.5 * (abs(fwd_w[0]) * sz[0] + abs(fwd_w[1]) * sz[1])
                pred_front = float((center - C) @ fwd_w) - apparent_half
                d_res = (pred_front - d_front) / (max(0.8, d_front * 0.12) if is_outdoor else max(0.18, d_front * 0.08))

                sup_res = [0.0, 0.0]
                if support_bounds is not None:
                    x_lo, x_hi, y_lo, y_hi = support_bounds
                    pad_s = 0.16
                    sup_res = [
                        max((x_lo - pad_s) - bc[0], 0.0, bc[0] - (x_hi + pad_s)) * 10.0,
                        max((y_lo - pad_s) - bc[1], 0.0, bc[1] - (y_hi + pad_s)) * 10.0,
                    ]

                wall_pen = 0.0
                against_pull = 0.0
                if facade is not None:
                    n_f = np.asarray(facade['normal_inward'], dtype=np.float64)
                    wall_pen = (float(bc @ n_f) - (float(facade['plane_d']) + sz[1] * 0.5)) * 18.0
                elif is_movable_indoor and wall_planes:
                    cpts = obb_corners(bc, sz, yw)
                    for wp_i in wall_planes:
                        n_w = np.asarray(wp_i['normal_inward'], dtype=np.float64)
                        t_w = np.asarray(wp_i['tangent'], dtype=np.float64)
                        u_c = float(bc @ t_w)
                        if wp_i['u_range'][0] - 0.5 <= u_c <= wp_i['u_range'][1] + 0.5:
                            min_s = float((cpts @ n_w - float(wp_i['plane_d'])).min())
                            if min_s < 0.005:
                                wall_pen += (0.005 - min_s) * 80.0
                if active_wp_local is not None:
                    n_a = np.asarray(active_wp_local['normal_inward'], dtype=np.float64)
                    back_gap = float(bc @ n_a) - (float(active_wp_local['plane_d']) + sz[1] * 0.5 + 0.02)
                    if back_gap > 0.0:
                        against_pull = back_gap * 5.0

                if prior['rotational']:
                    s_res = [(sz[1] - sz[0]) / max(0.015, w0_l * 0.08), (sz[0] - w0_l) / max(0.06, w0_l * 0.45), (sz[2] - h0_l) / max(0.06, h0_l * 0.30)]
                elif clipped_lr and approx_wdh is None and not ov.get('size_prior_wdh'):
                    # Do not snap a border-clipped object back down to its truncated pixel width
                    s_res = [
                        min(0.0, sz[0] - w0_l) / max(0.08, w0_l * 0.40),
                        min(0.0, sz[1] - d0_l) / max(0.08, d0_l * 0.40),
                        (sz[2] - h0_l) / max(0.06, h0_l * 0.28),
                    ]
                else:
                    d_sig = 0.22 if active_wp_local is not None else 0.35
                    h_sig = 0.20 if used_pc_height else 0.35
                    s_res = [
                        (sz[0] - w0_l) / max(0.08, w0_l * 0.40),
                        (sz[1] - d0_l) / max(0.08, d0_l * d_sig),
                        (sz[2] - h0_l) / max(0.06, h0_l * h_sig),
                    ]
                yaw_res = wrap_deg(yw - yaw0_l) / yaw_sigma
                return np.array([*err, d_res * 0.7, *sup_res, wall_pen, against_pull, *s_res, yaw_res * yaw_weight], dtype=np.float64)

            try:
                sol = least_squares(residual, x0_vec, bounds=(lo_vec, hi_vec), loss='soft_l1', f_scale=1.2, max_nfev=180)
                v_opt = sol.x
            except Exception:
                v_opt = x0_vec

            bc_l = v_opt[:3].copy()
            sz_l = v_opt[3:6].copy()
            yaw_l = wrap_deg(float(v_opt[6]))
            if z_fixed and support_z is not None:
                bc_l[2] = support_z
            if prior['rotational']:
                avg_d = 0.5 * (sz_l[0] + sz_l[1])
                sz_l[0] = sz_l[1] = avg_d

            wpen_l = 0.0
            if is_movable_indoor and wall_planes:
                bc_l, wpen_l = _clamp_inside_walls(bc_l, sz_l, yaw_l, wall_planes)
            elif facade is not None:
                n_f = np.asarray(facade['normal_inward'], dtype=np.float64)
                bc_l += n_f * ((float(facade['plane_d']) + sz_l[1] * 0.5) - float(bc_l @ n_f))

            mode_l = prior['mode']
            if mode_l != 'directed' and not is_horizontal_flat and sz_l[0] < sz_l[1]:
                sz_l[0], sz_l[1] = sz_l[1], sz_l[0]
                yaw_l = wrap_deg(yaw_l + 90.0)

            pts_obb_l = obb_corners(bc_l, sz_l, yaw_l)
            uv_obb_l, _ = project_world_points(pts_obb_l, camera)
            obb_bb_l = np.array([uv_obb_l[:, 0].min(), uv_obb_l[:, 1].min(), uv_obb_l[:, 0].max(), uv_obb_l[:, 1].max()])
            pts_sh_l = shape_envelope_points(bc_l, sz_l, yaw_l, kind, label)
            uv_sh_l, _ = project_world_points(pts_sh_l, camera)
            sh_bb_l = np.array([uv_sh_l[:, 0].min(), uv_sh_l[:, 1].min(), uv_sh_l[:, 0].max(), uv_sh_l[:, 1].max()])
            return bc_l, sz_l, yaw_l, bbox_iou_2d(sh_bb_l, bb, (img_w, img_h)), bbox_iou_2d(obb_bb_l, bb, (img_w, img_h)), wpen_l, (w_pc, d_pc)

        has_sem_constraint = (against_wp is not None) or (along_wp is not None) or (facing_info is not None)
        bc_f, sz_f, yaw_f, shape_iou, obb_iou, wall_pen_m, pc_wd = _optimize_one(use_sem_constraints=True)
        applied_constraint = constraint_kind if has_sem_constraint else None

        # Monotonic single-object protection: never allow a noisy semantic edge to tank reprojection IoU.
        if has_sem_constraint and shape_iou < 0.70:
            bc_u, sz_u, yaw_u, sh_u, obb_u, wpen_u, pc_wd_u = _optimize_one(use_sem_constraints=False)
            if shape_iou < sh_u - 0.15:
                constrained_iou_val = shape_iou
                bc_f, sz_f, yaw_f, shape_iou, obb_iou, wall_pen_m, pc_wd = bc_u, sz_u, yaw_u, sh_u, obb_u, wpen_u, pc_wd_u
                active_against_wall.pop(iid, None)
                applied_constraint = None
                constraint_audit.append({
                    'node': iid, 'constraint': constraint_kind, 'status': 'reverted_monotonic_iou',
                    'constrained_iou': round(constrained_iou_val, 3), 'unconstrained_iou': round(sh_u, 3),
                })

        if applied_constraint is not None:
            constraint_audit.append({
                'node': iid, 'constraint': applied_constraint, 'status': 'applied',
                'yaw_deg': round(yaw_f, 2), 'shape_iou': round(shape_iou, 3),
            })

        mode = prior['mode']
        pts_obb = obb_corners(bc_f, sz_f, yaw_f)
        conf = float(np.clip(0.35 + 0.55 * shape_iou + (0.06 if st.get('valid') else -0.08) - (0.08 if hidden_base else 0.0), 0.25, 0.96))

        entry = {
            'bottom_center_m': [round(float(v), 4) for v in bc_f],
            'size_wdh': [round(float(v), 4) for v in sz_f],
            'yaw_deg': round(yaw_f, 3),
            'orientation_mode': mode,
            'geom_kind': kind,
            'support_id': parent_id or support_id,
            'confidence': round(conf, 3),
            **({'constraint_applied': applied_constraint} if applied_constraint else {}),
        }
        solved[iid] = entry

        # Register fitted furniture top or horizontal floor rug as live support surface for subsequent props
        if (kind in ('furniture_box',) or is_horizontal_flat) and sz_f[0] * sz_f[1] > 0.15:
            supports[iid] = {
                'z': float(bc_f[2] + sz_f[2]),
                'bounds_xy': [float(pts_obb[:, 0].min()), float(pts_obb[:, 0].max()), float(pts_obb[:, 1].min()), float(pts_obb[:, 1].max())],
            }

        flags = []
        diag_details: dict[str, Any] = {}
        if shape_iou < 0.55:
            flags.append('low_reproj_iou')
        if wall_pen_m > 0.02:
            flags.append('wall_clamped')
        if hidden_base:
            flags.append('occluded_or_clipped')
        if not st.get('valid'):
            flags.append('no_depth_samples')
        if support_z is not None and h_pc is not None and not clipped_top and abs(float(sz_f[2]) - h_pc) > 0.25:
            flags.append('height_vs_pointcloud_mismatch')
            diag_details['h_solved_vs_pc_m'] = [round(float(sz_f[2]), 3), round(float(h_pc), 3)]
        if iid in active_against_wall:
            wp_chk = active_against_wall[iid]
            n_chk = np.asarray(wp_chk['normal_inward'], dtype=np.float64)
            back_gap_f = float(bc_f @ n_chk) - (float(wp_chk['plane_d']) + float(sz_f[1]) * 0.5)
            if back_gap_f > 0.35:
                flags.append('against_wall_detached')
                diag_details['wall_gap_m'] = round(back_gap_f, 3)
        if clipped_lr and kind in ('furniture_box', 'chair_seat', 'vehicle'):
            flags.append('edge_clipped_check')
            if approx_wdh:
                diag_details['approx_wdh'] = approx_wdh
        ref_d = max(pc_wd[1] or 0.0, approx_wdh[1] if approx_wdh else 0.0)
        if ref_d > 0.25 and float(sz_f[1]) > ref_d * 1.35 and float(sz_f[1]) > 1.1:
            flags.append('depth_inflated_vs_measured')
            diag_details['d_solved_vs_ref_m'] = [round(float(sz_f[1]), 3), round(float(ref_d), 3)]

        audit_rows.append({
            'id': iid,
            'label': label,
            'support_id': entry['support_id'],
            'geom_kind': kind,
            'bottom_center_m': entry['bottom_center_m'],
            'size_wdh': entry['size_wdh'],
            'yaw_deg': entry['yaw_deg'],
            'obb_iou': round(obb_iou, 3),
            'shape_iou': round(shape_iou, 3),
            'wall_clamped_m': round(wall_pen_m, 4),
            'flags': flags,
            **({'diag': diag_details} if diag_details else {}),
            **({'constraint': applied_constraint} if applied_constraint else {}),
        })

    # Post-solve row_groups soft alignment & tangent anti-overlap (with monotonic IoU guard)
    audit_by_id = {r['id']: r for r in audit_rows}
    for grp in clean_rows:
        members = [
            m for m in grp
            if m in solved and solved[m].get('bottom_center_m') is not None
            and overrides.get(m, {}).get('yaw_deg') is None
        ]
        if len(members) < 2:
            continue
        heights = [float(solved[m]['size_wdh'][2]) for m in members]
        if max(heights) / max(min(heights), 0.05) > 1.8:
            constraint_audit.append({'group': members, 'relation': 'row_group', 'status': 'skipped_height_mismatch'})
            continue
        grp_walls = {active_against_wall[m]['primitive_id']: active_against_wall[m] for m in members if m in active_against_wall}
        if len(grp_walls) == 1:
            wp = next(iter(grp_walls.values()))
            n_w = np.asarray(wp['normal_inward'], dtype=np.float64)
            t_w = np.asarray(wp['tangent'], dtype=np.float64)
            target_yaw = wrap_deg(float(wp['yaw_deg']))
            # Check normal spread gate (reject row alignment if members sit at wildly different distances from wall)
            gaps = [float(np.asarray(solved[m]['bottom_center_m']) @ n_w) - float(wp['plane_d']) - 0.5 * float(solved[m]['size_wdh'][1]) for m in members]
            if max(gaps) - min(gaps) > 1.5:
                constraint_audit.append({'group': members, 'relation': 'row_group', 'status': 'skipped_depth_spread'})
                continue
            med_gap = float(np.median(gaps))
            for m, g_val in zip(members, gaps):
                old_bc = np.asarray(solved[m]['bottom_center_m'], dtype=np.float64)
                sz_m = np.asarray(solved[m]['size_wdh'], dtype=np.float64)
                shift_n = float(np.clip((med_gap - g_val) * 0.5, -0.20, 0.20))
                cand_bc = old_bc + n_w * shift_n
                if not is_outdoor and wall_planes:
                    cand_bc, _ = _clamp_inside_walls(cand_bc, sz_m, target_yaw, wall_planes)
                k_m, l_m = node_kind_label[m]
                pts_s = shape_envelope_points(cand_bc, sz_m, target_yaw, k_m, l_m)
                uv_s, zs_s = project_world_points(pts_s, camera)
                if float(zs_s.min()) > 0.08:
                    sh_bb = np.array([uv_s[:, 0].min(), uv_s[:, 1].min(), uv_s[:, 0].max(), uv_s[:, 1].max()])
                    new_iou = bbox_iou_2d(sh_bb, node_bb_map[m], (img_w, img_h))
                    old_iou = float(audit_by_id[m]['shape_iou'])
                    if new_iou >= old_iou - 0.12:
                        solved[m]['bottom_center_m'] = [round(float(v), 4) for v in cand_bc]
                        solved[m]['yaw_deg'] = round(target_yaw, 3)
                        audit_by_id[m]['bottom_center_m'] = solved[m]['bottom_center_m']
                        audit_by_id[m]['yaw_deg'] = solved[m]['yaw_deg']
                        audit_by_id[m]['shape_iou'] = round(new_iou, 3)
            # Gentle tangent anti-overlap along wall
            ordered_m = sorted(members, key=lambda m: float(np.asarray(solved[m]['bottom_center_m']) @ t_w))
            for a_id, b_id in zip(ordered_m, ordered_m[1:]):
                bc_a = np.asarray(solved[a_id]['bottom_center_m'], dtype=np.float64)
                bc_b = np.asarray(solved[b_id]['bottom_center_m'], dtype=np.float64)
                sz_a = np.asarray(solved[a_id]['size_wdh'], dtype=np.float64)
                sz_b = np.asarray(solved[b_id]['size_wdh'], dtype=np.float64)
                du = float((bc_b - bc_a) @ t_w)
                min_du = 0.5 * (sz_a[0] + sz_b[0]) + 0.01
                if du < min_du - 0.02:
                    nudge = min(0.15, 0.5 * (min_du - du))
                    cand_a = bc_a - t_w * nudge
                    cand_b = bc_b + t_w * nudge
                    ok_pair = True
                    new_ious = {}
                    for cid, cbc, csz in ((a_id, cand_a, sz_a), (b_id, cand_b, sz_b)):
                        k_c, l_c = node_kind_label[cid]
                        pts_c = shape_envelope_points(cbc, csz, float(solved[cid]['yaw_deg']), k_c, l_c)
                        uv_c, zs_c = project_world_points(pts_c, camera)
                        if float(zs_c.min()) <= 0.08:
                            ok_pair = False
                            break
                        sh_c = np.array([uv_c[:, 0].min(), uv_c[:, 1].min(), uv_c[:, 0].max(), uv_c[:, 1].max()])
                        ni = bbox_iou_2d(sh_c, node_bb_map[cid], (img_w, img_h))
                        if ni < float(audit_by_id[cid]['shape_iou']) - 0.12:
                            ok_pair = False
                            break
                        new_ious[cid] = ni
                    if ok_pair:
                        for cid, cbc in ((a_id, cand_a), (b_id, cand_b)):
                            solved[cid]['bottom_center_m'] = [round(float(v), 4) for v in cbc]
                            audit_by_id[cid]['bottom_center_m'] = solved[cid]['bottom_center_m']
                            audit_by_id[cid]['shape_iou'] = round(new_ious[cid], 3)
            constraint_audit.append({'group': members, 'relation': 'row_group_wall', 'wall': wp['primitive_id'], 'status': 'applied', 'yaw_deg': round(target_yaw, 2)})
        else:
            yaws = [float(solved[m]['yaw_deg']) for m in members]
            med_y = _circular_median_deg(yaws)
            if max(abs(wrap_deg(y - med_y)) for y in yaws) <= 35.0:
                for m in members:
                    bc_m = np.asarray(solved[m]['bottom_center_m'], dtype=np.float64)
                    sz_m = np.asarray(solved[m]['size_wdh'], dtype=np.float64)
                    k_m, l_m = node_kind_label[m]
                    pts_s = shape_envelope_points(bc_m, sz_m, med_y, k_m, l_m)
                    uv_s, zs_s = project_world_points(pts_s, camera)
                    if float(zs_s.min()) > 0.08:
                        sh_bb = np.array([uv_s[:, 0].min(), uv_s[:, 1].min(), uv_s[:, 0].max(), uv_s[:, 1].max()])
                        new_iou = bbox_iou_2d(sh_bb, node_bb_map[m], (img_w, img_h))
                        if new_iou >= float(audit_by_id[m]['shape_iou']) - 0.12:
                            solved[m]['yaw_deg'] = round(med_y, 3)
                            audit_by_id[m]['yaw_deg'] = solved[m]['yaw_deg']
                            audit_by_id[m]['shape_iou'] = round(new_iou, 3)
                constraint_audit.append({'group': members, 'relation': 'row_group_free', 'status': 'applied', 'yaw_deg': round(med_y, 2)})

    # Convert to perception.json compatible layout dict (Camera-0 Z-up)
    layout: dict[str, Any] = {}
    for node in nodes:
        iid = node['id']
        if iid in solved and solved[iid].get('bottom_center_m') is not None:
            row = solved[iid]
            layout[iid] = {
                'position_xyz': row['bottom_center_m'],
                'size_wdh': row['size_wdh'],
                'yaw_deg': row['yaw_deg'],
            }
        else:
            pr = next((p for p in bg_data.get('primitives', []) if p['primitive_id'] == iid), None)
            if pr and pr.get('shape') == 'quad_patch':
                layout[iid] = {
                    'position_xyz': [round(float(c) * scale_adj, 4) for c in pr['bottom_center_m']],
                    'size_wdh': [
                        round(float(pr['width_m']) * scale_adj, 4),
                        round(float(pr['thickness_m']) * scale_adj, 4),
                        round(float(pr['height_m']) * scale_adj, 4),
                    ],
                    'yaw_deg': pr['yaw_deg'],
                }
            elif pr and pr.get('shape') == 'extruded_box':
                layout[iid] = {
                    'position_xyz': [round(float(c) * scale_adj, 4) for c in pr['bottom_center_m']],
                    'size_wdh': [round(float(c) * scale_adj, 4) for c in pr['size_m']],
                    'yaw_deg': pr['yaw_deg'],
                }
            else:
                layout[iid] = None

    def _anomaly_rank(r: dict[str, Any]) -> tuple[int, float, float]:
        phys_flags = [f for f in r.get('flags', []) if f in (
            'low_reproj_iou', 'height_vs_pointcloud_mismatch', 'against_wall_detached',
            'edge_clipped_check', 'depth_inflated_vs_measured',
        )]
        return (-len(phys_flags), float(r['shape_iou']), -float(r['wall_clamped_m']))

    flagged = sorted(audit_rows, key=_anomaly_rank)[:15]
    scene_diagnostics = build_scene_diagnostics(bg_data, camera, audit_rows, scale_adj=scale_adj)
    summary = {
        'object_count': len(audit_rows),
        'median_obb_iou': round(float(np.median([r['obb_iou'] for r in audit_rows])), 3) if audit_rows else 0.0,
        'median_shape_iou': round(float(np.median([r['shape_iou'] for r in audit_rows])), 3) if audit_rows else 0.0,
        'low_iou_count': sum(1 for r in audit_rows if r['shape_iou'] < 0.55),
        'wall_clamped_count': sum(1 for r in audit_rows if r['wall_clamped_m'] > 0.02),
        'flagged_top_k': flagged,
        'constraint_audit': constraint_audit,
        'scene_diagnostics': scene_diagnostics,
        'objects': audit_rows,
    }
    return {'camera': camera, 'solved': solved, 'layout': layout, 'audit': summary}


def build_scene_diagnostics(
    bg_data: dict[str, Any],
    camera: dict[str, Any],
    audit_rows: list[dict[str, Any]],
    *,
    vp_probe: dict[str, Any] | None = None,
    scale_adj: float = 1.0,
) -> dict[str, Any]:
    """Build objective physical room & object diagnostic report for VLM review (never mutates poses)."""
    topology = str(bg_data.get('scene_topology', 'enclosed_indoor'))
    is_outdoor = 'outdoor' in topology
    ceil_z = None
    wall_heights = {}
    for pr in bg_data.get('primitives', []):
        if pr.get('role') == 'ceiling' and pr.get('polygon_xyz'):
            zs = [float(pt[2]) * scale_adj for pt in pr['polygon_xyz']]
            ceil_z = round(float(np.median(zs)), 3)
        elif pr.get('role') == 'wall' and pr.get('height_m') is not None:
            wall_heights[pr['primitive_id']] = round(float(pr['height_m']) * scale_adj, 3)

    room_alerts: list[str] = []
    if not is_outdoor:
        if ceil_z is not None and (ceil_z < 2.1 or ceil_z > 5.5):
            room_alerts.append(f'abnormal_ceiling_height:{ceil_z}m')
        if wall_heights and max(wall_heights.values()) < 2.05:
            room_alerts.append(f'abnormal_low_walls:max={max(wall_heights.values())}m')
    wres = [float(w.get('residual_p50_m', 0.0)) for w in bg_data.get('wall_planes', [])]
    if wres and float(np.median(wres)) > 0.10:
        room_alerts.append(f'high_wall_plane_residual:{round(float(np.median(wres)), 3)}m')

    anomalies = []
    interesting = {'low_reproj_iou', 'height_vs_pointcloud_mismatch', 'against_wall_detached', 'edge_clipped_check', 'depth_inflated_vs_measured'}
    for r in audit_rows:
        hit = [f for f in r.get('flags', []) if f in interesting]
        if hit:
            anomalies.append({
                'id': r['id'],
                'label': r['label'],
                'size_wdh': r['size_wdh'],
                'yaw_deg': r['yaw_deg'],
                'shape_iou': r['shape_iou'],
                'flags': hit,
                **({'diag': r['diag']} if r.get('diag') else {}),
            })
    anomalies.sort(key=lambda x: (-len(x['flags']), x['shape_iou']))

    avail_fovs = []
    if vp_probe:
        for c in vp_probe.get('candidates') or []:
            avail_fovs.append({'choice': c['pair'], 'fov_x_deg': c['fov_x_deg'], 'max_err_px': c.get('max_err_px')})
        if vp_probe.get('moge_fov_deg') is not None:
            avail_fovs.append({'choice': 'moge2', 'fov_x_deg': vp_probe['moge_fov_deg'], 'max_err_px': None})

    return {
        'room_summary': {
            'scene_topology': topology,
            'fov_x_deg': camera.get('fov_x_deg'),
            'fov_source': camera.get('fov_source'),
            'available_fov_choices': avail_fovs,
            'camera_height_m': round(float(camera['position_m'][2]), 3),
            'ceiling_height_m': ceil_z,
            'wall_heights_m': wall_heights,
            'main_yaw_deg': bg_data.get('main_yaw_deg', 0.0),
            'main_yaw_source': bg_data.get('main_yaw_source', 'camera_default'),
            'room_alerts': room_alerts,
        },
        'anomalies': anomalies[:12],
    }


def render_audit_artifacts(
    image_path: Path,
    bg_data: dict[str, Any],
    solve_out: dict[str, Any],
    out_dir: Path,
) -> dict[str, str]:
    """Render reprojection_overlay.png, bev_overview.png, and audit_report.json for Stage 3 API."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(image_path).convert('RGB')
    w, h = im.size
    camera = solve_out['camera']
    solved = solve_out['solved']
    audit = solve_out['audit']
    audit_by_id = {r['id']: r for r in audit['objects']}

    # 1. 2D Reprojection Overlay
    overlay = im.copy()
    dr = ImageDraw.Draw(overlay)
    palette = [(60, 215, 255), (255, 175, 50), (110, 245, 95), (235, 125, 255)]
    for idx, (iid, row) in enumerate(solved.items(), 1):
        if row.get('bottom_center_m') is None:
            continue
        ar = audit_by_id.get(iid, {})
        low_iou = ar.get('shape_iou', 1.0) < 0.55
        col = (255, 55, 55) if low_iou else palette[idx % len(palette)]
        pts = obb_corners(np.array(row['bottom_center_m']), np.array(row['size_wdh']), row['yaw_deg'])
        uv, zs = project_world_points(pts, camera)
        if float(zs.min()) <= 0.1:
            continue
        for a, b in BOX_EDGES:
            dr.line([tuple(uv[a]), tuple(uv[b])], fill=col, width=2 if low_iou else 1)
        top_uv, _ = project_world_points((np.array(row['bottom_center_m']) + np.array([0, 0, row['size_wdh'][2]]))[None, :], camera)
        tx, ty = int(np.clip(top_uv[0, 0], 4, w - 90)), int(np.clip(top_uv[0, 1], 4, h - 18))
        tag = f"#{idx} {iid[:12]}" + (f" ({ar.get('shape_iou', 0):.2f})" if low_iou else '')
        dr.rectangle([tx - 1, ty - 1, tx + len(tag) * 6 + 4, ty + 13], fill=(15, 15, 18))
        dr.text((tx + 1, ty), tag, fill=col)

    banner = f"Reprojection Audit | objs={audit['object_count']} | med_shape_iou={audit['median_shape_iou']:.3f} | flagged(<0.55)={audit['low_iou_count']}"
    dr.rectangle([0, 0, w, 26], fill=(12, 14, 20))
    dr.text((8, 6), banner, fill=(255, 255, 255))
    reproj_path = out_dir / 'reprojection_overlay.png'
    overlay.save(reproj_path)

    # 2. Metric Top-Down BEV (Camera-0 Z-up: +X right, +Y up on image)
    all_xy = [np.array([0.0, 0.0])]
    for row in solved.values():
        if row.get('bottom_center_m') is not None:
            pts = obb_corners(np.array(row['bottom_center_m']), np.array(row['size_wdh']), row['yaw_deg'])
            all_xy.extend(pts[:4, :2])
    for pr in bg_data.get('primitives', []):
        if pr.get('shape') == 'sloped_plane':
            all_xy.extend(np.asarray(pr['polygon_xyz'])[:, :2])
        elif pr.get('shape') == 'quad_patch':
            bc = np.asarray(pr['bottom_center_m'])[:2]
            a = math.radians(pr['yaw_deg'])
            t = np.array([math.cos(a), math.sin(a)]) * (pr['width_m'] * 0.5)
            all_xy.extend([bc - t, bc + t])
    arr_xy = np.asarray(all_xy, dtype=np.float64)
    xmin, ymin = float(arr_xy[:, 0].min()) - 0.8, float(arr_xy[:, 1].min()) - 0.6
    xmax, ymax = float(arr_xy[:, 0].max()) + 0.8, float(arr_xy[:, 1].max()) + 0.8
    span = max(xmax - xmin, ymax - ymin, 2.0)
    size_px = 1024
    pad = 56
    sc = (size_px - 2 * pad) / span

    def mxy(xy: np.ndarray) -> tuple[float, float]:
        return (pad + (float(xy[0]) - xmin) * sc, size_px - pad - (float(xy[1]) - ymin) * sc)

    bev = Image.new('RGB', (size_px, size_px), (246, 245, 240))
    bd = ImageDraw.Draw(bev)
    grid_step = 5.0 if span > 25.0 else (1.0 if span > 6.0 else 0.5)
    gx = math.floor(xmin / grid_step) * grid_step
    while gx <= xmax:
        bd.line([mxy(np.array([gx, ymin])), mxy(np.array([gx, ymax]))], fill=(224, 226, 224), width=1)
        gx += grid_step
    gy = math.floor(ymin / grid_step) * grid_step
    while gy <= ymax:
        bd.line([mxy(np.array([xmin, gy])), mxy(np.array([xmax, gy]))], fill=(224, 226, 224), width=1)
        gy += grid_step

    # Draw background primitives
    for pr in bg_data.get('primitives', []):
        if pr.get('shape') == 'sloped_plane' and pr.get('role') == 'ground':
            poly = [mxy(p[:2]) for p in np.asarray(pr['polygon_xyz'])]
            bd.polygon(poly, fill=(230, 234, 238), outline=(140, 150, 160))
        elif pr.get('shape') == 'quad_patch':
            bc = np.asarray(pr['bottom_center_m'])[:2]
            a = math.radians(pr['yaw_deg'])
            t = np.array([math.cos(a), math.sin(a)]) * (pr['width_m'] * 0.5)
            bd.line([mxy(bc - t), mxy(bc + t)], fill=(70, 75, 85), width=6)
        elif pr.get('shape') == 'extruded_box':
            pts = obb_corners(np.array(pr['bottom_center_m']), np.array(pr['size_m']), pr.get('yaw_deg', 0.0))
            foot = [mxy(pts[k, :2]) for k in (0, 2, 6, 4)]
            bd.polygon(foot, outline=(120, 110, 95), width=2)

    # Draw objects
    for idx, (iid, row) in enumerate(solved.items(), 1):
        if row.get('bottom_center_m') is None:
            continue
        ar = audit_by_id.get(iid, {})
        low_iou = ar.get('shape_iou', 1.0) < 0.55
        pts = obb_corners(np.array(row['bottom_center_m']), np.array(row['size_wdh']), row['yaw_deg'])
        foot = [mxy(pts[k, :2]) for k in (0, 2, 6, 4)]
        z = row['bottom_center_m'][2]
        col = (210, 35, 35) if low_iou else ((30, 120, 200) if z > 0.6 else (150, 90, 35))
        bd.polygon(foot, outline=col, width=2)
        cxy = mxy(np.array(row['bottom_center_m'])[:2])
        bd.text((cxy[0] + 2, cxy[1] - 6), f"{idx}:{iid[:8]}", fill=col)

    # Camera marker & FOV cone
    cam_px = mxy(np.array([0.0, 0.0]))
    bd.ellipse([cam_px[0] - 6, cam_px[1] - 6, cam_px[0] + 6, cam_px[1] + 6], fill=(20, 20, 20))
    half_fov = math.radians(camera['fov_x_deg'] * 0.5)
    ray_len = min(span * 0.25, 4.0)
    for sign in (-1.0, 1.0):
        ep = np.array([sign * math.sin(half_fov) * ray_len, math.cos(half_fov) * ray_len])
        bd.line([cam_px, mxy(ep)], fill=(30, 30, 30), width=2)
    bd.text((16, 12), f"BEV Camera-0 Z-up (+X right, +Y forward) | grid={grid_step}m | topology={bg_data.get('scene_topology')}", fill=(20, 20, 20))
    bev_path = out_dir / 'bev_overview.png'
    bev.save(bev_path)

    audit_path = out_dir / 'audit_report.json'
    write(audit_path, audit)
    return {
        'reprojection_overlay_path': str(reproj_path),
        'bev_overview_path': str(bev_path),
        'audit_report_path': str(audit_path),
    }
