"""Deterministic single-view camera, vanishing-point FOV, background primitive, and planar depth calibration.

Produces a unified right-handed Camera-0 Z-up metric world frame:
  +X = image-right (horizontal), +Y = camera-forward (away from camera), +Z = gravity up.
  Camera optical center at [0, 0, cam_h] with yaw_deg = 0.0; visible ground/floor at z = 0.0.
Pure NumPy/SciPy/PIL with optional cv2 fast-path for LSD line extraction.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.interpolate import RBFInterpolator
from scipy.optimize import least_squares

from native3d.runtime.storage import write


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)


def wrap_deg(angle: float) -> float:
    return float((float(angle) + 180.0) % 360.0 - 180.0)


def camera_rotation_c2w(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Return 3x3 R_c2w mapping OpenCV camera (+X right, +Y down, +Z forward) to Camera-0 Z-up world.

    For point p_c in OpenCV camera coords, p_w = C + p_c @ R_c2w.T.
    For point p_w in world coords, p_c = (p_w - C) @ R_c2w.
    """
    y, p, r = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    fwd = np.array([-math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p)], dtype=np.float64)
    rt0 = np.array([math.cos(y), math.sin(y), 0.0], dtype=np.float64)
    up0 = np.cross(rt0, fwd)
    up0 = unit(up0)
    dn0 = -up0
    rt = rt0 * math.cos(r) + dn0 * math.sin(r)
    dn = dn0 * math.cos(r) - rt0 * math.sin(r)
    return np.stack([rt, dn, fwd], axis=1)


def camera_focal_px(width: float, fov_x_deg: float) -> float:
    half = math.radians(max(10.0, min(165.0, float(fov_x_deg))) * 0.5)
    return float((width * 0.5) / math.tan(half))


def project_world_points(pts_world: np.ndarray, camera: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Project (..., 3) world coordinates into pixel (u, v) and positive camera Z depth."""
    w, h = camera['image_size_wh']
    f = camera_focal_px(w, camera['fov_x_deg'])
    C = np.asarray(camera['position_m'], dtype=np.float64)
    R = camera_rotation_c2w(camera['yaw_deg'], camera['pitch_deg'], camera['roll_deg'])
    pts = np.asarray(pts_world, dtype=np.float64)
    q = (pts - C) @ R
    z = q[..., 2]
    z_safe = np.where(np.abs(z) < 1e-4, 1e-4, z)
    u = q[..., 0] / z_safe * f + (w * 0.5)
    v = q[..., 1] / z_safe * f + (h * 0.5)
    return np.stack([u, v], axis=-1), z


def unproject_pixel_rays(uv: np.ndarray, camera: dict[str, Any]) -> np.ndarray:
    """Return unit-optical-Z world ray vectors for (..., 2) pixel coordinates."""
    w, h = camera['image_size_wh']
    f = camera_focal_px(w, camera['fov_x_deg'])
    R = camera_rotation_c2w(camera['yaw_deg'], camera['pitch_deg'], camera['roll_deg'])
    uv = np.asarray(uv, dtype=np.float64)
    dirs_c = np.concatenate(
        [(uv - np.array([w * 0.5, h * 0.5], dtype=np.float64)) / f, np.ones((*uv.shape[:-1], 1), dtype=np.float64)],
        axis=-1,
    )
    return dirs_c @ R.T


def ray_plane_intersection(uv: np.ndarray, camera: dict[str, Any], normal_w: np.ndarray, offset_d: float) -> np.ndarray:
    """Intersect camera ray(s) at uv with plane n·x = offset_d."""
    C = np.asarray(camera['position_m'], dtype=np.float64)
    n = np.asarray(normal_w, dtype=np.float64)
    rays = unproject_pixel_rays(uv, camera)
    denom = rays @ n
    denom = np.where(np.abs(denom) < 1e-6, np.where(denom >= 0, 1e-6, -1e-6), denom)
    t = (offset_d - float(C @ n)) / denom
    return C + rays * t[..., None]


def _extract_line_segments(gray: np.ndarray) -> np.ndarray:
    """Extract straight line segments [x1, y1, x2, y2]. Uses cv2 LSD if installed, else pure SciPy."""
    h, w = gray.shape
    scale = 1.0
    max_side = max(w, h)
    work = gray
    if max_side > 1200:
        scale = max_side / 1200.0
        nw, nh = int(round(w / scale)), int(round(h / scale))
        work = np.asarray(Image.fromarray(gray).resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.uint8)
    try:
        import cv2  # type: ignore

        lsd = cv2.createLineSegmentDetector(0)
        raw = lsd.detect(work)[0]
        if raw is None or len(raw) == 0:
            return np.empty((0, 4), dtype=np.float64)
        segs = raw.reshape(-1, 4).astype(np.float64) * scale
        return segs
    except Exception:
        pass

    # Pure NumPy/SciPy architectural straight-edge extractor:
    # Percentile contrast stretch (helps dark indoor scenes) -> Gaussian smooth -> Sobel -> NMS -> PCA lines.
    g_lo, g_hi = np.percentile(work, [2, 98])
    if g_hi > g_lo + 5.0:
        norm_work = np.clip((work.astype(np.float32) - g_lo) * (255.0 / (g_hi - g_lo)), 0.0, 255.0)
    else:
        norm_work = work.astype(np.float32)
    img = ndimage.gaussian_filter(norm_work, sigma=1.0)
    gx = ndimage.sobel(img, axis=1)
    gy = ndimage.sobel(img, axis=0)
    mag = np.hypot(gx, gy)
    thr = max(float(np.percentile(mag, 82)), 14.0)
    strong = mag >= thr

    # Simple 4-direction non-maximum suppression
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    nms = np.zeros_like(strong)
    m_pad = np.pad(mag, 1, mode='edge')
    for lo, hi, dy, dx in (
        (0, 22.5, 0, 1),
        (157.5, 180.1, 0, 1),
        (22.5, 67.5, 1, 1),
        (67.5, 112.5, 1, 0),
        (112.5, 157.5, 1, -1),
    ):
        sector = strong & (ang >= lo) & (ang < hi)
        if not sector.any():
            continue
        p1 = m_pad[1 + dy : 1 + dy + work.shape[0], 1 + dx : 1 + dx + work.shape[1]]
        p2 = m_pad[1 - dy : 1 - dy + work.shape[0], 1 - dx : 1 - dx + work.shape[1]]
        nms |= sector & (mag >= p1) & (mag >= p2)

    # Use signed gradient direction [0, 360) so left/right edges of thin dark bars never merge into one fat blob.
    ang360 = (np.degrees(np.arctan2(gy, gx)) + 360.0) % 360.0
    min_len = max(24.0, 0.032 * min(work.shape))
    segs = []
    # Quantize into 24 signed orientation bins (15-deg width, 2 shifted passes to avoid bin seams)
    for shift in (0.0, 7.5):
        bins = (((ang360 + shift) % 360.0) / 15.0).astype(np.int32)
        for b in range(24):
            mask = nms & (bins == b)
            if int(mask.sum()) < 20:
                continue
            labels, n_comp = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int32))
            if n_comp == 0:
                continue
            slices = ndimage.find_objects(labels)
            for idx, sl in enumerate(slices, 1):
                if sl is None:
                    continue
                sub = labels[sl] == idx
                count = int(sub.sum())
                if count < 18:
                    continue
                yy, xx = np.where(sub)
                yy = yy.astype(np.float64) + sl[0].start
                xx = xx.astype(np.float64) + sl[1].start
                pts = np.stack([xx, yy], axis=1)
                mean = pts.mean(axis=0)
                centered = pts - mean
                cov = (centered.T @ centered) / max(count, 1)
                eigvals, eigvecs = np.linalg.eigh(cov)
                major_var, minor_var = float(eigvals[1]), float(max(eigvals[0], 0.0))
                if major_var < 30.0 or minor_var > 2.8:
                    continue
                direction = eigvecs[:, 1]
                proj = centered @ direction
                lo_t, hi_t = float(proj.min()), float(proj.max())
                length = hi_t - lo_t
                if length < min_len:
                    continue
                # Linearity check: max perpendicular residual must stay tight
                perp = np.abs(centered @ eigvecs[:, 0])
                if float(np.percentile(perp, 90)) > 2.2:
                    continue
                p0 = (mean + direction * lo_t) * scale
                p1 = (mean + direction * hi_t) * scale
                segs.append([p0[0], p0[1], p1[0], p1[1]])

    if not segs:
        return np.empty((0, 4), dtype=np.float64)
    arr = np.asarray(segs, dtype=np.float64)
    # Deduplicate near-identical segments from the 2-pass shifted binning
    mids = 0.5 * (arr[:, :2] + arr[:, 2:])
    lens = np.hypot(arr[:, 2] - arr[:, 0], arr[:, 3] - arr[:, 1])
    order = np.argsort(-lens)
    keep: list[int] = []
    for i in order:
        if len(keep) >= 600:
            break
        if any(
            abs(mids[i, 0] - mids[j, 0]) < 8.0
            and abs(mids[i, 1] - mids[j, 1]) < 8.0
            and abs(lens[i] - lens[j]) < 15.0
            for j in keep
        ):
            continue
        keep.append(int(i))
    return arr[keep]


def _seg_lines_normalized(segs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return homogeneous normalized lines [a, b, c] with a^2+b^2=1, midpoints, and lengths."""
    p1 = np.concatenate([segs[:, :2], np.ones((len(segs), 1), dtype=np.float64)], axis=1)
    p2 = np.concatenate([segs[:, 2:], np.ones((len(segs), 1), dtype=np.float64)], axis=1)
    lines = np.cross(p1, p2)
    norm = np.hypot(lines[:, 0], lines[:, 1])
    valid = norm > 1e-9
    lines = lines[valid] / norm[valid, None]
    mids = 0.5 * (segs[valid, :2] + segs[valid, 2:])
    lens = np.hypot(segs[valid, 2] - segs[valid, 0], segs[valid, 3] - segs[valid, 1])
    return lines, mids, lens


def _angular_residuals(vp_xy: np.ndarray, segs: np.ndarray, mids: np.ndarray, lens: np.ndarray) -> np.ndarray:
    """Perpendicular endpoint distance from line connecting segment midpoint to candidate VP (in px)."""
    v = mids - vp_xy[None, :]
    d = np.hypot(v[:, 0], v[:, 1])
    d = np.maximum(d, 1e-6)
    nx = -v[:, 1] / d
    ny = v[:, 0] / d
    dx = segs[:, 2] - mids[:, 0]
    dy = segs[:, 3] - mids[:, 1]
    return np.abs(dx * nx + dy * ny)


def _ransac_vp(
    segs: np.ndarray,
    *,
    rng: np.random.Generator,
    n_trials: int = 800,
    inlier_px: float = 2.2,
    max_dist_mult: float = 60.0,
    img_diag: float = 1800.0,
    min_inliers: int = 4,
    orth_vp_constraint: tuple[np.ndarray, np.ndarray, float, float] | None = None,
) -> dict[str, Any] | None:
    if len(segs) < min_inliers:
        return None
    lines, mids, lens = _seg_lines_normalized(segs)
    if len(lines) < min_inliers:
        return None
    n = len(lines)
    probs = lens / max(float(lens.sum()), 1e-6)
    best_score = -1.0
    best_vp = None
    best_mask = None
    max_r = img_diag * max_dist_mult

    # Enumerate pairs if small, else weighted random sampling
    if n <= 45:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        idx_a = rng.choice(n, size=n_trials, p=probs)
        idx_b = rng.choice(n, size=n_trials, p=probs)
        pairs = [(int(a), int(b)) for a, b in zip(idx_a, idx_b) if a != b]

    for i, j in pairs:
        pt = np.cross(lines[i], lines[j])
        if abs(pt[2]) < 1e-9:
            continue
        vp = pt[:2] / pt[2]
        if not np.all(np.isfinite(vp)) or float(np.hypot(vp[0], vp[1])) > max_r:
            continue
        # Projective orthogonality band: when a confident vertical VP is known, any true horizontal VP
        # must yield a physically plausible focal length f^2 = -dot(vp - pp, vp_v - pp) in [f_min^2, f_max^2].
        if orth_vp_constraint is not None:
            pp_c, vp_ref_c, f2_lo, f2_hi = orth_vp_constraint
            f2 = float(-np.dot(vp - pp_c, vp_ref_c - pp_c))
            if not (f2_lo <= f2 <= f2_hi):
                continue
        err = _angular_residuals(vp, segs, mids, lens)
        inliers = err < inlier_px
        if int(inliers.sum()) < min_inliers:
            continue
        score = float(np.sum(lens[inliers] * (1.0 - (err[inliers] / inlier_px) ** 2)))
        if score > best_score:
            best_score = score
            best_vp = vp
            best_mask = inliers

    if best_vp is None or best_mask is None:
        return None

    in_segs = segs[best_mask]
    in_mids = mids[best_mask]
    in_lens = lens[best_mask]
    w_sqrt = np.sqrt(in_lens / max(float(np.median(in_lens)), 1.0))

    def residual(xy: np.ndarray) -> np.ndarray:
        return _angular_residuals(xy, in_segs, in_mids, in_lens) * w_sqrt

    try:
        sol = least_squares(residual, best_vp, loss='soft_l1', f_scale=1.0, max_nfev=120)
        refined = sol.x
    except Exception:
        refined = best_vp

    final_err = _angular_residuals(refined, segs, mids, lens)
    final_mask = final_err < (inlier_px * 1.15)
    if int(final_mask.sum()) < min_inliers:
        return None
    return {
        'vp_xy': [float(refined[0]), float(refined[1])],
        'inlier_indices': np.where(final_mask)[0].tolist(),
        'inlier_count': int(final_mask.sum()),
        'total_inlier_length_px': float(lens[final_mask].sum()),
        'median_err_px': float(np.median(final_err[final_mask])),
    }


def probe_vanishing_points(
    image_path: Path,
    moge_fov_deg: float | None = None,
    out_dir: Path | None = None,
    intrinsics_label: str = "MoGe",
) -> dict[str, Any]:
    """Detect architectural straight segments and solve orthogonal vanishing points & candidate FOV."""
    image_path = Path(image_path)
    im = Image.open(image_path).convert('RGB')
    w, h = im.size
    pp = np.array([w * 0.5, h * 0.5], dtype=np.float64)
    diag = math.hypot(w, h)
    gray = np.asarray(im.convert('L'), dtype=np.uint8)
    segs = _extract_line_segments(gray)

    if len(segs) < 8:
        out = {
            'status': 'unavailable',
            'reason': 'too_few_line_segments',
            'image_size_wh': [w, h],
            'segment_count': int(len(segs)),
            'moge_fov_deg': moge_fov_deg,
            'fov_x_deg': None,
            'overlay_path': None,
        }
        return out

    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    lens = np.hypot(dx, dy)
    min_seg_len = max(30.0, 0.036 * min(w, h))

    # Vertical vs non-vertical architectural segments
    vert_sel = (lens >= min_seg_len) & (np.abs(dx) < np.abs(dy) * 0.28)
    horiz_sel = (lens >= min_seg_len) & (np.abs(dx) >= np.abs(dy) * 0.30) & (np.abs(dy) >= np.abs(dx) * 0.05)

    rng = np.random.default_rng(20261209)
    vert_segs = segs[vert_sel]
    horiz_segs = segs[horiz_sel]

    vp_v = _ransac_vp(vert_segs, rng=rng, inlier_px=2.0, max_dist_mult=80.0, img_diag=diag, min_inliers=4)
    # Enforce horizontal x-span & inlier support on vertical VP to avoid ill-conditioned local-clutter VPs
    vp_v_valid = False
    if vp_v is not None and vp_v['inlier_count'] >= 8:
        v_in = vert_segs[vp_v['inlier_indices']]
        v_xs = 0.5 * (v_in[:, 0] + v_in[:, 2])
        x_span_frac = float(v_xs.max() - v_xs.min()) / max(float(w), 1.0)
        if x_span_frac >= 0.35:
            vp_v_valid = True
        vp_v['x_span_frac'] = round(x_span_frac, 3)
        vp_v['well_conditioned'] = vp_v_valid

    # When a confident, well-conditioned finite vertical VP exists, constrain horizontal VPs to the projective horizon band
    orth_band = None
    if vp_v_valid:
        fov_lo = max(25.0, (moge_fov_deg - 24.0) if moge_fov_deg is not None else 25.0)
        fov_hi = min(115.0, (moge_fov_deg + 16.0) if moge_fov_deg is not None else 115.0)
        f_min = camera_focal_px(w, fov_hi)
        f_max = camera_focal_px(w, fov_lo)
        orth_band = (pp, np.array(vp_v['vp_xy'], dtype=np.float64), f_min * f_min, f_max * f_max)

    vp_h1 = _ransac_vp(
        horiz_segs, rng=rng, inlier_px=2.6, max_dist_mult=25.0, img_diag=diag, min_inliers=4, orth_vp_constraint=orth_band
    )
    vp_h2 = None
    if vp_h1 is not None and len(horiz_segs) > len(vp_h1['inlier_indices']) + 4:
        used = set(vp_h1['inlier_indices'])
        rem_idx = [i for i in range(len(horiz_segs)) if i not in used]
        rem_segs = horiz_segs[rem_idx]
        cand = _ransac_vp(
            rem_segs, rng=rng, inlier_px=2.8, max_dist_mult=35.0, img_diag=diag, min_inliers=4, orth_vp_constraint=orth_band
        )
        if cand is not None:
            # Ensure second horizontal VP is genuinely distinct from first
            sep = float(np.linalg.norm(np.array(cand['vp_xy']) - np.array(vp_h1['vp_xy'])))
            if sep > 0.25 * w:
                cand['inlier_indices'] = [rem_idx[k] for k in cand['inlier_indices']]
                vp_h2 = cand

    # Candidate focal lengths from orthogonal VP pairs: f^2 = -dot(u - pp, v - pp)
    # Expose ALL physically valid candidates (25..115 deg) with per-VP pixel residuals so VLM can choose visually.
    candidates: list[dict[str, Any]] = []
    vp_v_use = vp_v if vp_v_valid else None
    for name, a, b in (('h1_v', vp_h1, vp_v_use), ('h2_v', vp_h2, vp_v_use), ('h1_h2', vp_h1, vp_h2)):
        if a is None or b is None:
            continue
        u = np.array(a['vp_xy'], dtype=np.float64) - pp
        v = np.array(b['vp_xy'], dtype=np.float64) - pp
        f2 = float(-np.dot(u, v))
        if f2 <= 0.0:
            continue
        f = math.sqrt(f2)
        fov = math.degrees(2.0 * math.atan((w * 0.5) / f))
        if not (25.0 <= fov <= 115.0):
            continue
        # Near-level cameras (|pitch| < 5.5 deg) place the vertical VP near infinity, making h_v focal estimates noisy.
        cand_pitch = None
        cand_roll = None
        cand_up = None
        if vp_v_use is not None:
            up_check = unit(np.array([(vp_v_use['vp_xy'][0] - pp[0]) / f, (vp_v_use['vp_xy'][1] - pp[1]) / f, 1.0], dtype=np.float64))
            if up_check[1] > 0.0:
                up_check = -up_check
            cand_pitch = round(math.degrees(math.asin(float(np.clip(up_check[2], -1.0, 1.0)))), 3)
            cand_roll = round(math.degrees(-math.atan2(float(up_check[0]), float(-up_check[1]))), 3)
            cand_up = up_check.tolist()
            if name in ('h1_v', 'h2_v') and abs(cand_pitch) < 5.5:
                continue
        support = min(a['inlier_count'], b['inlier_count'])
        total_len = min(a['total_inlier_length_px'], b['total_inlier_length_px'])
        err_a = round(float(a.get('median_err_px', 1.0)), 3)
        err_b = round(float(b.get('median_err_px', 1.0)), 3)
        max_err = max(err_a, err_b)
        q_score = round(float(total_len) / max(max_err, 0.15), 1)
        candidates.append({
            'pair': name,
            'focal_px': round(f, 3),
            'fov_x_deg': round(fov, 3),
            'min_inliers': int(support),
            'min_length_px': round(total_len, 1),
            'err_a_px': err_a,
            'err_b_px': err_b,
            'max_err_px': round(max_err, 3),
            'quality_score': q_score,
            'vp_pitch_deg': cand_pitch,
            'vp_roll_deg': cand_roll,
            'vp_up_camera': cand_up,
        })

    # Rank by line support and fitting residual.
    chosen = None
    if candidates:
        candidates.sort(key=lambda c: (c['quality_score'], c['min_length_px'], c['min_inliers']), reverse=True)
        chosen = candidates[0]

    # Derive camera pitch/roll from vertical VP + chosen focal length (when vp_v exists)
    vp_pitch_deg = chosen.get('vp_pitch_deg') if chosen is not None else None
    vp_roll_deg = chosen.get('vp_roll_deg') if chosen is not None else None
    vp_up_cam = chosen.get('vp_up_camera') if chosen is not None else None

    overlay_path = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        vis = im.copy()
        dr = ImageDraw.Draw(vis)
        if vp_v is not None:
            for idx in vp_v['inlier_indices']:
                x1, y1, x2, y2 = vert_segs[idx]
                dr.line([(x1, y1), (x2, y2)], fill=(0, 220, 255), width=3)
        if vp_h1 is not None:
            for idx in vp_h1['inlier_indices']:
                x1, y1, x2, y2 = horiz_segs[idx]
                dr.line([(x1, y1), (x2, y2)], fill=(255, 145, 0), width=3)
        if vp_h2 is not None:
            for idx in vp_h2['inlier_indices']:
                x1, y1, x2, y2 = horiz_segs[idx]
                dr.line([(x1, y1), (x2, y2)], fill=(80, 240, 80), width=3)
        c_summary = ' '.join(f"{c['pair']}:{c['fov_x_deg']:.1f}({c['max_err_px']:.2f}px)" for c in candidates[:3])
        moge_txt = f"{intrinsics_label}:{moge_fov_deg:.1f}" if moge_fov_deg is not None else ""
        banner = f"Cyan=v Orange=h1 Green=h2 | {moge_txt} | {c_summary or 'VP=unavailable'}"
        dr.rectangle([0, 0, w, 34], fill=(15, 18, 24))
        dr.text((10, 9), banner, fill=(255, 255, 255))
        overlay_path = str(out_dir / 'vp_lines.jpg')
        vis.save(overlay_path, quality=92)

    return {
        'status': 'ok' if chosen is not None else 'unavailable',
        'image_size_wh': [w, h],
        'segment_count': int(len(segs)),
        'moge_fov_deg': round(float(moge_fov_deg), 3) if moge_fov_deg is not None else None,
        'fov_x_deg': chosen['fov_x_deg'] if chosen else None,
        'focal_px': chosen['focal_px'] if chosen else None,
        'selected_pair': chosen['pair'] if chosen else None,
        'candidates': candidates,
        'vp_vertical': vp_v,
        'vp_horiz_1': vp_h1,
        'vp_horiz_2': vp_h2,
        'vp_pitch_deg': vp_pitch_deg,
        'vp_roll_deg': vp_roll_deg,
        'vp_up_camera': vp_up_cam,
        'overlay_path': overlay_path,
    }


def _fit_plane_robust(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Iterative reweighted PCA plane fit returning (normal, centroid, residual_p50)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 30:
        return None
    if len(p) > 6000:
        p = p[:: max(1, len(p) // 6000)]
    orig = p
    for _ in range(4):
        c = np.median(p, axis=0)
        _, _, vt = np.linalg.svd(p - c, full_matrices=False)
        n = vt[-1]
        err = np.abs((p - c) @ n)
        thr = float(np.percentile(err, 82))
        nxt = p[err <= max(thr, 1e-5)]
        if len(nxt) < 20:
            break
        p = nxt
    c = np.median(p, axis=0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    n = unit(vt[-1])
    res_p50 = float(np.median(np.abs((orig - c) @ n)))
    return n, c, res_p50


def _load_resized_mask(mask_path: str | Path, shape_hw: tuple[int, int], erode_px: int = 0) -> np.ndarray:
    h, w = shape_hw
    m = np.asarray(Image.open(mask_path).convert('L').resize((w, h), Image.Resampling.NEAREST)) > 127
    if erode_px > 0 and m.any():
        eroded = ndimage.binary_erosion(m, iterations=erode_px)
        if int(eroded.sum()) >= 40:
            m = eroded
    return m


def _mask_from_norm_bbox(bbox: list[float], shape_hw: tuple[int, int], inset: float = 0.08) -> np.ndarray:
    h, w = shape_hw
    x0, y0, x1, y1 = [float(v) for v in bbox]
    dx = (x1 - x0) * inset
    dy = (y1 - y0) * inset
    ix0 = max(0, min(w - 1, int(round((x0 + dx) * w))))
    ix1 = max(ix0 + 1, min(w, int(round((x1 - dx) * w))))
    iy0 = max(0, min(h - 1, int(round((y0 + dy) * h))))
    iy1 = max(iy0 + 1, min(h, int(round((y1 - dy) * h))))
    m = np.zeros((h, w), dtype=bool)
    m[iy0:iy1, ix0:ix1] = True
    return m


def make_quadrant_details(image_path: Path, out_path: Path) -> Path:
    """Create a 2x2 overlapping high-resolution detail collage (ported from I01-SV / O01-SV)."""
    im = Image.open(image_path).convert('RGB')
    w, h = im.size
    canvas = Image.new('RGB', (1280, 1280), (20, 20, 20))
    boxes = [
        (0.00, 0.00, 0.58, 0.58, 'Q1 Top-Left'),
        (0.42, 0.00, 1.00, 0.58, 'Q2 Top-Right'),
        (0.00, 0.42, 0.58, 1.00, 'Q3 Bottom-Left'),
        (0.42, 0.42, 1.00, 1.00, 'Q4 Bottom-Right'),
    ]
    dr = ImageDraw.Draw(canvas)
    for idx, (x0, y0, x1, y1, label) in enumerate(boxes):
        crop = im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
        crop.thumbnail((640, 640), Image.Resampling.LANCZOS)
        ox = (idx % 2) * 640
        oy = (idx // 2) * 640
        canvas.paste(crop, (ox, oy))
        dr.rectangle([ox, oy, ox + 135, oy + 24], fill=(10, 10, 10))
        dr.text((ox + 6, oy + 5), label, fill=(255, 230, 80))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=93)
    return out_path


def fit_camera_and_background(
    image_path: Path,
    geometry_npz: Path,
    bg_masks: dict[str, str],
    api1_spec: dict[str, Any],
    vp_probe: dict[str, Any],
    out_dir: Path,
    *,
    scale_reference: dict[str, Any] | None = None,
    fov_choice_override: str | None = None,
) -> dict[str, Any]:
    """Build Camera-0 Z-up calibrated camera, RANSAC background primitives, and planar-calibrated depth."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(image_path).convert('RGB')
    img_w, img_h = im.size

    with np.load(geometry_npz) as g:
        raw_depth = np.asarray(g['depth'], dtype=np.float64)
        valid_mask = np.asarray(g['valid_mask'], dtype=bool)
        K_raw = np.asarray(g['K'], dtype=np.float64)
    dh, dw = raw_depth.shape
    moge_fov_x = float(math.degrees(2.0 * math.atan((dw * 0.5) / max(float(K_raw[0, 0]), 1e-6))))

    # 1. Select focal length from explicit VLM fov_choice (Stage 1 or Stage 3 override), or fallback to top geometric candidate
    cand_by_pair = {str(c.get('pair')): c for c in (vp_probe.get('candidates') or []) if isinstance(c, dict) and c.get('pair')}
    raw_choice = (fov_choice_override or api1_spec.get('fov_choice') or '').strip().lower()
    if raw_choice.startswith('vp_'):
        raw_choice = raw_choice[3:]
    selected_cand = None
    if raw_choice == 'moge2':
        use_vp = False
        fov_x_deg = moge_fov_x
        fov_source = 'moge2_vlm_selected'
    elif raw_choice in cand_by_pair:
        selected_cand = cand_by_pair[raw_choice]
        use_vp = True
        fov_x_deg = float(selected_cand['fov_x_deg'])
        fov_source = f'vp_{raw_choice}'
    else:
        use_vp = bool(api1_spec.get('vp_trust', True)) and vp_probe.get('status') == 'ok' and vp_probe.get('fov_x_deg') is not None
        if use_vp:
            sel_pair = vp_probe.get('selected_pair')
            selected_cand = cand_by_pair.get(str(sel_pair))
            fov_x_deg = float(vp_probe['fov_x_deg'])
            fov_source = f'vp_{sel_pair}'
        else:
            fov_x_deg = moge_fov_x
            fov_source = 'moge2_fallback'
    f_depth = camera_focal_px(dw, fov_x_deg)

    # Re-unproject MoGe2 depth along the calibrated pinhole rays
    yy, xx = np.mgrid[:dh, :dw]
    rays_c = np.stack([(xx + 0.5 - dw * 0.5) / f_depth, (yy + 0.5 - dh * 0.5) / f_depth, np.ones_like(xx, dtype=np.float64)], axis=-1)
    pts_c = rays_c * raw_depth[..., None]
    valid = valid_mask & np.isfinite(raw_depth) & (raw_depth > 0.05) & (raw_depth < 300.0)

    # 2. Estimate camera-frame gravity up (+Z in world, pointing toward -Y_c in OpenCV camera)
    surfaces = api1_spec.get('surfaces', [])
    floor_normals = []
    floor_points_c = []
    for surf in surfaces:
        if surf['role'] not in ('floor', 'ground'):
            continue
        sid = surf['id']
        m = _load_resized_mask(bg_masks[sid], (dh, dw), erode_px=3) if sid in bg_masks else (
            _mask_from_norm_bbox(surf['bbox_xyxy'], (dh, dw)) if surf.get('bbox_xyxy') else None
        )
        if m is None:
            continue
        sel = m & valid
        if int(sel.sum()) < 40:
            continue
        fit = _fit_plane_robust(pts_c[sel])
        if fit is None:
            continue
        n, c, _ = fit
        if n[1] > 0.0:
            n = -n  # gravity up points toward -Y_c
        floor_normals.append((int(sel.sum()), n))
        floor_points_c.append(pts_c[sel])

    floor_up_c = max(floor_normals, key=lambda t: t[0])[1] if floor_normals else None
    cand_up_raw = (selected_cand or {}).get('vp_up_camera') if use_vp else None
    vp_up_raw = cand_up_raw or (vp_probe.get('vp_up_camera') if use_vp else None)
    vp_up_c = np.array(vp_up_raw, dtype=np.float64) if vp_up_raw else None

    if vp_up_c is not None and floor_up_c is not None:
        # Blend VP vertical with floor normal when consistent (< 15 deg), strongly favoring VP precision
        ang_diff = math.degrees(math.acos(float(np.clip(np.dot(vp_up_c, floor_up_c), -1.0, 1.0))))
        up_c = unit(0.85 * vp_up_c + 0.15 * floor_up_c) if ang_diff < 15.0 else vp_up_c
    elif vp_up_c is not None:
        up_c = vp_up_c
    elif floor_up_c is not None:
        up_c = floor_up_c
    else:
        up_c = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    pitch_deg = float(math.degrees(math.asin(float(np.clip(up_c[2], -0.98, 0.98)))))
    roll_deg = float(math.degrees(-math.atan2(float(up_c[0]), float(max(-up_c[1], 1e-6)))))
    roll_deg = float(np.clip(roll_deg, -25.0, 25.0))
    R_c2w = camera_rotation_c2w(0.0, pitch_deg, roll_deg)

    # Unscaled world points (camera at origin)
    pts_w0 = pts_c @ R_c2w.T

    # Floor elevation in unscaled frame
    if floor_points_c:
        fp_all = np.concatenate(floor_points_c, axis=0) @ R_c2w.T
        floor_z_raw = float(np.median(fp_all[:, 2]))
    else:
        # Fallback: 5th percentile Z in lower third of image
        lower = pts_w0[int(dh * 0.65) :, :, :][valid[int(dh * 0.65) :, :]]
        floor_z_raw = float(np.percentile(lower[:, 2], 10)) if len(lower) > 50 else -1.5
    cam_h_raw = max(0.35, -floor_z_raw)

    # 3. Metric scale calibration from scale_reference (Mode B) or 1..3 VLM scale_anchors (robust median)
    scale = 1.0
    scale_source = 'moge2_metric_default'
    scale_diagnostics: list[dict[str, Any]] = []
    if scale_reference:
        anchor_list = [scale_reference]
    elif isinstance(api1_spec.get('scale_anchors'), list) and api1_spec['scale_anchors']:
        anchor_list = [a for a in api1_spec['scale_anchors'] if isinstance(a, dict)]
    elif isinstance(api1_spec.get('scale_anchor'), dict):
        anchor_list = [api1_spec['scale_anchor']]
    else:
        anchor_list = []

    computed_scales: list[float] = []
    used_labels: list[str] = []
    for anchor in anchor_list:
        if not (anchor.get('bbox_xyxy') and anchor.get('length_m')):
            continue
        target_len = float(anchor['length_m'])
        axis = str(anchor.get('axis', 'width')).lower()
        bx = list(anchor['bbox_xyxy'])
        if max(bx) > 1.5:
            bx = [bx[0] / img_w, bx[1] / img_h, bx[2] / img_w, bx[3] / img_h]
        amask = _mask_from_norm_bbox(bx, (dh, dw), inset=0.12) & valid
        if int(amask.sum()) < 30 or target_len <= 0.05:
            continue
        d_med = float(np.median(raw_depth[amask]))
        pw = (bx[2] - bx[0]) * dw
        ph = (bx[3] - bx[1]) * dh
        if axis == 'height':
            apts = pts_w0[amask]
            z_top = float(np.percentile(apts[:, 2], 95))
            z_bot = floor_z_raw if bx[3] >= 0.94 else float(np.percentile(apts[:, 2], 5))
            raw_extent = max(z_top - z_bot, ph * d_med / f_depth * 0.4)
        elif axis == 'depth':
            apts = pts_w0[amask]
            raw_extent = float(np.percentile(apts[:, 1], 92) - np.percentile(apts[:, 1], 8))
            raw_extent = max(raw_extent, pw * d_med / f_depth * 0.6)
        else:
            raw_extent = pw * d_med / f_depth
        if raw_extent <= 1e-3:
            continue
        raw_s = target_len / raw_extent
        if scale_reference:
            lo_s, hi_s = 0.2, 5.0
        elif axis == 'depth':
            lo_s, hi_s = 0.65, 1.50
        else:
            lo_s, hi_s = 0.50, 2.00
        clipped_s = float(np.clip(raw_s, lo_s, hi_s))
        lbl = str(anchor.get('label', 'ruler'))
        computed_scales.append(clipped_s)
        used_labels.append(f'{lbl}:{axis}')
        scale_diagnostics.append({
            'label': lbl,
            'axis': axis,
            'target_m': round(target_len, 3),
            'raw_extent_m': round(float(raw_extent), 3),
            'scale': round(clipped_s, 4),
        })

    if computed_scales:
        scale = float(np.median(computed_scales))
        scale_source = (
            f'anchor:{used_labels[0]}'
            if len(used_labels) == 1
            else f'anchors_median({len(used_labels)}):' + '+'.join(used_labels[:3])
        )

    cam_h = round(cam_h_raw * scale, 5)
    look_dist = 15.0 if 'outdoor' in str(api1_spec.get('topology', '')) else 3.5
    fwd_w = R_c2w[:, 2]
    look_at = (np.array([0.0, 0.0, cam_h]) + fwd_w * look_dist).tolist()
    camera = {
        'view_id': 'reference',
        'status': 'ok',
        'position_m': [0.0, 0.0, cam_h],
        'yaw_deg': 0.0,
        'pitch_deg': round(pitch_deg, 4),
        'roll_deg': round(roll_deg, 4),
        'fov_x_deg': round(fov_x_deg, 4),
        'image_size_wh': [img_w, img_h],
        'look_at_m': [round(float(v), 4) for v in look_at],
        'fov_source': fov_source,
        'scale_source': scale_source,
        'scale_factor': round(scale, 5),
    }

    # Metric world points in Camera-0 Z-up
    C_w = np.array(camera['position_m'], dtype=np.float64)
    pts_w = pts_w0 * scale + C_w

    # 4. Dominant room / street yaw angle from selected horizontal VP (or fallback to dominant wall plane below)
    main_yaw_deg = 0.0
    main_yaw_source = 'camera_default'
    vp_h_use = (
        vp_probe.get('vp_horiz_2')
        if (fov_source == 'vp_h2_v' and vp_probe.get('vp_horiz_2') is not None)
        else vp_probe.get('vp_horiz_1')
    )
    if use_vp and vp_h_use is not None:
        vx, vy = vp_h_use['vp_xy']
        f_img = camera_focal_px(img_w, fov_x_deg)
        dir_c = unit(np.array([(vx - img_w * 0.5) / f_img, (vy - img_h * 0.5) / f_img, 1.0], dtype=np.float64))
        dir_w = R_c2w @ dir_c
        horiz = unit(np.array([dir_w[0], dir_w[1], 0.0], dtype=np.float64))
        if np.linalg.norm(horiz) > 0.1:
            # Align main_yaw_deg to [-45, 45] so +Y_local roughly matches camera forward
            ang = math.degrees(math.atan2(-horiz[0], horiz[1]))
            while ang > 45.0:
                ang -= 90.0
            while ang < -45.0:
                ang += 90.0
            main_yaw_deg = round(ang, 4)
            main_yaw_source = 'vp_horiz'

    # 5. Fit background primitives & collect planar anchors for depth calibration
    # Fit wall/facade planes first so VP-fallback scenes can recover main_yaw_deg from real geometry
    # before projecting floor/ceiling/structure bounding polygons.
    primitives: list[dict[str, Any]] = []
    wall_planes_meta: list[dict[str, Any]] = []
    anchor_planes: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    topology = str(api1_spec.get('topology', 'enclosed_indoor'))
    is_outdoor = 'outdoor' in topology

    surface_order = [s for s in surfaces if s.get('role') in ('wall', 'facade')] + [
        s for s in surfaces if s.get('role') not in ('wall', 'facade')
    ]
    wall_phase_done = False

    for surf in surface_order:
        sid = surf['id']
        role = surf['role']
        z_hint = surf.get('z_hint_m')
        if not wall_phase_done and role not in ('wall', 'facade'):
            wall_phase_done = True
            if main_yaw_source == 'camera_default' and wall_planes_meta:
                reliable = [w for w in wall_planes_meta if float(w.get('residual_p50_m', 1.0)) < 0.08]
                if reliable:
                    dom = max(reliable, key=lambda w: int(w.get('point_count', 0)))
                    ang = float(dom['yaw_deg'])
                    while ang > 45.0:
                        ang -= 90.0
                    while ang < -45.0:
                        ang += 90.0
                    main_yaw_deg = round(ang, 4)
                    main_yaw_source = 'wall_plane_fallback'
        m = _load_resized_mask(bg_masks[sid], (dh, dw), erode_px=2) if sid in bg_masks else (
            _mask_from_norm_bbox(surf['bbox_xyxy'], (dh, dw), inset=0.06) if surf.get('bbox_xyxy') else None
        )
        if m is None:
            continue
        sel = m & valid
        if int(sel.sum()) < 40:
            continue
        p = pts_w[sel]

        if role in ('floor', 'ground'):
            z_val = float(z_hint) if z_hint is not None else 0.0
            a = math.radians(main_yaw_deg)
            U = np.array([math.cos(a), math.sin(a)], dtype=np.float64)
            V = np.array([-math.sin(a), math.cos(a)], dtype=np.float64)
            B2 = np.stack([U, V], axis=0)
            uv_loc = p[:, :2] @ B2.T
            u0, u1 = np.percentile(uv_loc[:, 0], [2, 98])
            v0, v1 = np.percentile(uv_loc[:, 1], [2, 98])
            v0 = max(v0, 0.3)
            corners_loc = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], dtype=np.float64)
            corners_xy = corners_loc @ B2
            poly = [[round(float(x), 4), round(float(y), 4), round(z_val, 4)] for x, y in corners_xy]
            primitives.append({'primitive_id': sid, 'role': 'ground', 'shape': 'sloped_plane', 'polygon_xyz': poly})
            anchor_planes.append((sid, m, np.array([0.0, 0.0, 1.0]), z_val))

        elif role in ('wall', 'facade'):
            fit = _fit_plane_robust(p)
            if fit is None:
                continue
            n_w, c_w, res = fit
            # Force vertical wall normal (horizontal unit vector facing camera)
            nh = unit(np.array([n_w[0], n_w[1], 0.0], dtype=np.float64))
            if np.linalg.norm(nh) < 0.2:
                continue
            if float(nh @ (C_w - c_w)) < 0.0:
                nh = -nh  # normal points toward camera (interior side)
            # Snap wall azimuth to main_yaw_deg / main_yaw_deg +- 90 only when VP main_yaw is active
            raw_yaw = wrap_deg(math.degrees(math.atan2(-nh[0], nh[1])))
            best_snap = raw_yaw
            if main_yaw_source == 'vp_horiz':
                for cand_yaw in (main_yaw_deg, wrap_deg(main_yaw_deg + 90.0), wrap_deg(main_yaw_deg - 90.0), wrap_deg(main_yaw_deg + 180.0)):
                    diff = abs(wrap_deg(raw_yaw - cand_yaw))
                    if diff < 12.0:
                        best_snap = cand_yaw
                        break
            snapped_rad = math.radians(best_snap)
            nh_snap = np.array([-math.sin(snapped_rad), math.cos(snapped_rad), 0.0], dtype=np.float64)
            # Wall tangent vector (along width)
            tw = np.array([math.cos(snapped_rad), math.sin(snapped_rad), 0.0], dtype=np.float64)
            plane_d = float(np.median(p @ nh_snap))
            u_coords = p @ tw
            u_lo, u_hi = np.percentile(u_coords, [2, 98])
            # Indoor walls always reach the floor (z=0) even when lower portion is occluded by furniture.
            if not is_outdoor:
                z_lo = float(z_hint) if z_hint is not None else 0.0
            else:
                z_lo = float(z_hint) if z_hint is not None else max(0.0, float(np.percentile(p[:, 2], 3)))
            z_hi = max(z_lo + 0.5, float(np.percentile(p[:, 2], 98)))
            width_m = max(0.4, float(u_hi - u_lo))
            height_m = max(0.5, float(z_hi - z_lo))
            bc = tw * (0.5 * (u_lo + u_hi)) + nh_snap * plane_d + np.array([0.0, 0.0, z_lo])
            primitives.append({
                'primitive_id': sid,
                'role': 'wall',
                'shape': 'quad_patch',
                'bottom_center_m': [round(float(v), 4) for v in bc],
                'width_m': round(width_m, 4),
                'height_m': round(height_m, 4),
                'thickness_m': 0.15,
                'yaw_deg': round(best_snap, 4),
            })
            wall_planes_meta.append({
                'primitive_id': sid,
                'normal_inward': nh_snap.tolist(),
                'tangent': tw.tolist(),
                'plane_d': plane_d,
                'u_range': [float(u_lo), float(u_hi)],
                'z_range': [float(z_lo), float(z_hi)],
                'yaw_deg': best_snap,
                'residual_p50_m': round(res, 4),
                'point_count': int(len(p)),
            })
            anchor_planes.append((sid, m, nh_snap, plane_d))

        elif role == 'ceiling':
            z_ceil = float(z_hint) if z_hint is not None else float(np.percentile(p[:, 2], 50))
            a = math.radians(main_yaw_deg)
            U = np.array([math.cos(a), math.sin(a)], dtype=np.float64)
            V = np.array([-math.sin(a), math.cos(a)], dtype=np.float64)
            B2 = np.stack([U, V], axis=0)
            uv_loc = p[:, :2] @ B2.T
            u0, u1 = np.percentile(uv_loc[:, 0], [2, 98])
            v0, v1 = np.percentile(uv_loc[:, 1], [2, 98])
            corners_xy = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]]) @ B2
            poly = [[round(float(x), 4), round(float(y), 4), round(z_ceil, 4)] for x, y in corners_xy]
            primitives.append({'primitive_id': sid, 'role': 'ceiling', 'shape': 'sloped_plane', 'polygon_xyz': poly})
            anchor_planes.append((sid, m, np.array([0.0, 0.0, -1.0]), -z_ceil))

        elif role in ('structure', 'building_volume'):
            a = math.radians(main_yaw_deg)
            U = np.array([math.cos(a), math.sin(a), 0.0], dtype=np.float64)
            V = np.array([-math.sin(a), math.cos(a), 0.0], dtype=np.float64)
            B3 = np.stack([U, V, np.array([0.0, 0.0, 1.0])], axis=0)
            qloc = p @ B3.T
            lo, hi = np.percentile(qloc, [4, 96], axis=0)
            sz = np.maximum(hi - lo, np.array([0.15, 0.15, 0.04]))
            # For support structures (worktops/counters/shelves), positive z_hint_m specifies the TOP
            # support surface elevation, never z_bot (which would stack sz[2] above z_hint_m!).
            if z_hint is not None and float(z_hint) > 0.05 and role == 'structure':
                z_top = float(z_hint)
                z_bot = max(0.0, z_top - float(sz[2]))
                sz[2] = max(0.04, z_top - z_bot)
            else:
                z_bot = float(z_hint) if z_hint is not None else max(0.0, float(lo[2]))
            bc_loc = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), z_bot])
            bc_w = bc_loc @ B3
            primitives.append({
                'primitive_id': sid,
                'role': 'building_volume' if role == 'building_volume' else 'structure',
                'shape': 'extruded_box',
                'bottom_center_m': [round(float(v), 4) for v in bc_w],
                'size_m': [round(float(v), 4) for v in sz],
                'yaw_deg': round(main_yaw_deg, 4),
            })

    # Also handle wall-only scenes (if all surfaces were walls/facades, still recover main_yaw_deg)
    if not wall_phase_done and main_yaw_source == 'camera_default' and wall_planes_meta:
        reliable = [w for w in wall_planes_meta if float(w.get('residual_p50_m', 1.0)) < 0.08]
        if reliable:
            dom = max(reliable, key=lambda w: int(w.get('point_count', 0)))
            ang = float(dom['yaw_deg'])
            while ang > 45.0:
                ang -= 90.0
            while ang < -45.0:
                ang += 90.0
            main_yaw_deg = round(ang, 4)
            main_yaw_source = 'wall_plane_fallback'

    # Extend orthogonal indoor walls to their shared corner when masks were partially occluded by furniture
    if not is_outdoor and len(wall_planes_meta) >= 2:
        pr_by_id = {pr['primitive_id']: pr for pr in primitives}
        for i in range(len(wall_planes_meta)):
            for j in range(i + 1, len(wall_planes_meta)):
                wa, wb = wall_planes_meta[i], wall_planes_meta[j]
                na = np.asarray(wa['normal_inward'][:2], dtype=np.float64)
                nb = np.asarray(wb['normal_inward'][:2], dtype=np.float64)
                if abs(float(np.dot(na, nb))) > 0.35:
                    continue  # not orthogonal / corner pair
                A = np.stack([na, nb], axis=0)
                try:
                    corner_xy = np.linalg.solve(A, np.array([wa['plane_d'], wb['plane_d']], dtype=np.float64))
                except np.linalg.LinAlgError:
                    continue
                if not np.all(np.isfinite(corner_xy)) or float(np.linalg.norm(corner_xy)) > 25.0:
                    continue
                for wm in (wa, wb):
                    tw = np.asarray(wm['tangent'][:2], dtype=np.float64)
                    uc = float(corner_xy @ tw)
                    u0, u1 = wm['u_range']
                    # Only extend if corner is within a reasonable occluded span (<= 3.5m beyond visible mask)
                    if u0 - 3.5 <= uc < u0:
                        u0 = uc
                    elif u1 < uc <= u1 + 3.5:
                        u1 = uc
                    else:
                        continue
                    wm['u_range'] = [float(u0), float(u1)]
                    pr = pr_by_id.get(wm['primitive_id'])
                    if pr is not None and pr.get('shape') == 'quad_patch':
                        nh = np.asarray(wm['normal_inward'], dtype=np.float64)
                        tw3 = np.asarray(wm['tangent'], dtype=np.float64)
                        bc = tw3 * (0.5 * (u0 + u1)) + nh * float(wm['plane_d']) + np.array([0.0, 0.0, pr['bottom_center_m'][2]])
                        pr['bottom_center_m'] = [round(float(v), 4) for v in bc]
                        pr['width_m'] = round(max(0.4, float(u1 - u0)), 4)

    # 6. Planar affine + TPS residual calibration of MoGe2 depth (ported from I01-SV/solve_scene.py)
    metric_depth = raw_depth * scale
    affine_a, affine_b = float(scale), 0.0
    anchor_diag: dict[str, Any] = {}
    if anchor_planes:
        rays_w = rays_c @ R_c2w.T
        xs_raw, ts_tgt = [], []
        plane_samples: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        max_d = 160.0 if is_outdoor else 18.0
        for name, amask, n_w, d_off in anchor_planes:
            denom = rays_w @ n_w
            good = amask & valid & (np.abs(denom) > 0.06)
            if int(good.sum()) < 40:
                continue
            t_ana = (d_off - float(C_w @ n_w)) / np.where(np.abs(denom) > 0.06, denom, 1.0)
            good &= (t_ana > 0.25) & (t_ana < max_d)
            if int(good.sum()) < 40:
                continue
            gy, gx = np.where(good)
            stride = max(1, len(gx) // 1200)
            sy, sx = gy[::stride], gx[::stride]
            rv = raw_depth[sy, sx]
            tv = t_ana[sy, sx]
            xs_raw.append(rv)
            ts_tgt.append(tv)
            plane_samples.append((name, gy, gx, t_ana, good))

        if xs_raw:
            xa = np.concatenate(xs_raw)
            ta = np.concatenate(ts_tgt)
            try:
                fit = least_squares(
                    lambda ab: ab[0] * xa + ab[1] - ta,
                    [scale, 0.0],
                    loss='soft_l1',
                    f_scale=0.15 if is_outdoor else 0.04,
                    bounds=([0.15, -4.0], [5.0, 4.0]),
                    max_nfev=120,
                )
                affine_a, affine_b = float(fit.x[0]), float(fit.x[1])
                metric_depth = np.maximum(0.1, affine_a * raw_depth + affine_b)
            except Exception:
                pass

            centers, biases = [], []
            step_y = max(16, dh // 8)
            step_x = max(16, dw // 8)
            for name, gy, gx, t_ana, _ in plane_samples:
                err = metric_depth[gy, gx] - t_ana[gy, gx]
                anchor_diag[name] = {
                    'sample_count': int(len(gx)),
                    'median_error_m': round(float(np.median(err)), 4),
                    'mae_m': round(float(np.median(np.abs(err))), 4),
                }
                for y0 in range(0, dh, step_y):
                    for x0 in range(0, dw, step_x):
                        cell = (gy >= y0) & (gy < y0 + step_y) & (gx >= x0) & (gx < x0 + step_x)
                        if int(cell.sum()) >= 25:
                            cy_m, cx_m = float(np.median(gy[cell])), float(np.median(gx[cell]))
                            delta = float(np.median(t_ana[gy[cell], gx[cell]] - metric_depth[gy[cell], gx[cell]]))
                            centers.append([cx_m / dw, cy_m / dh])
                            biases.append(delta)

            if len(centers) >= 6:
                try:
                    rbf = RBFInterpolator(
                        np.asarray(centers, dtype=np.float64),
                        np.asarray(biases, dtype=np.float64),
                        kernel='thin_plate_spline',
                        smoothing=0.05,
                    )
                    gy_g, gx_g = np.mgrid[0:dh:8, 0:dw:8]
                    grid_uv = np.stack([gx_g.ravel() / dw, gy_g.ravel() / dh], axis=1)
                    co_small = rbf(grid_uv).reshape(gy_g.shape)
                    co = np.asarray(
                        Image.fromarray(co_small.astype(np.float32)).resize((dw, dh), Image.Resampling.BILINEAR),
                        dtype=np.float64,
                    )
                    cap = 3.0 if is_outdoor else 0.5
                    co = np.clip(co, -cap, cap)
                    metric_depth = np.maximum(0.1, metric_depth + co)
                except Exception:
                    pass

    cal_depth_path = out_dir / 'calibrated_depth.npy'
    np.save(cal_depth_path, metric_depth.astype(np.float32))

    # 7. Render wireframe background overlay + 2x2 high-res detail crops
    wire_path = out_dir / 'bg_wireframe_check.jpg'
    _render_bg_wireframe(im, camera, primitives, wire_path)
    details_path = make_quadrant_details(image_path, out_dir / 'details_2x2.jpg')

    result = {
        'protocol': 'single_chain_bg_camera_v1',
        'frame_convention': 'camera0_zup',
        'scene_topology': topology,
        'main_yaw_deg': main_yaw_deg,
        'main_yaw_source': main_yaw_source,
        'camera': camera,
        'primitives': primitives,
        'wall_planes': wall_planes_meta,
        'depth_calibration': {
            'moge_fov_deg': round(moge_fov_x, 3),
            'used_fov_deg': round(fov_x_deg, 3),
            'fov_source': fov_source,
            'scale_diagnostics': scale_diagnostics,
            'affine_a': round(affine_a, 5),
            'affine_b_m': round(affine_b, 5),
            'anchor_diagnostics': anchor_diag,
            'calibrated_depth_path': str(cal_depth_path),
        },
        'wireframe_path': str(wire_path),
        'details_2x2_path': str(details_path),
    }
    write(out_dir / 'bg_camera.json', result)
    return result


def _render_bg_wireframe(im: Image.Image, camera: dict[str, Any], primitives: list[dict[str, Any]], out_path: Path) -> None:
    vis = im.copy()
    dr = ImageDraw.Draw(vis)
    w, h = im.size
    palette = {'ground': (80, 235, 110), 'wall': (70, 195, 255), 'ceiling': (220, 160, 255), 'structure': (255, 185, 60), 'building_volume': (255, 120, 90)}

    def draw_seg(p0: np.ndarray, p1: np.ndarray, color: tuple[int, int, int], width: int = 2) -> None:
        uv, z = project_world_points(np.stack([p0, p1], axis=0), camera)
        if z[0] <= 0.15 or z[1] <= 0.15:
            return
        if max(abs(uv[0, 0]), abs(uv[0, 1]), abs(uv[1, 0]), abs(uv[1, 1])) > 10000:
            return
        dr.line([tuple(uv[0]), tuple(uv[1])], fill=color, width=width)

    for pr in primitives:
        color = palette.get(pr.get('role', 'structure'), (255, 220, 80))
        shape = pr.get('shape')
        label_pt = None
        if shape == 'sloped_plane':
            poly = np.asarray(pr['polygon_xyz'], dtype=np.float64)
            for i in range(len(poly)):
                draw_seg(poly[i], poly[(i + 1) % len(poly)], color, width=2)
            label_pt = poly.mean(axis=0)
        elif shape == 'quad_patch':
            bc = np.asarray(pr['bottom_center_m'], dtype=np.float64)
            a = math.radians(pr['yaw_deg'])
            t = np.array([math.cos(a), math.sin(a), 0.0]) * (pr['width_m'] * 0.5)
            z = np.array([0.0, 0.0, pr['height_m']])
            pts = [bc - t, bc + t, bc + t + z, bc - t + z]
            for i in range(4):
                draw_seg(pts[i], pts[(i + 1) % 4], color, width=2)
            label_pt = bc + z * 0.5
        elif shape == 'extruded_box':
            bc = np.asarray(pr['bottom_center_m'], dtype=np.float64)
            sx, sy, sz = pr['size_m']
            a = math.radians(pr['yaw_deg'])
            R = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
            sig = np.array([[i * sx * 0.5, j * sy * 0.5, k * sz] for k in (0, 1) for j in (-1, 1) for i in (-1, 1)])
            pts = bc + sig @ R.T
            for i, j in ((0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
                draw_seg(pts[i], pts[j], color, width=2)
            label_pt = bc + np.array([0.0, 0.0, sz * 0.5])
        if label_pt is not None:
            uv, z = project_world_points(label_pt[None, :], camera)
            if z[0] > 0.2 and 0 <= uv[0, 0] < w and 0 <= uv[0, 1] < h:
                x, y = int(uv[0, 0]), int(uv[0, 1])
                dr.rectangle([x - 2, y - 2, x + len(pr['primitive_id']) * 7 + 6, y + 15], fill=(12, 14, 18))
                dr.text((x + 2, y), pr['primitive_id'], fill=color)
    vis.save(out_path, quality=92)
