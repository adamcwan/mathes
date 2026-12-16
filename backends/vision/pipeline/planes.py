from __future__ import annotations
from typing import Any
import numpy as np


def fit_plane_ransac(
    points: np.ndarray,
    normals: np.ndarray | None = None,
    *,
    n_iters: int = 200,
    dist_thresh: float = 0.03,
    normal_cos_thresh: float = 0.85,
    rng: np.random.Generator | None = None,
) -> dict[str, Any] | None:
    """Fit dominant plane; return normal / point / inlier stats / confidence."""
    if points.shape[0] < 50:
        return None
    rng = rng or np.random.default_rng(0)
    n = points.shape[0]
    # Subsample for speed
    if n > 4000:
        idx = rng.choice(n, 4000, replace=False)
        pts = points[idx]
        nrm = normals[idx] if normals is not None else None
    else:
        pts = points
        nrm = normals

    best: dict[str, Any] | None = None
    best_count = 0
    for _ in range(n_iters):
        ijk = rng.choice(pts.shape[0], 3, replace=False)
        p0, p1, p2 = pts[ijk]
        v1, v2 = p1 - p0, p2 - p0
        normal = np.cross(v1, v2)
        nn = np.linalg.norm(normal)
        if nn < 1e-8:
            continue
        normal = normal / nn
        # Prefer normals consistent with MoGe if available
        if nrm is not None:
            sample_n = nrm[ijk]
            sample_n = sample_n / (np.linalg.norm(sample_n, axis=1, keepdims=True) + 1e-8)
            align = float(np.mean(np.abs(sample_n @ normal)))
            if align < 0.5:
                continue
        dist = np.abs((pts - p0) @ normal)
        inliers = dist < dist_thresh
        if nrm is not None:
            nnrm = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-8)
            cos = np.abs(nnrm @ normal)
            inliers = inliers & (cos >= normal_cos_thresh)
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            residual = float(np.median(dist[inliers])) if count else 1.0
            best = {
                "normal": normal.astype(np.float64),
                "point": p0.astype(np.float64),
                "inlier_count": count,
                "inlier_ratio": count / float(pts.shape[0]),
                "residual_m": residual,
            }

    if best is None:
        return None

    # Refine with SVD on inliers
    dist = np.abs((pts - best["point"]) @ best["normal"])
    inl = pts[dist < dist_thresh]
    if inl.shape[0] >= 30:
        c = inl.mean(axis=0)
        _, _, vh = np.linalg.svd(inl - c, full_matrices=False)
        normal = vh[-1]
        normal = normal / (np.linalg.norm(normal) + 1e-8)
        # Orient toward camera (origin): normal · center < 0 means pointing toward cam
        if float(normal @ c) > 0:
            normal = -normal
        best["normal"] = normal.astype(np.float64)
        best["point"] = c.astype(np.float64)
        dist2 = np.abs((inl - c) @ normal)
        best["residual_m"] = float(np.median(dist2))
        best["inlier_count"] = int(inl.shape[0])
        best["inlier_ratio"] = float(inl.shape[0] / pts.shape[0])

    ratio = float(best["inlier_ratio"])
    residual = float(best["residual_m"])
    conf = float(
        np.clip(0.35 + 0.55 * ratio - 2.0 * max(0.0, residual - 0.02), 0.05, 0.95)
    )
    best["confidence"] = conf
    best["reliable"] = bool(ratio >= 0.25 and residual <= 0.05 and conf >= 0.45)
    return best
