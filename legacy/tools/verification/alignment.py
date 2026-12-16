"""SE(2)/Sim(2) alignment between anchor-plane-relative perception and world XY."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from tools.verification.three_d_contracts import CoordinateAlignment


@dataclass
class Point2:
    x: float
    y: float
    weight: float = 1.0
    entity_id: str = ""


@dataclass
class AlignmentResult:
    mode: Literal["identity", "se2", "sim2", "relative_only", "unavailable"]
    yaw_delta_deg: float | None
    scale: float | None
    tx: float
    ty: float
    residual_m: float | None
    pairwise_distance_residual: float | None
    scale_policy: Literal["metric", "relative_only", "unknown"]
    notes: str = ""
    transformed: dict[str, tuple[float, float]] | None = None

    def to_coordinate_alignment(self) -> CoordinateAlignment:
        return CoordinateAlignment(
            mode=self.mode,
            yaw_delta_deg=self.yaw_delta_deg,
            scale=self.scale,
            residual_m=self.residual_m,
            pairwise_distance_residual=self.pairwise_distance_residual,
            scale_policy=self.scale_policy,
            notes=self.notes,
        )


def _centroid(pts: list[Point2]) -> tuple[float, float]:
    w = sum(max(0.0, p.weight) for p in pts) or 1.0
    cx = sum(p.x * max(0.0, p.weight) for p in pts) / w
    cy = sum(p.y * max(0.0, p.weight) for p in pts) / w
    return cx, cy


def pairwise_distance_residual(
    src: list[Point2],
    dst: list[Point2],
    *,
    scale: float = 1.0,
) -> float | None:
    """Rotation-invariant residual on pairwise distances (scale-normalized)."""
    if len(src) != len(dst) or len(src) < 2:
        return None
    errs: list[float] = []
    for i in range(len(src)):
        for j in range(i + 1, len(src)):
            ds = math.hypot(src[i].x - src[j].x, src[i].y - src[j].y) * scale
            dd = math.hypot(dst[i].x - dst[j].x, dst[i].y - dst[j].y)
            if dd < 1e-9 and ds < 1e-9:
                continue
            errs.append(abs(ds - dd))
    if not errs:
        return None
    return sum(errs) / len(errs)


def fit_se2_sim2(
    src: list[Point2],
    dst: list[Point2],
    *,
    allow_scale: bool,
    metric_scale: bool,
) -> AlignmentResult:
    """Fit yaw + translation (+ optional uniform scale) without reflection.

    src: perception XY (anchor-relative)
    dst: world XY (manifest centers)
    """
    if len(src) != len(dst) or len(src) < 1:
        return AlignmentResult(
            mode="unavailable",
            yaw_delta_deg=None,
            scale=None,
            tx=0.0,
            ty=0.0,
            residual_m=None,
            pairwise_distance_residual=None,
            scale_policy="unknown",
            notes="insufficient matched pairs",
        )
    if len(src) == 1:
        # Pure translation of single point; no yaw/scale observable.
        tx = dst[0].x - src[0].x
        ty = dst[0].y - src[0].y
        return AlignmentResult(
            mode="identity",
            yaw_delta_deg=0.0,
            scale=1.0 if metric_scale else None,
            tx=tx,
            ty=ty,
            residual_m=0.0,
            pairwise_distance_residual=None,
            scale_policy="metric" if metric_scale else "relative_only",
            notes="single matched pair; translation only",
            transformed={src[0].entity_id: (dst[0].x, dst[0].y)},
        )

    csx, csy = _centroid(src)
    cdx, cdy = _centroid(dst)
    sxx = syy = sxy = syx = 0.0
    src_norm = 0.0
    dst_norm = 0.0
    for a, b in zip(src, dst):
        w = max(0.0, a.weight) * max(0.0, b.weight)
        ax, ay = a.x - csx, a.y - csy
        bx, by = b.x - cdx, b.y - cdy
        sxx += w * ax * bx
        syy += w * ay * by
        sxy += w * ax * by
        syx += w * ay * bx
        src_norm += w * (ax * ax + ay * ay)
        dst_norm += w * (bx * bx + by * by)

    # Kabsch 2D without reflection: R = [[c,-s],[s,c]]
    yaw = math.atan2(sxy - syx, sxx + syy)
    c, s = math.cos(yaw), math.sin(yaw)
    scale = 1.0
    mode: Literal["se2", "sim2", "relative_only"] = "se2"
    scale_policy: Literal["metric", "relative_only", "unknown"] = (
        "metric" if metric_scale else "unknown"
    )
    if allow_scale and src_norm > 1e-12:
        # scale = trace(R^T * cov) / ||src||^2
        num = c * (sxx + syy) + s * (sxy - syx)
        scale = num / src_norm
        if not metric_scale:
            mode = "relative_only"
            scale_policy = "relative_only"
        else:
            mode = "sim2"
            scale_policy = "metric"
    elif not metric_scale:
        mode = "relative_only"
        scale_policy = "relative_only"

    # translation after rotation/scale of src centroid → dst centroid
    rx = scale * (c * csx - s * csy)
    ry = scale * (s * csx + c * csy)
    tx = cdx - rx
    ty = cdy - ry

    residuals: list[float] = []
    transformed: dict[str, tuple[float, float]] = {}
    for a in src:
        px = scale * (c * a.x - s * a.y) + tx
        py = scale * (s * a.x + c * a.y) + ty
        transformed[a.entity_id or f"{a.x:.4f}_{a.y:.4f}"] = (px, py)
    for a, b in zip(src, dst):
        px, py = transformed[a.entity_id or f"{a.x:.4f}_{a.y:.4f}"]
        residuals.append(math.hypot(px - b.x, py - b.y))
    residual = sum(residuals) / len(residuals) if residuals else None
    pwd = pairwise_distance_residual(src, dst, scale=scale)

    notes = f"pairs={len(src)}; allow_scale={allow_scale}; metric={metric_scale}"
    if mode == "relative_only":
        notes += "; absolute meter translations not recommended"

    return AlignmentResult(
        mode=mode,
        yaw_delta_deg=math.degrees(yaw),
        scale=scale,
        tx=tx,
        ty=ty,
        residual_m=residual,
        pairwise_distance_residual=pwd,
        scale_policy=scale_policy,
        notes=notes,
        transformed=transformed,
    )


def transform_xy(
    x: float,
    y: float,
    *,
    yaw_deg: float,
    scale: float,
    tx: float,
    ty: float,
) -> tuple[float, float]:
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    return scale * (c * x - s * y) + tx, scale * (s * x + c * y) + ty


def infer_metric_policy(evidence: dict[str, Any] | None) -> tuple[bool, str]:
    """Return (is_metric, reason) from EvidenceBundle-like dict."""
    if not evidence:
        return False, "no_evidence"
    scale = evidence.get("scale") or {}
    if isinstance(scale, dict):
        if scale.get("metric") is True or str(scale.get("mode") or "").lower() in {
            "metric",
            "metric_layout",
            "absolute",
        }:
            return True, "evidence.scale.metric"
        if str(scale.get("status") or "").lower() in {"metric", "calibrated"}:
            return True, "evidence.scale.status"
    conf = evidence.get("confidence_summary") or {}
    if float(conf.get("scale") or 0.0) >= 0.7 and "metric_depth" in (
        evidence.get("completed_tasks") or []
    ):
        # Depth is metric-ish but layout may still be relative; keep conservative.
        return False, "metric_depth_present_but_layout_relative"
    lq = evidence.get("layout_quality") or {}
    if str(lq.get("layout_mode") or lq.get("mode") or "").lower() == "metric_layout":
        return True, "layout_quality.metric_layout"
    return False, "default_relative_only"
