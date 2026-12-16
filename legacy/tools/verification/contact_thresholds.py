"""Shared contact / support-gap thresholds for layout refine and verifiers.

Grounding and plan_relations must use the same bands so a 1cm shelf gap
does not flip-flop between pass and warn across checks.
"""

from __future__ import annotations

import math
from typing import Any

EPS_TOUCH = 0.005
EPS_MICRO = 0.03
EPS_OBVIOUS = 0.05
ON_XY_INSET = 0.01
MAX_ON_XY_SHIFT = 0.40

OBVIOUS_SUPPORT_STATUSES = frozenset({"off_support", "floating", "penetrating"})
SOFT_SUPPORT_STATUSES = frozenset({"supported", "micro_gap", "micro_penetrate"})


def xy_overlap_len(
    amin: list[float],
    amax: list[float],
    bmin: list[float],
    bmax: list[float],
) -> tuple[float, float]:
    ox = min(float(amax[0]), float(bmax[0])) - max(float(amin[0]), float(bmin[0]))
    oy = min(float(amax[1]), float(bmax[1])) - max(float(amin[1]), float(bmin[1]))
    return ox, oy


def xy_gap_m(
    amin: list[float],
    amax: list[float],
    bmin: list[float],
    bmax: list[float],
) -> float:
    dx = max(float(bmin[0]) - float(amax[0]), float(amin[0]) - float(bmax[0]), 0.0)
    dy = max(float(bmin[1]) - float(amax[1]), float(amin[1]) - float(bmax[1]), 0.0)
    return math.hypot(dx, dy)


def vertical_gap_m(subject_min_z: float, support_max_z: float) -> float:
    """Subject bottom minus support top. Positive = above, negative = penetrating."""
    return float(subject_min_z) - float(support_max_z)


def classify_support_contact(
    *,
    gap_m: float | None = None,
    overlap_xy: bool | None = None,
    xy_gap_m: float | None = None,
    vertical_gap_m: float | None = None,
    status_hint: str | None = None,
) -> str:
    """Classify a declared on/support pair.

    Returns one of: missing_mesh, supported, micro_gap, micro_penetrate,
    off_support, floating, penetrating.
    """
    del xy_gap_m  # reserved for callers' finding text
    hint = str(status_hint or "")
    if hint in {
        "missing_mesh",
        "missing_mesh_probe",
        "support_bvh_failed",
        "no_bottom_samples",
        "no_contact_samples",
    }:
        return "missing_mesh"
    if overlap_xy is False:
        return "off_support"
    gap = vertical_gap_m if vertical_gap_m is not None else gap_m
    if gap is None:
        if hint == "supported":
            return "supported"
        if hint in {"floating", "off_support", "penetrating"}:
            return hint
        return "missing_mesh"
    g = float(gap)
    if abs(g) <= EPS_TOUCH:
        return "supported"
    if g > EPS_OBVIOUS:
        return "floating"
    if g > EPS_TOUCH:
        return "micro_gap"
    if g < -EPS_OBVIOUS:
        return "penetrating"
    return "micro_penetrate"


def is_obvious_support_issue(kind: str) -> bool:
    return kind in OBVIOUS_SUPPORT_STATUSES or kind == "missing_mesh"


def support_finding_text(
    subject: str,
    support: str,
    kind: str,
    *,
    gap_m: float | None = None,
    xy_gap_m: float | None = None,
) -> str:
    if kind == "off_support":
        gap = xy_gap_m if xy_gap_m is not None else gap_m
        extra = f" xy_gap={float(gap):.3f}m" if gap is not None else ""
        return f"{subject} off_support {support}{extra}"
    if kind == "floating":
        extra = f" gap={float(gap_m):.3f}m" if gap_m is not None else ""
        return f"{subject} floating above {support}{extra}"
    if kind == "penetrating":
        extra = f" gap={float(gap_m):.3f}m" if gap_m is not None else ""
        return f"{subject} penetrating {support}{extra}"
    if kind == "missing_mesh":
        return f"{subject} on {support}: missing_mesh"
    return f"{subject} on {support}: {kind}"


def contact_fields(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize probe / mock support-contact fields."""
    overlap = row.get("overlap_xy")
    if overlap is None:
        overlap_xy = None
    else:
        overlap_xy = bool(overlap)
    gap = row.get("gap_m")
    xy_gap = row.get("xy_gap_m")
    vert = row.get("vertical_gap_m")
    return {
        "gap_m": None if gap is None else float(gap),
        "overlap_xy": overlap_xy,
        "xy_gap_m": None if xy_gap is None else float(xy_gap),
        "vertical_gap_m": None if vert is None else float(vert),
        "status_hint": str(row.get("status") or ""),
    }
