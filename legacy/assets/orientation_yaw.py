"""Discrete canonical yaw helpers."""

from __future__ import annotations

DISCRETE_YAW_DEG = (0.0, 90.0, -90.0, 180.0)


def quantize_yaw_deg(deg: float) -> float:
    """Snap any yaw suggestion to {0, 90, -90, 180}."""
    d = float(deg)
    if abs(d) < 1e-6:
        return 0.0
    best = 0.0
    best_abs = 1e9
    for target in DISCRETE_YAW_DEG:
        delta = target - d
        while delta > 180.0:
            delta -= 360.0
        while delta < -180.0:
            delta += 360.0
        if abs(delta) < best_abs:
            best_abs = abs(delta)
            best = target
    if best == -180.0:
        return 180.0
    return best
