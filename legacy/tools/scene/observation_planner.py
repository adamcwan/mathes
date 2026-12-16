"""Camera poses and bounding box centers used during asset inspection."""

from __future__ import annotations

import math
from typing import Any


def look_at_rotation(
    eye: list[float],
    target: list[float],
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> list[float]:
    """Return XYZ Euler angles in radians for a Blender camera facing along local -Z."""
    ex, ey, ez = float(eye[0]), float(eye[1]), float(eye[2])
    tx, ty, tz = float(target[0]), float(target[1]), float(target[2])
    dx, dy, dz = tx - ex, ty - ey, tz - ez
    dist = math.sqrt(dx * dx + dy * dy + dz * dz) or 1e-9
    dx, dy, dz = dx / dist, dy / dist, dz / dist
    # camera local -Z aligns with (target - eye)
    zx, zy, zz = -dx, -dy, -dz
    upx, upy, upz = up
    rx = upy * zz - upz * zy
    ry = upz * zx - upx * zz
    rz = upx * zy - upy * zx
    rlen = math.sqrt(rx * rx + ry * ry + rz * rz) or 1e-9
    rx, ry, rz = rx / rlen, ry / rlen, rz / rlen
    ux = zy * rz - zz * ry
    uy = zz * rx - zx * rz
    uz = zx * ry - zy * rx
    r00, r10, r20 = rx, ry, rz
    r01, r11, r21 = ux, uy, uz
    r02, r12, r22 = zx, zy, zz
    _ = (r01, r02, r12)
    sy = math.sqrt(r00 * r00 + r10 * r10)
    if sy > 1e-6:
        rot_x = math.atan2(r21, r22)
        rot_y = math.atan2(-r20, sy)
        rot_z = math.atan2(r10, r00)
    else:
        rot_x = math.atan2(-r12, r11)
        rot_y = math.atan2(-r20, sy)
        rot_z = 0.0
    return [float(rot_x), float(rot_y), float(rot_z)]


def orbit_pose(
    target: list[float],
    radius: float,
    theta: float,
    phi: float,
    *,
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
    lens_mm: float = 50.0,
) -> dict[str, Any]:
    """Compute a camera orbit from azimuth and elevation in radians."""
    r = max(float(radius), 0.05)
    phi = max(min(float(phi), math.pi / 2 - 0.1), -math.pi / 2 + 0.1)
    theta = float(theta)
    tx, ty, tz = float(target[0]), float(target[1]), float(target[2])
    x = r * math.cos(phi) * math.cos(theta)
    y = r * math.cos(phi) * math.sin(theta)
    z = r * math.sin(phi)
    eye = [tx + x, ty + y, tz + z]
    rot = look_at_rotation(eye, [tx, ty, tz], up=up)
    return {
        "location": eye,
        "rotation_euler": rot,
        "lens_mm": float(lens_mm),
        "target": [tx, ty, tz],
        "radius": r,
        "theta": theta,
        "phi": phi,
        "purpose": "orbit",
    }


def bbox_center_from_entry(bbox: dict[str, Any] | None) -> list[float]:
    if not bbox:
        return [0.0, 0.0, 1.0]
    if bbox.get("min") and bbox.get("max"):
        mn, mx = bbox["min"], bbox["max"]
        return [
            0.5 * (float(mn[0]) + float(mx[0])),
            0.5 * (float(mn[1]) + float(mx[1])),
            0.5 * (float(mn[2]) + float(mx[2])),
        ]
    center = bbox.get("center")
    if center and len(center) >= 3:
        return [float(center[0]), float(center[1]), float(center[2])]
    return [0.0, 0.0, 1.0]
