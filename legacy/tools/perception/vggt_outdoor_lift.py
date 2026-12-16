"""Outdoor street lift from VGGT depth. Does not use the indoor room shell."""

from __future__ import annotations

from typing import Any

import numpy as np

from tools.perception.vggt_lift import mask_bottom_uv, opencv_xyz_to_canonical, parse_room_size

DEFAULT_PLAZA_WDH = [30.0, 45.0, 14.0]
PERSON_SIZE_WDH = [0.5, 0.5, 1.7]
TREE_SIZE_WDH = [8.0, 8.0, 10.0]
BUILDING_CATALOG = (
    [15.0, 15.0, 16.0],
    [30.0, 30.0, 20.0],
    [60.0, 30.0, 20.0],
)
FACILITY_CATALOG = (
    [2.0, 2.0, 1.0],
    [4.0, 3.0, 3.0],
    [8.0, 6.0, 4.0],
)

_BUILDING_TOKENS = frozenset(
    {
        "building",
        "house",
        "facade",
        "tower",
        "church",
        "apartment",
        "palace",
        "block",
    }
)
_PERSON_TOKENS = frozenset(
    {
        "person",
        "people",
        "pedestrian",
        "cyclist",
        "rider",
        "man",
        "woman",
        "child",
    }
)
_TREE_TOKENS = frozenset({"tree", "trees"})


def outdoor_kind(instance_id: str, query: str = "") -> str:
    blob = f"{query} {instance_id}".lower().replace("_", " ").replace("-", " ")
    tokens = set(blob.split())
    if tokens & _PERSON_TOKENS:
        return "person"
    if tokens & _BUILDING_TOKENS:
        return "building"
    if tokens & _TREE_TOKENS:
        return "tree"
    return "facility"


def plaza_size_wdh(raw: Any) -> list[float]:
    size = parse_room_size(raw)
    if size is None:
        return list(DEFAULT_PLAZA_WDH)
    return [max(float(size[0]), 1.0), max(float(size[1]), 1.0), max(float(size[2]), 1.0)]


def _depth_map(vggt: dict[str, Any]) -> np.ndarray:
    depth = np.squeeze(np.asarray(vggt["depth"], dtype=np.float64))
    if depth.ndim == 3:
        depth = depth[0]
    return depth


def _unproject(u: float, v: float, z: float, vggt: dict[str, Any]) -> np.ndarray:
    k = np.asarray(vggt["K"], dtype=np.float64)
    r = np.asarray(vggt["R"], dtype=np.float64)
    t = np.asarray(vggt["t"], dtype=np.float64).reshape(3)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    cam = np.array([(u - cx) / fx * z, (v - cy) / fy * z, z], dtype=np.float64)
    world = r.T @ (cam - t)
    canon = opencv_xyz_to_canonical([float(world[0]), float(world[1]), float(world[2])])
    return np.array(canon, dtype=np.float64)


def _positive_depths(depth: np.ndarray, uu: np.ndarray, vv: np.ndarray) -> np.ndarray:
    h, w = depth.shape[:2]
    ui = np.clip(np.rint(uu).astype(int), 0, w - 1)
    vi = np.clip(np.rint(vv).astype(int), 0, h - 1)
    zz = depth[vi, ui]
    return zz[np.isfinite(zz) & (zz > 0.05)]


def _sample_ground_points(vggt: dict[str, Any]) -> np.ndarray:
    depth = _depth_map(vggt)
    h, w = depth.shape[:2]
    y0 = int(0.80 * h)
    if y0 >= h - 1:
        y0 = max(h // 2, 0)
    ys = np.linspace(y0, h - 1, num=14)
    xs = np.linspace(0, w - 1, num=18)
    pts: list[np.ndarray] = []
    for v in ys:
        for u in xs:
            zz = _positive_depths(depth, np.array([u]), np.array([v]))
            if zz.size == 0:
                continue
            z = float(np.median(zz))
            pts.append(_unproject(float(u), float(v), z, vggt))
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.stack(pts, axis=0)


def _rotation_to_up(normal: np.ndarray) -> np.ndarray:
    n = np.asarray(normal, dtype=np.float64)
    n = n / (np.linalg.norm(n) or 1.0)
    up = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, up)
    c = float(np.dot(n, up))
    if c > 0.999999:
        return np.eye(3)
    if c < -0.999999:
        return np.diag([1.0, -1.0, -1.0])
    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def _fit_ground_transform(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (R, origin) with p_out = R @ (p - origin). Ground lands on z=0."""
    if points.shape[0] < 6:
        origin = np.zeros(3, dtype=np.float64)
        if points.shape[0]:
            origin[2] = float(np.median(points[:, 2]))
        return np.eye(3), origin
    span = float(np.ptp(points, axis=0).max()) or 1.0
    thresh = max(0.08 * span, 1e-3)
    rng = np.random.default_rng(0)
    best_idx: np.ndarray | None = None
    best_n = 0
    n = points.shape[0]
    for _ in range(48):
        choose = rng.choice(n, size=3, replace=False)
        tri = points[choose]
        raw_n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        norm = float(np.linalg.norm(raw_n))
        if norm < 1e-8:
            continue
        normal = raw_n / norm
        if normal[2] < 0:
            normal = -normal
        dist = np.abs((points - tri[0]) @ normal)
        idx = np.nonzero(dist <= thresh)[0]
        if idx.size > best_n:
            best_n = int(idx.size)
            best_idx = idx
    if best_idx is None or best_n < 6:
        origin = np.zeros(3, dtype=np.float64)
        origin[2] = float(np.median(points[:, 2]))
        return np.eye(3), origin
    inliers = points[best_idx]
    centroid = inliers.mean(axis=0)
    _, _, vh = np.linalg.svd(inliers - centroid, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0:
        normal = -normal
    return _rotation_to_up(normal), centroid


def _apply(point: np.ndarray, rot: np.ndarray, origin: np.ndarray) -> np.ndarray:
    return rot @ (np.asarray(point, dtype=np.float64) - origin)


def _box(detection: dict[str, Any], height: int, width: int) -> list[float]:
    box = list(detection.get("bbox_xyxy") or [0.0, 0.0, float(width - 1), float(height - 1)])
    while len(box) < 4:
        box.append(0.0)
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [
        min(max(x1, 0.0), width - 1.0),
        min(max(y1, 0.0), height - 1.0),
        min(max(x2, 0.0), width - 1.0),
        min(max(y2, 0.0), height - 1.0),
    ]


def _band_depth(depth: np.ndarray, box: list[float], y0_frac: float, y1_frac: float) -> float | None:
    x1, y1, x2, y2 = box
    span = max(y2 - y1, 1.0)
    ya = y1 + y0_frac * span
    yb = y1 + y1_frac * span
    xs = np.linspace(x1, x2, num=9)
    ys = np.linspace(ya, yb, num=5)
    uu, vv = np.meshgrid(xs, ys)
    vals = _positive_depths(depth, uu.ravel(), vv.ravel())
    if vals.size == 0:
        return None
    return float(np.percentile(vals, 70))


def _contact_uv_z(
    detection: dict[str, Any],
    kind: str,
    vggt: dict[str, Any],
) -> tuple[float, float, float] | None:
    depth = _depth_map(vggt)
    h, w = depth.shape[:2]
    box = _box(detection, h, w)
    if kind == "building":
        z = _band_depth(depth, box, 0.65, 0.92)
        u = 0.5 * (box[0] + box[2])
        v = box[1] + 0.82 * max(box[3] - box[1], 1.0)
    else:
        u, v = mask_bottom_uv(detection, h, w)
        vals = _positive_depths(
            depth,
            np.array([u - 2, u, u + 2]),
            np.array([v, v, v]),
        )
        z = float(np.median(vals)) if vals.size else None
    if z is None or z <= 0.05:
        return None
    return float(u), float(v), float(z)


def _span_rank(span_px: float, image_width: float) -> int:
    """Rank a box by its pixel width only. Metric size comes from the catalog."""
    frac = span_px / max(float(image_width), 1.0)
    if frac < 0.22:
        return 0
    if frac < 0.42:
        return 1
    return 2


def _catalog_size(box: list[float], image_width: float, kind: str) -> list[float]:
    if kind == "person":
        return list(PERSON_SIZE_WDH)
    if kind == "tree":
        return list(TREE_SIZE_WDH)
    rank = _span_rank(max(box[2] - box[0], 1.0), image_width)
    if kind == "building":
        return list(BUILDING_CATALOG[rank])
    return list(FACILITY_CATALOG[rank])


def lift_outdoor_scene(
    matches: list[dict[str, Any]],
    vggt: dict[str, Any] | None,
    plaza_wdh: list[float],
) -> dict[str, Any]:
    """Lift matched boxes onto a fitted ground plane and apply one uniform scale.

    Nearer contacts get a larger canonical Y (toward the camera). Positions are
    not clamped into a room box.
    """
    plaza = [float(v) for v in plaza_wdh[:3]]
    empty: dict[str, Any] = {
        "poses": {},
        "scale": 1.0,
        "plaza_wdh": plaza,
        "ground_points": 0,
    }
    if not vggt:
        return empty
    ground = _sample_ground_points(vggt)
    rot, origin = _fit_ground_transform(ground)
    raw: list[dict[str, Any]] = []
    for match in matches:
        if str(match.get("match_status") or "") == "not_found":
            continue
        detection = match.get("detection")
        if not isinstance(detection, dict):
            continue
        inst = str(match.get("instance_id") or "")
        query = str(match.get("query") or inst)
        kind = outdoor_kind(inst, query)
        contact = _contact_uv_z(detection, kind, vggt)
        if contact is None:
            continue
        u, v, z = contact
        point = _apply(_unproject(u, v, z, vggt), rot, origin)
        point[2] = 0.0
        depth = _depth_map(vggt)
        box = _box(detection, int(depth.shape[0]), int(depth.shape[1]))
        raw.append(
            {
                "instance_id": inst,
                "kind": kind,
                "position": point,
                "size": _catalog_size(box, float(depth.shape[1]), kind),
                "yaw_deg": 0.0,
            }
        )
    far = 0.0
    for row in raw:
        if row["kind"] == "building":
            far = max(far, float(-row["position"][1]))
    if far < 1.0:
        for row in raw:
            far = max(far, float(-row["position"][1]))
    if far < 1.0 and ground.shape[0]:
        aligned = np.stack([_apply(p, rot, origin) for p in ground], axis=0)
        far = max(far, float(np.max(-aligned[:, 1])))
    scale = float(plaza[1]) / far if far >= 1.0 else 1.0
    poses: dict[str, dict[str, Any]] = {}
    for row in raw:
        pos = row["position"] * scale
        pos[2] = 0.0
        size = list(row["size"])
        poses[row["instance_id"]] = {
            "position_xyz": [float(pos[0]), float(pos[1]), 0.0],
            "size_wdh": [float(size[0]), float(size[1]), float(size[2])],
            "yaw_deg": 0.0,
        }
    return {
        "poses": poses,
        "scale": scale,
        "plaza_wdh": plaza,
        "ground_points": int(ground.shape[0]),
    }
