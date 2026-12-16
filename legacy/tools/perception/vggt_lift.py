"""Lift open-vocab 2D boxes into the canonical room using VGGT depth.

No Harmony furniture vocabulary. Matching uses layout_stack's target matcher.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from tools.perception.bbox_refine import _yaw_from_inward, canonical_wall_planes

_FILE = Path(__file__).resolve()
_LAYOUT_STACK = _FILE.parents[3] / "backends/vision"


def opencv_xyz_to_canonical(xyz: list[float] | tuple[float, ...]) -> list[float]:
    """OpenCV camera frame → canonical_v1 (image-left +X, forward -Y, up +Z)."""
    x, y, z = (float(xyz[0]), float(xyz[1]), float(xyz[2])) if len(xyz) >= 3 else (0.0, 0.0, 0.0)
    return [-x, -z, -y]


def _coerce_targets(targets: list[Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for target in targets or []:
        if isinstance(target, dict):
            inst = str(target.get("instance_id") or "")
            query = str(target.get("query") or inst)
            asset_id = target.get("asset_id")
        else:
            inst = str(getattr(target, "instance_id", "") or "")
            query = str(getattr(target, "query", "") or inst)
            asset_id = getattr(target, "asset_id", None)
        rows.append(
            {
                "instance_id": inst,
                "query": query.replace("_", " ").strip() or inst,
                "asset_id": asset_id,
            }
        )
    return rows


# Directional / ordinal suffixes stripped from instance_id → generic alias.
# Not a furniture vocabulary: only drops pose-in-name tokens.
_DIRECTIONAL_SUFFIXES = frozenset(
    {
        "left",
        "right",
        "top",
        "bot",
        "bottom",
        "mid",
        "middle",
        "front",
        "back",
        "upper",
        "lower",
        "first",
        "second",
        "third",
        "1",
        "2",
        "3",
        "4",
        "5",
    }
)


def target_aliases(instance_id: str, query: str = "") -> list[str]:
    """Harness-agnostic aliases: original query, instance phrase, stripped suffix."""
    seen: set[str] = set()
    out: list[str] = []

    def _add(raw: str) -> None:
        text = " ".join(str(raw or "").replace("_", " ").replace("-", " ").split()).strip().lower()
        if not text or text in seen:
            return
        seen.add(text)
        out.append(text)

    _add(query)
    _add(instance_id)
    tokens = [t for t in str(instance_id or "").replace("-", "_").split("_") if t]
    while tokens and tokens[-1].lower() in _DIRECTIONAL_SUFFIXES:
        tokens.pop()
    if tokens:
        _add(" ".join(tokens))
    return out


def dino_prompt_from_targets(targets: list[Any]) -> str:
    """Detector caption: original query + stripped generic alias only.

    Intermediate instance phrases such as ``frame bot mid`` stay in matching
    aliases but are not sent to GroundingDINO (they spawn spurious classes).
    """
    phrases: list[str] = []
    seen: set[str] = set()
    for row in _coerce_targets(targets):
        aliases = target_aliases(row["instance_id"], row["query"])
        keep: list[str] = []
        if aliases:
            keep.append(aliases[0])
        tokens = [t for t in str(row["instance_id"] or "").replace("-", "_").split("_") if t]
        while tokens and tokens[-1].lower() in _DIRECTIONAL_SUFFIXES:
            tokens.pop()
        if tokens:
            keep.append(" ".join(tokens).lower())
        for alias in keep:
            if alias and alias not in seen:
                seen.add(alias)
                phrases.append(alias)
    return " . ".join(phrases)


_HANGING_TOKENS = frozenset(
    {
        "window",
        "curtain",
        "rod",
        "frame",
        "art",
        "painting",
        "picture",
        "macrame",
        "hanging",
        "poster",
        "mirror",
        "tapestry",
    }
)


def _token_set(*parts: str) -> set[str]:
    blob = " ".join(str(p or "").replace("_", " ").replace("-", " ").lower() for p in parts)
    return {t for t in blob.split() if t}


def is_hanging_target(instance_id: str, query: str = "") -> bool:
    tokens = _token_set(instance_id, query)
    return bool(tokens & _HANGING_TOKENS)


def heuristic_size_wdh(query: str, instance_id: str = "") -> list[float]:
    """Query-token size prior. Not VGGT extent, not Harmony LA catalog matching."""
    blob = f"{query} {instance_id}".lower().replace("_", " ")
    if is_hanging_target(instance_id, query):
        if "window" in blob:
            return [1.20, 0.06, 1.40]
        if "curtain" in blob or " rod" in f" {blob} ":
            return [1.20, 0.08, 1.60]
        if "macrame" in blob:
            return [0.40, 0.06, 0.80]
        return [0.40, 0.04, 0.50]
    if "rug" in blob or "carpet" in blob:
        return [1.80, 2.20, 0.02]
    if "plant" in blob:
        return [0.55, 0.55, 1.20]
    if "bench" in blob:
        return [1.10, 0.45, 0.45]
    if "desk" in blob or "table" in blob:
        return [1.20, 0.65, 0.75]
    if "chair" in blob or "armchair" in blob:
        return [0.70, 0.70, 0.90]
    return [0.70, 0.70, 0.70]


def _targets_for_matching(targets: list[Any]) -> list[dict[str, Any]]:
    """Join aliases into query so layout_stack matching can score open-vocab labels."""
    rows: list[dict[str, Any]] = []
    for row in _coerce_targets(targets):
        aliases = target_aliases(row["instance_id"], row["query"])
        rows.append(
            {
                "instance_id": row["instance_id"],
                "query": " ".join(aliases) if aliases else row["query"],
                "asset_id": row["asset_id"],
                "_orig_query": row["query"],
            }
        )
    return rows


def _layout_matching():
    if str(_LAYOUT_STACK) not in sys.path:
        sys.path.insert(0, str(_LAYOUT_STACK))
    from pipeline import matching as matching_mod

    return matching_mod


def detections_for_targets(
    targets: list[Any],
    detections: list[dict[str, Any]],
    *,
    min_text_score: float = 0.25,
) -> list[dict[str, Any]]:
    """Drop closed-set extras that do not match any request query.

    Harmony LA emits overlapping sofa/desk/tv_stand boxes; layout_stack NMS
    would otherwise suppress the query hit at IoU 0.85.
    """
    matching = _layout_matching()
    queries: list[str] = []
    for row in _coerce_targets(targets):
        queries.extend(target_aliases(row["instance_id"], row["query"]))
        if row["query"] not in queries:
            queries.append(row["query"])
    if not queries:
        return list(detections or [])
    keep: list[dict[str, Any]] = []
    for det in detections or []:
        label = str(det.get("label") or "")
        if any(matching.text_match_score(query, label) >= min_text_score for query in queries):
            keep.append(det)
    return keep


def match_targets_to_detections(
    targets: list[Any],
    detections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    matching = _layout_matching()
    coerced = _coerce_targets(targets)
    floor_t = [r for r in coerced if not is_hanging_target(r["instance_id"], r["query"])]
    hang_t = [r for r in coerced if is_hanging_target(r["instance_id"], r["query"])]
    floor_d = [
        d for d in (detections or []) if not is_hanging_target("", str(d.get("label") or ""))
    ]
    hang_d = [d for d in (detections or []) if is_hanging_target("", str(d.get("label") or ""))]

    by_id: dict[str, dict[str, Any]] = {}

    def _run(pool_t: list[dict[str, Any]], pool_d: list[dict[str, Any]]) -> None:
        if not pool_t:
            return
        expanded = _targets_for_matching(pool_t)
        filtered = detections_for_targets(expanded, pool_d)
        results = matching.match_targets_to_detections(expanded, filtered)
        orig = {row["instance_id"]: row.get("_orig_query") or row["query"] for row in expanded}
        for row in results:
            inst = str(row.get("instance_id") or "")
            if inst in orig:
                row["query"] = orig[inst]
            by_id[inst] = row

    _run(floor_t, floor_d)
    _run(hang_t, hang_d)
    ordered: list[dict[str, Any]] = []
    for row in coerced:
        inst = row["instance_id"]
        ordered.append(
            by_id.get(inst)
            or {
                "instance_id": inst,
                "query": row["query"],
                "match_status": "not_found",
                "detection": None,
                "alternatives": [],
                "match_score": 0.0,
            }
        )
    return ordered


def resolve_layout_detections(
    result: dict[str, Any],
    targets: list[Any],
) -> tuple[list[dict[str, Any]], str]:
    """Return (match_rows, source). Production never infers LA unless source is 'la'."""
    matches = result.get("match_results")
    if isinstance(matches, list) and matches:
        return matches, str(result.get("detection_source") or "grounding_dino")
    detections = result.get("detections")
    if isinstance(detections, list):
        source = str(result.get("detection_source") or "explicit")
        if detections:
            return match_targets_to_detections(targets, detections), source
        return (
            [
                {
                    "instance_id": row["instance_id"],
                    "query": row["query"],
                    "match_status": "not_found",
                    "detection": None,
                    "alternatives": [],
                    "match_score": 0.0,
                }
                for row in _coerce_targets(targets)
            ],
            source,
        )
    if str(result.get("detection_source") or "").strip().lower() == "la":
        return match_targets_to_detections(targets, assets_as_detections(list(result.get("assets") or []))), "la"
    return (
        [
            {
                "instance_id": row["instance_id"],
                "query": row["query"],
                "match_status": "not_found",
                "detection": None,
                "alternatives": [],
                "match_score": 0.0,
            }
            for row in _coerce_targets(targets)
        ],
        str(result.get("detection_source") or "none"),
    )


def assets_as_detections(assets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Treat cached 2D boxes as open-vocab detections labeled by their type."""
    dets: list[dict[str, Any]] = []
    for asset in assets or []:
        box = asset.get("box_px") or asset.get("bbox_xyxy")
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        dets.append(
            {
                "label": str(asset.get("type") or asset.get("label") or "")
                .replace("_", " ")
                .strip(),
                "score": float(asset.get("score") or 1.0),
                "bbox_xyxy": [float(v) for v in box[:4]],
                "_asset": asset,
            }
        )
    return dets


def room_alignment(
    corners_opencv: list[Any],
    target_size_wdh: list[float] | None,
) -> dict[str, list[float]]:
    pts = [
        opencv_xyz_to_canonical(c)
        for c in corners_opencv
        if isinstance(c, (list, tuple)) and len(c) >= 3
    ]
    if not pts:
        room = list(target_size_wdh or [4.0, 5.0, 2.6])
        return {
            "origin": [0.0, 0.0, 0.0],
            "scale_xyz": [1.0, 1.0, 1.0],
            "room_size_wdh": [max(float(room[0]), 0.5), max(float(room[1]), 0.5), max(float(room[2]), 0.5)],
        }
    xs, ys, zs = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    zmin, zmax = min(zs), max(zs)
    source_span = [
        max(xmax - xmin, 1e-6),
        max(ymax - ymin, 1e-6),
        max(zmax - zmin, 1e-6),
    ]
    if target_size_wdh and len(target_size_wdh) >= 3:
        room_size = [
            max(float(target_size_wdh[0]), 0.5),
            max(float(target_size_wdh[1]), 0.5),
            max(float(target_size_wdh[2]), 0.5),
        ]
        scale_xyz = [room_size[i] / source_span[i] for i in range(3)]
    else:
        uniform = 2.6 / source_span[2]
        scale_xyz = [uniform, uniform, uniform]
        room_size = [source_span[0] * uniform, source_span[1] * uniform, 2.6]
    return {
        "origin": [0.5 * (xmin + xmax), 0.5 * (ymin + ymax), zmin],
        "scale_xyz": scale_xyz,
        "room_size_wdh": room_size,
    }


def align_point(raw_opencv: list[float], alignment: dict[str, list[float]]) -> list[float]:
    point = opencv_xyz_to_canonical(raw_opencv)
    origin = alignment["origin"]
    scale = alignment["scale_xyz"]
    return [
        (point[0] - origin[0]) * scale[0],
        (point[1] - origin[1]) * scale[1],
        (point[2] - origin[2]) * scale[2],
    ]


def size_wdh_from_extent(extent_opencv: list[float], alignment: dict[str, list[float]]) -> list[float]:
    """Map OpenCV axis-aligned extent (dx, dy, dz) into canonical [W, D, H]."""
    scale = alignment["scale_xyz"]
    dx, dy, dz = (float(extent_opencv[0]), float(extent_opencv[1]), float(extent_opencv[2]))
    # canonical: x=-X, y=-Z, z=-Y
    return [
        max(abs(dx) * scale[0], 0.05),
        max(abs(dz) * scale[1], 0.05),
        max(abs(dy) * scale[2], 0.05),
    ]


def yaw_toward_nearest_wall(
    pos: list[float],
    shell_layout: str,
    room_size_wdh: list[float],
) -> float | None:
    planes = canonical_wall_planes(shell_layout, room_size_wdh)
    if not planes:
        return None
    span = max(float(room_size_wdh[0]), float(room_size_wdh[1]), 1.0)
    best_dist = None
    best_normal = None
    for plane in planes.values():
        n = plane.inward_normal
        dist = abs(
            n[0] * (pos[0] - plane.point[0]) + n[1] * (pos[1] - plane.point[1])
        )
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_normal = n
    if best_normal is None or best_dist is None or best_dist > 0.22 * span:
        return None
    return float(_yaw_from_inward(best_normal))


def _unproject_uvz(u, v, z, k, r, t):
    import numpy as np

    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    pts_c = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=-1)
    if pts_c.ndim == 1:
        pts_c = pts_c.reshape(1, 3)
    return (r.T @ (pts_c - t).T).T


def bottom_center_uv(box_xyxy: list[float], height: int) -> tuple[float, float]:
    x1, y1, x2, y2 = (float(v) for v in box_xyxy[:4])
    u = 0.5 * (x1 + x2)
    v = min(float(height) - 1.0, max(y1, y2 - 2.0))
    return u, v


def box_center_uv(box_xyxy: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = (float(v) for v in box_xyxy[:4])
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2)


def _load_mask_array(detection: dict[str, Any]):
    import numpy as np

    mask = detection.get("mask")
    if mask is not None:
        return np.asarray(mask).astype(bool)
    path = detection.get("mask_file")
    if not path:
        return None
    p = Path(str(path))
    if not p.is_file():
        return None
    try:
        from PIL import Image

        arr = np.array(Image.open(p))
    except Exception:  # noqa: BLE001
        return None
    if arr.ndim == 3:
        return arr[:, :, -1] > 0 if arr.shape[-1] == 4 else arr[:, :, 0] > 0
    return arr > 0


def mask_bottom_uv(detection: dict[str, Any], height: int, width: int) -> tuple[float, float]:
    import numpy as np

    box = list(detection.get("bbox_xyxy") or [0, 0, 1, 1])
    mask = _load_mask_array(detection)
    if mask is not None and mask.any():
        ys, xs = np.nonzero(mask)
        y_cut = float(np.percentile(ys, 90))
        sel = ys >= y_cut
        u = float(np.median(xs[sel]))
        v = float(np.max(ys[sel]))
        return min(max(u, 0.0), width - 1.0), min(max(v, 0.0), height - 1.0)
    return bottom_center_uv(box, height)


def mask_center_uv(detection: dict[str, Any], height: int, width: int) -> tuple[float, float]:
    import numpy as np

    box = list(detection.get("bbox_xyxy") or [0, 0, 1, 1])
    mask = _load_mask_array(detection)
    if mask is not None and mask.any():
        ys, xs = np.nonzero(mask)
        u = float(np.median(xs))
        v = float(np.median(ys))
        return min(max(u, 0.0), width - 1.0), min(max(v, 0.0), height - 1.0)
    u, v = box_center_uv(box)
    return min(max(u, 0.0), width - 1.0), min(max(v, 0.0), height - 1.0)


def _ray_opencv(u: float, v: float, vggt: dict[str, Any]):
    import numpy as np

    k, r, t = vggt["K"], vggt["R"], vggt["t"]
    near = _unproject_uvz(np.array([u]), np.array([v]), np.array([1.0]), k, r, t)[0]
    far = _unproject_uvz(np.array([u]), np.array([v]), np.array([2.0]), k, r, t)[0]
    return [float(x) for x in near], [float(x) for x in far]


def _camera_origin_opencv(vggt: dict[str, Any]) -> list[float]:
    import numpy as np

    r, t = vggt["R"], vggt["t"]
    cam = -r.T @ t
    return [float(cam[0]), float(cam[1]), float(cam[2])]


def _aligned_ray(
    u: float, v: float, vggt: dict[str, Any], alignment: dict[str, list[float]]
) -> tuple[list[float], list[float]]:
    cam_cv = _camera_origin_opencv(vggt)
    near_cv, _far_cv = _ray_opencv(u, v, vggt)
    p_cam = align_point(cam_cv, alignment)
    p_pix = align_point(near_cv, alignment)
    direction = [p_pix[i] - p_cam[i] for i in range(3)]
    return p_cam, direction


def intersect_ray_plane(
    origin: list[float],
    direction: list[float],
    plane_point: list[float],
    plane_normal: list[float],
    *,
    tmin: float = 1e-4,
) -> tuple[list[float], float] | None:
    denom = (
        plane_normal[0] * direction[0]
        + plane_normal[1] * direction[1]
        + plane_normal[2] * direction[2]
    )
    if abs(denom) < 1e-9:
        return None
    t = (
        plane_normal[0] * (plane_point[0] - origin[0])
        + plane_normal[1] * (plane_point[1] - origin[1])
        + plane_normal[2] * (plane_point[2] - origin[2])
    ) / denom
    if t < tmin:
        return None
    hit = [origin[i] + t * direction[i] for i in range(3)]
    return hit, float(t)


def _hit_on_wall(
    hit: list[float],
    plane,
    room_size: list[float],
    *,
    slop: float = 0.35,
) -> bool:
    w, d, h = float(room_size[0]), float(room_size[1]), float(room_size[2])
    if hit[2] < -0.2 or hit[2] > h + 0.2:
        return False
    n = plane.inward_normal
    if abs(float(n[0])) >= abs(float(n[1])):
        return -0.5 * d - slop <= hit[1] <= 0.5 * d + slop
    return -0.5 * w - slop <= hit[0] <= 0.5 * w + slop


def lift_floor_contact(
    detection: dict[str, Any],
    vggt: dict[str, Any],
    alignment: dict[str, list[float]],
    room_size: list[float],
) -> list[float] | None:
    """Ray through mask/box bottom ∩ canonical floor z=0."""
    import numpy as np

    h, w = int(vggt["H"]), int(vggt["W"])
    u, v = mask_bottom_uv(detection, h, w)
    origin, direction = _aligned_ray(u, v, vggt, alignment)
    hit = intersect_ray_plane(origin, direction, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    if hit is not None:
        pos = hit[0]
        pos[2] = 0.0
        half_w, half_d = 0.5 * float(room_size[0]), 0.5 * float(room_size[1])
        pos[0] = min(max(pos[0], -half_w + 0.05), half_w - 0.05)
        pos[1] = min(max(pos[1], -half_d + 0.05), half_d - 0.05)
        return pos
    depth = vggt["depth"]
    ui = int(round(min(max(u, 0.0), w - 1)))
    vi = int(round(min(max(v, 0.0), h - 1)))
    z = float(depth[vi, ui])
    if z <= 0:
        return None
    raw = _unproject_uvz(np.array([u]), np.array([v]), np.array([z]), vggt["K"], vggt["R"], vggt["t"])[0]
    pos = align_point([float(raw[0]), float(raw[1]), float(raw[2])], alignment)
    pos[2] = 0.0
    return pos


def lift_wall_contact(
    detection: dict[str, Any],
    vggt: dict[str, Any],
    alignment: dict[str, list[float]],
    shell_layout: str,
    room_size: list[float],
    size_wdh: list[float],
) -> tuple[list[float], float | None] | None:
    """Ray through mask/box center ∩ canonical wall. Returns (pos, yaw)."""
    h, w = int(vggt["H"]), int(vggt["W"])
    u, v = mask_center_uv(detection, h, w)
    origin, direction = _aligned_ray(u, v, vggt, alignment)
    planes = canonical_wall_planes(shell_layout, room_size)
    if not planes:
        return None
    hits: list[tuple[float, str, list[float], list[float]]] = []
    for pid, plane in planes.items():
        found = intersect_ray_plane(origin, direction, plane.point, plane.inward_normal)
        if found is None:
            continue
        hit, t = found
        if not _hit_on_wall(hit, plane, room_size):
            continue
        hits.append((t, pid, hit, list(plane.inward_normal)))
    if not hits:
        return None
    hits.sort(key=lambda row: row[0])
    prefer_left = u < 0.45 * w
    chosen = hits[0]
    if prefer_left:
        left = next((row for row in hits if row[1] == "wall_left"), None)
        if left is not None:
            chosen = left
    _t, pid, hit, normal = chosen
    height = float(room_size[2])
    hit[2] = min(max(hit[2], 0.15), height - 0.15)
    offset = 0.5 * max(float(size_wdh[1]), 0.04)
    pos = [hit[0] + normal[0] * offset, hit[1] + normal[1] * offset, hit[2]]
    half_w, half_d = 0.5 * float(room_size[0]), 0.5 * float(room_size[1])
    pos[0] = min(max(pos[0], -half_w + 0.03), half_w - 0.03)
    pos[1] = min(max(pos[1], -half_d + 0.03), half_d - 0.03)
    yaw = float(_yaw_from_inward(normal))
    return pos, yaw


def load_vggt_depth_camera(result: dict[str, Any]) -> dict[str, Any] | None:
    import numpy as np

    cam = dict(result.get("camera") or {})
    k = cam.get("intrinsic_3x3")
    e = cam.get("extrinsic_3x4_vggt") or cam.get("extrinsic_3x4")
    vggt = dict(result.get("vggt") or {})
    depth_path = vggt.get("depth_npy")
    if not depth_path:
        out_dir = result.get("out_dir")
        if out_dir:
            cand = Path(out_dir) / "vggt" / "depth_0.npy"
            if cand.is_file():
                depth_path = str(cand)
    if not k or not e or not depth_path or not Path(str(depth_path)).is_file():
        return None
    try:
        depth = np.load(str(depth_path)).astype("float32")
        k_arr = np.array(k, dtype="float64")
        e_arr = np.array(e, dtype="float64")
    except Exception:  # noqa: BLE001
        return None
    return {
        "K": k_arr,
        "R": e_arr[:3, :3],
        "t": e_arr[:3, 3],
        "depth": depth,
        "H": int(depth.shape[0]),
        "W": int(depth.shape[1]),
    }


def lift_box_opencv(box_xyxy: list[float], vggt: dict[str, Any]) -> tuple[list[float], list[float]] | None:
    """Return (position_opencv, extent_opencv).

    Floor height comes from the box bottom strip. Planar placement uses the
    farthest valid sample in the box (not the median) so wall furniture stays
    on the far side of the room.
    """
    import numpy as np

    depth = vggt["depth"]
    h, w = int(vggt["H"]), int(vggt["W"])
    k, r, t = vggt["K"], vggt["R"], vggt["t"]
    x1, y1, x2, y2 = (float(v) for v in box_xyxy[:4])
    height = max(y2 - y1, 1.0)
    xs = np.linspace(x1, x2, num=9)
    ys = np.linspace(y1, y2, num=7)
    uu, vv = np.meshgrid(xs, ys)
    uu = np.clip(uu.ravel(), 0, w - 1)
    vv = np.clip(vv.ravel(), 0, h - 1)
    zz = depth[vv.astype(int), uu.astype(int)].astype("float64")
    ok = zz > 0
    if int(ok.sum()) < 1:
        u, v = bottom_center_uv(box_xyxy, h)
        ui = int(round(min(max(u, 0.0), w - 1)))
        vi = int(round(min(max(v, 0.0), h - 1)))
        z = float(depth[vi, ui])
        if z <= 0:
            return None
        pos = _unproject_uvz(np.array([u]), np.array([v]), np.array([z]), k, r, t)[0]
        return [float(pos[0]), float(pos[1]), float(pos[2])], [0.4, 0.4, 0.4]

    pts = _unproject_uvz(uu[ok], vv[ok], zz[ok], k, r, t)
    far = pts[int(np.argmax(pts[:, 2]))]
    strip_top = max(y1, y2 - 0.12 * height)
    ys_strip = np.linspace(strip_top, y2, num=4)
    uu_s, vv_s = np.meshgrid(xs, ys_strip)
    uu_s = np.clip(uu_s.ravel(), 0, w - 1)
    vv_s = np.clip(vv_s.ravel(), 0, h - 1)
    zz_s = depth[vv_s.astype(int), uu_s.astype(int)].astype("float64")
    ok_s = zz_s > 0
    if int(ok_s.sum()) >= 1:
        strip_pts = _unproject_uvz(uu_s[ok_s], vv_s[ok_s], zz_s[ok_s], k, r, t)
        floor_y = float(np.median(strip_pts[:, 1]))
    else:
        floor_y = float(far[1])
    pos = [float(far[0]), floor_y, float(far[2])]
    lo = np.percentile(pts, 8, axis=0)
    hi = np.percentile(pts, 92, axis=0)
    extent = np.maximum(hi - lo, 1e-3)
    return pos, [float(x) for x in extent]


def photo_delta_from_canonical(delta_xyz: list[float]) -> list[float]:
    """canonical image-left=+X → layout_http / photo_dx (image-right=+X)."""
    return [-float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2])]


def parse_room_size(raw: Any) -> list[float] | None:
    if raw is None or raw == "":
        return None
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
        size = [float(v) for v in value]
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if len(size) < 3:
        return None
    return [max(size[0], 0.5), max(size[1], 0.5), max(size[2], 0.5)]
