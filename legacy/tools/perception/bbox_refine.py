"""Bbox-level multi-objective pose refine (REST3D-style, no mesh / no Isaac).

Priority: scene-graph relations >> room-bounds > collision ≈ stay near init.
next_to / close_to / near / left_of / right_of / in_front_of / behind between
objects imply no XY overlap (overlap is charged on the relation term).
left_of / right_of / in_front_of / behind also project AABB gaps before search.
Support (on/hang/inside/against) is re-applied after order so children follow hosts.
Hang / against / faces (towards) lock yaw from the graph; VLM init yaw is ignored
for those assets. Hang / next_to-wall also lock wall-normal after projection.
Declared on/hang/inside pairs are excluded from the global collision term.
Overflow through floor / ceiling / walls is projected then charged as e_bound.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from tools.verification.contact_thresholds import ON_XY_INSET
from state.scene_relation_vocab import (
    FACES_ALIGN_DEG,
    NEAR_MAX_GAP_M,
    SHELL_SUPPORT_CLASSES,
    WALL_ALIGN_RELATIONS,
    proximity_max_gap_m,
)
from tools.perception.asset_tree import is_floor_cover_text

LAMBDA_REL = 16.0
LAMBDA_BOUND = 8.0  # room overflow; weaker than relations, stronger than col/init
LAMBDA_INIT = 2.0
LAMBDA_COL = 2.0  # same order as init; related pairs separate via e_rel
ALPHA_YAW = 0.15
R_XY = 0.50
R_Z = 0.10
R_YAW_DEG = 45.0
PERTURB_XY = 0.25 * R_XY  # 0.125 m; must reach the trust boundary in a few iters
REL_NO_OVERLAP = frozenset(
    {
        "next_to",
        "close_to",
        "near",
        "left_of",
        "right_of",
        "in_front_of",
        "behind",
    }
)
ON_EPS = 0.01
ORDER_GAP_M = 0.02
ORDER_RELS = frozenset({"left_of", "right_of", "in_front_of", "behind"})
ORDER_LOCK_ALIGN = 0.7
COVER_Z_MAX = 0.05
COVER_MIN_SPAN = 0.8
FACES_LATERAL_RATIO = 1.2
HANG_INSET = 0.01
AGAINST_INSET = 0.01
HANG_PANEL_ASPECT = 0.35  # swap W↔D when hang W/D is thinner than this
WALL_YAW_ALIGN_DEG = FACES_ALIGN_DEG
SEARCH_ITERS = 12
SEARCH_POP = 24
RNG_SEED = 7
ROUND_ASPECT = 0.85
ROUND_TABLE_H_MAX = 0.55
ROUND_NAME_TOKENS = ("round", "circular")
TABLE_NAME_TOKENS = ("table", "coffee", "ottoman")
SURROUND_MIN_SPAN_RAD = math.radians(120.0)
FACES_AXIS_LATERAL_M = 0.05


@dataclass
class WallPlane:
    instance_id: str
    point: list[float]
    inward_normal: list[float]  # unit, XY mostly


@dataclass
class RoomLimits:
    z_floor: float | None = None  # top of floor slab
    z_ceil: float | None = None  # bottom of ceiling slab


@dataclass
class PoseBox:
    instance_id: str
    position: list[float]  # canonical bottom-center xyz
    size_wdh: list[float]
    yaw_deg: float = 0.0
    support_class: str = "gravity"
    lock_normal: bool = False  # hang/against: freeze wall-normal translation + yaw
    locked_inward: list[float] | None = None  # XY unit inward of the first locked wall
    lock_yaw: bool = False  # hang/against/faces: ignore VLM init yaw


def _is_shell_box(box: PoseBox) -> bool:
    return str(box.support_class or "") in SHELL_SUPPORT_CLASSES


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _ang_diff_deg(a: float, b: float) -> float:
    d = (float(a) - float(b) + 180.0) % 360.0 - 180.0
    return d


def _aabb(box: PoseBox) -> tuple[list[float], list[float]]:
    x, y, z = box.position
    w, d, h = box.size_wdh
    yaw = math.radians(box.yaw_deg)
    # Approximate world XY extents after yaw (axis-aligned hull of rotated rectangle).
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    hx = 0.5 * (w * c + d * s)
    hy = 0.5 * (w * s + d * c)
    return [x - hx, y - hy, z], [x + hx, y + hy, z + h]


def _overlap_volume(a: PoseBox, b: PoseBox) -> float:
    amin, amax = _aabb(a)
    bmin, bmax = _aabb(b)
    dx = min(amax[0], bmax[0]) - max(amin[0], bmin[0])
    dy = min(amax[1], bmax[1]) - max(amin[1], bmin[1])
    dz = min(amax[2], bmax[2]) - max(amin[2], bmin[2])
    if dx <= 0 or dy <= 0 or dz <= 0:
        return 0.0
    return dx * dy * dz


def _overlap_xy_area(a: PoseBox, b: PoseBox) -> float:
    """Plan-view overlap. Chairs colliding on the floor have small volume but large XY area."""
    amin, amax = _aabb(a)
    bmin, bmax = _aabb(b)
    dx = min(amax[0], bmax[0]) - max(amin[0], bmin[0])
    dy = min(amax[1], bmax[1]) - max(amin[1], bmin[1])
    if dx <= 0 or dy <= 0:
        return 0.0
    return dx * dy


def _xy_signed_gap(a: PoseBox, b: PoseBox) -> float:
    """XY AABB gap: positive if separated, negative if overlapping."""
    amin, amax = _aabb(a)
    bmin, bmax = _aabb(b)
    ox = min(amax[0], bmax[0]) - max(amin[0], bmin[0])
    oy = min(amax[1], bmax[1]) - max(amin[1], bmin[1])
    if ox > 0.0 and oy > 0.0:
        return -math.hypot(ox, oy)
    dx = 0.0 if ox > 0.0 else -ox
    dy = 0.0 if oy > 0.0 else -oy
    return math.hypot(dx, dy)


def _hinge(x: float) -> float:
    return x * x if x > 0.0 else 0.0


def apply_trust_region(
    box: PoseBox,
    init: PoseBox,
    *,
    xy_radius: float = R_XY,
) -> None:
    dx = box.position[0] - init.position[0]
    dy = box.position[1] - init.position[1]
    horiz = math.hypot(dx, dy)
    radius = max(0.0, float(xy_radius))
    if horiz > radius and horiz > 1e-9:
        scale = radius / horiz
        box.position[0] = init.position[0] + dx * scale
        box.position[1] = init.position[1] + dy * scale
    box.position[2] = init.position[2] + _clamp(
        box.position[2] - init.position[2], -R_Z, R_Z
    )
    if box.lock_normal or box.lock_yaw or init.lock_normal or init.lock_yaw:
        return
    box.yaw_deg = init.yaw_deg + _clamp(
        _ang_diff_deg(box.yaw_deg, init.yaw_deg), -R_YAW_DEG, R_YAW_DEG
    )


def _yaw_from_inward(normal: list[float]) -> float:
    """Yaw so local +Y (front) faces the inward normal projected on XY.

    Local +Y at yaw maps to world (-sin(yaw), cos(yaw)). Setting that equal
    to (nx, ny) gives yaw = atan2(-nx, ny). Left wall (-1,0) → +90°,
    right wall (1,0) → −90°, back wall (0,1) → 0°.
    """
    nx, ny = _unit([normal[0], normal[1], 0.0])[0:2]
    return math.degrees(math.atan2(-nx, ny))


def hang_thickness(box: PoseBox) -> float:
    """Normal-axis thickness for hang snap (thin board uses min(W, D))."""
    w = float(box.size_wdh[0])
    d = float(box.size_wdh[1])
    return min(w, d) if (w > 0.0 and d > 0.0) else max(w, d, 0.01)


def canonicalize_hang_axes(box: PoseBox) -> bool:
    """Put the thin hang axis on D (local +Y). Poster [0.02, 0.55, H] → [0.55, 0.02, H].

    Shelves (W > D) and near-cubes (helmets) are left unchanged.
    """
    w, d, h = (float(box.size_wdh[0]), float(box.size_wdh[1]), float(box.size_wdh[2]))
    if d <= 1e-9:
        return False
    if w < d and (w / d) < HANG_PANEL_ASPECT:
        box.size_wdh = [d, w, h]
        return True
    return False


def canonicalize_hang_boxes(
    boxes: dict[str, PoseBox], edges: list[dict[str, str]]
) -> None:
    primary = _primary_pairs(edges)
    for iid, (rel, _tgt) in primary.items():
        if rel != "hang":
            continue
        box = boxes.get(iid)
        if box is not None:
            canonicalize_hang_axes(box)


def _local_plus_y_world(yaw_deg: float) -> list[float]:
    yaw = math.radians(float(yaw_deg))
    return _unit([-math.sin(yaw), math.cos(yaw), 0.0])


def _local_plus_x_world(yaw_deg: float) -> list[float]:
    yaw = math.radians(float(yaw_deg))
    return _unit([math.cos(yaw), math.sin(yaw), 0.0])


def _box_aspect(box: PoseBox) -> float:
    w = float(box.size_wdh[0]) if box.size_wdh else 0.0
    d = float(box.size_wdh[1]) if len(box.size_wdh) > 1 else 0.0
    mx = max(w, d)
    if mx <= 1e-9:
        return 0.0
    return min(w, d) / mx


def hub_is_round(box: PoseBox) -> bool:
    text = str(box.instance_id or "").lower()
    return any(tok in text for tok in ROUND_NAME_TOKENS)


def _is_round_table(box: PoseBox) -> bool:
    text = str(box.instance_id or "").lower()
    named_round = any(tok in text for tok in ROUND_NAME_TOKENS)
    tableish = any(tok in text for tok in TABLE_NAME_TOKENS)
    h = float(box.size_wdh[2]) if len(box.size_wdh) > 2 else 0.0
    if not tableish:
        tableish = h <= ROUND_TABLE_H_MAX
    if named_round and tableish:
        return True
    return tableish and _box_aspect(box) >= ROUND_ASPECT


def _yaw_for_long_axis(axis_xy: list[float]) -> float:
    return math.degrees(math.atan2(float(axis_xy[1]), float(axis_xy[0])))


def _wall_tangent(nxy: list[float]) -> list[float]:
    return [-float(nxy[1]), float(nxy[0])]


def _wall_align_bins(wall: WallPlane, rel: str) -> list[float]:
    nxy = _unit([wall.inward_normal[0], wall.inward_normal[1]])
    txy = _wall_tangent(nxy)
    if rel == "parallel_to":
        axes = [txy, [-txy[0], -txy[1]]]
    elif rel == "orthogonal_to":
        axes = [nxy, [-nxy[0], -nxy[1]]]
    else:
        axes = [txy, [-txy[0], -txy[1]], nxy, [-nxy[0], -nxy[1]]]
    return [_yaw_for_long_axis(ax) for ax in axes]


def _all_wall_bins(wall: WallPlane) -> list[float]:
    return _wall_align_bins(wall, "")


def _wall_align_subjects(edges: list[dict[str, str]]) -> set[str]:
    return {
        str(e.get("subject") or "")
        for e in edges
        if str(e.get("relation") or "") in WALL_ALIGN_RELATIONS and e.get("subject")
    }


def _faces_target_of(edges: list[dict[str, str]], subject_id: str) -> str:
    for e in edges:
        if str(e.get("relation") or "") != "faces":
            continue
        if str(e.get("subject") or "") == subject_id:
            return str(e.get("target") or "")
    return ""


_SUPPORT_WALK_RELS = frozenset({"on", "on_top_of", "supported_by", "hang"})
_WORLD_SIDE_NORMALS = {
    "pos_y": [0.0, 1.0],
    "neg_y": [0.0, -1.0],
    "pos_x": [1.0, 0.0],
    "neg_x": [-1.0, 0.0],
}
_WORLD_SIDE_CANDS = ("pos_y", "pos_x", "neg_x", "neg_y")


def _support_parent_id(iid: str, edges: list[dict[str, str]]) -> str:
    for e in edges:
        if str(e.get("subject") or "") != iid:
            continue
        if str(e.get("relation") or "") not in _SUPPORT_WALK_RELS:
            continue
        tgt = str(e.get("target") or "")
        if tgt:
            return tgt
    return ""


def _parallel_to_wall_axis(
    box: PoseBox,
    edges: list[dict[str, str]],
    boxes: dict[str, PoseBox],
    walls: dict[str, WallPlane],
) -> list[float] | None:
    for e in edges:
        if str(e.get("subject") or "") != box.instance_id:
            continue
        if str(e.get("relation") or "") != "parallel_to":
            continue
        wall = _resolve_wall(str(e.get("target") or ""), boxes, walls)
        if wall is not None:
            return _unit([wall.inward_normal[0], wall.inward_normal[1]])
    return None


def _target_front_axis(
    tgt: PoseBox,
    edges: list[dict[str, str]],
    boxes: dict[str, PoseBox],
    walls: dict[str, WallPlane],
) -> list[float]:
    hit = _parallel_to_wall_axis(tgt, edges, boxes, walls)
    if hit is not None:
        return hit
    seen = {tgt.instance_id}
    cur_id = _support_parent_id(tgt.instance_id, edges)
    while cur_id and cur_id not in seen:
        seen.add(cur_id)
        wall = walls.get(cur_id)
        if wall is not None:
            return _unit([wall.inward_normal[0], wall.inward_normal[1]])
        parent = boxes.get(cur_id)
        if parent is None or _is_shell_box(parent):
            break
        hit = _parallel_to_wall_axis(parent, edges, boxes, walls)
        if hit is not None:
            return hit
        cur_id = _support_parent_id(cur_id, edges)
    return _local_plus_y_world(tgt.yaw_deg)[:2]


def _has_faces_axis(
    box: PoseBox,
    edges: list[dict[str, str]],
    boxes: dict[str, PoseBox],
) -> bool:
    if not _is_round_table(box):
        return False
    tgt_id = _faces_target_of(edges, box.instance_id)
    if not tgt_id:
        return False
    tgt = boxes.get(tgt_id)
    return tgt is not None and not _is_shell_box(tgt)


def project_faces_axis(subj: PoseBox, tgt: PoseBox, axis_xy: list[float]) -> None:
    ax = _unit([axis_xy[0], axis_xy[1]])
    if abs(ax[0]) < 1e-9 and abs(ax[1]) < 1e-9:
        return
    rel = [subj.position[0] - tgt.position[0], subj.position[1] - tgt.position[1]]
    along = rel[0] * ax[0] + rel[1] * ax[1]
    if abs(along) < 1e-6:
        along = 1.0
    subj.position[0] = tgt.position[0] + along * ax[0]
    subj.position[1] = tgt.position[1] + along * ax[1]


def plane_from_hang_support(support: PoseBox) -> WallPlane | None:
    """Mount plane = support front face (local +Y), inward into the room."""
    if str(support.support_class or "") == "ceiling":
        return None
    inward = _local_plus_y_world(support.yaw_deg)
    if abs(inward[0]) < 1e-6 and abs(inward[1]) < 1e-6:
        return None
    thick = hang_thickness(support)
    point = [
        support.position[0] + inward[0] * 0.5 * thick,
        support.position[1] + inward[1] * 0.5 * thick,
        support.position[2] + 0.5 * float(support.size_wdh[2]),
    ]
    return WallPlane(support.instance_id, point, inward)


def resolve_hang_plane(
    tgt_id: str,
    boxes: dict[str, PoseBox],
    walls: dict[str, WallPlane],
) -> WallPlane | None:
    if tgt_id in walls:
        return walls[tgt_id]
    support = boxes.get(tgt_id)
    if support is None:
        return None
    return plane_from_hang_support(support)


def project_hang(box: PoseBox, wall: WallPlane) -> None:
    n = _unit(wall.inward_normal)
    # Push the back face (opposite inward) onto the wall + inset.
    # Bottom-center is `position`; back is -n * (thickness/2).
    depth = hang_thickness(box)
    center_xy = [box.position[0], box.position[1]]
    wall_xy = [wall.point[0], wall.point[1]]
    nxy = _unit([n[0], n[1]])
    if abs(nxy[0]) < 1e-9 and abs(nxy[1]) < 1e-9:
        box.lock_normal = True
        return
    # Signed distance of center to wall plane (inward positive = inside room).
    rel = [center_xy[0] - wall_xy[0], center_xy[1] - wall_xy[1]]
    dist = rel[0] * nxy[0] + rel[1] * nxy[1]
    # Want the back face at inset: center should be at inset + depth/2 along inward.
    target = HANG_INSET + 0.5 * depth
    delta = target - dist
    box.position[0] += delta * nxy[0]
    box.position[1] += delta * nxy[1]
    box.yaw_deg = _yaw_from_inward(n)
    box.lock_normal = True
    box.lock_yaw = True
    if box.locked_inward is None:
        box.locked_inward = list(nxy)


def _thickness_along_xy_normal(box: PoseBox, nxy: list[float]) -> float:
    """World thickness of the box along a unit XY wall inward."""
    yaw = math.radians(float(box.yaw_deg))
    ex = [math.cos(yaw), math.sin(yaw)]
    ey = [-math.sin(yaw), math.cos(yaw)]
    w = float(box.size_wdh[0])
    d = float(box.size_wdh[1])
    return abs(_dot(ex, nxy)) * w + abs(_dot(ey, nxy)) * d


def project_against(box: PoseBox, wall: WallPlane, *, set_yaw: bool = True) -> None:
    """Snap a floor-standing box so its back is flush to the wall.

    Unlike hang, Z is left alone (on-floor still applies). Thickness is the
    furniture extent along the wall normal (D after yaw), not min(W, D).
    """
    nxy = _unit([wall.inward_normal[0], wall.inward_normal[1]])
    if abs(nxy[0]) < 1e-9 and abs(nxy[1]) < 1e-9:
        box.lock_normal = True
        return
    if set_yaw:
        box.yaw_deg = _yaw_from_inward(wall.inward_normal)
    depth = _thickness_along_xy_normal(box, nxy)
    if depth <= 1e-9:
        depth = max(float(box.size_wdh[1]), 0.01)
    center_xy = [box.position[0], box.position[1]]
    wall_xy = [wall.point[0], wall.point[1]]
    rel = [center_xy[0] - wall_xy[0], center_xy[1] - wall_xy[1]]
    dist = rel[0] * nxy[0] + rel[1] * nxy[1]
    target = AGAINST_INSET + 0.5 * depth
    delta = target - dist
    box.position[0] += delta * nxy[0]
    box.position[1] += delta * nxy[1]
    box.lock_normal = True
    box.lock_yaw = True
    if box.locked_inward is None:
        box.locked_inward = list(nxy)


def _host_wall_for_faces(
    box: PoseBox,
    edges: list[dict[str, str]],
    boxes: dict[str, PoseBox],
    walls: dict[str, WallPlane],
) -> WallPlane | None:
    for e in edges:
        if str(e.get("subject") or "") != box.instance_id:
            continue
        if str(e.get("relation") or "") != "parallel_to":
            continue
        wall = _resolve_wall(str(e.get("target") or ""), boxes, walls)
        if wall is not None:
            return wall
    seen = {box.instance_id}
    cur_id = _support_parent_id(box.instance_id, edges)
    while cur_id and cur_id not in seen:
        seen.add(cur_id)
        if cur_id in walls:
            return walls[cur_id]
        parent = boxes.get(cur_id)
        if parent is None or _is_shell_box(parent):
            break
        for e in edges:
            if str(e.get("subject") or "") != parent.instance_id:
                continue
            if str(e.get("relation") or "") != "parallel_to":
                continue
            wall = _resolve_wall(str(e.get("target") or ""), boxes, walls)
            if wall is not None:
                return wall
        cur_id = _support_parent_id(cur_id, edges)
    return None


def _faces_want_yaw(
    subj: PoseBox,
    tgt_id: str,
    boxes: dict[str, PoseBox],
    walls: dict[str, WallPlane],
    edges: list[dict[str, str]] | None = None,
) -> float | None:
    """Yaw so subject front points at a wall or another object's center."""
    tgt = boxes.get(tgt_id)
    wall = _resolve_wall(tgt_id, boxes, walls)
    tgt_is_shell = tgt is not None and str(tgt.support_class or "") in SHELL_SUPPORT_CLASSES
    use_wall = wall is not None and (tgt is None or tgt_is_shell)
    if use_wall:
        nxy = _unit([wall.inward_normal[0], wall.inward_normal[1]])
        return _yaw_from_inward([-nxy[0], -nxy[1], 0.0])
    if tgt is None:
        return None
    if edges:
        host_wall = _host_wall_for_faces(subj, edges, boxes, walls)
        if host_wall is None and not _is_shell_box(tgt):
            host_wall = _host_wall_for_faces(tgt, edges, boxes, walls)
        if host_wall is not None:
            bins = _all_wall_bins(host_wall)
            want_dir = [
                tgt.position[0] - subj.position[0],
                tgt.position[1] - subj.position[1],
            ]
            return _pick_yaw_bin_facing(bins, want_dir)
    dx = tgt.position[0] - subj.position[0]
    dy = tgt.position[1] - subj.position[1]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return None
    return _yaw_from_inward([dx, dy, 0.0])


def _faces_target_is_lateral(
    subj: PoseBox,
    tgt_id: str,
    boxes: dict[str, PoseBox],
    walls: dict[str, WallPlane],
    edges: list[dict[str, str]] | None = None,
) -> bool:
    """True when the target is almost purely image-left/right of the subject."""
    tgt = boxes.get(tgt_id)
    wall = _resolve_wall(tgt_id, boxes, walls)
    tgt_is_shell = tgt is not None and str(tgt.support_class or "") in SHELL_SUPPORT_CLASSES
    use_wall = wall is not None and (tgt is None or tgt_is_shell)
    if use_wall or tgt is None:
        return False
    if edges:
        if _host_wall_for_faces(subj, edges, boxes, walls) is not None:
            return False
        if not _is_shell_box(tgt) and _host_wall_for_faces(tgt, edges, boxes, walls) is not None:
            return False
    dx = tgt.position[0] - subj.position[0]
    dy = tgt.position[1] - subj.position[1]
    return abs(dx) > FACES_LATERAL_RATIO * abs(dy)


def support_is_floor_cover(support: PoseBox) -> bool:
    if str(support.support_class or "") in SHELL_SUPPORT_CLASSES:
        return False
    if is_floor_cover_text(support.instance_id):
        return True
    h = float(support.size_wdh[2]) if len(support.size_wdh) > 2 else 0.0
    w = float(support.size_wdh[0]) if support.size_wdh else 0.0
    d = float(support.size_wdh[1]) if len(support.size_wdh) > 1 else 0.0
    return h <= COVER_Z_MAX and min(w, d) >= COVER_MIN_SPAN


def project_faces(box: PoseBox, want_yaw: float) -> None:
    box.yaw_deg = float(want_yaw)
    box.lock_yaw = True


def _pick_yaw_bin(bins: list[float], current_yaw: float) -> float:
    return min(bins, key=lambda yaw: abs(_ang_diff_deg(yaw, current_yaw)))


def _pick_yaw_bin_facing(bins: list[float], want_dir: list[float]) -> float:
    wx, wy = float(want_dir[0]), float(want_dir[1])
    if abs(wx) < 1e-9 and abs(wy) < 1e-9:
        return bins[0]

    def _score(yaw: float) -> float:
        front = _local_plus_y_world(yaw)
        return -(front[0] * wx + front[1] * wy)

    return min(bins, key=_score)


def _project_wall_align(
    boxes: dict[str, PoseBox],
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane],
) -> None:
    for e in edges:
        rel = str(e.get("relation") or "")
        if rel not in WALL_ALIGN_RELATIONS:
            continue
        subj = boxes.get(str(e.get("subject") or ""))
        if subj is None or _is_shell_box(subj):
            continue
        wall = _resolve_wall(str(e.get("target") or ""), boxes, walls)
        if wall is None:
            continue
        faces_tgt = _faces_target_of(edges, subj.instance_id)
        if faces_tgt:
            bins = _all_wall_bins(wall)
            tgt = boxes.get(faces_tgt)
            if tgt is not None:
                want = [
                    tgt.position[0] - subj.position[0],
                    tgt.position[1] - subj.position[1],
                ]
                subj.yaw_deg = _pick_yaw_bin_facing(bins, want)
            else:
                subj.yaw_deg = _pick_yaw_bin(bins, subj.yaw_deg)
        else:
            bins = _wall_align_bins(wall, rel)
            subj.yaw_deg = _pick_yaw_bin(bins, subj.yaw_deg)
        subj.lock_yaw = True


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _angular_span(angles: list[float]) -> float:
    if len(angles) <= 1:
        return 0.0
    wrapped = sorted(a % (2.0 * math.pi) for a in angles)
    gaps = [
        (wrapped[(i + 1) % len(wrapped)] - wrapped[i]) % (2.0 * math.pi)
        for i in range(len(wrapped))
    ]
    return (2.0 * math.pi) - max(gaps)


def _spread_angles(angles: list[float]) -> list[float]:
    n = len(angles)
    if n <= 1:
        return list(angles)
    order = sorted(range(n), key=lambda i: angles[i] % (2.0 * math.pi))
    if n == 2:
        a0, a1 = angles[order[0]], angles[order[1]]
        mid = math.atan2(math.sin(a0) + math.sin(a1), math.cos(a0) + math.cos(a1))
        placed = [mid + 0.5 * math.pi, mid - 0.5 * math.pi]
        out = list(angles)
        out[order[0]], out[order[1]] = placed[0], placed[1]
        return out
    start = angles[order[0]]
    step = 2.0 * math.pi / n
    out = list(angles)
    for k, idx in enumerate(order):
        out[idx] = start + k * step
    return out


def _project_surround_round(hub: PoseBox, members: list[PoseBox]) -> list[str]:
    moved: list[str] = []
    if not members:
        return moved
    hub_r = 0.5 * max(float(hub.size_wdh[0]), float(hub.size_wdh[1]))
    radii: list[float] = []
    angles: list[float] = []
    for member in members:
        dx = member.position[0] - hub.position[0]
        dy = member.position[1] - hub.position[1]
        dist = math.hypot(dx, dy)
        mem_r = 0.5 * max(float(member.size_wdh[0]), float(member.size_wdh[1]))
        radii.append(max(dist, hub_r + mem_r + ORDER_GAP_M))
        angles.append(math.atan2(dy, dx) if dist > 1e-9 else 0.0)
    radius = max(_median(radii), hub_r + ORDER_GAP_M)
    if _angular_span(angles) < SURROUND_MIN_SPAN_RAD:
        angles = _spread_angles(angles)
    for member, ang in zip(members, angles):
        member.position[0] = hub.position[0] + radius * math.cos(ang)
        member.position[1] = hub.position[1] + radius * math.sin(ang)
        want = _faces_want_yaw(member, hub.instance_id, {hub.instance_id: hub, member.instance_id: member}, {})
        if want is None:
            want = _yaw_from_inward(
                [hub.position[0] - member.position[0], hub.position[1] - member.position[1], 0.0]
            )
        member.yaw_deg = float(want)
        member.lock_yaw = True
        moved.append(member.instance_id)
    return moved


def _rect_side_normal(hub: PoseBox, side: str) -> list[float]:
    front = _local_plus_y_world(hub.yaw_deg)
    right = _local_plus_x_world(hub.yaw_deg)
    if side == "back":
        return [-front[0], -front[1]]
    if side == "right":
        return [right[0], right[1]]
    if side == "left":
        return [-right[0], -right[1]]
    return [front[0], front[1]]


def _hub_side_for_world_dir(hub: PoseBox, world_dir: list[float]) -> str:
    best = "front"
    best_dot = -1e9
    for side in ("front", "back", "left", "right"):
        nxy = _rect_side_normal(hub, side)
        score = nxy[0] * world_dir[0] + nxy[1] * world_dir[1]
        if score > best_dot:
            best_dot = score
            best = side
    return best


def _rel_world_side(rel: str, *, member_is_subject: bool) -> str | None:
    if member_is_subject:
        return {
            "in_front_of": "pos_y",
            "behind": "neg_y",
            "left_of": "pos_x",
            "right_of": "neg_x",
        }.get(rel)
    return {
        "behind": "pos_y",
        "in_front_of": "neg_y",
        "left_of": "neg_x",
        "right_of": "pos_x",
    }.get(rel)


def _order_world_sides(
    member: PoseBox,
    hub: PoseBox,
    edges: list[dict[str, str]],
) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for e in edges:
        rel = str(e.get("relation") or "")
        subj = str(e.get("subject") or "")
        tgt = str(e.get("target") or "")
        side: str | None = None
        if subj == member.instance_id and tgt == hub.instance_id:
            side = _rel_world_side(rel, member_is_subject=True)
        elif subj == hub.instance_id and tgt == member.instance_id:
            side = _rel_world_side(rel, member_is_subject=False)
        if side and side not in seen:
            seen.add(side)
            found.append(side)
    return found


def _member_order_vote(member: PoseBox, edges: list[dict[str, str]]) -> list[float]:
    """World XY vote from this member's order edges to other objects."""
    inverse = {
        "left_of": "right_of",
        "right_of": "left_of",
        "in_front_of": "behind",
        "behind": "in_front_of",
    }
    dirs = {
        "left_of": [1.0, 0.0],
        "right_of": [-1.0, 0.0],
        "in_front_of": [0.0, 1.0],
        "behind": [0.0, -1.0],
    }
    vote = [0.0, 0.0]
    for edge in edges:
        rel = str(edge.get("relation") or "")
        if rel not in dirs:
            continue
        subj = str(edge.get("subject") or "")
        tgt = str(edge.get("target") or "")
        if subj == member.instance_id:
            own = rel
        elif tgt == member.instance_id:
            own = inverse[rel]
        else:
            continue
        step = dirs[own]
        vote[0] += step[0]
        vote[1] += step[1]
    return vote


def _voted_free_side(
    member: PoseBox,
    hub: PoseBox,
    edges: list[dict[str, str]],
    used: set[str],
) -> str:
    """Unused world side that best matches pairwise order votes."""
    vote = _member_order_vote(member, edges)
    if abs(vote[0]) < 1e-9 and abs(vote[1]) < 1e-9:
        return _fallback_rect_side(member, hub, single=False, used=used)
    rel = [member.position[0] - hub.position[0], member.position[1] - hub.position[1]]
    best = ""
    best_key = (-1e9, -1e9)
    for name, nxy in _WORLD_SIDE_NORMALS.items():
        if name in used:
            continue
        score = vote[0] * nxy[0] + vote[1] * nxy[1]
        geom = rel[0] * nxy[0] + rel[1] * nxy[1]
        if (score, geom) > best_key:
            best_key = (score, geom)
            best = name
    if best:
        return best
    return _fallback_rect_side(member, hub, single=False, used=used)


def _fallback_rect_side(
    member: PoseBox,
    hub: PoseBox,
    *,
    single: bool,
    used: set[str],
) -> str:
    if single:
        return "hub_front"
    best = "pos_y"
    best_dot = -1e9
    found = False
    rel = [member.position[0] - hub.position[0], member.position[1] - hub.position[1]]
    for name, nxy in _WORLD_SIDE_NORMALS.items():
        if name in used:
            continue
        score = rel[0] * nxy[0] + rel[1] * nxy[1]
        if score > best_dot:
            best_dot = score
            best = name
            found = True
    if found:
        return best
    for cand in _WORLD_SIDE_CANDS:
        if cand not in used:
            return cand
    return best


def _side_outward(hub: PoseBox, side: str) -> list[float]:
    if side == "hub_front":
        return _rect_side_normal(hub, "front")
    return list(_WORLD_SIDE_NORMALS.get(side) or _WORLD_SIDE_NORMALS["pos_y"])


def _surround_want_yaw(
    member: PoseBox,
    hub: PoseBox,
    edges: list[dict[str, str]],
    boxes: dict[str, PoseBox],
    walls: dict[str, WallPlane],
    inward_xy: list[float],
) -> float:
    faces_tgt = _faces_target_of(edges, member.instance_id)
    want: float | None = None
    if faces_tgt and faces_tgt != hub.instance_id:
        want = _faces_want_yaw(member, faces_tgt, boxes, walls, edges)
    if want is None:
        want = _yaw_from_inward([inward_xy[0], inward_xy[1], 0.0])
    return float(want)


def _inward_of_sides(hub: PoseBox, sides: list[str]) -> list[float]:
    inward = [0.0, 0.0]
    for side in sides:
        nxy = _side_outward(hub, side)
        inward[0] -= nxy[0]
        inward[1] -= nxy[1]
    if abs(inward[0]) < 1e-9 and abs(inward[1]) < 1e-9:
        return [0.0, -1.0]
    return inward


def _contact_dist(member: PoseBox, hub: PoseBox, nxy: list[float]) -> float:
    return (
        0.5 * _thickness_along_xy_normal(hub, nxy)
        + 0.5 * _thickness_along_xy_normal(member, nxy)
        + ORDER_GAP_M
    )


def _pair_order_rel(
    member: PoseBox,
    other: PoseBox,
    edges: list[dict[str, str]],
) -> str | None:
    """How `member` sits relative to `other` on an order edge, if one exists."""
    inverse = {
        "left_of": "right_of",
        "right_of": "left_of",
        "in_front_of": "behind",
        "behind": "in_front_of",
    }
    for e in edges:
        rel = str(e.get("relation") or "")
        if rel not in inverse:
            continue
        subj = str(e.get("subject") or "")
        tgt = str(e.get("target") or "")
        if subj == member.instance_id and tgt == other.instance_id:
            return rel
        if subj == other.instance_id and tgt == member.instance_id:
            return inverse[rel]
    return None


def _tangent_sort_key(
    member: PoseBox,
    peers: list[PoseBox],
    hub: PoseBox,
    edges: list[dict[str, str]],
    txy: list[float],
) -> tuple[float, float]:
    score = 0.0
    for other in peers:
        if other.instance_id == member.instance_id:
            continue
        rel = _pair_order_rel(member, other, edges)
        if rel == "left_of":
            score += txy[0]
        elif rel == "right_of":
            score -= txy[0]
        elif rel == "in_front_of":
            score += txy[1]
        elif rel == "behind":
            score -= txy[1]
    rel_xy = [
        member.position[0] - hub.position[0],
        member.position[1] - hub.position[1],
    ]
    along = rel_xy[0] * txy[0] + rel_xy[1] * txy[1]
    return (score, along)


def _seat_on_side(
    member: PoseBox,
    hub: PoseBox,
    side: str,
    *,
    along: float,
) -> list[float]:
    nxy = _unit(_side_outward(hub, side))
    txy = _wall_tangent(nxy)
    dist = _contact_dist(member, hub, nxy)
    member.position[0] = hub.position[0] + dist * nxy[0] + along * txy[0]
    member.position[1] = hub.position[1] + dist * nxy[1] + along * txy[1]
    return nxy


def _place_on_world_side(member: PoseBox, hub: PoseBox, side: str) -> list[float]:
    nxy = _unit(_side_outward(hub, side))
    txy = _wall_tangent(nxy)
    rel = [member.position[0] - hub.position[0], member.position[1] - hub.position[1]]
    along = rel[0] * txy[0] + rel[1] * txy[1]
    hub_half_t = 0.5 * _thickness_along_xy_normal(hub, txy)
    along = _clamp(along, -hub_half_t, hub_half_t)
    return _seat_on_side(member, hub, side, along=along)


def _spread_on_world_side(
    members: list[PoseBox],
    hub: PoseBox,
    side: str,
    edges: list[dict[str, str]],
) -> None:
    nxy = _unit(_side_outward(hub, side))
    txy = _wall_tangent(nxy)
    ordered = sorted(
        members,
        key=lambda box: _tangent_sort_key(box, members, hub, edges, txy),
    )
    extents = [0.5 * _thickness_along_xy_normal(box, txy) for box in ordered]
    span = sum(2.0 * ext for ext in extents) + ORDER_GAP_M * max(len(ordered) - 1, 0)
    cursor = -0.5 * span
    for box, ext in zip(ordered, extents):
        _seat_on_side(box, hub, side, along=cursor + ext)
        cursor += 2.0 * ext + ORDER_GAP_M


def _restore_side_gap(member: PoseBox, hub: PoseBox, side: str) -> None:
    nxy = _unit(_side_outward(hub, side))
    txy = _wall_tangent(nxy)
    rel = [member.position[0] - hub.position[0], member.position[1] - hub.position[1]]
    along = rel[0] * txy[0] + rel[1] * txy[1]
    _seat_on_side(member, hub, side, along=along)


def _assign_rect_sides(
    hub: PoseBox,
    members: list[PoseBox],
    edges: list[dict[str, str]],
    boxes: dict[str, PoseBox],
    walls: dict[str, WallPlane],
) -> tuple[dict[str, list[PoseBox]], list[str]]:
    """Claim ordered sides first. Sideless members vote onto a free side."""
    moved: list[str] = []
    used: set[str] = set()
    single = len(members) == 1
    direct: list[tuple[PoseBox, str]] = []
    sideless: list[PoseBox] = []
    for member in members:
        sides = _order_world_sides(member, hub, edges)
        if len(sides) >= 2:
            member.yaw_deg = _surround_want_yaw(
                member, hub, edges, boxes, walls, _inward_of_sides(hub, sides)
            )
            member.lock_yaw = True
            used.update(sides)
            moved.append(member.instance_id)
            continue
        if len(sides) == 1:
            direct.append((member, sides[0]))
            used.add(sides[0])
        else:
            sideless.append(member)
    seated: dict[str, list[PoseBox]] = {}

    def _take(member: PoseBox, side: str) -> None:
        nxy = _unit(_side_outward(hub, side))
        member.yaw_deg = _surround_want_yaw(
            member, hub, edges, boxes, walls, [-nxy[0], -nxy[1]]
        )
        member.lock_yaw = True
        used.add(side)
        seated.setdefault(side, []).append(member)
        moved.append(member.instance_id)

    for member, side in direct:
        _take(member, side)
    for member in sideless:
        if single:
            side = _fallback_rect_side(member, hub, single=True, used=used)
        else:
            side = _voted_free_side(member, hub, edges, used)
        _take(member, side)
    return seated, moved


def _project_surround_rect(
    hub: PoseBox,
    members: list[PoseBox],
    edges: list[dict[str, str]],
    boxes: dict[str, PoseBox],
    walls: dict[str, WallPlane],
) -> list[str]:
    seated, moved = _assign_rect_sides(hub, members, edges, boxes, walls)
    for side, group in seated.items():
        if len(group) == 1:
            _place_on_world_side(group[0], hub, side)
        else:
            _spread_on_world_side(group, hub, side, edges)
    return moved


def _surround_members(
    boxes: dict[str, PoseBox], group: dict[str, Any]
) -> list[PoseBox]:
    out: list[PoseBox] = []
    for raw_id in group.get("members") or []:
        member = boxes.get(str(raw_id or ""))
        if member is None or _is_shell_box(member):
            continue
        out.append(member)
    return out


def _restore_surround_gaps(
    boxes: dict[str, PoseBox],
    groups: list[dict[str, Any]],
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane],
) -> None:
    """Push single-side surround members back to contact. Corners stay put."""
    for group in groups or []:
        if str(group.get("kind") or "") != "surround":
            continue
        hub = boxes.get(str(group.get("hub") or ""))
        if hub is None or _is_shell_box(hub) or hub_is_round(hub):
            continue
        members = _surround_members(boxes, group)
        if not members:
            continue
        seated, _moved = _assign_rect_sides(hub, members, edges, boxes, walls)
        for side, group_members in seated.items():
            for member in group_members:
                _restore_side_gap(member, hub, side)


def _shell_floor(boxes: dict[str, PoseBox]) -> PoseBox | None:
    for box in boxes.values():
        if str(box.support_class or "") == "floor":
            return box
    return None


def _floor_center_span(member: PoseBox, floor: PoseBox) -> tuple[float, float, float, float] | None:
    fmin, fmax = _aabb(floor)
    hx = 0.5 * _thickness_along_xy_normal(member, [1.0, 0.0])
    hy = 0.5 * _thickness_along_xy_normal(member, [0.0, 1.0])
    lo_x = fmin[0] + hx + ON_XY_INSET
    hi_x = fmax[0] - hx - ON_XY_INSET
    lo_y = fmin[1] + hy + ON_XY_INSET
    hi_y = fmax[1] - hy - ON_XY_INSET
    if lo_x > hi_x or lo_y > hi_y:
        return None
    return lo_x, hi_x, lo_y, hi_y


def _overflow_along_side(
    member: PoseBox,
    side: str,
    span: tuple[float, float, float, float],
) -> float:
    lo_x, hi_x, lo_y, hi_y = span
    x, y = float(member.position[0]), float(member.position[1])
    normal = _WORLD_SIDE_NORMALS.get(side)
    if normal is None:
        return 0.0
    if normal[1] > 0.5:
        return y - hi_y
    if normal[1] < -0.5:
        return lo_y - y
    if normal[0] > 0.5:
        return x - hi_x
    if normal[0] < -0.5:
        return lo_x - x
    return 0.0


def _reseat_buckets(
    hub: PoseBox,
    seated: dict[str, list[PoseBox]],
    edges: list[dict[str, str]],
) -> None:
    for side, group_members in seated.items():
        if len(group_members) >= 2:
            _spread_on_world_side(group_members, hub, side, edges)
        else:
            _restore_side_gap(group_members[0], hub, side)


def _fit_surround_inside_floor(
    boxes: dict[str, PoseBox],
    groups: list[dict[str, Any]],
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane],
) -> None:
    """Shift a hub back when contact seats fall outside the floor, then reseat."""
    floor = _shell_floor(boxes)
    if floor is None:
        return
    for group in groups or []:
        if str(group.get("kind") or "") != "surround":
            continue
        hub = boxes.get(str(group.get("hub") or ""))
        if hub is None or _is_shell_box(hub) or hub_is_round(hub):
            continue
        members = _surround_members(boxes, group)
        if not members:
            continue
        seated, _moved = _assign_rect_sides(hub, members, edges, boxes, walls)
        if not seated:
            continue
        _reseat_buckets(hub, seated, edges)
        shift = [0.0, 0.0]
        for side, group_members in seated.items():
            nxy = _unit(_side_outward(hub, side))
            overflow = 0.0
            for member in group_members:
                span = _floor_center_span(member, floor)
                if span is None:
                    continue
                overflow = max(overflow, _overflow_along_side(member, side, span))
            if overflow > 1e-6:
                shift[0] -= overflow * nxy[0]
                shift[1] -= overflow * nxy[1]
        if abs(shift[0]) < 1e-9 and abs(shift[1]) < 1e-9:
            continue
        hub.position[0] += shift[0]
        hub.position[1] += shift[1]
        _reseat_buckets(hub, seated, edges)


def _lock_plain_surround_hubs(
    boxes: dict[str, PoseBox],
    groups: list[dict[str, Any]],
    edges: list[dict[str, str]],
) -> None:
    """Keep a square surround hub at its current yaw when nothing else sets it."""
    aligned = _wall_align_subjects(edges)
    for group in groups or []:
        if str(group.get("kind") or "") != "surround":
            continue
        hub = boxes.get(str(group.get("hub") or ""))
        if hub is None or _is_shell_box(hub) or hub_is_round(hub):
            continue
        if _faces_target_of(edges, hub.instance_id):
            continue
        if hub.instance_id in aligned:
            continue
        hub.lock_yaw = True


def _project_symmetric(
    about: PoseBox,
    members: list[PoseBox],
    edges: list[dict[str, str]],
    boxes: dict[str, PoseBox],
    walls: dict[str, WallPlane],
) -> list[str]:
    if len(members) < 2:
        return []
    left, right = members[0], members[1]
    axis = _target_front_axis(about, edges, boxes, walls)
    ax = _unit([axis[0], axis[1]])
    px, py = -ax[1], ax[0]
    def _decomp(box: PoseBox) -> tuple[float, float]:
        rel = [box.position[0] - about.position[0], box.position[1] - about.position[1]]
        return rel[0] * ax[0] + rel[1] * ax[1], rel[0] * px + rel[1] * py

    along_a, perp_a = _decomp(left)
    along_b, perp_b = _decomp(right)
    along = 0.5 * (along_a + along_b)
    mag = 0.5 * (abs(perp_a) + abs(perp_b))
    if mag < 1e-6:
        mag = 0.5 * (
            0.5 * max(float(left.size_wdh[0]), float(left.size_wdh[1]))
            + 0.5 * max(float(right.size_wdh[0]), float(right.size_wdh[1]))
            + ORDER_GAP_M
        )
    if perp_a <= perp_b:
        new_a, new_b = -mag, mag
    else:
        new_a, new_b = mag, -mag
    left.position[0] = about.position[0] + along * ax[0] + new_a * px
    left.position[1] = about.position[1] + along * ax[1] + new_a * py
    right.position[0] = about.position[0] + along * ax[0] + new_b * px
    right.position[1] = about.position[1] + along * ax[1] + new_b * py
    return [left.instance_id, right.instance_id]


def _project_groups(
    boxes: dict[str, PoseBox],
    groups: list[dict[str, Any]],
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane],
) -> list[str]:
    moved: list[str] = []
    for group in groups or []:
        kind = str(group.get("kind") or "")
        members_ids = [str(x) for x in (group.get("members") or []) if str(x)]
        member_boxes = [
            boxes[mid]
            for mid in members_ids
            if mid in boxes and not _is_shell_box(boxes[mid])
        ]
        if kind == "surround":
            hub = boxes.get(str(group.get("hub") or ""))
            if hub is None or _is_shell_box(hub) or not member_boxes:
                continue
            if hub_is_round(hub):
                moved.extend(_project_surround_round(hub, member_boxes))
            else:
                moved.extend(
                    _project_surround_rect(hub, member_boxes, edges, boxes, walls)
                )
        elif kind == "symmetric":
            about = boxes.get(str(group.get("about") or ""))
            if about is None or _is_shell_box(about) or len(member_boxes) < 2:
                continue
            moved.extend(
                _project_symmetric(about, member_boxes[:2], edges, boxes, walls)
            )
    return moved


def _axis_locked(box: PoseBox, axis: int) -> bool:
    if not box.lock_normal:
        return False
    inward = box.locked_inward
    if inward is None:
        return True
    nxy = _unit([inward[0], inward[1]])
    axis_vec = [1.0, 0.0] if axis == 0 else [0.0, 1.0]
    return abs(nxy[0] * axis_vec[0] + nxy[1] * axis_vec[1]) >= ORDER_LOCK_ALIGN


def _order_subject_delta(subj: PoseBox, tgt: PoseBox, rel: str) -> tuple[int, float] | None:
    """Axis and subject translation that would satisfy the AABB order gap."""
    smin, smax = _aabb(subj)
    tmin, tmax = _aabb(tgt)
    if rel == "left_of":
        viol = (tmax[0] + ORDER_GAP_M) - smin[0]
        return (0, viol) if viol > 1e-9 else None
    if rel == "right_of":
        viol = (smax[0] + ORDER_GAP_M) - tmin[0]
        return (0, -viol) if viol > 1e-9 else None
    if rel == "in_front_of":
        viol = (tmax[1] + ORDER_GAP_M) - smin[1]
        return (1, viol) if viol > 1e-9 else None
    if rel == "behind":
        viol = (smax[1] + ORDER_GAP_M) - tmin[1]
        return (1, -viol) if viol > 1e-9 else None
    return None


def project_order(subj: PoseBox, tgt: PoseBox, rel: str) -> dict[str, set[int]]:
    """Translate along one axis so the AABB order gap holds. Does not change yaw."""
    hit = _order_subject_delta(subj, tgt, rel)
    if hit is None:
        return {}
    axis, subj_delta = hit
    if _axis_locked(subj, axis):
        if _axis_locked(tgt, axis):
            return {}
        tgt.position[axis] -= subj_delta
        return {tgt.instance_id: {axis}}
    subj.position[axis] += subj_delta
    return {subj.instance_id: {axis}}


def _project_order_edges(
    boxes: dict[str, PoseBox],
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane],
) -> dict[str, set[int]]:
    moved: dict[str, set[int]] = {}
    for _ in range(2):
        for e in edges:
            rel = str(e.get("relation") or "")
            if rel not in ORDER_RELS:
                continue
            subj = boxes.get(str(e.get("subject") or ""))
            tgt_id = str(e.get("target") or "")
            tgt = boxes.get(tgt_id)
            if subj is None or tgt is None or tgt_id in walls:
                continue
            if _is_shell_box(subj) or _is_shell_box(tgt):
                continue
            if rel in {"left_of", "right_of"} and _share_wall(
                subj.instance_id, tgt_id, edges, walls
            ):
                continue
            if rel in {"in_front_of", "behind"} and _has_faces_axis(subj, edges, boxes):
                continue
            for iid, axes in project_order(subj, tgt, rel).items():
                moved.setdefault(iid, set()).update(axes)
    return moved


def _clamp_center_on_span(
    center: float,
    support_min: float,
    support_max: float,
    half_extent: float,
    inset: float = ON_XY_INSET,
) -> float:
    """Keep the subject's XY center over the support top.

    If the subject is larger than the support (minus inset), sit on the
    support center so the AABBs still overlap as much as possible.
    """
    lo = support_min + half_extent + inset
    hi = support_max - half_extent - inset
    if lo > hi:
        return 0.5 * (support_min + support_max)
    return _clamp(center, lo, hi)


def project_on(subject: PoseBox, support: PoseBox) -> None:
    smin, smax = _aabb(support)
    if not subject.lock_normal and not support_is_floor_cover(support):
        amin, amax = _aabb(subject)
        hx = 0.5 * (amax[0] - amin[0])
        hy = 0.5 * (amax[1] - amin[1])
        subject.position[0] = _clamp_center_on_span(
            subject.position[0], smin[0], smax[0], hx
        )
        subject.position[1] = _clamp_center_on_span(
            subject.position[1], smin[1], smax[1], hy
        )
    subject.position[2] = smax[2]


def project_inside(subject: PoseBox, container: PoseBox) -> None:
    cmin, cmax = _aabb(container)
    w, d, h = subject.size_wdh
    subject.position[0] = _clamp(subject.position[0], cmin[0] + 0.5 * w, cmax[0] - 0.5 * w)
    subject.position[1] = _clamp(subject.position[1], cmin[1] + 0.5 * d, cmax[1] - 0.5 * d)
    subject.position[2] = _clamp(subject.position[2], cmin[2], max(cmin[2], cmax[2] - h))


def _primary_pairs(
    edges: list[dict[str, str]],
) -> dict[str, tuple[str, str]]:
    """subject → (relation, target) for primary support."""
    out: dict[str, tuple[str, str]] = {}
    for e in edges:
        rel = str(e.get("relation") or "")
        if rel not in {"on", "hang", "inside", "float", "on_top_of", "supported_by"}:
            continue
        if rel in {"on_top_of", "supported_by"}:
            rel = "on"
        subj = str(e.get("subject") or "")
        tgt = str(e.get("target") or "")
        if subj and tgt:
            out[subj] = (rel, tgt)
    return out


def _against_pairs(
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane] | None = None,
) -> list[tuple[str, str]]:
    """Ordered (subject, wall_id) for tight wall contact. First wall per subject sets yaw.

    next_to a wall (≤10 cm) is the public relation; against is accepted as a leftover alias.
    """
    walls = walls or {}
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for e in edges:
        rel = str(e.get("relation") or "")
        subj = str(e.get("subject") or "")
        tgt = str(e.get("target") or "")
        if not subj or not tgt:
            continue
        if rel == "against" or (rel == "next_to" and tgt in walls):
            key = (subj, tgt)
            if key in seen:
                continue
            seen.add(key)
            out.append(key)
    return out


def _wall_ids_of(
    iid: str,
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane],
) -> set[str]:
    hits: set[str] = set()
    for e in edges:
        if str(e.get("subject") or "") != iid:
            continue
        rel = str(e.get("relation") or "")
        tgt = str(e.get("target") or "")
        if tgt not in walls:
            continue
        if rel in {"next_to", "against", "parallel_to"}:
            hits.add(tgt)
    return hits


def _share_wall(
    a: str,
    b: str,
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane],
) -> bool:
    return bool(_wall_ids_of(a, edges, walls) & _wall_ids_of(b, edges, walls))


def _skip_collision(
    a: str, b: str, primary: dict[str, tuple[str, str]], boxes: dict[str, PoseBox]
) -> bool:
    for iid in (a, b):
        sc = str((boxes.get(iid).support_class if boxes.get(iid) else "") or "")
        if sc in {"wall", "floor", "ceiling"}:
            return True
    for subj, (rel, tgt) in primary.items():
        pair = {subj, tgt}
        if {a, b} != pair:
            continue
        if rel in {"inside", "on", "hang"}:
            return True
    return False


def _xy_bbox_gap(a: PoseBox, b: PoseBox) -> float:
    return max(_xy_signed_gap(a, b), 0.0)


def _face_gap_to_wall(box: PoseBox, wall: WallPlane) -> float:
    nxy = _unit([wall.inward_normal[0], wall.inward_normal[1]])
    rel_xy = [box.position[0] - wall.point[0], box.position[1] - wall.point[1]]
    dist = rel_xy[0] * nxy[0] + rel_xy[1] * nxy[1]
    depth = _thickness_along_xy_normal(box, nxy)
    return dist - 0.5 * max(depth, 0.01)


def _room_limits(boxes: dict[str, PoseBox], walls: dict[str, WallPlane]) -> RoomLimits:
    """Floor-slab top and ceiling-slab bottom. XY limits are the wall planes."""
    del walls  # XY uses WallPlane inward gaps at project / energy time.
    z_floor: float | None = None
    z_ceil: float | None = None
    for box in boxes.values():
        sc = str(box.support_class or "")
        if sc == "floor":
            top = float(box.position[2]) + max(float(box.size_wdh[2]), 0.0)
            z_floor = top if z_floor is None else max(z_floor, top)
        elif sc == "ceiling":
            bot = float(box.position[2])
            z_ceil = bot if z_ceil is None else min(z_ceil, bot)
    return RoomLimits(z_floor=z_floor, z_ceil=z_ceil)


def project_in_room(
    box: PoseBox,
    limits: RoomLimits,
    walls: dict[str, WallPlane],
) -> None:
    """Hard-clamp a non-shell box into the room shell (Z/H always; XY unless hang-locked)."""
    if str(box.support_class or "") in SHELL_SUPPORT_CLASSES:
        return
    z_floor = limits.z_floor
    z_ceil = limits.z_ceil
    h = float(box.size_wdh[2])
    if z_floor is not None and z_ceil is not None:
        span = z_ceil - z_floor
        if h > span:
            h = max(span, 0.01)
            box.size_wdh[2] = h
    z = float(box.position[2])
    if z_floor is not None and z_ceil is not None:
        box.position[2] = _clamp(z, z_floor, z_ceil - h)
    elif z_ceil is not None:
        box.position[2] = min(z, z_ceil - h)
    elif z_floor is not None:
        box.position[2] = max(z, z_floor)
    if box.lock_normal:
        return
    for wall in walls.values():
        gap = _face_gap_to_wall(box, wall)
        if gap >= 0.0:
            continue
        nxy = _unit([wall.inward_normal[0], wall.inward_normal[1]])
        push = -gap
        box.position[0] += push * nxy[0]
        box.position[1] += push * nxy[1]


def _resolve_wall(tgt_id: str, boxes: dict[str, PoseBox], walls: dict[str, WallPlane]) -> WallPlane | None:
    wall = walls.get(tgt_id)
    if wall is not None:
        return wall
    return resolve_hang_plane(tgt_id, boxes, walls)


def energy(
    boxes: dict[str, PoseBox],
    init: dict[str, PoseBox],
    *,
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane],
    groups: list[dict[str, Any]] | None = None,
) -> dict[str, float]:
    primary = _primary_pairs(edges)
    e_init = 0.0
    for iid, box in boxes.items():
        src = init.get(iid)
        if src is None:
            continue
        dx = box.position[0] - src.position[0]
        dy = box.position[1] - src.position[1]
        dz = box.position[2] - src.position[2]
        e_init += dx * dx + dy * dy + dz * dz
        if box.lock_normal or box.lock_yaw or src.lock_normal or src.lock_yaw:
            continue
        e_init += ALPHA_YAW * (_ang_diff_deg(box.yaw_deg, src.yaw_deg) ** 2) / (R_YAW_DEG ** 2)

    e_rel = 0.0
    first_against: dict[str, str] = {}
    for subj_id, wall_id in _against_pairs(edges, walls):
        first_against.setdefault(subj_id, wall_id)
    for e in edges:
        subj = boxes.get(str(e.get("subject") or ""))
        tgt_id = str(e.get("target") or "")
        rel = str(e.get("relation") or "")
        if subj is None:
            continue
        if rel == "hang":
            wall = resolve_hang_plane(tgt_id, boxes, walls)
            if wall is not None:
                nxy = _unit([wall.inward_normal[0], wall.inward_normal[1]])
                rel_xy = [
                    subj.position[0] - wall.point[0],
                    subj.position[1] - wall.point[1],
                ]
                dist = rel_xy[0] * nxy[0] + rel_xy[1] * nxy[1]
                target = HANG_INSET + 0.5 * hang_thickness(subj)
                e_rel += _hinge(abs(dist - target) - 0.02)
                want = _yaw_from_inward(wall.inward_normal)
                e_rel += _hinge(abs(_ang_diff_deg(subj.yaw_deg, want)) - WALL_YAW_ALIGN_DEG)
                continue
        if rel == "against":
            wall = walls.get(tgt_id)
            if wall is None:
                wall = resolve_hang_plane(tgt_id, boxes, walls)
            if wall is not None:
                nxy = _unit([wall.inward_normal[0], wall.inward_normal[1]])
                rel_xy = [
                    subj.position[0] - wall.point[0],
                    subj.position[1] - wall.point[1],
                ]
                dist = rel_xy[0] * nxy[0] + rel_xy[1] * nxy[1]
                depth = _thickness_along_xy_normal(subj, nxy)
                target = AGAINST_INSET + 0.5 * max(depth, 0.01)
                e_rel += _hinge(abs(dist - target) - 0.02)
                if tgt_id == first_against.get(str(e.get("subject") or "")):
                    want = _yaw_from_inward(wall.inward_normal)
                    e_rel += _hinge(abs(_ang_diff_deg(subj.yaw_deg, want)) - WALL_YAW_ALIGN_DEG)
                continue
        tgt = boxes.get(tgt_id)
        tgt_is_shell = tgt is not None and str(tgt.support_class or "") in SHELL_SUPPORT_CLASSES
        if tgt_is_shell and rel in {
            "left_of",
            "right_of",
            "in_front_of",
            "behind",
            "above",
            "below",
        }:
            continue
        if rel in WALL_ALIGN_RELATIONS:
            wall = _resolve_wall(tgt_id, boxes, walls)
            if wall is None:
                continue
            bins = _wall_align_bins(wall, rel)
            miss = min(abs(_ang_diff_deg(subj.yaw_deg, yaw)) for yaw in bins)
            e_rel += _hinge(miss - WALL_YAW_ALIGN_DEG)
            continue
        if rel in {"next_to", "close_to", "near", "faces"}:
            wall = _resolve_wall(tgt_id, boxes, walls)
            use_wall = wall is not None and (tgt is None or tgt_is_shell)
            if rel in {"next_to", "close_to", "near"}:
                max_gap = proximity_max_gap_m(rel) or NEAR_MAX_GAP_M
                if use_wall:
                    e_rel += _hinge(_face_gap_to_wall(subj, wall) - max_gap)
                    continue
                if tgt is None:
                    continue
                gap = _xy_signed_gap(subj, tgt)
                e_rel += _hinge(gap - max_gap)
                cover_zone = rel in {"near", "close_to"} and support_is_floor_cover(tgt)
                if not cover_zone:
                    e_rel += _overlap_xy_area(subj, tgt)
                continue
            # faces
            if (
                not use_wall
                and tgt is not None
                and _is_round_table(subj)
                and not _is_shell_box(tgt)
            ):
                axis = _target_front_axis(tgt, edges, boxes, walls)
                perp = [-axis[1], axis[0]]
                rel_xy = [
                    subj.position[0] - tgt.position[0],
                    subj.position[1] - tgt.position[1],
                ]
                lat = abs(rel_xy[0] * perp[0] + rel_xy[1] * perp[1])
                e_rel += _hinge(lat - FACES_AXIS_LATERAL_M)
                continue
            if use_wall:
                nxy = _unit([wall.inward_normal[0], wall.inward_normal[1]])
                want = _yaw_from_inward([-nxy[0], -nxy[1], 0.0])
            elif tgt is not None:
                want = _yaw_from_inward(
                    [
                        tgt.position[0] - subj.position[0],
                        tgt.position[1] - subj.position[1],
                        0.0,
                    ]
                )
            else:
                continue
            e_rel += _hinge(abs(_ang_diff_deg(subj.yaw_deg, want)) - WALL_YAW_ALIGN_DEG)
            continue
        if tgt is None:
            continue
        if rel in {"on", "on_top_of", "supported_by"}:
            smin, smax = _aabb(tgt)
            amin, amax = _aabb(subj)
            gap = abs(subj.position[2] - smax[2])
            e_rel += _hinge(gap - ON_EPS)
            if not support_is_floor_cover(tgt):
                ox = min(amax[0], smax[0]) - max(amin[0], smin[0])
                oy = min(amax[1], smax[1]) - max(amin[1], smin[1])
                e_rel += _hinge(ON_XY_INSET - ox) + _hinge(ON_XY_INSET - oy)
        elif rel == "inside":
            smin, smax = _aabb(subj)
            cmin, cmax = _aabb(tgt)
            e_rel += _hinge(cmin[0] - smin[0]) + _hinge(smax[0] - cmax[0])
            e_rel += _hinge(cmin[1] - smin[1]) + _hinge(smax[1] - cmax[1])
            e_rel += _hinge(cmin[2] - smin[2]) + _hinge(smax[2] - cmax[2])
        elif rel in {"left_of", "right_of", "in_front_of", "behind", "above", "below"}:
            if rel in {"left_of", "right_of"} and _share_wall(
                str(e.get("subject") or ""), tgt_id, edges, walls
            ):
                continue
            if rel in {"in_front_of", "behind"} and _has_faces_axis(subj, edges, boxes):
                continue
            sc, tc = subj.position, tgt.position
            smin, smax = _aabb(subj)
            tmin, tmax = _aabb(tgt)
            if rel == "left_of":
                e_rel += _hinge((tmax[0] + ORDER_GAP_M) - smin[0])
            elif rel == "right_of":
                e_rel += _hinge((smax[0] + ORDER_GAP_M) - tmin[0])
            elif rel == "in_front_of":
                e_rel += _hinge((tmax[1] + ORDER_GAP_M) - smin[1])
            elif rel == "behind":
                e_rel += _hinge((smax[1] + ORDER_GAP_M) - tmin[1])
            elif rel == "above":
                e_rel += _hinge(0.01 - (sc[2] - tc[2]))
            elif rel == "below":
                e_rel += _hinge(0.01 - (tc[2] - sc[2]))
            if rel in REL_NO_OVERLAP:
                e_rel += _overlap_xy_area(subj, tgt)

    for group in groups or []:
        kind = str(group.get("kind") or "")
        member_ids = [str(x) for x in (group.get("members") or []) if str(x)]
        member_boxes = [
            boxes[mid] for mid in member_ids if mid in boxes and not _is_shell_box(boxes[mid])
        ]
        if kind == "surround":
            hub = boxes.get(str(group.get("hub") or ""))
            if hub is None or _is_shell_box(hub) or not member_boxes:
                continue
            if hub_is_round(hub):
                angles = [
                    math.atan2(
                        m.position[1] - hub.position[1],
                        m.position[0] - hub.position[0],
                    )
                    for m in member_boxes
                ]
                span = _angular_span(angles)
                if len(member_boxes) >= 2 and span < SURROUND_MIN_SPAN_RAD:
                    e_rel += (SURROUND_MIN_SPAN_RAD - span) ** 2
                for member in member_boxes:
                    want = _yaw_from_inward(
                        [
                            hub.position[0] - member.position[0],
                            hub.position[1] - member.position[1],
                            0.0,
                        ]
                    )
                    e_rel += _hinge(abs(_ang_diff_deg(member.yaw_deg, want)) - WALL_YAW_ALIGN_DEG)
            else:
                single = len(member_boxes) == 1
                used: set[str] = set()
                for member in member_boxes:
                    sides = _order_world_sides(member, hub, edges)
                    if len(sides) >= 2:
                        want = _surround_want_yaw(
                            member,
                            hub,
                            edges,
                            boxes,
                            walls,
                            _inward_of_sides(hub, sides),
                        )
                        used.update(sides)
                    else:
                        if len(sides) == 1:
                            side = sides[0]
                        else:
                            side = _fallback_rect_side(
                                member, hub, single=single, used=used
                            )
                        nxy = _unit(_side_outward(hub, side))
                        rel_xy = [
                            member.position[0] - hub.position[0],
                            member.position[1] - hub.position[1],
                        ]
                        proj = rel_xy[0] * nxy[0] + rel_xy[1] * nxy[1]
                        need = (
                            0.5 * _thickness_along_xy_normal(hub, nxy)
                            + 0.5 * _thickness_along_xy_normal(member, nxy)
                        )
                        e_rel += _hinge(need - proj)
                        want = _surround_want_yaw(
                            member, hub, edges, boxes, walls, [-nxy[0], -nxy[1]]
                        )
                        used.add(side)
                    e_rel += _hinge(
                        abs(_ang_diff_deg(member.yaw_deg, want)) - WALL_YAW_ALIGN_DEG
                    )
        elif kind == "symmetric" and len(member_boxes) >= 2:
            about = boxes.get(str(group.get("about") or ""))
            if about is None or _is_shell_box(about):
                continue
            axis = _target_front_axis(about, edges, boxes, walls)
            ax = _unit([axis[0], axis[1]])
            px, py = -ax[1], ax[0]
            perps = []
            for member in member_boxes[:2]:
                rel_xy = [
                    member.position[0] - about.position[0],
                    member.position[1] - about.position[1],
                ]
                perps.append(rel_xy[0] * px + rel_xy[1] * py)
            e_rel += (0.5 * (perps[0] + perps[1])) ** 2
            e_rel += (abs(perps[0]) - abs(perps[1])) ** 2

    e_col = 0.0
    ids = list(boxes.keys())
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            if _skip_collision(a, b, primary, boxes):
                continue
            e_col += _overlap_volume(boxes[a], boxes[b]) + _overlap_xy_area(boxes[a], boxes[b])

    limits = _room_limits(boxes, walls)
    e_bound = 0.0
    for box in boxes.values():
        if str(box.support_class or "") in SHELL_SUPPORT_CLASSES:
            continue
        z = float(box.position[2])
        h = float(box.size_wdh[2])
        if limits.z_ceil is not None:
            e_bound += _hinge((z + h) - limits.z_ceil)
        if limits.z_floor is not None:
            e_bound += _hinge(limits.z_floor - z)
        for wall in walls.values():
            e_bound += _hinge(-_face_gap_to_wall(box, wall))

    total = (
        LAMBDA_REL * e_rel
        + LAMBDA_BOUND * e_bound
        + LAMBDA_INIT * e_init
        + LAMBDA_COL * e_col
    )
    return {"total": total, "rel": e_rel, "bound": e_bound, "init": e_init, "col": e_col}


def _hang_inward_xy(
    iid: str,
    boxes: dict[str, PoseBox],
    walls: dict[str, WallPlane],
    primary: dict[str, tuple[str, str]],
) -> list[float]:
    box = boxes.get(iid)
    if box is not None and box.locked_inward is not None:
        n = _unit([box.locked_inward[0], box.locked_inward[1]])
        if abs(n[0]) > 1e-9 or abs(n[1]) > 1e-9:
            return [n[0], n[1]]
    tgt = (primary.get(iid) or (None, None))[1]
    if tgt and tgt in walls:
        return _unit([walls[tgt].inward_normal[0], walls[tgt].inward_normal[1]])
    if tgt and tgt in boxes:
        n = _local_plus_y_world(boxes[tgt].yaw_deg)
        if abs(n[0]) > 1e-9 or abs(n[1]) > 1e-9:
            return [n[0], n[1]]
    return [0.0, 1.0]


def _copy_box(box: PoseBox) -> PoseBox:
    return PoseBox(
        instance_id=box.instance_id,
        position=list(box.position),
        size_wdh=list(box.size_wdh),
        yaw_deg=float(box.yaw_deg),
        support_class=box.support_class,
        lock_normal=box.lock_normal,
        locked_inward=list(box.locked_inward) if box.locked_inward is not None else None,
        lock_yaw=box.lock_yaw,
    )


def _lateral_faces_subjects(
    boxes: dict[str, PoseBox],
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane],
) -> set[str]:
    skip: set[str] = set()
    aligned = _wall_align_subjects(edges)
    for e in edges:
        if str(e.get("relation") or "") != "faces":
            continue
        sid = str(e.get("subject") or "")
        tgt_id = str(e.get("target") or "")
        subj = boxes.get(sid)
        if subj is None or not tgt_id:
            continue
        if sid in aligned or _is_round_table(subj):
            continue
        if _faces_target_is_lateral(subj, tgt_id, boxes, walls, edges):
            skip.add(sid)
    return skip


def _project_support(
    boxes: dict[str, PoseBox],
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane],
) -> None:
    """Hang / against / on / inside. Re-run after order so children follow hosts."""
    primary = _primary_pairs(edges)
    for iid, (rel, tgt) in primary.items():
        box = boxes.get(iid)
        if box is None or _is_shell_box(box):
            continue
        if rel == "hang" and tgt in walls:
            project_hang(box, walls[tgt])
    for _ in range(2):
        for iid, (rel, tgt) in primary.items():
            box = boxes.get(iid)
            if box is None or _is_shell_box(box) or rel != "hang" or tgt in walls:
                continue
            plane = resolve_hang_plane(tgt, boxes, walls)
            if plane is not None:
                project_hang(box, plane)
    yaw_set: set[str] = set()
    for subj, tgt in _against_pairs(edges, walls):
        box = boxes.get(subj)
        if box is None or _is_shell_box(box):
            continue
        wall = walls.get(tgt)
        if wall is None:
            wall = resolve_hang_plane(tgt, boxes, walls)
        if wall is None:
            continue
        project_against(box, wall, set_yaw=subj not in yaw_set)
        yaw_set.add(subj)
    for iid, (rel, tgt) in primary.items():
        box = boxes.get(iid)
        support = boxes.get(tgt)
        if box is None or support is None or _is_shell_box(box):
            continue
        if rel == "on":
            project_on(box, support)
        elif rel == "inside":
            project_inside(box, support)


def _surround_hub_of(
    member_id: str, groups: list[dict[str, Any]] | None
) -> str:
    for group in groups or []:
        if str(group.get("kind") or "") != "surround":
            continue
        members = [str(x) for x in (group.get("members") or []) if str(x)]
        if member_id in members:
            return str(group.get("hub") or "")
    return ""


def _project_faces_edges(
    boxes: dict[str, PoseBox],
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane],
    skip_faces_lock: set[str] | None,
    *,
    axis_only: bool = False,
    ignore_lock_yaw: bool = False,
    groups: list[dict[str, Any]] | None = None,
) -> list[str]:
    moved: list[str] = []
    for e in edges:
        if str(e.get("relation") or "") != "faces":
            continue
        subj = boxes.get(str(e.get("subject") or ""))
        tgt_id = str(e.get("target") or "")
        tgt = boxes.get(tgt_id)
        if subj is None or not tgt_id or _is_shell_box(subj):
            continue
        if subj.lock_normal:
            continue
        if _is_round_table(subj) and tgt is not None and not _is_shell_box(tgt):
            axis = _target_front_axis(tgt, edges, boxes, walls)
            project_faces_axis(subj, tgt, axis)
            moved.append(subj.instance_id)
            continue
        if axis_only:
            continue
        if subj.lock_yaw and not ignore_lock_yaw:
            continue
        if skip_faces_lock and str(e.get("subject") or "") in skip_faces_lock:
            continue
        if ignore_lock_yaw and tgt_id == _surround_hub_of(subj.instance_id, groups):
            continue
        want = _faces_want_yaw(subj, tgt_id, boxes, walls, edges)
        if want is not None and not _faces_target_is_lateral(
            subj, tgt_id, boxes, walls, edges
        ):
            project_faces(subj, want)
    return moved


def _project_tree(
    boxes: dict[str, PoseBox],
    *,
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane],
    skip_faces_lock: set[str] | None = None,
    groups: list[dict[str, Any]] | None = None,
) -> dict[str, set[int]]:
    order_moved: dict[str, set[int]] = {}
    groups = groups or []
    del skip_faces_lock
    for _ in range(2):
        skip = _lateral_faces_subjects(boxes, edges, walls)
        _project_support(boxes, edges, walls)
        _project_wall_align(boxes, edges, walls)
        for iid in _project_faces_edges(boxes, edges, walls, skip):
            order_moved.setdefault(iid, set()).update({0, 1})
        for iid, axes in _project_order_edges(boxes, edges, walls).items():
            order_moved.setdefault(iid, set()).update(axes)
        for iid in _project_faces_edges(
            boxes, edges, walls, skip, axis_only=True
        ):
            order_moved.setdefault(iid, set()).update({0, 1})
        for iid in _project_groups(boxes, groups, edges, walls):
            order_moved.setdefault(iid, set()).update({0, 1})
        for iid, axes in _project_order_edges(boxes, edges, walls).items():
            order_moved.setdefault(iid, set()).update(axes)
        _restore_surround_gaps(boxes, groups, edges, walls)
        skip = _lateral_faces_subjects(boxes, edges, walls)
        for iid in _project_faces_edges(
            boxes,
            edges,
            walls,
            skip,
            ignore_lock_yaw=True,
            groups=groups,
        ):
            order_moved.setdefault(iid, set()).update({0, 1})
    _project_support(boxes, edges, walls)
    limits = _room_limits(boxes, walls)
    for box in boxes.values():
        if _is_shell_box(box):
            continue
        project_in_room(box, limits, walls)
    _fit_surround_inside_floor(boxes, groups, edges, walls)
    return order_moved


def _perturb(
    boxes: dict[str, PoseBox],
    init: dict[str, PoseBox],
    rng: random.Random,
    walls: dict[str, WallPlane],
    primary: dict[str, tuple[str, str]],
    *,
    fixed_ids: set[str] | None = None,
    xy_radius: float = R_XY,
) -> dict[str, PoseBox]:
    out = {k: _copy_box(v) for k, v in boxes.items()}
    fixed_ids = fixed_ids or set()
    for iid, box in out.items():
        src = init.get(iid) or box
        if _is_shell_box(box) or iid in fixed_ids:
            continue
        if box.lock_normal:
            # REST3D: hang is fixed in the wall normal; allow small tangent + height.
            n = _hang_inward_xy(iid, out, walls, primary)
            tx, ty = -n[1], n[0]
            t = rng.uniform(-PERTURB_XY, PERTURB_XY)
            box.position[0] += t * tx
            box.position[1] += t * ty
            box.position[2] += rng.uniform(-0.04, 0.04)
        else:
            box.position[0] += rng.gauss(0.0, PERTURB_XY)
            box.position[1] += rng.gauss(0.0, PERTURB_XY)
            box.position[2] += rng.gauss(0.0, 0.02)
            if not box.lock_yaw:
                box.yaw_deg += rng.gauss(0.0, 0.2 * R_YAW_DEG)
        apply_trust_region(box, src, xy_radius=xy_radius)
    return out


def _restore_fixed(
    boxes: dict[str, PoseBox],
    fixed: dict[str, PoseBox],
) -> None:
    for iid, src in fixed.items():
        if iid in boxes:
            boxes[iid] = _copy_box(src)


def _clamp_to_initial_xy(
    boxes: dict[str, PoseBox],
    init: dict[str, PoseBox],
    *,
    fixed_ids: set[str],
    xy_radius: float,
    yaw_radius: float,
) -> None:
    for iid, box in boxes.items():
        if iid in fixed_ids or _is_shell_box(box):
            continue
        src = init.get(iid)
        if src is not None:
            apply_trust_region(box, src, xy_radius=xy_radius)
            box.yaw_deg = src.yaw_deg + _clamp(
                _ang_diff_deg(box.yaw_deg, src.yaw_deg),
                -abs(float(yaw_radius)),
                abs(float(yaw_radius)),
            )


def refine_layout(
    boxes: dict[str, PoseBox],
    *,
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane] | None = None,
    groups: list[dict[str, Any]] | None = None,
    seed: int = RNG_SEED,
    fixed_ids: set[str] | None = None,
    preserve_xy_init: bool = False,
    xy_radius: float = R_XY,
    yaw_radius: float = R_YAW_DEG,
    search_iters: int = SEARCH_ITERS,
    search_pop: int = SEARCH_POP,
) -> tuple[dict[str, PoseBox], dict[str, float]]:
    """Two-phase refine: tree projection then trust-region search around init."""
    walls = walls or {}
    groups = groups or []
    fixed_ids = set(fixed_ids or ())
    init = {k: _copy_box(v) for k, v in boxes.items()}
    current = {k: _copy_box(v) for k, v in boxes.items()}
    canonicalize_hang_boxes(init, edges)
    canonicalize_hang_boxes(current, edges)
    fixed = {iid: _copy_box(current[iid]) for iid in fixed_ids if iid in current}
    _lock_plain_surround_hubs(current, groups, edges)
    primary = _primary_pairs(edges)
    skip_faces_lock = _lateral_faces_subjects(init, edges, walls)
    order_moved = _project_tree(
        current,
        edges=edges,
        walls=walls,
        skip_faces_lock=skip_faces_lock,
        groups=groups,
    )
    for iid, box in current.items():
        src = init.get(iid)
        if src is None or _is_shell_box(box):
            continue
        z_clamped = abs(box.position[2] - src.position[2]) > 1e-9
        h_clipped = abs(float(box.size_wdh[2]) - float(src.size_wdh[2])) > 1e-9
        if box.lock_normal:
            # Wall contact owns height/yaw, but hierarchy-safe callers retain
            # the VLM XY prior instead of silently recentering after a snap.
            if preserve_xy_init:
                src.position[2] = float(box.position[2])
            else:
                src.position = list(box.position)
            if not preserve_xy_init:
                src.yaw_deg = box.yaw_deg
            src.lock_normal = True
            src.lock_yaw = True
            if h_clipped:
                src.size_wdh = list(box.size_wdh)
        else:
            rel_tgt = primary.get(iid)
            if rel_tgt and rel_tgt[0] == "on":
                # Support contact owns Z. Hierarchy-safe callers keep the VLM
                # XY as the protected prior instead of rebasing after graph
                # projections.
                if preserve_xy_init:
                    src.position[2] = float(box.position[2])
                else:
                    src.position = list(box.position)
            elif not preserve_xy_init:
                for axis in order_moved.get(iid, ()):
                    src.position[axis] = float(box.position[axis])
            if box.lock_yaw:
                src.yaw_deg = box.yaw_deg
                src.lock_yaw = True
            if z_clamped:
                src.position[2] = float(box.position[2])
            if h_clipped:
                src.size_wdh = list(box.size_wdh)
            apply_trust_region(box, src, xy_radius=xy_radius)
    _restore_fixed(current, fixed)
    if preserve_xy_init:
        _clamp_to_initial_xy(
            current,
            init,
            fixed_ids=fixed_ids,
            xy_radius=xy_radius,
            yaw_radius=yaw_radius,
        )
    _project_tree(
        current,
        edges=edges,
        walls=walls,
        skip_faces_lock=skip_faces_lock,
        groups=groups,
    )
    _restore_fixed(current, fixed)
    if preserve_xy_init:
        _clamp_to_initial_xy(
            current,
            init,
            fixed_ids=fixed_ids,
            xy_radius=xy_radius,
            yaw_radius=yaw_radius,
        )
    best = {k: _copy_box(v) for k, v in current.items()}
    best_e = energy(best, init, edges=edges, walls=walls, groups=groups)
    rng = random.Random(seed)
    for _ in range(max(0, int(search_iters))):
        for _j in range(max(0, int(search_pop))):
            cand = _perturb(
                best,
                init,
                rng,
                walls,
                primary,
                fixed_ids=fixed_ids,
                xy_radius=xy_radius,
            )
            _project_tree(
                cand,
                edges=edges,
                walls=walls,
                skip_faces_lock=skip_faces_lock,
                groups=groups,
            )
            _restore_fixed(cand, fixed)
            if preserve_xy_init:
                _clamp_to_initial_xy(
                    cand,
                    init,
                    fixed_ids=fixed_ids,
                    xy_radius=xy_radius,
                    yaw_radius=yaw_radius,
                )
            e = energy(cand, init, edges=edges, walls=walls, groups=groups)
            if e["total"] < best_e["total"]:
                best = cand
                best_e = e
    return best, best_e


def _subset_groups(
    groups: list[dict[str, Any]],
    allowed: set[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for group in groups:
        anchor_key = "hub" if group.get("hub") else "about"
        anchor = str(group.get(anchor_key) or "")
        if anchor not in allowed:
            continue
        members = [str(iid) for iid in group.get("members") or [] if str(iid) in allowed]
        if not members:
            continue
        out.append({**group, anchor_key: anchor, "members": members})
    return out


def _subset_edges(
    edges: list[dict[str, str]],
    allowed: set[str],
) -> list[dict[str, str]]:
    return [
        edge
        for edge in edges
        if str(edge.get("subject") or "") in allowed
        and str(edge.get("target") or "") in allowed
    ]


def _top_host(
    iid: str,
    parents: dict[str, tuple[str, str]],
    host_ids: set[str],
) -> str:
    cur = iid
    seen: set[str] = set()
    while cur and cur not in seen:
        if cur in host_ids:
            return cur
        seen.add(cur)
        cur = str((parents.get(cur) or ("", ""))[1] or "")
    return ""


def _needs_xy_recovery(
    boxes: dict[str, PoseBox],
    *,
    walls: dict[str, WallPlane],
) -> bool:
    """Use only hard geometric failures to expand the XY trust region.

    Dense graph relation disagreement is intentionally excluded: relation
    count is not evidence that a strong model's initial layout is bad.
    """
    hard = energy(boxes, boxes, edges=[], walls=walls, groups=[])
    movable = max(1, len([box for box in boxes.values() if not _is_shell_box(box)]))
    # Mild perspective overlap is common in dense VLM layouts. Recovery is
    # reserved for unmistakable geometric failure, not any non-zero penalty.
    bound_limit = max(4.0, 0.5 * movable)
    collision_limit = max(8.0, 0.75 * movable)
    return hard["bound"] > bound_limit or hard["col"] > collision_limit


def _propagate_host_delta(
    boxes: dict[str, PoseBox],
    *,
    original_host: PoseBox,
    refined_host: PoseBox,
    descendant_ids: set[str],
) -> None:
    delta_yaw = math.radians(refined_host.yaw_deg - original_host.yaw_deg)
    c = math.cos(delta_yaw)
    s = math.sin(delta_yaw)
    for iid in sorted(descendant_ids):
        child = boxes.get(iid)
        if child is None:
            continue
        dx = child.position[0] - original_host.position[0]
        dy = child.position[1] - original_host.position[1]
        child.position[0] = refined_host.position[0] + c * dx - s * dy
        child.position[1] = refined_host.position[1] + s * dx + c * dy
        child.position[2] += refined_host.position[2] - original_host.position[2]
        child.yaw_deg += math.degrees(delta_yaw)


def refine_layout_hierarchical(
    boxes: dict[str, PoseBox],
    *,
    edges: list[dict[str, str]],
    walls: dict[str, WallPlane] | None = None,
    groups: list[dict[str, Any]] | None = None,
    host_ids: set[str] | frozenset[str],
    seed: int = RNG_SEED,
    sanitize_root_xy: float = 0.25,
    recovery_root_xy: float = 1.50,
    sanitize_child_xy: float = 0.20,
    recovery_child_xy: float = 0.75,
    sanitize_root_yaw: float = 15.0,
    recovery_root_yaw: float = 45.0,
    sanitize_child_yaw: float = 20.0,
    recovery_child_yaw: float = 45.0,
) -> tuple[dict[str, PoseBox], dict[str, float]]:
    """Refine roots first, then independent descendant clusters.

    Existing projection and search rules are reused, but dense child relations
    cannot push roots or unrelated parent clusters.  A strong initial layout
    receives a small trust region; hard overlap/bounds failures opt into the
    wider recovery radius used for weak layouts.
    """
    walls = walls or {}
    groups = groups or []
    original = {iid: _copy_box(box) for iid, box in boxes.items()}
    result = {iid: _copy_box(box) for iid, box in boxes.items()}
    shell_ids = {iid for iid, box in boxes.items() if _is_shell_box(box)}
    hosts = {str(iid) for iid in host_ids if str(iid) in boxes and str(iid) not in shell_ids}
    if not hosts:
        return refine_layout(
            boxes,
            edges=edges,
            walls=walls,
            groups=groups,
            seed=seed,
            preserve_xy_init=True,
        )

    root_allowed = shell_ids | hosts
    root_boxes = {iid: _copy_box(boxes[iid]) for iid in sorted(root_allowed)}
    root_edges = _subset_edges(edges, root_allowed)
    root_groups = _subset_groups(groups, root_allowed)
    root_recovery = _needs_xy_recovery(root_boxes, walls=walls)
    root_radius = recovery_root_xy if root_recovery else sanitize_root_xy
    if not root_recovery:
        # In sanitize mode, secondary root-root evidence is diagnostic rather
        # than a hard projector. Keep structural support and shell contact;
        # dense ordering/groups are enabled only for genuine recovery.
        root_edges = [
            edge
            for edge in root_edges
            if str(edge.get("relation") or "") in {"on", "hang", "inside", "float"}
            or str(edge.get("target") or "") in shell_ids
        ]
        root_groups = []
    refined_roots, _root_energy = refine_layout(
        root_boxes,
        edges=root_edges,
        walls=walls,
        groups=root_groups,
        seed=seed,
        preserve_xy_init=True,
        xy_radius=root_radius,
        yaw_radius=recovery_root_yaw if root_recovery else sanitize_root_yaw,
        search_iters=SEARCH_ITERS if root_recovery else 0,
    )
    for iid in sorted(hosts):
        if iid in refined_roots:
            result[iid] = _copy_box(refined_roots[iid])

    parents = _primary_pairs(edges)
    descendants_by_host: dict[str, set[str]] = {iid: set() for iid in sorted(hosts)}
    for iid in sorted(boxes):
        if iid in shell_ids or iid in hosts:
            continue
        root = _top_host(iid, parents, hosts)
        if root:
            descendants_by_host[root].add(iid)

    for host_id, descendants in descendants_by_host.items():
        if not descendants:
            continue
        _propagate_host_delta(
            result,
            original_host=original[host_id],
            refined_host=result[host_id],
            descendant_ids=descendants,
        )
        cluster_ids = shell_ids | {host_id} | descendants
        cluster_boxes = {iid: _copy_box(result[iid]) for iid in sorted(cluster_ids)}
        cluster_edges = _subset_edges(edges, cluster_ids)
        cluster_groups = _subset_groups(groups, cluster_ids)
        child_radius = (
            recovery_child_xy
            if _needs_xy_recovery(cluster_boxes, walls=walls)
            else sanitize_child_xy
        )
        child_recovery = child_radius == recovery_child_xy
        fixed_ids = shell_ids | {host_id}
        refined_cluster, _cluster_energy = refine_layout(
            cluster_boxes,
            edges=cluster_edges,
            walls=walls,
            groups=cluster_groups,
            seed=seed,
            fixed_ids=fixed_ids,
            preserve_xy_init=True,
            xy_radius=child_radius,
            yaw_radius=recovery_child_yaw if child_recovery else sanitize_child_yaw,
        )
        for iid in sorted(descendants):
            if iid in refined_cluster:
                result[iid] = _copy_box(refined_cluster[iid])

    # Keep unparented non-shell objects usable without letting them alter roots.
    for iid in sorted(boxes):
        result.setdefault(iid, _copy_box(boxes[iid]))
    final_energy = energy(result, original, edges=edges, walls=walls, groups=groups)
    return result, final_energy


def boxes_from_estimates(
    estimates: list[dict[str, Any]],
    *,
    tree_classes: dict[str, str] | None = None,
) -> dict[str, PoseBox]:
    tree_classes = tree_classes or {}
    out: dict[str, PoseBox] = {}
    for row in estimates:
        iid = str(row.get("instance_id") or "").strip()
        if not iid:
            continue
        pos = list(row.get("position_xyz") or [0.0, 0.0, 0.0])
        while len(pos) < 3:
            pos.append(0.0)
        size = list(row.get("size_wdh") or [0.4, 0.4, 0.4])
        while len(size) < 3:
            size.append(0.4)
        out[iid] = PoseBox(
            instance_id=iid,
            position=[float(pos[0]), float(pos[1]), float(pos[2])],
            size_wdh=[float(size[0]), float(size[1]), float(size[2])],
            yaw_deg=float(row.get("yaw_deg") or 0.0),
            support_class=str(tree_classes.get(iid) or row.get("category") or "gravity"),
        )
    return out


def estimates_from_boxes(boxes: dict[str, PoseBox]) -> list[dict[str, Any]]:
    rows = []
    for box in boxes.values():
        rows.append(
            {
                "instance_id": box.instance_id,
                "position_xyz": [round(x, 4) for x in box.position],
                "size_wdh": [round(x, 4) for x in box.size_wdh],
                "yaw_deg": round(float(box.yaw_deg), 2),
            }
        )
    return rows


def walls_from_payload(raw: Any) -> dict[str, WallPlane]:
    out: dict[str, WallPlane] = {}
    rows = raw if isinstance(raw, list) else (raw or {}).get("walls") or []
    for row in rows:
        if not isinstance(row, dict):
            continue
        iid = str(row.get("instance_id") or "").strip()
        if not iid:
            continue
        pt = list(row.get("point") or row.get("position_xyz") or [0.0, 0.0, 1.2])
        n = list(row.get("inward_normal") or row.get("normal") or [0.0, 1.0, 0.0])
        while len(pt) < 3:
            pt.append(0.0)
        while len(n) < 3:
            n.append(0.0)
        out[iid] = WallPlane(
            instance_id=iid,
            point=[float(pt[0]), float(pt[1]), float(pt[2])],
            inward_normal=_unit([float(n[0]), float(n[1]), float(n[2])]),
        )
    return out


def default_wall_plane(instance_id: str, *, shell_layout: str = "") -> WallPlane:
    """Fallback plane when Fill omitted a wall that hang/against still names.

    corner wall_right is the other meeting face (far-wall default), not a parallel -X side wall.
    """
    layout = str(shell_layout or "").strip().lower()
    if not layout:
        layout = "three_walls"
    plane = canonical_wall_planes(layout).get(instance_id)
    if plane is not None:
        return plane
    return WallPlane(instance_id, [0.0, -2.5, 1.3], [0.0, 1.0, 0.0])


def canonical_wall_planes(
    shell_layout: str,
    room_size_wdh: list[float] | tuple[float, ...] | None = None,
) -> dict[str, WallPlane]:
    """Build the locked wall planes for a canonical room shell.

    The camera is on +Y looking toward -Y. Image-left is +X. Providers may
    estimate W/D/H, but they do not define wall ids, positions, or normals.
    """
    size = list(room_size_wdh or [4.0, 5.0, 2.6])
    while len(size) < 3:
        size.append([4.0, 5.0, 2.6][len(size)])
    width = max(float(size[0]), 0.5)
    depth = max(float(size[1]), 0.5)
    height = max(float(size[2]), 0.5)
    zmid = 0.5 * height
    layout = str(shell_layout or "none").strip().lower()

    if layout == "none":
        return {}
    if layout == "back_only":
        return {
            "wall_back": WallPlane(
                "wall_back", [0.0, -0.5 * depth, zmid], [0.0, 1.0, 0.0]
            )
        }
    if layout == "corner":
        return {
            "wall_left": WallPlane(
                "wall_left", [0.5 * width, 0.0, zmid], [-1.0, 0.0, 0.0]
            ),
            "wall_right": WallPlane(
                "wall_right", [0.0, -0.5 * depth, zmid], [0.0, 1.0, 0.0]
            ),
        }
    if layout == "three_walls":
        return {
            "wall_left": WallPlane(
                "wall_left", [0.5 * width, 0.0, zmid], [-1.0, 0.0, 0.0]
            ),
            "wall_back": WallPlane(
                "wall_back", [0.0, -0.5 * depth, zmid], [0.0, 1.0, 0.0]
            ),
            "wall_right": WallPlane(
                "wall_right", [-0.5 * width, 0.0, zmid], [1.0, 0.0, 0.0]
            ),
        }
    return {}


def overlay_wall_span_height(
    plane_row: dict[str, Any],
    vlm_row: dict[str, Any] | None,
) -> dict[str, Any]:
    """Keep plane yaw/thickness; copy along-wall span and height from VLM size_wdh."""
    out = dict(plane_row)
    if not vlm_row:
        return out
    size = list(vlm_row.get("size_wdh") or [])
    if len(size) < 3:
        return out
    span = max(float(size[0] or 0.0), 0.5)
    height = max(float(size[2] or 0.0), 0.5)
    out["size_wdh"] = [span, 0.05, height]
    return out


def estimate_from_wall_plane(wall: WallPlane) -> dict[str, Any]:
    """Thin wall box whose inward face sits on the plane."""
    nxy = _unit([wall.inward_normal[0], wall.inward_normal[1]])
    thickness = 0.05
    width = 4.0
    height = 2.6
    yaw = _yaw_from_inward(wall.inward_normal)
    pos = [
        float(wall.point[0]) - nxy[0] * 0.5 * thickness,
        float(wall.point[1]) - nxy[1] * 0.5 * thickness,
        0.0,
    ]
    return {
        "instance_id": wall.instance_id,
        "position_xyz": pos,
        "size_wdh": [width, thickness, height],
        "yaw_deg": yaw,
        "source": "wall_plane",
        "notes": "from wall plane",
    }
