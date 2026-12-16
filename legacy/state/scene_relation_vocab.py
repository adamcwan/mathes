"""Scene-graph relation whitelist (REST3D support tree + CA3D lateral/proximity)."""

from __future__ import annotations

# Support / attachment (REST3D-aligned)
SUPPORT_RELATIONS = frozenset(
    {
        "on",
        "supported_by",
        "on_top_of",
        "inside",
        "attach",
        "hang",
        "on_attach",
        "float",
    }
)

# Image-frame lateral order (0824_2 place_x: image-left -> +X world)
LATERAL_RELATIONS = frozenset(
    {
        "left_of",
        "right_of",
        "in_front_of",
        "behind",
        "above",
        "below",
    }
)

# Floor-standing contact is now next_to (≤10 cm). against is an alias.
CONTACT_RELATIONS = frozenset()

# Semantic front (local +Y) points at the target center, or at a wall.
FACING_RELATIONS = frozenset({"faces"})

# Pairwise wall alignment (still binary edges; target is a wall).
WALL_ALIGN_RELATIONS = frozenset({"parallel_to", "orthogonal_to"})

# Multi-member layouts live in groups[], never in the binary whitelist.
GROUP_RELATIONS = frozenset({"surround", "symmetric"})

# Shared metric bands (perception refine + harness).
NEXT_TO_MAX_GAP_M = 0.10
CLOSE_TO_MAX_GAP_M = 0.30
NEAR_MAX_GAP_M = 0.50
FACES_ALIGN_DEG = 15.0

# Exclusive support-class edges required for every non-shell asset.
PRIMARY_SUPPORT_RELATIONS = frozenset({"on", "hang", "inside", "float"})

SUPPORT_CLASS_VALUES = frozenset(
    {"wall", "floor", "ceiling", "gravity", "hanging", "floating"}
)

SHELL_SUPPORT_CLASSES = frozenset({"wall", "floor", "ceiling"})

PROXIMITY_RELATIONS = frozenset({"next_to", "close_to", "near"})

SCENE_RELATION_WHITELIST = (
    SUPPORT_RELATIONS
    | LATERAL_RELATIONS
    | PROXIMITY_RELATIONS
    | CONTACT_RELATIONS
    | FACING_RELATIONS
    | WALL_ALIGN_RELATIONS
)

_RELATION_ALIASES: dict[str, str] = {
    "on-top-of": "on_top_of",
    "on_top": "on_top_of",
    "supported-by": "supported_by",
    "on-attach": "on_attach",
    "left-of": "left_of",
    "right-of": "right_of",
    "in-front-of": "in_front_of",
    "next-to": "next_to",
    "close-to": "close_to",
    "facing": "faces",
    "faces_toward": "faces",
    "toward": "faces",
    "towards": "faces",
    "floating": "float",
    "above_of": "above",
    "below_of": "below",
    "against": "next_to",
    "against_wall": "next_to",
    "flush_to": "next_to",
    "flush_against": "next_to",
    "abutting": "next_to",
    "abuts": "next_to",
    "parallel": "parallel_to",
    "orthogonal": "orthogonal_to",
    "surrounds": "surround",
    "symmetric_to": "symmetric",
}

_GROUP_KIND_ALIASES: dict[str, str] = {
    "surrounds": "surround",
    "surround": "surround",
    "symmetric_to": "symmetric",
    "symmetric": "symmetric",
}


def normalize_scene_relation(relation: str) -> str:
    """Canonicalize relation name; unknown strings pass through unchanged."""
    raw = str(relation or "").strip().lower().replace(" ", "_")
    return _RELATION_ALIASES.get(raw, raw)


def is_known_scene_relation(relation: str) -> bool:
    return normalize_scene_relation(relation) in SCENE_RELATION_WHITELIST


def normalize_group_kind(kind: str) -> str:
    raw = str(kind or "").strip().lower().replace(" ", "_")
    return _GROUP_KIND_ALIASES.get(raw, raw)


def is_known_group_relation(kind: str) -> bool:
    return normalize_group_kind(kind) in GROUP_RELATIONS


def relation_category(relation: str) -> str:
    rel = normalize_scene_relation(relation)
    if rel in SUPPORT_RELATIONS:
        return "support"
    if rel in CONTACT_RELATIONS:
        return "contact"
    if rel in LATERAL_RELATIONS:
        return "lateral"
    if rel in PROXIMITY_RELATIONS:
        return "proximity"
    if rel in FACING_RELATIONS:
        return "facing"
    if rel in WALL_ALIGN_RELATIONS:
        return "wall_align"
    return "unknown"


def proximity_max_gap_m(relation: str) -> float | None:
    rel = normalize_scene_relation(relation)
    if rel == "next_to":
        return NEXT_TO_MAX_GAP_M
    if rel == "close_to":
        return CLOSE_TO_MAX_GAP_M
    if rel == "near":
        return NEAR_MAX_GAP_M
    return None
