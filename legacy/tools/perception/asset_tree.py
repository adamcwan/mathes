"""Scene asset tree: merge enum/leak-check passes and validate support classes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from state.scene_relation_vocab import (
    PRIMARY_SUPPORT_RELATIONS,
    SHELL_SUPPORT_CLASSES,
    SUPPORT_CLASS_VALUES,
    normalize_scene_relation,
)

ATTACH_RELATIONS = frozenset({"on", "hang", "inside", "float"})
_COVER_TOKENS = frozenset({"rug", "carpet", "runner", "doormat", "bathmat"})


def is_floor_cover_text(*parts: str) -> bool:
    """Thin floor sheet (rug / carpet / runner). Bare 'mat' is not enough."""
    blob = " ".join(str(p or "") for p in parts).lower().replace("-", " ").replace("_", " ")
    tokens = set(blob.split())
    if "bath" in tokens and "mat" in tokens:
        return True
    return bool(tokens & _COVER_TOKENS)


def is_floor_cover(node: AssetTreeNode) -> bool:
    return is_floor_cover_text(node.instance_id, node.label, node.query)


@dataclass
class AssetTreeNode:
    instance_id: str
    label: str = ""
    query: str = ""
    support_class: str = "gravity"
    parent_id: str | None = None
    attach: str | None = None
    visual_notes: str = ""
    importance: str = "secondary"

    def as_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "label": self.label,
            "query": self.query or self.label or self.instance_id,
            "support_class": self.support_class,
            "parent_id": self.parent_id,
            "attach": self.attach,
            "visual_notes": self.visual_notes,
            "importance": self.importance,
        }


def _slug(raw: str) -> str:
    text = str(raw or "").strip().lower()
    out = []
    for ch in text:
        if ch.isalnum() or ch == "_":
            out.append(ch)
        elif ch in {" ", "-", "/"}:
            out.append("_")
    slug = "".join(out).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or "asset"


def node_from_dict(raw: dict[str, Any]) -> AssetTreeNode | None:
    iid = _slug(str(raw.get("instance_id") or raw.get("id") or ""))
    if not iid:
        return None
    sc = str(raw.get("support_class") or raw.get("category") or "gravity").strip().lower()
    if sc not in SUPPORT_CLASS_VALUES:
        if sc in {"wall_shell", "walls"}:
            sc = "wall"
        elif sc in {"floors"}:
            sc = "floor"
        elif sc in {"ceilings"}:
            sc = "ceiling"
        else:
            sc = "gravity"
    attach = raw.get("attach") or raw.get("relation") or raw.get("parent_relation")
    attach_n = normalize_scene_relation(str(attach)) if attach else None
    if attach_n and attach_n not in ATTACH_RELATIONS:
        attach_n = None
    parent = raw.get("parent_id") or raw.get("parent")
    parent_id = _slug(str(parent)) if parent else None
    if parent_id in {"", "none", "null"}:
        parent_id = None
    importance = str(raw.get("importance") or "secondary")
    if importance not in {"primary", "secondary", "background"}:
        importance = "secondary"
    label = str(raw.get("label") or raw.get("name") or iid)
    query = str(raw.get("query") or label)
    return AssetTreeNode(
        instance_id=iid,
        label=label,
        query=query,
        support_class=sc,
        parent_id=parent_id,
        attach=attach_n,
        visual_notes=str(raw.get("visual_notes") or raw.get("notes") or ""),
        importance=importance,
    )


def parse_tree_payload(payload: Any) -> dict[str, AssetTreeNode]:
    """Parse a VLM JSON payload into instance_id → node (later keys do not drop earlier)."""
    nodes: list[Any]
    if isinstance(payload, dict):
        nodes = payload.get("nodes") or payload.get("assets") or payload.get("tree") or []
        if isinstance(nodes, dict):
            nodes = list(nodes.values())
    elif isinstance(payload, list):
        nodes = payload
    else:
        nodes = []
    out: dict[str, AssetTreeNode] = {}
    for raw in nodes:
        if not isinstance(raw, dict):
            continue
        node = node_from_dict(raw)
        if node is None:
            continue
        out[node.instance_id] = node
    return out


def merge_trees(*trees: dict[str, AssetTreeNode]) -> dict[str, AssetTreeNode]:
    """Union by instance_id: later passes may fill empty fields but never delete nodes."""
    merged: dict[str, AssetTreeNode] = {}
    for tree in trees:
        for iid, node in (tree or {}).items():
            if iid not in merged:
                merged[iid] = AssetTreeNode(**node.as_dict())
                continue
            cur = merged[iid]
            if node.label and (not cur.label or cur.label == cur.instance_id):
                cur.label = node.label
            if node.query and (not cur.query or cur.query == cur.instance_id):
                cur.query = node.query
            if node.visual_notes and not cur.visual_notes:
                cur.visual_notes = node.visual_notes
            if node.parent_id and not cur.parent_id:
                cur.parent_id = node.parent_id
            if node.attach and not cur.attach:
                cur.attach = node.attach
            if node.support_class in SUPPORT_CLASS_VALUES:
                cur.support_class = node.support_class
            if node.importance == "primary":
                cur.importance = "primary"
    return merged


SHELL_LAYOUTS = frozenset({"none", "back_only", "corner", "three_walls"})
WALLS_FOR_LAYOUT: dict[str, tuple[str, ...]] = {
    "none": (),
    "back_only": ("wall_back",),
    "corner": ("wall_left", "wall_right"),
    "three_walls": ("wall_left", "wall_back", "wall_right"),
}
_OPENING_MARKERS = ("window", "door", "opening")


def _shell_node(instance_id: str, support_class: str) -> AssetTreeNode:
    label = instance_id.replace("_", " ")
    return AssetTreeNode(
        instance_id=instance_id,
        label=label,
        query=label,
        support_class=support_class,
        importance="primary",
    )


def shell_nodes_from_layout(
    shell_layout: str,
    has_ceiling: bool = False,
) -> dict[str, AssetTreeNode]:
    """Locked floor / wall_* / optional ceiling for a closed shell_layout."""
    layout = str(shell_layout or "none").strip().lower()
    if layout not in SHELL_LAYOUTS:
        layout = "none"
    out: dict[str, AssetTreeNode] = {"floor": _shell_node("floor", "floor")}
    for wid in WALLS_FOR_LAYOUT[layout]:
        out[wid] = _shell_node(wid, "wall")
    if has_ceiling:
        out["ceiling"] = _shell_node("ceiling", "ceiling")
    return out


def _is_opening_shell(instance_id: str) -> bool:
    low = str(instance_id or "").lower()
    return any(marker in low for marker in _OPENING_MARKERS)


def strip_extra_shells(
    tree: dict[str, AssetTreeNode],
    allowed_ids: set[str],
) -> dict[str, AssetTreeNode]:
    """Drop VLM-invented floor/ceiling/wall_* nodes; keep locked shells and openings."""
    allowed = set(allowed_ids)
    out: dict[str, AssetTreeNode] = {}
    for iid, node in (tree or {}).items():
        if node.support_class in SHELL_SUPPORT_CLASSES and iid not in allowed:
            if node.support_class == "wall" and _is_opening_shell(iid):
                out[iid] = node
            continue
        out[iid] = node
    return out


def retarget_cover_parents(
    tree: dict[str, AssetTreeNode],
) -> dict[str, AssetTreeNode]:
    """Standing furniture on a floor cover parents to floor, not the sheet."""
    if "floor" not in tree:
        return tree
    for node in tree.values():
        if node.support_class in SHELL_SUPPORT_CLASSES:
            continue
        if (node.attach or "") != "on" or not node.parent_id:
            continue
        parent = tree.get(node.parent_id)
        if parent is None or not is_floor_cover(parent):
            continue
        node.parent_id = "floor"
    return tree


def retarget_stripped_parents(
    tree: dict[str, AssetTreeNode],
) -> dict[str, AssetTreeNode]:
    """If hang/on parent was stripped, point at a remaining wall or floor."""
    walls = [n.instance_id for n in tree.values() if n.support_class == "wall"]
    fallback_wall = walls[0] if walls else "floor"
    for node in tree.values():
        if node.support_class in SHELL_SUPPORT_CLASSES:
            continue
        if node.parent_id and node.parent_id in tree:
            continue
        if node.attach == "hang":
            node.parent_id = fallback_wall
        else:
            node.parent_id = "floor" if "floor" in tree else node.parent_id
    return tree


def ensure_shell_roots(tree: dict[str, AssetTreeNode]) -> dict[str, AssetTreeNode]:
    """Guarantee floor exists as a root so hang/on targets can attach."""
    out = dict(tree)
    if "floor" not in out:
        out["floor"] = _shell_node("floor", "floor")
    return out


def metric_targets(tree: dict[str, AssetTreeNode]) -> list[dict[str, str]]:
    """Targets for 3d_perception: skip pure shell planes (walls/floor/ceiling)."""
    targets: list[dict[str, str]] = []
    for node in tree.values():
        if node.support_class in SHELL_SUPPORT_CLASSES:
            continue
        targets.append(
            {
                "instance_id": node.instance_id,
                "query": node.query or node.label or node.instance_id,
            }
        )
    return targets


def pick_anchor_id(tree: dict[str, AssetTreeNode]) -> str | None:
    gravity = [
        n
        for n in tree.values()
        if n.support_class == "gravity" and n.importance == "primary"
    ]
    if gravity:
        return gravity[0].instance_id
    gravity = [n for n in tree.values() if n.support_class == "gravity"]
    if gravity:
        return gravity[0].instance_id
    rest = [n for n in tree.values() if n.support_class not in SHELL_SUPPORT_CLASSES]
    return rest[0].instance_id if rest else None


def inventory_role(node: AssetTreeNode, tree: dict[str, AssetTreeNode]) -> str:
    if node.support_class in SHELL_SUPPORT_CLASSES:
        return "shell"
    parent = tree.get(node.parent_id) if node.parent_id else None
    if parent is not None and is_floor_cover(parent):
        return "host"
    if (
        parent is not None
        and parent.support_class not in SHELL_SUPPORT_CLASSES
        and (node.attach or "") in ATTACH_RELATIONS
    ):
        return "attached"
    return "host"


def inventory_upserts(tree: dict[str, AssetTreeNode]) -> list[dict[str, Any]]:
    rows = []
    for node in tree.values():
        rows.append(
            {
                "instance_id": node.instance_id,
                "asset_id": node.instance_id,
                "label": node.label or node.instance_id,
                "category": node.support_class,
                "importance": node.importance,
                "visual_notes": node.visual_notes,
                "parent_id": node.parent_id,
                "attach": node.attach,
                "role": inventory_role(node, tree),
            }
        )
    return rows


def tree_support_edges(tree: dict[str, AssetTreeNode]) -> list[dict[str, str]]:
    """Primary support edges implied by parent/attach."""
    edges: list[dict[str, str]] = []
    for node in tree.values():
        if node.support_class in SHELL_SUPPORT_CLASSES:
            continue
        parent = node.parent_id
        attach = node.attach
        if not parent:
            if node.support_class == "floating":
                attach = "float"
                parent = "ceiling" if "ceiling" in tree else "floor"
            elif node.support_class == "hanging":
                attach = "hang"
                parent = next(
                    (n.instance_id for n in tree.values() if n.support_class == "wall"),
                    "floor",
                )
            else:
                attach = "on"
                parent = "floor"
        rel = normalize_scene_relation(attach or "on")
        if rel not in PRIMARY_SUPPORT_RELATIONS:
            rel = "on"
        edges.append(
            {
                "subject": node.instance_id,
                "relation": rel,
                "target": parent,
            }
        )
    return edges


def non_shell_ids(tree: dict[str, AssetTreeNode]) -> list[str]:
    return [
        n.instance_id
        for n in tree.values()
        if n.support_class not in SHELL_SUPPORT_CLASSES
    ]
