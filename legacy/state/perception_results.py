"""Perception Results: one immutable snapshot written only by perceive_scene."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class InventoryItem(BaseModel):
    instance_id: str
    asset_id: str | None = None
    label: str = ""
    category: str = ""
    importance: str = "secondary"
    visual_notes: str = ""
    display_name: str = ""
    parent_id: str | None = None
    attach: str | None = None
    role: str = "host"


class PerceptionRelation(BaseModel):
    subject: str
    relation: str
    target: str
    notes: str = ""


class LayoutPose(BaseModel):
    position_xyz: list[float]
    yaw_deg: float = 0.0
    row: int | None = None
    col: int | None = None


class LayoutEstimate(BaseModel):
    instance_id: str
    position_xyz: list[float] | None = None
    size_wdh: list[float] | None = None
    yaw_deg: float = 0.0
    notes: str = ""
    source: str = ""
    poses: list[LayoutPose] | None = None


class PerceptionResults(BaseModel):
    status: Literal["not_run", "completed"] = "not_run"
    round: int | None = None
    summary: str = ""
    inventory: list[InventoryItem] = Field(default_factory=list)
    relations: list[PerceptionRelation] = Field(default_factory=list)
    estimated_layout: list[LayoutEstimate] = Field(default_factory=list)
    layout_source: str = ""
    metric_status: str = ""
    camera_view: str = ""
    shell_layout: str = ""
    has_ceiling: bool = False

    def is_completed(self) -> bool:
        return self.status == "completed"

    def layout_by_id(self) -> dict[str, LayoutEstimate]:
        return {row.instance_id: row for row in self.estimated_layout}

    def inventory_by_id(self) -> dict[str, InventoryItem]:
        return {row.instance_id: row for row in self.inventory}

    def to_agent_dict(self, *, compact: bool = False) -> dict[str, Any]:
        if self.status != "completed":
            return {"status": "not_run"}
        if compact:
            roles = {item.instance_id: item.role for item in self.inventory}
            support_relations = {"on", "hang", "inside", "float"}
            inventory: list[dict[str, Any]] = []
            for item in self.inventory:
                row: dict[str, Any] = {
                    "instance_id": item.instance_id,
                    "label": item.label,
                    "category": item.category,
                    "importance": item.importance,
                    "parent_id": item.parent_id,
                    "attach": item.attach,
                    "role": item.role,
                }
                if item.visual_notes and item.importance != "background":
                    row["visual_notes"] = item.visual_notes
                inventory.append({key: value for key, value in row.items() if value not in {"", None}})
            relations = [
                {
                    "subject": rel.subject,
                    "relation": rel.relation,
                    "target": rel.target,
                }
                for rel in self.relations
                if rel.relation in support_relations
                or (
                    roles.get(rel.subject) in {"host", "shell"}
                    and roles.get(rel.target) in {"host", "shell"}
                )
            ]
            estimated_layout = []
            for estimate in self.estimated_layout:
                row = {
                    "instance_id": estimate.instance_id,
                    "position_xyz": estimate.position_xyz,
                    "size_wdh": estimate.size_wdh,
                    "yaw_deg": estimate.yaw_deg,
                    "poses": [
                        pose.model_dump(exclude_none=True) for pose in estimate.poses
                    ]
                    if estimate.poses
                    else None,
                }
                estimated_layout.append(
                    {key: value for key, value in row.items() if value is not None}
                )
        else:
            inventory = [item.model_dump(exclude_none=True) for item in self.inventory]
            relations = [
                rel.model_dump(exclude_defaults=True, exclude_none=True)
                for rel in self.relations
            ]
            estimated_layout = [
                row.model_dump(exclude_none=True) for row in self.estimated_layout
            ]
        out: dict[str, Any] = {
            "status": "completed",
            "round": self.round,
            "summary": self.summary or None,
            "inventory": inventory,
            "relations": relations,
            "estimated_layout": estimated_layout,
        }
        if self.layout_source:
            out["layout_source"] = self.layout_source
        if self.metric_status:
            out["metric_status"] = self.metric_status
        if self.camera_view:
            out["camera_view"] = self.camera_view
        if self.shell_layout:
            out["shell_layout"] = self.shell_layout
        out["has_ceiling"] = bool(self.has_ceiling)
        return out


def empty_perception() -> PerceptionResults:
    return PerceptionResults(status="not_run")
