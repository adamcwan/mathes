"""Plan section models for 0817 set_plan transaction (inventory/relations/layout/build)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field

SectionName = Literal["inventory", "relations", "layout", "build"]
SectionDecision = Literal["accept", "patch", "defer"]
SectionStatus = Literal[
    "accepted",
    "applied",
    "deferred",
    "blocked",
    "failed",
    "unchanged",
]
Importance = Literal["primary", "secondary", "background"]
BuildMethod = Literal["create_asset", "execute_code", "skip"]


class SceneRelationSpec(BaseModel):
    relation_id: str
    subject: str
    relation: str
    target: str
    confidence: float = 0.5
    evidence_ids: list[str] = Field(default_factory=list)
    notes: str = ""


class BuildHint(BaseModel):
    instance_id: str
    method: BuildMethod = "create_asset"
    strategy: str = "auto"
    fidelity_priorities: list[str] = Field(default_factory=list)
    notes: str = ""
    co_generate: list[str] = Field(default_factory=list)
    absorbed_by: str | None = None


class InventoryUpsert(BaseModel):
    instance_id: str
    asset_id: str | None = None
    label: str = ""
    category: str = ""
    importance: Importance = "secondary"
    visual_notes: str = ""
    display_name: str = ""
    parent_id: str | None = None
    attach: str | None = None
    role: str = "host"


class LayoutUpsert(BaseModel):
    instance_id: str
    size_wdh: list[float] | None = None
    position_xyz: list[float] | None = None
    yaw_deg: float | None = None
    relative_placement: dict[str, Any] | None = None
    semantic_placement: dict[str, Any] | None = None
    confidence: float | None = None
    notes: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class SectionPatch(BaseModel):
    decision: SectionDecision = "accept"
    reason: str = ""
    upsert: list[dict[str, Any]] = Field(default_factory=list)
    remove_instance_ids: list[str] = Field(default_factory=list)
    upsert_edges: list[dict[str, Any]] = Field(default_factory=list)
    remove_relation_ids: list[str] = Field(default_factory=list)
    estimates: list[dict[str, Any]] = Field(default_factory=list)
    hints: list[dict[str, Any]] = Field(default_factory=list)


class SectionMeta(BaseModel):
    section: SectionName
    status: str = "empty"  # empty|fresh|stale|deferred|blocked
    version: int = 0
    content_hash: str = ""
    updated_at_action_id: int | None = None
    reason: str = ""


class SectionResult(BaseModel):
    section: SectionName
    decision: SectionDecision
    status: SectionStatus
    changes: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    blocked_by: str | None = None


def section_content_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def compact_inventory(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return items


def compact_relations(relations: list[SceneRelationSpec]) -> list[dict[str, Any]]:
    return [r.model_dump() for r in relations]


def compact_build_hints(hints: list[BuildHint]) -> list[dict[str, Any]]:
    return [h.model_dump() for h in hints]
