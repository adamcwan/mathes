"""Provider contracts for perception and generation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field


class CapabilityStatus(BaseModel):
    name: str
    available: bool
    provider: str
    reason: str | None = None


class LayoutTargetSpec(BaseModel):
    instance_id: str
    query: str
    asset_id: str | None = None


class LayoutScaleReference(BaseModel):
    instance_id: str
    dimension: Literal["width", "depth", "height"] = "width"
    value_m: float
    confidence: float = 0.5
    source: Literal["llm_estimate", "known"] = "llm_estimate"


class PerceptionRequest(BaseModel):
    tasks: list[str]
    image_uri: str
    prompts: dict[str, str] = Field(default_factory=dict)
    asset_ids: list[str] = Field(default_factory=list)
    masks_uri: str | None = None
    quality: str = "balanced"
    # v2 layout query (opt-in perceive_layout)
    targets: list[LayoutTargetSpec] = Field(default_factory=list)
    anchor_instance_id: str | None = None
    measurements: list[str] = Field(default_factory=list)
    scale_reference: LayoutScaleReference | None = None


class PerceivedEntity(BaseModel):
    entity_id: str
    label: str
    mask_uri: str | None = None
    bbox_2d: list[float] | None = None
    pose: dict[str, Any] | None = None
    match_status: str | None = None
    confidence: float = 0.0


class EvidenceBundle(BaseModel):
    evidence_id: str
    provider: str
    provider_version: str | None = None
    schema_version: str | None = None
    requested_tasks: list[str]
    completed_tasks: list[str] = Field(default_factory=list)
    skipped_tasks: dict[str, str] = Field(default_factory=dict)
    artifacts: list[str] = Field(default_factory=list)
    entities: list[PerceivedEntity] = Field(default_factory=list)
    camera: dict[str, Any] | None = None
    planes: list[dict[str, Any]] = Field(default_factory=list)
    confidence_summary: dict[str, float] = Field(default_factory=dict)
    anchor_instance_id: str | None = None
    coordinate_frame: dict[str, Any] | None = None
    scale: dict[str, Any] | None = None
    compact_summary: str | None = None
    pose_convention: dict[str, Any] | None = None
    agent_report: str | None = None
    bev_image_path: str | None = None  # legacy alias → layout_projection
    detection_overlay_path: str | None = None
    depth_heatmap_path: str | None = None
    image_artifacts: dict[str, str] = Field(default_factory=dict)
    layout_quality: dict[str, Any] | None = None


class GenerationReferenceView(BaseModel):
    view_type: Literal[
        "left",
        "right",
        "back",
        "top",
        "bottom",
        "left_front",
        "right_front",
    ]
    image_uri: str


class GenerationRequest(BaseModel):
    asset_id: str
    display_name: str
    description: str = ""
    negative_prompt: str = ""
    reference_type: Literal["text", "image"] = "text"
    reference_image_uri: str | None = None
    reference_views: list[GenerationReferenceView] = Field(default_factory=list)
    target_dimensions_m: list[float] | None = None


class GeneratedAsset(BaseModel):
    asset_id: str
    provider: str
    glb_path: str | None = None
    preview_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PerceptionProvider(ABC):
    @abstractmethod
    def capabilities(self) -> list[CapabilityStatus]:
        raise NotImplementedError

    @abstractmethod
    def analyze(self, request: PerceptionRequest) -> EvidenceBundle:
        raise NotImplementedError


class GenerationProvider(ABC):
    @abstractmethod
    def capabilities(self) -> list[CapabilityStatus]:
        raise NotImplementedError

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GeneratedAsset:
        raise NotImplementedError
