"""SceneManifest: Agent-readable projection of scene.blend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from state.atomic_io import atomic_write_json, read_json
from state.schemas import SCHEMA_VERSION, LENGTH_UNIT


class Vec3(BaseModel):
    values: list[float] = Field(min_length=3, max_length=3)

    @classmethod
    def of(cls, x: float, y: float, z: float) -> "Vec3":
        return cls(values=[float(x), float(y), float(z)])

    def as_list(self) -> list[float]:
        return list(self.values)


class BBox(BaseModel):
    min: list[float] = Field(min_length=3, max_length=3)
    max: list[float] = Field(min_length=3, max_length=3)
    center: list[float] = Field(min_length=3, max_length=3)
    size: list[float] = Field(min_length=3, max_length=3)


class ObjectSummary(BaseModel):
    uuid: str | None = None
    name: str
    type: str
    asset_id: str | None = None
    part_id: str | None = None
    semantic_role: str | None = None
    parent: str | None = None
    children: list[str] = Field(default_factory=list)
    collections: list[str] = Field(default_factory=list)
    location: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation_mode: str = "XYZ"
    rotation_euler: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation_quaternion: list[float] | None = None
    scale: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    bbox: BBox | None = None
    visible: bool = True
    hide_render: bool = False
    mesh_stats: dict[str, int] = Field(default_factory=dict)
    material_slots: list[str] = Field(default_factory=list)
    modifiers: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    rigid_body: dict[str, Any] | None = None
    animation: dict[str, Any] | None = None


class PartSummary(BaseModel):
    part_id: str
    object: str
    parent_part_id: str | None = None
    role: str = "other"
    uuid: str | None = None


class AssetManifestEntry(BaseModel):
    asset_id: str
    display_name: str
    status: Literal[
        "unclassified", "planned", "building", "present", "verified", "failed"
    ] = "present"
    root_collection: str | None = None
    parts: list[PartSummary] = Field(default_factory=list)
    materials: list[str] = Field(default_factory=list)
    physics: dict[str, Any] = Field(default_factory=dict)
    pose: dict[str, Any] = Field(default_factory=dict)
    bbox: BBox | None = None


class MaterialSummary(BaseModel):
    name: str
    users: int = 0
    use_nodes: bool = True
    base_color: list[float] | None = None
    metallic: float | None = None
    roughness: float | None = None
    ior: float | None = None
    alpha: float | None = None
    emission: list[float] | None = None
    image_textures: list[dict[str, str]] = Field(default_factory=list)
    node_count: int = 0
    node_summary: list[str] = Field(default_factory=list)


class LightSummary(BaseModel):
    name: str
    type: str
    location: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation_euler: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    energy: float = 0.0
    color: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    size: float | None = None
    shadow: bool | None = None


class CameraSummary(BaseModel):
    name: str
    location: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation_euler: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    lens: float | None = None
    sensor_width: float | None = None
    clip_start: float | None = None
    clip_end: float | None = None
    type: str = "PERSP"
    dof: dict[str, Any] = Field(default_factory=dict)
    is_active: bool = False


class PhysicsWorldSummary(BaseModel):
    enabled: bool = False
    gravity: list[float] = Field(default_factory=lambda: [0.0, 0.0, -9.81])
    steps_per_second: int | None = None
    substeps_per_frame: int | None = None
    cache_start: int | None = None
    cache_end: int | None = None


class AnimationSummary(BaseModel):
    frame_start: int = 1
    frame_end: int = 250
    current_frame: int = 1
    action_names: list[str] = Field(default_factory=list)
    fcurve_count: int = 0
    keyframe_min: int | None = None
    keyframe_max: int | None = None
    drivers: list[str] = Field(default_factory=list)


class SceneSummary(BaseModel):
    name: str = "Scene"
    frame_start: int = 1
    frame_end: int = 250
    frame_current: int = 1
    render_engine: str = "CYCLES"
    resolution_x: int = 512
    resolution_y: int = 512
    view_transform: str | None = None
    world_color: list[float] | None = None
    world_hdri: str | None = None
    unit: str = LENGTH_UNIT
    unit_system: str = "METRIC"
    gravity: list[float] = Field(default_factory=lambda: [0.0, 0.0, -9.81])
    active_camera: str | None = None
    collection_roots: list[str] = Field(default_factory=list)
    object_count: int = 0
    mesh_count: int = 0
    light_count: int = 0
    camera_count: int = 0


class ManifestSummary(BaseModel):
    asset_count: int = 0
    unclassified_count: int = 0
    has_rigidbody_world: bool = False
    active_camera: str | None = None


class SceneManifest(BaseModel):
    schema_version: str = SCHEMA_VERSION
    manifest_version: int = 0
    checkpoint_id: int = 0
    blender_version: str = "unknown"
    blend_sha256: str = ""
    scene: SceneSummary = Field(default_factory=SceneSummary)
    assets: list[AssetManifestEntry] = Field(default_factory=list)
    orphan_objects: list[ObjectSummary] = Field(default_factory=list)
    materials: list[MaterialSummary] = Field(default_factory=list)
    lights: list[LightSummary] = Field(default_factory=list)
    cameras: list[CameraSummary] = Field(default_factory=list)
    physics_world: PhysicsWorldSummary | None = None
    animation: AnimationSummary | None = None
    summary: ManifestSummary = Field(default_factory=ManifestSummary)
    content_hash: str = ""

    def save(self, path) -> None:
        atomic_write_json(path, self)

    @classmethod
    def load(cls, path) -> "SceneManifest":
        return cls.model_validate(read_json(path))

    @classmethod
    def empty(cls, *, checkpoint_id: int = 0, blend_sha256: str = "") -> "SceneManifest":
        return cls(
            manifest_version=0,
            checkpoint_id=checkpoint_id,
            blend_sha256=blend_sha256,
            summary=ManifestSummary(),
        )

    def recompute_summary(self) -> None:
        self.summary = ManifestSummary(
            asset_count=len(self.assets),
            unclassified_count=len(self.orphan_objects),
            has_rigidbody_world=bool(self.physics_world and self.physics_world.enabled),
            active_camera=self.scene.active_camera,
        )
