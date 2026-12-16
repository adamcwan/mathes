"""Whole-asset geometry relation specs (no component_tree).

Selectors resolve Blender objects via ca3d_part_id / ca3d_role / name tags.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Vec3 = list[float]

GeometryRelationKind = Literal[
    "on_surface",
    "supported_by",
    "contact",
    "clearance",
    "contained_in",
    "interpenetrates",
    "disjoint",
    "aligned",
    "repetition",
]


def _as_vec3(value: Any, *, default: Vec3 | None = None) -> Vec3:
    if value is None:
        return list(default or [0.0, 0.0, 0.0])
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError("expected vec3 with at least 3 numbers")
    return [float(value[0]), float(value[1]), float(value[2])]


class GeometrySelector(BaseModel):
    """Resolve mesh objects by stable semantic metadata."""

    component_id: str | None = None  # optional alias; prefer part_id/role
    part_id: str | None = None
    role: str | None = None
    name_pattern: str | None = None

    @model_validator(mode="after")
    def _has_selector(self) -> "GeometrySelector":
        if not any((self.component_id, self.part_id, self.role, self.name_pattern)):
            raise ValueError(
                "geometry selector requires component_id/part_id/role/name_pattern"
            )
        return self


class GeometryRelationSpec(BaseModel):
    relation_id: str
    relation: GeometryRelationKind
    subject: GeometrySelector
    target: GeometrySelector | None = None
    severity: Literal["hard", "warn", "diagnostic"] = "hard"
    gap_range_m: list[float] | None = None
    offset_range_m: list[float] | None = None
    clearance_range_m: list[float] | None = None
    penetration_max_m: float = 0.0
    penetration_ratio_max: float = 0.0
    contact_ratio_min: float = 0.0
    projected_containment_min: float = 0.0
    normal_angle_max_deg: float = 5.0
    angular_tolerance_rad: float = 0.05
    direction_local: Vec3 = Field(default_factory=lambda: [0.0, 0.0, -1.0])
    expected_count: int | None = None
    spacing_tolerance_ratio: float = 0.1
    notes: str = ""
    source: Literal["explicit", "role_default"] = "explicit"

    @field_validator("direction_local", mode="before")
    @classmethod
    def _v_direction(cls, v: Any) -> Vec3:
        return _as_vec3(v, default=[0.0, 0.0, -1.0])

    @field_validator("gap_range_m", "offset_range_m", "clearance_range_m", mode="before")
    @classmethod
    def _v_range(cls, v: Any) -> list[float] | None:
        if v is None:
            return None
        if not isinstance(v, (list, tuple)) or len(v) < 2:
            raise ValueError("range requires [min,max]")
        lo, hi = float(v[0]), float(v[1])
        if lo > hi:
            lo, hi = hi, lo
        return [lo, hi]
