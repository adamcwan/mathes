from __future__ import annotations

import itertools
from typing import Any, Literal

from pydantic import BaseModel, Field

AxisLabel = Literal[
    "+X",
    "-X",
    "+Y",
    "-Y",
    "+Z",
    "-Z",
    "unknown",
]
SourceType = Literal["procedural", "3d_gen", "library", "unknown"]


class AxisCandidate(BaseModel):
    axis: AxisLabel
    confidence: float = 0.0
    evidence: str = ""


class SemanticDimensions(BaseModel):

    width_axis: Literal["X", "Y", "Z"] = "X"
    height_axis: Literal["X", "Y", "Z"] = "Z"
    depth_axis: Literal["X", "Y", "Z"] = "Y"

    def axis_index(self, semantic: Literal["width", "height", "depth"]) -> int:
        name = getattr(self, f"{semantic}_axis")
        return {"X": 0, "Y": 1, "Z": 2}[name]


class SurfaceHint(BaseModel):
    kind: str = "support"  # support | mount
    normal_axis: AxisLabel = "unknown"
    confidence: float = 0.0
    notes: str = ""


class AssetPoseDescriptor(BaseModel):

    version: int = 1
    source_type: SourceType = "unknown"
    units: str = "m"
    local_bbox_size: list[float] | None = None  # [sx, sy, sz] in asset local/world AABB at publish
    origin_local: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    up_axis: AxisLabel = "unknown"
    front_axis_candidates: list[AxisCandidate] = Field(default_factory=list)
    semantic_dimensions: SemanticDimensions = Field(default_factory=SemanticDimensions)
    support_surfaces: list[SurfaceHint] = Field(default_factory=list)
    mount_surfaces: list[SurfaceHint] = Field(default_factory=list)
    symmetry: list[str] = Field(default_factory=list)
    descriptor_confidence: float = 0.0
    evidence: list[str] = Field(default_factory=list)
    notes: str = ""

    def primary_front(self) -> AxisLabel:
        if not self.front_axis_candidates:
            return "unknown"
        best = max(self.front_axis_candidates, key=lambda c: c.confidence)
        return best.axis if best.confidence > 0 else "unknown"

    def verified_front(self, min_confidence: float = 0.8) -> AxisLabel:
        """Return a front backed by an explicit verifier, otherwise unknown."""

        candidates = [
            item
            for item in self.front_axis_candidates
            if item.confidence >= min_confidence
            and "verified" in str(item.evidence or "").lower()
        ]
        if not candidates:
            return "unknown"
        return max(candidates, key=lambda item: item.confidence).axis

    def semantic_size(self, bbox_xyz: list[float] | None = None) -> dict[str, float]:
        size = list(bbox_xyz or self.local_bbox_size or [0.0, 0.0, 0.0])
        while len(size) < 3:
            size.append(0.0)
        sd = self.semantic_dimensions
        return {
            "width": float(size[sd.axis_index("width")]),
            "height": float(size[sd.axis_index("height")]),
            "depth": float(size[sd.axis_index("depth")]),
        }


class TransformProvenance(BaseModel):

    asset_id: str
    asset_version_id: str | None = None
    pose_descriptor_version: int | None = None
    source: Literal["import", "execute", "agent", "unknown"] = "unknown"
    placement: dict[str, Any] = Field(default_factory=dict)
    advisory_plan_pose: dict[str, Any] | None = None
    reason: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    verifier_suggestions: list[str] = Field(default_factory=list)
    round_index: int | None = None
    staging: bool = False


AXIS_PERMUTATIONS: list[tuple[str, str, str]] = list(itertools.permutations(["X", "Y", "Z"], 3))  # type: ignore[arg-type]


def best_fit_semantic_dimensions(
    target_whd: list[float],
    bbox_xyz: list[float],
) -> tuple[SemanticDimensions, float]:
    if len(target_whd) < 3 or len(bbox_xyz) < 3:
        return SemanticDimensions(), 1e9
    tw, th, td = (float(target_whd[0]), float(target_whd[1]), float(target_whd[2]))
    bx, by, bz = (float(bbox_xyz[0]), float(bbox_xyz[1]), float(bbox_xyz[2]))
    best: SemanticDimensions | None = None
    best_cost = 1e9
    for w_ax, h_ax, d_ax in AXIS_PERMUTATIONS:
        got = {"X": bx, "Y": by, "Z": bz}
        want = {"width": tw, "height": th, "depth": td}
        axes = {"width": w_ax, "height": h_ax, "depth": d_ax}
        cost = 0.0
        for sem, ax in axes.items():
            w = want[sem]
            g = got[ax]
            if w <= 1e-9:
                continue
            ratio = g / w
            # log-ish penalty around ratio=1
            cost += abs(ratio - 1.0) + (0.0 if 0.35 <= ratio <= 2.5 else 5.0)
        if cost < best_cost:
            best_cost = cost
            best = SemanticDimensions(width_axis=w_ax, height_axis=h_ax, depth_axis=d_ax)  # type: ignore[arg-type]
    return best or SemanticDimensions(), best_cost


def compare_semantic_dimensions(
    *,
    target_whd: list[float],
    bbox_xyz: list[float],
    semantic: SemanticDimensions | None = None,
    hard_lo: float = 0.35,
    hard_hi: float = 2.5,
    warn_lo: float = 0.5,
    warn_hi: float = 2.0,
) -> tuple[list[str], list[str], SemanticDimensions]:
    if semantic is None:
        semantic, _ = best_fit_semantic_dimensions(target_whd, bbox_xyz)
    hard: list[str] = []
    warn: list[str] = []
    labels = ("width", "height", "depth")
    for i, sem in enumerate(labels):
        want = float(target_whd[i]) if i < len(target_whd) else 0.0
        if want <= 0:
            continue
        idx = semantic.axis_index(sem)  # type: ignore[arg-type]
        got = float(bbox_xyz[idx]) if idx < len(bbox_xyz) else 0.0
        ratio = got / want if want else 0.0
        ax = getattr(semantic, f"{sem}_axis")
        msg = f"{sem}(local {ax}) size~{got:.3f} vs target {want:.3f} (ratio={ratio:.2f})"
        if ratio < hard_lo or ratio > hard_hi:
            hard.append(msg)
        elif ratio < warn_lo or ratio > warn_hi:
            warn.append(msg)
    return hard, warn, semantic


def build_pose_descriptor_from_bbox(
    *,
    bbox_xyz: list[float] | None,
    target_whd: list[float] | None = None,
    source_type: SourceType = "unknown",
    up_axis: AxisLabel = "+Z",
    front_candidates: list[AxisCandidate] | None = None,
    evidence: list[str] | None = None,
) -> AssetPoseDescriptor:
    bbox = list(bbox_xyz or [])
    while len(bbox) < 3:
        bbox.append(0.0)
    semantic = SemanticDimensions()
    confidence = 0.25
    ev = list(evidence or [])
    if target_whd and len(target_whd) >= 3:
        semantic, cost = best_fit_semantic_dimensions(target_whd, bbox)
        confidence = max(0.2, min(0.85, 1.0 / (1.0 + cost)))
        ev.append(f"semantic_fit_cost={cost:.3f}")
    else:
        semantic = SemanticDimensions(width_axis="X", height_axis="Z", depth_axis="Y")
        confidence = 0.2
        ev.append("default_z_up_whd_mapping")

    fronts = list(front_candidates or [])
    if not fronts:
        fronts = [AxisCandidate(axis="unknown", confidence=0.0, evidence="unspecified")]

    return AssetPoseDescriptor(
        source_type=source_type,
        local_bbox_size=[float(bbox[0]), float(bbox[1]), float(bbox[2])],
        up_axis=up_axis if up_axis else "unknown",
        front_axis_candidates=fronts,
        semantic_dimensions=semantic,
        descriptor_confidence=confidence,
        evidence=ev,
        notes="pose descriptor describes current local frame; does not rewrite geometry",
    )


def load_pose_descriptor(data: dict[str, Any] | AssetPoseDescriptor | None) -> AssetPoseDescriptor | None:
    if data is None:
        return None
    if isinstance(data, AssetPoseDescriptor):
        return data
    if isinstance(data, dict):
        return AssetPoseDescriptor.model_validate(data)
    return None
