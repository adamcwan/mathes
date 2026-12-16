"""Canonical asset coordinates use +X for width, +Y for front and +Z for up.
The origin is the support center. At zero yaw the asset faces world +Y."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field

from assets.pose_descriptor import (
    AssetPoseDescriptor,
    AxisCandidate,
    SemanticDimensions,
    build_pose_descriptor_from_bbox,
)

PROTOCOL_VERSION = "canonical_v1"

CANONICAL_REFERENCE_CAMERA_DOC = """Reference viewing (main scene camera vs canonical front):
- yaw_deg=0 means asset semantic front (+Y) faces world +Y.
- To photograph that front (reference-image framing), place the camera on world +Y
  and look toward -Y (camera location Y > target Y).
- Example: set_camera('Camera', [0.0, 2.0, 1.2], target=[0.0, 0.2, 1.0], lens=35)
- Do NOT place the reference camera on world -Y ([x, -dist, z]) when assets use
  yaw_deg=0 — that views the back of +Y-front assets.
- Alternative: camera on -Y only if the asset root uses yaw_deg=180 (front faces -Y).
"""

CANONICAL_PROTOCOL_DOC_BASE = """Canonical Asset Frame (canonical_v1) — shared by Main Agent and Asset Subagent:
- Local +Z = up
- Local +X = width / right
- Local +Y = semantic front / depth
- Origin = support_center (bottom center of the support plane)
- size_wdh=[W, D, H] maps to local extents [X, Y, Z]
- yaw_deg=0 means asset front (+Y) faces world +Y
- If an object has no semantic front (sphere / round stool / symmetric vase),
  set symmetry=no_semantic_front and do not invent a front.
- Source assets with a different local frame MUST be wrapped via source_to_canonical;
  do not silently fight the protocol.
""" + CANONICAL_REFERENCE_CAMERA_DOC

CANONICAL_PROTOCOL_DOC_PERCEPTION = """Canonical Asset Frame (canonical_v1) — shared by Main Agent, Asset Subagent, and perceive_scene:
- Local +Z = up
- Local +X = width / right
- Local +Y = semantic front / depth
- Origin = support_center (bottom center of the support plane)
- size_wdh=[W, D, H] maps to local extents [X, Y, Z]
- yaw_deg=0 means asset front (+Y) faces world +Y
- If an object has no semantic front (sphere / round stool / symmetric vase),
  set symmetry=no_semantic_front and do not invent a front.
- Source assets with a different local frame MUST be wrapped via source_to_canonical;
  do not silently fight the protocol.
- perceive_scene writes layout with place_x / position_xyz for each entity.
  Match the reference image left-to-right: image left → +X; image right → -X.
  Use place_x as position_xyz.x. Keep left_of/right_of as in the reference image.
  Metric deltas are converted by the runtime — never paste relative deltas as Blender world coordinates.
""" + CANONICAL_REFERENCE_CAMERA_DOC

# Backward-compatible alias (perception-aware text).
CANONICAL_PROTOCOL_DOC = CANONICAL_PROTOCOL_DOC_PERCEPTION

SymmetryKind = Literal["none", "no_semantic_front", "rotational"]


class SourceFrame(BaseModel):

    up_axis: str = "unknown"
    front_axis: str = "unknown"
    origin_local: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    notes: str = ""
    wrapper_applied: bool = False


class CanonicalPose(BaseModel):

    protocol_version: str = PROTOCOL_VERSION
    up_axis: Literal["+Z"] = "+Z"
    width_axis: Literal["+X"] = "+X"
    front_axis: Literal["+Y"] = "+Y"
    origin: Literal["support_center"] = "support_center"
    size_wdh: list[float] | None = None  # [W, D, H] -> [X, Y, Z]
    symmetry: SymmetryKind = "none"
    front_confidence: float = 1.0
    source_frame: SourceFrame | None = None
    # 4x4 row-major; identity if source already canonical
    source_to_canonical: list[list[float]] | None = None
    notes: str = ""

    def size_xyz(self) -> list[float] | None:
        if not self.size_wdh or len(self.size_wdh) < 3:
            return None
        return [float(self.size_wdh[0]), float(self.size_wdh[1]), float(self.size_wdh[2])]

    def has_semantic_front(self) -> bool:
        return self.symmetry != "no_semantic_front" and self.front_confidence > 0.0


def identity_matrix4() -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def semantic_axis_to_canonical(
    semantic: SemanticDimensions | dict[str, Any] | None,
    *,
    up_axis: str | None = None,
    local_bbox_size: list[float] | None = None,
    target_size_wdh: list[float] | None = None,
    verified_front_axis: str | None = None,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Return a right-handed axis rotation that maps semantic W/D/H to X/Y/Z."""
    if semantic is None:
        return identity_matrix4(), {"applied": False, "reason": "missing_descriptor"}
    if isinstance(semantic, dict):
        semantic = SemanticDimensions.model_validate(semantic)
    axes = {
        "width": str(semantic.width_axis),
        "depth": str(semantic.depth_axis),
        "height": str(semantic.height_axis),
    }
    original_axes = dict(axes)
    front_guard_applied = False
    front_descriptor_reconciled = False
    up_guard_applied = False
    plan_horizontal_swap_applied = False
    plan_horizontal_swap_candidate = False
    horizontal_swap_skip_reason: str | None = None
    horizontal_identity_cost: float | None = None
    horizontal_swapped_cost: float | None = None
    verified_front = str(verified_front_axis or "").upper()
    verified_horizontal_front = verified_front in {"+X", "-X", "+Y", "-Y"}
    if (
        str(up_axis or "").upper() == "+Z"
        and verified_front == "+Y"
    ):
        # FrontYawPicker has already baked the semantic front to +Y. A bbox-only
        # width/depth fit must not quarter-turn that verified geometry at import.
        canonical_axes = {"width": "X", "depth": "Y", "height": "Z"}
        front_guard_applied = True
        if axes != canonical_axes:
            axes = canonical_axes
            front_descriptor_reconciled = True
    if str(up_axis or "").upper() == "+Z" and axes["height"] != "Z":
        # A confirmed +Z up-axis outranks the validator's dimension permutation.
        # The latter is inferred only from bbox/target fit and can arbitrarily call
        # X or Y "height" for near-square generated assets. Preserve Z and choose
        # only between the two safe horizontal W/D assignments.
        width_axis = "X"
        if (
            local_bbox_size
            and target_size_wdh
            and len(local_bbox_size) >= 2
            and len(target_size_wdh) >= 2
        ):
            sx, sy = max(float(local_bbox_size[0]), 1e-9), max(
                float(local_bbox_size[1]), 1e-9
            )
            tw, td = max(float(target_size_wdh[0]), 1e-9), max(
                float(target_size_wdh[1]), 1e-9
            )
            target_ratio = tw / td
            identity_cost = abs(math.log((sx / sy) / target_ratio))
            swapped_cost = abs(math.log((sy / sx) / target_ratio))
            width_axis = "Y" if swapped_cost < identity_cost else "X"
        axes = {
            "width": width_axis,
            "depth": "X" if width_axis == "Y" else "Y",
            "height": "Z",
        }
        up_guard_applied = True
    if (
        str(up_axis or "").upper() == "+Z"
        and axes["height"] == "Z"
        and {axes["width"], axes["depth"]} == {"X", "Y"}
        and local_bbox_size
        and target_size_wdh
        and len(local_bbox_size) >= 2
        and len(target_size_wdh) >= 2
    ):
        # A generated mesh can claim canonical X/Y while its observed footprint is
        # still quarter-turned. Correct that before axis_wdh fitting; otherwise the
        # short side is stretched to the planned width and the long side is crushed
        # to the planned depth.
        axis_index = {"X": 0, "Y": 1}
        sw = max(float(local_bbox_size[axis_index[axes["width"]]]), 1e-9)
        sd = max(float(local_bbox_size[axis_index[axes["depth"]]]), 1e-9)
        tw = max(float(target_size_wdh[0]), 1e-9)
        td = max(float(target_size_wdh[1]), 1e-9)
        target_ratio = tw / td
        horizontal_identity_cost = abs(math.log((sw / sd) / target_ratio))
        horizontal_swapped_cost = abs(math.log((sd / sw) / target_ratio))
        target_aspect = max(tw, td) / min(tw, td)
        observed_aspect = max(sw, sd) / min(sw, sd)
        plan_horizontal_swap_candidate = bool(
            min(tw, td) >= 0.12
            and target_aspect > 1.12
            and observed_aspect > 1.12
            and horizontal_identity_cost > 0.25
            and horizontal_swapped_cost + 0.08 < horizontal_identity_cost
        )
        if plan_horizontal_swap_candidate:
            if verified_horizontal_front:
                # A visually verified front fixes the horizontal semantic frame.
                # Satisfy approximate target dimensions by scaling, never by a
                # quarter-turn that silently invalidates the front contract.
                horizontal_swap_skip_reason = "verified_front_locked"
            else:
                axes["width"], axes["depth"] = axes["depth"], axes["width"]
                plan_horizontal_swap_applied = True
    if len(set(axes.values())) != 3:
        return identity_matrix4(), {
            "applied": False,
            "reason": "invalid_axis_mapping",
            "source_mapping": axes,
        }
    axis_index = {"X": 0, "Y": 1, "Z": 2}
    source_for_target = [
        axis_index[axes["width"]],
        axis_index[axes["depth"]],
        axis_index[axes["height"]],
    ]
    matrix3 = [[0.0, 0.0, 0.0] for _ in range(3)]
    for target_index, source_index in enumerate(source_for_target):
        matrix3[target_index][source_index] = 1.0
    determinant = (
        matrix3[0][0]
        * (matrix3[1][1] * matrix3[2][2] - matrix3[1][2] * matrix3[2][1])
        - matrix3[0][1]
        * (matrix3[1][0] * matrix3[2][2] - matrix3[1][2] * matrix3[2][0])
        + matrix3[0][2]
        * (matrix3[1][0] * matrix3[2][1] - matrix3[1][1] * matrix3[2][0])
    )
    flipped_width = determinant < 0.0
    if flipped_width:
        matrix3[0][source_for_target[0]] = -1.0
    matrix4 = [
        [matrix3[0][0], matrix3[0][1], matrix3[0][2], 0.0],
        [matrix3[1][0], matrix3[1][1], matrix3[1][2], 0.0],
        [matrix3[2][0], matrix3[2][1], matrix3[2][2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    applied = matrix4 != identity_matrix4()
    return matrix4, {
        "applied": applied,
        "reason": (
            "front_verified_descriptor_reconciled"
            if front_descriptor_reconciled
            else (
                "verified_front_locked"
                if verified_horizontal_front and not applied
                else (
                    "up_axis_guard_horizontal_align"
                    if up_guard_applied
                    else (
                        "plan_horizontal_wd_swap"
                        if plan_horizontal_swap_applied
                        else ("semantic_dimensions" if applied else "already_canonical")
                    )
                )
            )
        ),
        "source_mapping": axes,
        "original_source_mapping": original_axes,
        "target_mapping": {"width": "X", "depth": "Y", "height": "Z"},
        "up_axis_guard_applied": up_guard_applied,
        "front_guard_applied": front_guard_applied,
        "front_descriptor_reconciled": front_descriptor_reconciled,
        "verified_front_axis": verified_front_axis,
        "verified_front_locked": verified_horizontal_front,
        "plan_horizontal_swap_candidate": plan_horizontal_swap_candidate,
        "plan_horizontal_swap_applied": plan_horizontal_swap_applied,
        "horizontal_swap_skip_reason": horizontal_swap_skip_reason,
        "horizontal_identity_cost": horizontal_identity_cost,
        "horizontal_swapped_cost": horizontal_swapped_cost,
        "flipped_width": flipped_width,
        "matrix": matrix4,
    }


def yaw_deg_to_rotation_euler(yaw_deg: float) -> list[float]:
    """Canonical yaw around world +Z -> Blender XYZ Euler radians."""
    return [0.0, 0.0, math.radians(float(yaw_deg))]


def rotation_euler_to_yaw_deg(rotation_euler: list[float] | None) -> float:
    if not rotation_euler or len(rotation_euler) < 3:
        return 0.0
    return float(math.degrees(float(rotation_euler[2])))


def placement_from_xyz_yaw(
    *,
    position_xyz: list[float] | None = None,
    yaw_deg: float = 0.0,
    scale: list[float] | None = None,
) -> dict[str, Any]:
    loc = list(position_xyz or [0.0, 0.0, 0.0])
    while len(loc) < 3:
        loc.append(0.0)
    sc = list(scale or [1.0, 1.0, 1.0])
    while len(sc) < 3:
        sc.append(1.0)
    return {
        "location": [float(loc[0]), float(loc[1]), float(loc[2])],
        "rotation_euler": yaw_deg_to_rotation_euler(yaw_deg),
        "scale": [float(sc[0]), float(sc[1]), float(sc[2])],
        "yaw_deg": float(yaw_deg),
    }


def normalize_size_wdh(size_wdh: list[float] | None) -> list[float] | None:
    if size_wdh is None:
        return None
    if len(size_wdh) < 3:
        raise ValueError("size_wdh requires [W, D, H]")
    return [float(size_wdh[0]), float(size_wdh[1]), float(size_wdh[2])]


def build_canonical_pose(
    *,
    size_wdh: list[float] | None = None,
    symmetry: SymmetryKind = "none",
    front_confidence: float | None = None,
    source_frame: SourceFrame | dict[str, Any] | None = None,
    source_to_canonical: list[list[float]] | None = None,
    notes: str = "",
) -> CanonicalPose:
    size = normalize_size_wdh(size_wdh)
    if front_confidence is None:
        front_confidence = 0.0 if symmetry == "no_semantic_front" else 1.0
    src = None
    if source_frame is not None:
        src = (
            source_frame
            if isinstance(source_frame, SourceFrame)
            else SourceFrame.model_validate(source_frame)
        )
    return CanonicalPose(
        size_wdh=size,
        symmetry=symmetry,
        front_confidence=float(front_confidence),
        source_frame=src,
        source_to_canonical=source_to_canonical or identity_matrix4(),
        notes=notes,
    )


def canonical_pose_from_legacy_descriptor(
    desc: AssetPoseDescriptor | dict[str, Any] | None,
    *,
    size_wdh: list[float] | None = None,
) -> CanonicalPose:
    if desc is None:
        return build_canonical_pose(size_wdh=size_wdh, notes="legacy_missing_descriptor")
    if isinstance(desc, dict):
        desc = AssetPoseDescriptor.model_validate(desc)
    size = size_wdh
    if size is None and desc.local_bbox_size and len(desc.local_bbox_size) >= 3:
        # Prefer semantic mapped size if available
        sem = desc.semantic_size(desc.local_bbox_size)
        size = [sem["width"], sem["depth"], sem["height"]]
    front = desc.primary_front()
    symmetry: SymmetryKind = "none"
    conf = float(desc.descriptor_confidence or 0.0)
    if front == "unknown" or conf < 0.2:
        symmetry = "no_semantic_front"
        conf = 0.0
    src = SourceFrame(
        up_axis=str(desc.up_axis or "unknown"),
        front_axis=str(front),
        origin_local=list(desc.origin_local or [0.0, 0.0, 0.0]),
        notes="adapted_from_pose_descriptor",
        wrapper_applied=False,
    )
    return build_canonical_pose(
        size_wdh=size,
        symmetry=symmetry,
        front_confidence=conf,
        source_frame=src,
        notes="legacy_pose_descriptor_adaptation",
    )


def pose_descriptor_from_canonical(
    pose: CanonicalPose,
    *,
    source_type: str = "procedural",
) -> AssetPoseDescriptor:
    from assets.pose_descriptor import SourceType

    st: SourceType
    if source_type in {"procedural", "3d_gen", "library", "unknown"}:
        st = source_type  # type: ignore[assignment]
    else:
        st = "unknown"
    bbox = pose.size_xyz()
    fronts: list[AxisCandidate] = []
    if pose.has_semantic_front():
        fronts = [
            AxisCandidate(
                axis="+Y",
                confidence=float(pose.front_confidence),
                evidence="canonical_v1",
            )
        ]
    else:
        fronts = [
            AxisCandidate(axis="unknown", confidence=0.0, evidence="no_semantic_front")
        ]
    return AssetPoseDescriptor(
        source_type=st,
        local_bbox_size=bbox,
        origin_local=[0.0, 0.0, 0.0],
        up_axis="+Z",
        front_axis_candidates=fronts,
        semantic_dimensions=SemanticDimensions(
            width_axis="X", depth_axis="Y", height_axis="Z"
        ),
        symmetry=[pose.symmetry] if pose.symmetry != "none" else [],
        descriptor_confidence=float(pose.front_confidence),
        evidence=["canonical_v1"],
        notes=pose.notes or "from_canonical_pose",
    )


def compare_canonical_dimensions(
    *,
    size_wdh: list[float],
    bbox_xyz: list[float],
    hard_lo: float = 0.35,
    hard_hi: float = 2.5,
    warn_lo: float = 0.5,
    warn_hi: float = 2.0,
) -> tuple[list[str], list[str]]:
    hard: list[str] = []
    warn: list[str] = []
    labels = ("width/X", "depth/Y", "height/Z")
    for i, label in enumerate(labels):
        want = float(size_wdh[i]) if i < len(size_wdh) else 0.0
        got = float(bbox_xyz[i]) if i < len(bbox_xyz) else 0.0
        if want <= 0:
            continue
        ratio = got / want
        msg = f"{label} size~{got:.3f} vs target {want:.3f} (ratio={ratio:.2f})"
        if ratio < hard_lo or ratio > hard_hi:
            hard.append(msg)
        elif ratio < warn_lo or ratio > warn_hi:
            warn.append(msg)
    return hard, warn


def canonical_prompt_block(
    *,
    audience: Literal["main", "asset"] = "main",
    include_perception: bool = False,
) -> str:
    doc = (
        CANONICAL_PROTOCOL_DOC_PERCEPTION
        if include_perception and audience == "main"
        else CANONICAL_PROTOCOL_DOC_BASE
    )
    if audience == "asset":
        extra = (
            "\nWhen modeling, build geometry in this canonical local frame. "
            "Never create a mesh named exactly the asset_id "
            "(reserved for the scene import root). "
            "The asset root origin must sit on the bottom support center."
        )
    elif include_perception:
        extra = (
            "\nWhen placing assets, position_xyz is the canonical root "
            "(bottom support center) in Blender world Z-up. "
            "yaw_deg rotates the canonical root around world +Z. "
            "Create/revise tools place the canonical root; do not move part meshes. "
            "Perception evidence is relative to an anchor support center — "
            "never paste relative deltas as world position_xyz."
        )
    else:
        extra = (
            "\nWhen placing assets, position_xyz is the canonical root "
            "(bottom support center) in Blender world Z-up. "
            "yaw_deg rotates the canonical root around world +Z. "
            "Create/revise tools place the canonical root; do not move part meshes."
        )
    return doc + extra
