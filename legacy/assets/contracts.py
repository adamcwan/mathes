"""Typed records for an isolated asset job."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from assets.geometry_relations import GeometryRelationSpec
from assets.pose_descriptor import AssetPoseDescriptor, TransformProvenance, load_pose_descriptor

AssetStrategyName = Literal["auto", "procedural", "hybrid", "3d_gen"]
AssetJobStatus = Literal[
    "CREATED",
    "QUEUED",
    "LEASED",
    "RUNNING",
    "REVIEW_READY",
    "REVISION_QUEUED",
    "ACCEPTED",
    "PUBLISHING",
    "PUBLISHED",
    "FAILED_RETRYABLE",
    "FAILED_FINAL",
    "CANCELLED",
]
SceneBindStatus = Literal[
    "NOT_IMPORTED",
    "IMPORTING",
    "IMPORTED",
    "REPLACEMENT_PENDING",
    "REPLACED",
    "IMPORT_FAILED",
]

_THREE_D_GEN_MATERIAL_INSTRUCTIONS = (
    "ASSET_MATERIAL_CONTRACT: this imported 3d_gen asset is an atomic textured "
    "asset. A shared PBR atlas may encode the colors and identities of all visible "
    "parts. Treat child meshes and materials as read-only and preserve existing "
    "texture links. For appearance changes, call revise_asset instead of recoloring "
    "the asset in the main scene."
)


def build_imported_material_contract(
    *,
    strategy: str | None = None,
    provider: str | None = None,
) -> dict[str, Any] | None:
    """Return main-scene editing guidance for provider-authored 3D assets."""
    if (
        str(strategy or "").lower() != "3d_gen"
        and str(provider or "").lower() != "hunyuan3d"
    ):
        return None
    return {
        "appearance_edit_policy": "provider_pbr_read_only",
        "material_topology": "shared_texture_atlas_or_unknown",
        "allowed_scene_edits": ["root_transform"],
        "appearance_fix_tool": "revise_asset",
        "instructions": _THREE_D_GEN_MATERIAL_INSTRUCTIONS,
    }


def build_scene_usage(
    asset_id: str,
    *,
    part_ids: list[str] | None = None,
    placement_hint: dict[str, Any] | None = None,
    imported: bool = False,
    pose_descriptor: AssetPoseDescriptor | dict[str, Any] | None = None,
    transform_provenance: TransformProvenance | dict[str, Any] | None = None,
    strategy: str | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    hint = dict(placement_hint or {})
    has_location = hint.get("location") is not None
    loc = list(hint.get("location") or [])
    rot = list(hint.get("rotation_euler") or [0.0, 0.0, 0.0])
    scale = list(hint.get("scale") or [1.0, 1.0, 1.0])
    while len(rot) < 3:
        rot.append(0.0)
    while len(scale) < 3:
        scale.append(1.0)
    parts = [f"{asset_id}__{p}" for p in (part_ids or []) if p]
    when = "after import_asset" if not imported else "now in scene.blend"
    pose = load_pose_descriptor(pose_descriptor)
    pose_dump = pose.model_dump() if pose else None
    front = pose.primary_front() if pose else "unknown"
    up = pose.up_axis if pose else "unknown"
    layout_snippet = (
        f"obj = bpy.data.objects.get('{asset_id}')\n"
        f"if obj:\n"
        f"    # set location/rotation_euler/scale on ROOT only\n"
        f"    pass"
    )
    if has_location and len(loc) >= 3:
        layout_snippet = (
            f"obj = bpy.data.objects.get('{asset_id}')\n"
            f"if obj:\n"
            f"    obj.location = ({float(loc[0])}, {float(loc[1])}, {float(loc[2])})\n"
            f"    obj.rotation_euler = ({float(rot[0])}, {float(rot[1])}, {float(rot[2])})\n"
            f"    obj.scale = ({float(scale[0])}, {float(scale[1])}, {float(scale[2])})"
        )
    prov = None
    if transform_provenance is not None:
        prov = (
            transform_provenance.model_dump()
            if isinstance(transform_provenance, TransformProvenance)
            else dict(transform_provenance)
        )
    material_contract = build_imported_material_contract(
        strategy=strategy,
        provider=provider,
    )
    material_note = (
        f" {material_contract['instructions']}" if material_contract is not None else ""
    )
    return {
        "asset_id": asset_id,
        "collection": f"ASSET__{asset_id}",
        "root_object": asset_id,
        "do_not_move": parts,
        "when": when,
        "pose_descriptor": pose_dump,
        "up_axis": up,
        "front_axis": front,
        "front_axis_candidates": (
            [c.model_dump() for c in pose.front_axis_candidates] if pose else []
        ),
        "descriptor_confidence": pose.descriptor_confidence if pose else 0.0,
        "transform_provenance": prov,
        "import_hint": {
            "placement_hint": (
                {
                    "location": list(loc),
                    "rotation_euler": list(rot),
                    "scale": list(scale),
                }
                if has_location
                else {
                    "required": True,
                    "note": "Agent must supply location (and preferably rotation_euler) explicitly; plan is advisory only.",
                }
            )
        },
        "layout_snippet": layout_snippet,
        "material_contract": material_contract,
        "instructions": (
            f"SCENE_USAGE: move object '{asset_id}' only "
            f"(collection ASSET__{asset_id}); do not move part meshes. "
            f"Pass explicit placement_hint.location on import_asset "
            f"(plan is advisory; empty placement is rejected unless staging=true). "
            f"Use pose_descriptor up={up} front={front} to choose root rotation; "
            f"orbit/focus when front is unknown/low-confidence."
            f"{material_note}"
        ),
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str = "") -> str:
    raw = uuid4().hex
    return f"{prefix}{raw}" if prefix else raw


class AssetBudget(BaseModel):
    max_rounds: int = 16
    max_llm_tokens: int = 250000
    max_blender_execs: int = 10
    max_renders: int = 6
    max_verifier_calls: int = 5
    max_provider_calls: int = 3
    max_cost_usd: float = 10.0
    deadline_seconds: int = 3600


class AssetBudgetUsage(BaseModel):
    rounds: int = 0
    llm_tokens: int = 0
    blender_execs: int = 0
    blender_internal_execs: int = 0
    renders: int = 0
    verifier_calls: int = 0
    provider_calls: int = 0
    provider_cache_hits: int = 0
    cost_usd: float = 0.0


class AssetPlanPart(BaseModel):
    part_id: str
    role: str = "other"
    notes: str = ""


class AssetPlan(BaseModel):

    target_localization: str = ""
    overall_approach: str = ""
    parts: list[AssetPlanPart] = Field(default_factory=list)
    modeling_order: list[str] = Field(default_factory=list)
    style_notes: str = ""
    geometry_relations: list[GeometryRelationSpec] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now)


class VisualVerificationReport(BaseModel):
    delivery_policy: str = 'legacy'
    assessment_status: Literal['complete','incomplete'] = 'complete'
    critical_structure_errors: list[dict[str,str]] = Field(default_factory=list)
    delivery_decision: Literal['keep','review','reject'] | None = None
    accepted_variations: list[str] = Field(default_factory=list)
    verdict: Literal["pass", "revise", "fail"] = "revise"
    sofa_identity: float | None = 0.0
    part_completeness: float | None = 0.0
    proportion_and_layout: float | None = 0.0
    reference_similarity: float | None = 0.0
    material_and_style: float | None = 0.0
    multi_view_consistency: float | None = 0.0
    render_legibility: float | None = 0.0
    confidence: float | None = 0.0
    blocking_findings: list[str] = Field(default_factory=list)
    edit_suggestions: str = ""
    average_score: float | None = 0.0
    raw: dict[str, Any] = Field(default_factory=dict)

    def compute_average(self) -> float | None:
        vals = [
            self.sofa_identity,
            self.part_completeness,
            self.proportion_and_layout,
            self.reference_similarity,
            self.material_and_style,
            self.multi_view_consistency,
            self.render_legibility,
        ]
        vals=[v for v in vals if v is not None]
        self.average_score = sum(vals) / len(vals) if vals else None
        return self.average_score


class OrientationVerificationReport(BaseModel):
    verdict: Literal["pass", "revise", "fail"] = "revise"
    front_toward_plus_y: bool = False
    up_ok: bool = True
    suggested_delta_yaw_deg: float = 0.0
    suggested_up_fix: Literal[
        "none", "lay_flat_xy", "stand_up_z", "face_plus_y"
    ] = "none"
    confidence: float = 0.0
    evidence: str = ""
    blocking_findings: list[str] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)


class ReferenceImageRef(BaseModel):
    uri: str
    role: str = "appearance"
    sha256: str | None = None
    crop_bbox: list[float] | None = None  # [x0,y0,x1,y1] normalized 0-1


class TargetMaskRecord(BaseModel):
    """Persisted target mask for 3d_gen image2mesh."""

    mask_id: str
    target_description: str
    reference_image_uri: str
    quality: Literal["usable", "retry"] = "retry"
    bbox_xyxy: list[int] | None = None
    area_ratio: float = 0.0
    mask_path: str = ""
    masked_rgba_path: str | None = None
    crop_path: str | None = None
    overlay_path: str | None = None
    source: str = "unknown"
    refinement: str | None = None
    created_at: str = Field(default_factory=utc_now)


class AssetConstraints(BaseModel):
    target_dimensions_m: list[float] | None = None
    style: str | None = None
    poly_budget: int | None = None
    required_parts: list[str] = Field(default_factory=list)
    placement_hint: dict[str, Any] = Field(default_factory=dict)
    physics_hint: dict[str, Any] = Field(default_factory=dict)


class ValidationIssue(BaseModel):
    code: str
    message: str
    severity: Literal["hard", "warning"] = "hard"
    part_id: str | None = None


class ValidationReport(BaseModel):
    ok: bool
    hard_failures: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)
    part_ids: list[str] = Field(default_factory=list)
    bbox_m: list[float] | None = None
    poly_count: int | None = None
    pose_descriptor: AssetPoseDescriptor | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class AssetRevision(BaseModel):
    revision: int
    strategy_used: AssetStrategyName | None = None
    strategy_reason: str = ""
    candidate_blend: str | None = None
    candidate_sha256: str | None = None
    preview_paths: list[str] = Field(default_factory=list)
    validation: ValidationReport | None = None
    visual_verification: VisualVerificationReport | None = None
    feedback: str | None = None
    created_at: str = Field(default_factory=utc_now)
    notes: str = ""


class PublishRecord(BaseModel):
    asset_key: str
    version_id: str
    blend_path: str
    manifest_path: str
    provenance_path: str
    validation_path: str
    preview_paths: list[str] = Field(default_factory=list)
    sha256: str
    published_at: str = Field(default_factory=utc_now)
    pose_descriptor: AssetPoseDescriptor | None = None


class AssetJobEvent(BaseModel):
    sequence: int
    event_type: str
    message: str
    data: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now)


class SubmitAssetRequest(BaseModel):
    protocol_version: str = "1.0"
    request_id: str = Field(default_factory=lambda: new_id("req_"))
    idempotency_key: str | None = None
    parent_run_id: str
    asset_id: str
    display_name: str
    description: str = ""
    strategy: AssetStrategyName = "auto"
    reference_images: list[ReferenceImageRef] = Field(default_factory=list)
    constraints: AssetConstraints = Field(default_factory=AssetConstraints)
    budget: AssetBudget = Field(default_factory=AssetBudget)
    provider: str = "auto"
    priority: int = 0
    seed_procedural_code: str | None = None


class ReviseAssetRequest(BaseModel):
    job_id: str
    expected_revision: int
    base_version_id: str | None = None
    feedback_id: str = Field(default_factory=lambda: new_id("fb_"))
    instructions: str
    annotations: list[dict[str, Any]] = Field(default_factory=list)
    budget_increment: AssetBudget | None = None


class AssetJob(BaseModel):
    schema_version: str = "1.0.0"
    job_id: str
    request_id: str
    idempotency_key: str
    parent_run_id: str
    asset_id: str
    display_name: str
    description: str = ""
    strategy_requested: AssetStrategyName = "auto"
    strategy_resolved: AssetStrategyName | None = None
    strategy_reason: str = ""
    status: AssetJobStatus = "CREATED"
    scene_bind_status: SceneBindStatus = "NOT_IMPORTED"
    revision: int = 0
    sequence: int = 0
    reference_images: list[ReferenceImageRef] = Field(default_factory=list)
    constraints: AssetConstraints = Field(default_factory=AssetConstraints)
    budget: AssetBudget = Field(default_factory=AssetBudget)
    usage: AssetBudgetUsage = Field(default_factory=AssetBudgetUsage)
    provider: str = "auto"
    priority: int = 0
    lease_owner: str | None = None
    lease_until: str | None = None
    revisions: list[AssetRevision] = Field(default_factory=list)
    published: PublishRecord | None = None
    internal_plan: AssetPlan | None = None
    active_mask_id: str | None = None
    mask_records: list[TargetMaskRecord] = Field(default_factory=list)
    generation_reference_uri: str | None = None
    resolved_required_parts: list[str] = Field(default_factory=list)
    verifier_reports: list[VisualVerificationReport] = Field(default_factory=list)
    latest_verifier_feedback: str = ""
    mode: Literal["fixture", "llm"] = "fixture"
    seed_procedural_code: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)

    def touch(self) -> None:
        self.updated_at = utc_now()

    def append_event_seq(self) -> int:
        self.sequence += 1
        self.touch()
        return self.sequence

    def current_revision(self) -> AssetRevision | None:
        if not self.revisions:
            return None
        return self.revisions[-1]

    def compact_summary(self) -> dict[str, Any]:
        cur = self.current_revision()
        part_ids = [
            p.part_id for p in (self.internal_plan.parts if self.internal_plan else [])
        ]
        if not part_ids and self.resolved_required_parts:
            part_ids = list(self.resolved_required_parts)
        usage = build_scene_usage(
            self.asset_id,
            part_ids=part_ids,
            placement_hint=(self.constraints.placement_hint or None),
            imported=self.scene_bind_status == "IMPORTED",
            pose_descriptor=(
                self.published.pose_descriptor if self.published else None
            ),
            strategy=self.strategy_resolved or self.strategy_requested,
            provider=self.provider,
        )
        return {
            "job_id": self.job_id,
            "asset_id": self.asset_id,
            "display_name": self.display_name,
            "status": self.status,
            "scene_bind_status": self.scene_bind_status,
            "revision": self.revision,
            "strategy_requested": self.strategy_requested,
            "strategy_resolved": self.strategy_resolved,
            "published": self.published.model_dump() if self.published else None,
            "validation_ok": cur.validation.ok if cur and cur.validation else None,
            "visual_verdict": (
                cur.visual_verification.verdict
                if cur and cur.visual_verification
                else None
            ),
            "latest_verifier_feedback": (self.latest_verifier_feedback or "")[:800],
            "visual_verification": cur.visual_verification.model_dump() if cur and cur.visual_verification else None,
            "review_required": bool(cur and cur.visual_verification and cur.visual_verification.verdict == "revise"),
            "delivery_policy": cur.visual_verification.delivery_policy if cur and cur.visual_verification else None,
            "delivery_decision": cur.visual_verification.delivery_decision if cur and cur.visual_verification else None,
            "non_blocking_differences": cur.visual_verification.accepted_variations if cur and cur.visual_verification else [],
            "review_feedback": cur.feedback if cur else None,
            "candidate_blend": cur.candidate_blend if cur else None,
            "internal_plan_parts": part_ids,
            "scene_usage": usage,
            "preview_paths": cur.preview_paths if cur else [],
            "usage": self.usage.model_dump(),
            "error_code": self.error_code,
            "error_message": self.error_message,
            "next_allowed_actions": self.next_allowed_actions(),
            "mode": self.mode,
        }

    def next_allowed_actions(self) -> list[str]:
        if self.status in {"QUEUED", "LEASED", "RUNNING", "REVISION_QUEUED"}:
            return ["status", "wait", "cancel"]
        if self.status == "REVIEW_READY":
            return ["status", "revise", "accept", "cancel"]
        if self.status == "PUBLISHED":
            return ["status", "import"]
        if self.status == "FAILED_RETRYABLE":
            from native3d.local_mesh_runtime import LOCAL_MESH_ERRORS
            if self.error_code in LOCAL_MESH_ERRORS:
                return ['status', 'resume', 'cancel']
            return ["status", "revise", "cancel"]
        if self.status in {"FAILED_FINAL", "CANCELLED"}:
            return ["status"]
        if self.status in {"ACCEPTED", "PUBLISHING"}:
            return ["status", "wait"]
        return ["status"]
