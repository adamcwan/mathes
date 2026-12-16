"""RunState: goals, plan, issues, budget, cursors."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from state.atomic_io import atomic_write_json, read_json
from state.build_plan import BuildPlan
from state.layout_plan import LayoutInstance
from state.perception_results import PerceptionResults
from state.plan_sections import BuildHint, SceneRelationSpec, SectionMeta
from state.schemas import SCHEMA_VERSION, IssueSource, IssueStatus, RunPhase
from state.tool_reliability import ToolReliabilityAssessment


class StaleVersionError(RuntimeError):
    pass


class GoalSpec(BaseModel):
    description: str
    reference_image_uri: str | None = None
    target_description: str | None = None
    mode: str = "mathes"


class PlanState(BaseModel):
    overall_description: str = ""
    detailed_plan: str = ""
    # advisory object-level layout; does not auto-fill import placement
    layout_instances: list[LayoutInstance] = Field(default_factory=list)
    scene_relations: list[SceneRelationSpec] = Field(default_factory=list)
    build_hints: list[BuildHint] = Field(default_factory=list)
    section_meta: list[SectionMeta] = Field(default_factory=list)
    updated_at_action_id: int | None = None


class ObservationTransaction(BaseModel):
    """Commit a pending observation once the verdict is durable."""

    tx_id: str
    status: Literal["pending_render", "pending_verify", "completed", "failed"] = "pending_render"
    mode: str = "main"
    render_dir: str | None = None
    render_paths: list[str] = Field(default_factory=list)
    camera_metadata: list[dict[str, Any]] = Field(default_factory=list)
    validation_path: str | None = None
    round_index: int | None = None
    triggered_by: str = ""
    created_at_action_id: int | None = None


class IssueRecord(BaseModel):
    issue_id: str
    text: str
    status: IssueStatus = IssueStatus.OPEN
    source: IssueSource = IssueSource.AGENT
    related_asset_ids: list[str] = Field(default_factory=list)
    created_at_action_id: int = 0
    resolved_at_action_id: int | None = None


class BudgetState(BaseModel):
    round: int = 0
    max_rounds: int = 60
    token_budget: int = 24000
    tokens_used_estimate: int = 0
    blender_exec_count: int = 0
    render_count: int = 0


class CursorState(BaseModel):
    current_checkpoint_id: int = 0
    next_checkpoint_id: int = 1
    last_action_id: int = 0
    next_action_id: int = 1
    manifest_version: int = 0
    undo_stack: list[int] = Field(default_factory=list)
    redo_stack: list[int] = Field(default_factory=list)


class CapabilityState(BaseModel):
    name: str
    available: bool
    provider: str
    reason: str | None = None


class FinishSummary(BaseModel):
    final_summary: str
    verification_status: Literal["unverified", "partially_verified", "verified"] = "unverified"
    simulation_status: Literal["not_run", "failed", "passed"] = "not_run"
    sim_ready_status: Literal["agent_claim_only", "unverified", "verified"] = "unverified"
    agent_claim_sim_ready: bool = False
    unresolved_issue_count: int = 0


class EvidenceAssessment(BaseModel):
    """Agent self-check of perceive_layout evidence; never auto-edits goal/plan."""

    assessment_id: str
    evidence_id: str
    decision: Literal["metric_layout", "relative_only", "reject"] = "reject"
    indicators: dict[str, Literal["pass", "uncertain", "fail"]] = Field(default_factory=dict)
    usable_instances: list[str] = Field(default_factory=list)
    rejected_instances: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    created_at_action_id: int | None = None
    stale: bool = False


class RunState(BaseModel):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    version: int = 0
    phase: RunPhase = "initializing"
    goal: GoalSpec
    plan: PlanState | None = None
    perception_results: PerceptionResults | None = None
    build_plan: BuildPlan | None = None
    issues: list[IssueRecord] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    evidence_assessments: list[EvidenceAssessment] = Field(default_factory=list)
    reliability_assessments: list[ToolReliabilityAssessment] = Field(default_factory=list)
    observation_refs: list[str] = Field(default_factory=list)
    validation_refs: list[str] = Field(default_factory=list)
    simulation_refs: list[str] = Field(default_factory=list)
    budget: BudgetState = Field(default_factory=BudgetState)
    cursors: CursorState = Field(default_factory=CursorState)
    capabilities: dict[str, CapabilityState] = Field(default_factory=dict)
    finish_summary: FinishSummary | None = None
    pending_observation: ObservationTransaction | None = None
    last_completed_observation_action_id: int | None = None
    # Opt-in harness-owned post-mutation verification. Kept as an extensible
    # payload so older run_state files and legacy profiles remain compatible.
    harness_verification: dict[str, Any] = Field(default_factory=dict)
    transform_provenance: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def bump_version(self) -> None:
        self.version += 1
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def require_version(self, expected: int | None) -> None:
        if expected is None:
            return
        if expected != self.version:
            raise StaleVersionError(
                f"Expected run_state version {expected}, found {self.version}"
            )

    def bump_round(self) -> None:
        self.budget.round += 1
        self.bump_version()

    def allocate_action_id(self) -> int:
        action_id = self.cursors.next_action_id
        self.cursors.next_action_id += 1
        self.cursors.last_action_id = action_id
        return action_id

    def allocate_checkpoint_id(self) -> int:
        checkpoint_id = self.cursors.next_checkpoint_id
        self.cursors.next_checkpoint_id += 1
        return checkpoint_id

    def open_issues(self) -> list[IssueRecord]:
        return [i for i in self.issues if i.status == IssueStatus.OPEN]

    def save(self, path) -> None:
        atomic_write_json(path, self)

    @classmethod
    def load(cls, path) -> "RunState":
        state = cls.model_validate(read_json(path))
        from state.legacy_migrate import migrate_legacy_run_state_in_memory

        return migrate_legacy_run_state_in_memory(state)

    @classmethod
    def bootstrap(
        cls,
        run_id: str,
        goal: str,
        *,
        reference_image_uri: str | None = None,
        max_rounds: int = 60,
        capabilities: dict[str, Any] | None = None,
    ) -> "RunState":
        caps = {}
        for name, payload in (capabilities or {}).items():
            if isinstance(payload, CapabilityState):
                caps[name] = payload
            else:
                caps[name] = CapabilityState.model_validate(payload)
        return cls(
            run_id=run_id,
            goal=GoalSpec(description=goal, reference_image_uri=reference_image_uri),
            budget=BudgetState(max_rounds=max_rounds),
            capabilities=caps,
            phase="initializing",
        )
