"""Create, evaluate and revise a candidate in an isolated Blender workspace."""

from __future__ import annotations

import json
import hashlib
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from agents.asset_context_manager import AssetContextManager
from agents.prompt_contracts import validate_rationale
from agents.prompt_dump import messages_to_readable_md, redact_messages
from agents.asset_execute_classify import script_mutates_geometry
from agents.asset_fast_generation import (
    FastGenCounts,
    fast_generation_block_reason,
    fast_generation_should_stop,
    record_fast_generation,
)
from agents.asset_tool_schemas import (
    ASSET_GENERATOR_TOOL_SCHEMAS,
    ASSET_LEGACY_V2_TOOL_SCHEMAS,
    LEGACY_ASSET_GENERATOR_TOOL_SCHEMAS,
    asset_tool_schemas_for_strategy,
)
from agents.asset_verifier import AssetVerifier
from agents.clean_view_verifier import CleanViewVerifier
from agents.asset_orientation_verifier import AssetOrientationVerifier
from agents.material_audit import audit_material_colors
from assets.canonical_pose import build_canonical_pose, pose_descriptor_from_canonical
from assets.footprint_axis_snap import FootprintAxisSnapConfig
from assets.front_yaw_picker import FrontYawPicker
from native3d.creator_timing import timed_job_stage
from native3d.creator_local import with_scheduler_local_pool
from assets.contracts import (
    AssetJob,
    AssetPlan,
    AssetPlanPart,
    AssetRevision,
    OrientationVerificationReport,
    VisualVerificationReport,
    utc_now,
)
from assets.scheduler import AssetScheduler
from assets.task_store import AssetTaskStore
from assets.validator import AssetValidator
from assets.workspace import AssetWorkspace
from state.atomic_io import append_jsonl, atomic_copy, atomic_write_json, file_sha256
from state.sync_coordinator import blender_fail_summary
from state.tool_result import ArtifactRef, ToolError, ToolFailure, ToolResult
from tools.assets.render_candidate import render_asset_candidate


def _workflow(job: AssetJob) -> str:
    s = (job.strategy_requested or "").strip()
    if s == "3d_gen":
        return "3d_gen"
    if s == "procedural":
        return "procedural"
    return "legacy"


def _requires_verified_front(job: AssetJob) -> bool:
    placement = dict(getattr(job.constraints, "placement_hint", None) or {})
    return bool(placement.get("wall_attachment"))


def _visual_feedback(report):
    scores=''
    if report.average_score is not None:scores+=f' avg={report.average_score:.2f}'
    if report.confidence is not None:scores+=f' confidence={report.confidence:.2f}'
    return f'verdict={report.verdict}{scores}\nblocking={report.blocking_findings}\nsuggestions={report.edit_suggestions}'


def _summary_with_blender_log(error: ToolError) -> str:
    """Build ToolResult.summary with optional Blender log tail (align main agent)."""
    details = error.details or {}
    tail = str(details.get("stderr_tail") or details.get("stdout_tail") or "")
    return blender_fail_summary(error.code or "", error.message or "", log_tail=tail)


def _tool_exception_to_result(tool: str, exc: BaseException) -> ToolResult:
    """Keep the LLM loop alive when a tool raises an unexpected exception."""
    msg = f"{type(exc).__name__}: {exc}"[:700]
    return ToolResult(
        ok=False,
        tool=tool,
        summary=(
            f"{msg}. Inspect the error and supported actions before continuing. "
            "An unknown provider outcome must be inspected before any new generation."
        ),
        error=ToolError.of("E_ASSET_GENERATOR", str(exc)[:800]),
        data={"technical_status": "error", "exception_type": type(exc).__name__},
    )


class AssetDecisionBackend(Protocol):
    def decide(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> Any: ...


@dataclass
class AssetSubagentConfig:
    max_rounds: int = 14
    max_rebuild_cycles: int = 5
    auto_render_verify_after_execute: bool = False
    require_initialize_first: bool = True
    auto_structural_check_on_finish: bool = True
    publish_on_finish: bool = False
    allow_best_effort_finish: bool = True
    promote_best_score_on_exhaust: bool = True
    # v2 | legacy
    tool_profile: str = "v2"
    require_visual_pass_on_finish: bool = False
    include_external_visual_default: bool = True
    include_orientation_visual_default: bool = False
    require_orientation_pass_on_finish: bool = False
    max_orientation_revise_rounds: int = 2
    max_orientation_apply_count: int = 2
    # Off: original tools, prompts, snap, and rebuild accounting.
    sub_creator_fast: bool = False
    deterministic_fast_path: bool = False
    cache_clean_view_reviews: bool = False
    joint_quality_front: bool = False
    fused_review_rendering: bool = False
    fused_finalization: bool = False
    fused_normalization: bool = False
    fused_pose_inspection: bool = False
    clean_view_strategy: str = 'front_lr'
    mesh_provider: str = 'hunyuan3d'

    def __post_init__(self):
        if self.fused_review_rendering and not self.joint_quality_front:
            raise ValueError('Bundled rendering requires joint_quality_front')


@dataclass
class _ScoredSnapshot:
    cycle: int
    score: float
    verdict: str
    candidate: str
    render_paths: list[str]
    visual: VisualVerificationReport | None = None


@dataclass
class _CandidateRecord:
    candidate_id: str
    provider: str
    mode: str
    dir: str
    blend_path: str
    glb_path: str | None = None
    preview_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    verification_id: str | None = None


@dataclass
class _LoopState:
    workspace: AssetWorkspace
    recent_results: list[ToolResult] = field(default_factory=list)
    latest_render_paths: list[str] = field(default_factory=list)
    latest_structural: dict[str, Any] = field(default_factory=dict)
    latest_validation_ok: bool = False
    latest_visual: VisualVerificationReport | None = None
    latest_orientation: OrientationVerificationReport | None = None
    orientation_revise_rounds: int = 0
    orientation_apply_count: int = 0
    latest_verification_id: str | None = None
    last_geometry_action_id: int = 0
    last_verified_action_id: int = -1
    action_seq: int = 0
    initialized: bool = False
    finished: bool = False
    renders_stale: bool = False
    consecutive_executes: int = 0
    rebuild_cycles: int = 0
    scored_snapshots: list[_ScoredSnapshot] = field(default_factory=list)
    canonical_pose: dict[str, Any] = field(default_factory=dict)
    candidates: list[_CandidateRecord] = field(default_factory=list)
    active_candidate_id: str | None = None
    generation_source: str | None = None  # procedural | 3d_gen
    postprocessed_by_execute_code: bool = False
    fast_mutating_executes: int = 0
    fast_gen: FastGenCounts = field(default_factory=FastGenCounts)

class AssetSubagent:

    def __init__(
        self,
        store: AssetTaskStore,
        *,
        blender_command: Path,
        empty_scene: Path,
        scheduler: AssetScheduler,
        validator: AssetValidator,
        generator_backend: AssetDecisionBackend,
        verifier: AssetVerifier,
        orientation_verifier: AssetOrientationVerifier | None = None,
        config: AssetSubagentConfig | None = None,
        context: AssetContextManager | None = None,
        providers: Any | None = None,
        image_gen_client: Any | None = None,
        clean_view_verifier: CleanViewVerifier | None = None,
        footprint_axis_snap: FootprintAxisSnapConfig | None = None,
        front_yaw_picker: FrontYawPicker | None = None,
    ):
        self.store = store
        self.blender_command = Path(blender_command)
        self.empty_scene = Path(empty_scene)
        self.scheduler = scheduler
        self.validator = validator
        self.backend = generator_backend
        self.verifier = verifier
        self.orientation_verifier = orientation_verifier
        self.config = config or AssetSubagentConfig()
        self.context = context or AssetContextManager()
        self.providers = providers
        self.image_gen_client = image_gen_client
        self.clean_view_verifier = clean_view_verifier
        self.footprint_axis_snap = footprint_axis_snap or FootprintAxisSnapConfig()
        self.front_yaw_picker = front_yaw_picker
        # Smoke tests set this to an existing glb. Provider HTTP is skipped.
        self.replay_glb_path: Path | None = None

    def job_workspace_root(self, job_id: str) -> Path:
        return self.store.job_dir(job_id) / "workspace"

    def generator_dir(self, job_id: str) -> Path:
        return self.store.job_dir(job_id) / "generator"

    def _sync_workspace_manifest(
        self,
        loop: _LoopState,
        *,
        blend_path: Path | None = None,
        bump_checkpoint: bool = True,
    ) -> None:
        """Inspect blend and persist scene_manifest after external mesh import."""
        blend = Path(blend_path or loop.workspace.paths.scene_blend)
        if not blend.is_file():
            raise ToolFailure.of("E_ASSET_MISSING", f"workspace blend missing: {blend}")
        state = loop.workspace.load_state()
        checkpoint_id = int(state.get("next_checkpoint_id", 1)) if bump_checkpoint else int(
            state.get("current_checkpoint_id", 0)
        )
        manifest_version = int(state.get("manifest_version", 0)) + 1
        man=None
        config=getattr(self,'config',None);capture_diagnostics={}
        if getattr(config,'fused_normalization',False) or getattr(config,'fused_pose_inspection',False):
            from native3d.creator_normalization import captured_manifest
            man=captured_manifest(blend,loop.workspace.inspector,checkpoint_id=checkpoint_id,
                                  manifest_version=manifest_version,diagnostics=capture_diagnostics)
        if man is not None:
            counter=('_pose_manifest_hits' if capture_diagnostics.get('capture_kind')=='pose'
                     else '_normalization_manifest_hits')
            setattr(self,counter,getattr(self,counter,0)+1)
        else:
            man = loop.workspace.inspector.inspect_blend(blend,checkpoint_id=checkpoint_id,manifest_version=manifest_version)
        atomic_copy(blend, loop.workspace.paths.scene_blend)
        atomic_copy(blend, loop.workspace.paths.checkpoint(checkpoint_id))
        man.save(loop.workspace.paths.scene_manifest)
        atomic_write_json(
            loop.workspace.paths.manifest_history_dir / f"{checkpoint_id:06d}.json",
            man.model_dump(mode="json"),
        )
        if bump_checkpoint:
            state["current_checkpoint_id"] = checkpoint_id
            state["next_checkpoint_id"] = checkpoint_id + 1
        state["manifest_version"] = man.manifest_version
        loop.workspace.save_state(state)

    def _restore_loop_from_prior_rounds(
        self,
        job: AssetJob,
        loop: _LoopState,
        *,
        prompts_root: Path,
    ) -> None:
        """Rebuild in-memory loop state when resuming mid-job (e.g. after round 1)."""
        if job.usage.rounds <= 0:
            return
        for round_idx in range(job.usage.rounds):
            tr_path = prompts_root / f"round_{round_idx:02d}" / "tool_result.json"
            if not tr_path.is_file():
                continue
            try:
                payload = json.loads(tr_path.read_text(encoding="utf-8"))
                result = ToolResult.model_validate(payload)
            except Exception:
                continue
            loop.recent_results.append(result)
            tool = result.tool or ""
            data = result.data if isinstance(result.data, dict) else {}
            if self.config.sub_creator_fast and _workflow(job) == "3d_gen":
                decision_path = tr_path.with_name("decision.json")
                action = tool
                if decision_path.is_file():
                    action = str(json.loads(decision_path.read_text(encoding="utf-8")).get("tool") or tool)
                if data.get('fast_do_not_count') or self._non_generation_error(result):
                    continue
                if result.error and result.error.code=='E_INVALID_ARGUMENT':
                    continue
                record_fast_generation(loop.fast_gen, action,
                    ok=bool(data.get("fast_mesh_generated")) or result.ok,
                    fallback_allowed=bool(data.get("fast_fallback_allowed")))
            if tool in {"image2mesh", "text2mesh", "generate_3d"} and result.ok:
                cid = str(data.get("candidate_id") or "")
                cand_dir = self._candidates_root(job) / cid if cid else None
                blend_path = ""
                if cand_dir and cand_dir.is_dir():
                    norm = cand_dir / "normalize" / "candidate.blend"
                    blend_path = str(norm) if norm.is_file() else ""
                if not blend_path:
                    gen_path = cand_dir / "generation.json" if cand_dir else None
                    if gen_path and gen_path.is_file():
                        gen = json.loads(gen_path.read_text(encoding="utf-8"))
                        glb = ((gen.get("generated") or {}).get("glb_path")) or ""
                        if glb:
                            blend_path = str(cand_dir / Path(glb).name) if cand_dir else glb
                loop.candidates.append(
                    _CandidateRecord(
                        candidate_id=cid or f"cand_{round_idx:03d}",
                        provider=str(data.get("provider") or job.provider or "unknown"),
                        mode=str(data.get("mode") or "image_to_3d"),
                        dir=str(cand_dir) if cand_dir else "",
                        blend_path=blend_path,
                        glb_path=str(data.get("glb_path") or "") or None,
                        preview_path=str(data.get("preview_path") or "") or None,
                        metadata=(
                            data.get("metadata")
                            if isinstance(data.get("metadata"), dict)
                            else {}
                        ),
                    )
                )
                loop.active_candidate_id = cid or loop.active_candidate_id
                loop.generation_source = "3d_gen"
                loop.rebuild_cycles += 1
                loop.action_seq = int(data.get("last_geometry_action_id") or loop.action_seq + 1)
                loop.last_geometry_action_id = loop.action_seq
                loop.renders_stale = True
        if len(loop.recent_results) > 8:
            loop.recent_results = loop.recent_results[-8:]
        if not loop.active_candidate_id:
            self._restore_candidates_from_disk(job, loop)

    def _restore_candidates_from_disk(self, job: AssetJob, loop: _LoopState) -> None:
        """Recover 3d_gen candidate state when image2mesh ran but prompt artifacts are missing."""
        cand_root = self._candidates_root(job)
        if not cand_root.is_dir():
            return
        for cand_dir in sorted(cand_root.iterdir()):
            if not cand_dir.is_dir():
                continue
            gen_path = cand_dir / "generation.json"
            if not gen_path.is_file():
                continue
            try:
                gen = json.loads(gen_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            tool = str(gen.get("tool") or "")
            if tool not in {"image2mesh", "text2mesh", "generate_3d", "reference_to_mesh"}:
                continue
            cid = str(gen.get("candidate_id") or cand_dir.name)
            if any(c.candidate_id == cid for c in loop.candidates):
                continue
            generated = gen.get("generated") if isinstance(gen.get("generated"), dict) else {}
            norm = cand_dir / "normalize" / "candidate.blend"
            blend_path = str(norm) if norm.is_file() else ""
            if not blend_path:
                glb = str(generated.get("glb_path") or "")
                local_glb = cand_dir / Path(glb).name if glb else cand_dir / "result_glb.glb"
                if local_glb.is_file():
                    blend_path = str(local_glb)
                elif glb:
                    blend_path = glb
            glb_path = cand_dir / Path(str(generated.get('glb_path') or 'result_glb.glb')).name
            loop.candidates.append(
                _CandidateRecord(
                    candidate_id=cid,
                    provider=str(generated.get("provider") or job.provider or "unknown"),
                    mode=str(gen.get("mode") or "image_to_3d"),
                    dir=str(cand_dir),
                    blend_path=blend_path,
                    glb_path=str(glb_path) if glb_path.is_file() else str(generated.get("glb_path") or "") or None,
                    preview_path=str(generated.get("preview_path") or "") or None,
                    metadata=(
                        generated.get("metadata")
                        if isinstance(generated.get("metadata"), dict)
                        else {}
                    ),
                )
            )
            loop.active_candidate_id = cid
            loop.generation_source = "3d_gen"
            loop.rebuild_cycles = max(loop.rebuild_cycles, 1)
            loop.action_seq = max(loop.action_seq, 1)
            loop.last_geometry_action_id = loop.action_seq
            loop.renders_stale = True

    @with_scheduler_local_pool
    def run_job(self, job_id: str) -> AssetJob:
        job = self.store.load(job_id)
        if job.status not in {"QUEUED", "REVISION_QUEUED", "FAILED_RETRYABLE", "LEASED"}:
            return job

        if job.status != "LEASED":
            if not self.scheduler.try_lease(job, worker_id="asset-generator"):
                return job
            self.store.append_event(job, "leased", "leased by asset-generator")

        try:
            job.status = "RUNNING"
            # Keep strategy unresolved until the first generation action when auto/legacy.
            if job.strategy_requested in {"procedural", "3d_gen"}:
                job.strategy_resolved = job.strategy_requested
                job.strategy_reason = f"explicit strategy={job.strategy_requested}"
            elif job.strategy_requested == "auto":
                job.strategy_resolved = None
                job.strategy_reason = (
                    "legacy auto: Asset Generator may choose generate_3d / procedural"
                )
            else:
                job.strategy_resolved = job.strategy_requested
                job.strategy_reason = f"explicit strategy={job.strategy_requested}"
            self.store.append_event(job, "running", "LLM Asset Generator started")
            return self._run_llm_loop(job)
        except ToolFailure as e:
            job = self.store.load(job_id)
            exported = self._export_after_exception(
                job, reason=e.error.message[:800], error_code=e.error.code
            )
            if exported.status == "REVIEW_READY":
                return exported
            job = self.store.load(job_id)
            job.status = "FAILED_RETRYABLE"
            job.error_code = e.error.code
            job.error_message = e.error.message[:800]
            self.store.append_event(
                job, "failed", job.error_message, {"error_code": job.error_code}
            )
            return job
        except Exception as e:  # noqa: BLE001
            job = self.store.load(job_id)
            exported = self._export_after_exception(
                job, reason=str(e)[:800], error_code="E_ASSET_GENERATOR"
            )
            if exported.status == "REVIEW_READY":
                return exported
            job = self.store.load(job_id)
            job.status = "FAILED_RETRYABLE"
            job.error_code = "E_ASSET_GENERATOR"
            job.error_message = str(e)[:800]
            self.store.append_event(
                job, "failed", job.error_message, {"error_code": job.error_code}
            )
            return job
        finally:
            job = self.store.load(job_id)
            self.scheduler.release_lease(job)
            self.store.save(job)

    def _run_llm_loop(self, job: AssetJob) -> AssetJob:
        self._check_task_deadline()
        ws = AssetWorkspace(
            self.job_workspace_root(job.job_id),
            blender_command=self.blender_command,
            empty_scene=self.empty_scene,
            asset_id=job.asset_id,
        )
        loop = _LoopState(workspace=ws)
        if job.internal_plan is not None:
            loop.initialized = True
        if _workflow(job) == "3d_gen":
            self._ensure_3d_gen_contract(job, loop)
        if job.verifier_reports:
            loop.latest_visual = job.verifier_reports[-1]
        cur = job.current_revision()
        if cur is not None:
            if cur.preview_paths:
                existing = [p for p in cur.preview_paths if Path(p).is_file()]
                if existing:
                    loop.latest_render_paths = existing
                    loop.renders_stale = False
            if cur.validation is not None:
                loop.latest_validation_ok = bool(cur.validation.ok)
            if cur.candidate_blend and Path(cur.candidate_blend).is_file():
                try:
                    atomic_copy(Path(cur.candidate_blend), ws.current_candidate_path())
                except Exception:
                    pass
        gen_root = self.generator_dir(job.job_id)
        gen_root.mkdir(parents=True, exist_ok=True)
        prompts_root = gen_root / "prompts"
        prompts_root.mkdir(parents=True, exist_ok=True)
        self._restore_loop_from_prior_rounds(job, loop, prompts_root=prompts_root)
        # A complete provider result outranks a failed/missing tool receipt.
        # Finish its local stages before allowing any new generator decision.
        if self._resume_retained_candidate(job, loop):
            return job
        if (gen_root/'review_resume.json').is_file():
            raise ToolFailure.of('E_CREATOR_REVIEW_RECOVERY_BLOCKED',
                'Review-only recovery cannot find its retained candidate; generation is forbidden')
        # Resume an immutable operation, not another model decision. This also
        # recovers old saved decisions when the operation predates this protocol.
        if self._resume_reference_operation(job, loop, prompts_root):
            if loop.finished or job.status not in {'RUNNING','LEASED'}:
                return job
        if self.config.sub_creator_fast and self.config.deterministic_fast_path and _workflow(job)=='3d_gen':
            fixed_result=self._fixed_fast_initial(job,loop)
            if fixed_result is not None:
                return fixed_result
        trace_path = self.store.job_dir(job.job_id) / "trace" / "tool_calls.jsonl"
        trace_path.parent.mkdir(parents=True, exist_ok=True)

        max_rounds = max(int(self.config.max_rounds), int(job.budget.max_rounds))
        max_rebuilds = max(1, int(self.config.max_rebuild_cycles))
        while job.usage.rounds < max_rounds and not loop.finished:
            self._check_task_deadline()
            self.scheduler.check_run_budget(job)
            if (
                self.config.sub_creator_fast
                and _workflow(job) == "procedural"
                and loop.fast_mutating_executes >= 3
            ):
                self.store.append_event(
                    job,
                    "fast_procedural_cap",
                    "Reached 3 mesh-changing execute_code calls",
                )
                break
            if (
                self.config.sub_creator_fast
                and _workflow(job) == "3d_gen"
                and fast_generation_should_stop(loop.fast_gen)
            ):
                self.store.append_event(
                    job,
                    "fast_generation_cap",
                    "Fast creator finished its single generation",
                    {
                        "successes": loop.fast_gen.successes,
                        "image_failures": loop.fast_gen.image_failures,
                        "text_attempts": loop.fast_gen.text_attempts,
                    },
                )
                break
            if loop.rebuild_cycles >= max_rebuilds:
                self.store.append_event(
                    job,
                    "max_rebuild_cycles",
                    f"Reached max rebuild cycles={max_rebuilds}; promoting best score",
                )
                break
            # Pre-check round budget
            if job.usage.rounds >= job.budget.max_rounds:
                break
            if job.usage.llm_tokens >= job.budget.max_llm_tokens:
                self.store.append_event(
                    job,
                    "budget_exhausted",
                    "asset job llm token budget exceeded; exporting best candidate",
                )
                break

            tool_schemas = self._tool_schemas(job)
            masks_dir = self.generator_dir(job.job_id) / "masks"
            messages = self.context.build_messages(
                job,
                recent_results=loop.recent_results,
                latest_render_paths=loop.latest_render_paths,
                renders_stale=loop.renders_stale,
                consecutive_executes=loop.consecutive_executes,
                tool_schemas=tool_schemas,
                workspace=loop.workspace,
                last_geometry_action_id=loop.last_geometry_action_id,
                last_verified_action_id=loop.last_verified_action_id,
                masks_dir=masks_dir,
                sub_creator_fast=self.config.sub_creator_fast,
            )
            round_idx = job.usage.rounds
            round_dir = prompts_root / f"round_{round_idx:02d}"
            round_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                round_dir / "request_meta.json",
                {
                    "round": round_idx,
                    "asset_id": job.asset_id,
                    "usage": job.usage.model_dump(),
                    "has_plan": job.internal_plan is not None,
                    "renders_stale": loop.renders_stale,
                    "consecutive_executes": loop.consecutive_executes,
                    "latest_verdict": (
                        loop.latest_visual.verdict if loop.latest_visual else None
                    ),
                },
            )
            (round_dir / "request.md").write_text(
                messages_to_readable_md(redact_messages(messages), tool_schemas),
                encoding="utf-8",
            )


            try:
                decision = self.backend.decide(
                    messages=messages, tools=tool_schemas
                )
            except RuntimeError as e:
                job.error_code = "E_ASSET_GENERATOR"
                job.error_message = str(e)[:800]
                self.store.append_event(job, "failed", job.error_message)
                if self.config.sub_creator_fast and _workflow(job) == "3d_gen":
                    return self._mark_fast_failed(
                        job,
                        loop,
                        code="E_ASSET_GENERATOR",
                        message=job.error_message,
                    )
                # Full workflows may still export a previously verified candidate.
                return self._export_best_available(job, loop, reason=str(e)[:800])
            tokens = 0
            record = (
                self.backend.last_record()
                if hasattr(self.backend, "last_record")
                else self.backend.records[-1]
                if hasattr(self.backend, "records") and self.backend.records
                else None
            )
            if record is not None:
                usage = getattr(record, "usage", {}) or {}
                tokens = int(usage.get("total_tokens") or usage.get("completion_tokens") or 0)
            self.scheduler.record_usage(job, rounds=1, llm_tokens=tokens)

            tool = decision.tool
            args = dict(decision.arguments or {})
            thought = getattr(decision, "thought", "") or ""
            rationale_err = None
            if hasattr(self.backend, "records"):
                rationale_err = validate_rationale(args)
            if rationale_err:
                result = ToolResult(
                    ok=False,
                    tool=tool,
                    summary=rationale_err,
                    error=ToolError.of("E_INVALID_ARGUMENT", rationale_err),
                )
                loop.recent_results.append(result)
                self._persist_round(round_dir, result)
                append_jsonl(
                    trace_path,
                    {
                        "round": round_idx,
                        "tool": tool,
                        "ok": False,
                        "summary": result.summary,
                    },
                )
                self.store.save(job)
                continue

            atomic_write_json(
                round_dir / "decision.json",
                {"tool": tool, "arguments": args, "thought": thought},
            )

            if self.config.require_initialize_first and not loop.initialized:
                wf = _workflow(job)
                if wf == "procedural":
                    first_ok = tool in {"set_plan", "set_asset_plan"} or (
                        tool == "manage_asset_work" and args.get("action") == "initialize"
                    )
                elif wf == "3d_gen":
                    if self.config.sub_creator_fast:
                        first_ok = tool == "reference_to_mesh" or (
                            tool == "text2mesh" and loop.fast_gen.image_failures >= 1
                        )
                    else:
                        first_ok = tool in {
                            "target_mask",
                            "generate_clean_view",
                            "text2mesh",
                            "image2mesh",
                        }
                else:
                    first_ok = tool == "set_asset_plan" or (
                        tool == "manage_asset_work" and args.get("action") == "initialize"
                    )
                if not first_ok:
                    hint = (
                        "set_plan"
                        if wf == "procedural"
                        else "reference_to_mesh"
                        if wf == "3d_gen" and self.config.sub_creator_fast
                        else "target_mask, generate_clean_view, or text2mesh"
                        if wf == "3d_gen"
                        else "set_asset_plan"
                    )
                    result = ToolResult(
                        ok=False,
                        tool=tool,
                        summary=(
                            f"First action must be {hint}. Got {tool}."
                        ),
                        error=ToolError.of(
                            "E_INVALID_ARGUMENT",
                            "initialize required first",
                        ),
                    )
                    loop.recent_results.append(result)
                    self._persist_round(round_dir, result)
                    append_jsonl(
                        trace_path,
                        {
                            "round": round_idx,
                            "tool": tool,
                            "ok": False,
                            "summary": result.summary,
                        },
                    )
                    self.store.save(job)
                    continue

            fast_block = None
            if self.config.sub_creator_fast and _workflow(job) == "3d_gen":
                fast_block = fast_generation_block_reason(tool, loop.fast_gen)
            if fast_block:
                result = ToolResult(
                    ok=False,
                    tool=tool,
                    summary=fast_block,
                    error=ToolError.of("E_INVALID_ARGUMENT", fast_block),
                    data={'fast_do_not_count':True},
                )
                loop.recent_results.append(result)
                self._persist_round(round_dir, result)
                append_jsonl(
                    trace_path,
                    {
                        "round": round_idx,
                        "tool": tool,
                        "ok": False,
                        "summary": result.summary,
                    },
                )
                self.store.append_event(
                    job,
                    f"tool_{tool}",
                    result.summary[:400],
                    {"ok": False, "round": round_idx},
                )
                self.store.save(job)
                continue

            try:
                result = self._dispatch(job, loop, tool=tool, args=args, round_idx=round_idx)
            except ToolFailure as e:
                result = ToolResult(
                    ok=False,
                    tool=tool,
                    summary=_summary_with_blender_log(e.error),
                    error=e.error.model_dump(),
                )
            except Exception as e:  # noqa: BLE001
                result = _tool_exception_to_result(tool, e)

            loop.recent_results.append(result)
            if len(loop.recent_results) > 8:
                loop.recent_results = loop.recent_results[-8:]
            self._persist_round(round_dir, result)
            append_jsonl(
                trace_path,
                {
                    "round": round_idx,
                    "tool": tool,
                    "ok": result.ok,
                    "summary": result.summary[:500],
                    "data_keys": list((result.data or {}).keys()),
                },
            )
            self.store.append_event(
                job,
                f"tool_{tool}",
                result.summary[:400],
                {"ok": result.ok, "round": round_idx},
            )
            terminal = self._prompt_limit_terminal(job, loop, result)
            if terminal is not None:
                return terminal
            if self.config.sub_creator_fast and _workflow(job) == "3d_gen" and not (result.data or {}).get('fast_do_not_count'):
                generated = bool((result.data or {}).get("fast_mesh_generated"))
                record_fast_generation(
                    loop.fast_gen,
                    tool,
                    ok=generated or bool(result.ok),
                    fallback_allowed=bool((result.data or {}).get("fast_fallback_allowed")),
                )
            self.store.save(job)


        if loop.finished:
            return self.store.load(job.job_id)

        verdict = loop.latest_visual.verdict if loop.latest_visual else None
        if self.config.sub_creator_fast and _workflow(job) == "3d_gen":
            if loop.fast_gen.successes >= 1:
                reason = (
                    "Fast creator stopped without a passing final verification "
                    f"(verdict={verdict}, structural_ok={loop.latest_validation_ok})"
                )
            elif fast_generation_should_stop(loop.fast_gen):
                reason = (
                    "Fast creator image-to-mesh returned no mesh and "
                    "the single text-to-3d fallback also returned no mesh"
                )
            else:
                reason = (
                    f"Fast creator stopped after {job.usage.rounds} rounds "
                    "without a publishable mesh"
                )
            return self._mark_fast_failed(
                job,
                loop,
                code="E_FAST_CREATE_FAILED",
                message=reason,
            )
        reason = (
            f"Generator stopped after {job.usage.rounds} rounds without finish "
            f"(verdict={verdict}, structural_ok={loop.latest_validation_ok})"
        )
        return self._export_best_available(job, loop, reason=reason)

    def _prompt_limit_terminal(self, job, loop, result):
        """Invalid text prompts never consume another model or provider turn."""
        if result.error is None or result.error.code != 'E_PROMPT_TOO_LONG':
            return None
        self.store.append_event(job, 'text_prompt_rejected', result.error.message,
                                {'provider_submitted': False, 'retry_allowed': False, 'max_characters': 899})
        return self._mark_fast_failed(job, loop, code='E_PROMPT_TOO_LONG', message=result.error.message)

    def _mark_fast_failed(
        self,
        job: AssetJob,
        loop: _LoopState,
        *,
        code: str,
        message: str,
    ) -> AssetJob:
        """Give fast creation one explicit non-publishable terminal state."""
        job.status = "FAILED_FINAL"
        job.error_code = code
        job.error_message = str(message or "Fast asset creation failed.")[:800]
        loop.finished = True
        self.store.append_event(job, "fast_failed_final", job.error_message)
        self.store.save(job)
        return job

    def _loop_from_workspace(self, job: AssetJob) -> _LoopState:
        ws = AssetWorkspace(
            self.job_workspace_root(job.job_id),
            blender_command=self.blender_command,
            empty_scene=self.empty_scene,
            asset_id=job.asset_id,
        )
        loop = _LoopState(workspace=ws)
        if job.internal_plan is not None:
            loop.initialized = True
        if job.verifier_reports:
            loop.latest_visual = job.verifier_reports[-1]
        scores_path = self.store.job_dir(job.job_id) / "best_of" / "scores.json"
        if scores_path.is_file():
            try:
                from state.atomic_io import read_json

                rows = read_json(scores_path) or []
                for row in rows:
                    cand = str(row.get("candidate") or "")
                    if not cand or not Path(cand).is_file():
                        continue
                    loop.scored_snapshots.append(
                        _ScoredSnapshot(
                            cycle=int(row.get("cycle") or 0),
                            score=float(row.get("score") or -1.0),
                            verdict=str(row.get("verdict") or "none"),
                            candidate=cand,
                            render_paths=[],
                            visual=loop.latest_visual,
                        )
                    )
            except Exception:  # noqa: BLE001
                pass
        return loop

    def _export_after_exception(
        self,
        job: AssetJob,
        *,
        reason: str,
        error_code: str,
    ) -> AssetJob:
        try:
            loop = self._loop_from_workspace(job)
        except Exception:  # noqa: BLE001
            return job
        job.error_code = error_code
        return self._export_best_available(job, loop, reason=reason)

    def _export_best_available(
        self, job: AssetJob, loop: _LoopState, *, reason: str
    ) -> AssetJob:
        """Select the best available mesh after the job budget is exhausted."""
        job = self.store.load(job.job_id)
        if job.status in {"REVIEW_READY", "PUBLISHED", "ACCEPTED"} or loop.finished:
            return job
        note = (reason or "")[:800]
        if job.status != "RUNNING":
            job.status = "RUNNING"
        if self.config.promote_best_score_on_exhaust and self._promote_best_scored(job, loop):
            job = self.store.load(job.job_id)
            if note:
                job.error_message = note
                self.store.save(job)
            return job
        if self.config.allow_best_effort_finish:
            if self._try_best_effort_finish(job, loop):
                job = self.store.load(job.job_id)
                if note:
                    job.error_message = note
                    self.store.save(job)
                return job
            if self._force_promote_staging(job, loop):
                job = self.store.load(job.job_id)
                if note:
                    job.error_message = note
                    self.store.save(job)
                return job
        if self._restore_prior_review_ready(job):
            return self.store.load(job.job_id)
        job.status = "FAILED_RETRYABLE"
        job.error_code = job.error_code or "E_BUDGET_EXCEEDED"
        job.error_message = note or (
            f"Generator stopped after {job.usage.rounds} rounds without a usable candidate"
        )
        self.store.append_event(job, "budget_exhausted", job.error_message)
        self.store.save(job)
        return job

    def _restore_prior_review_ready(self, job: AssetJob) -> bool:
        """Keep the last structurally valid candidate when a revision fails."""
        cur = job.current_revision()
        if cur is None or not cur.candidate_blend:
            return False
        if cur.validation is None or not cur.validation.ok:
            return False
        job.status = "REVIEW_READY"
        job.error_code = None
        job.error_message = (
            "Later revision attempt exhausted budget; "
            "previous REVIEW_READY candidate preserved for accept/import."
        )
        self.store.append_event(job, "review_ready_restored", job.error_message)
        return True

    def _persist_round(self, round_dir: Path, result: ToolResult) -> None:
        atomic_write_json(round_dir / "tool_result.json", result.model_dump(mode="json"))

    def _tool_schemas(self, job: AssetJob) -> list[dict[str, Any]]:
        if self.config.tool_profile == "legacy":
            return LEGACY_ASSET_GENERATOR_TOOL_SCHEMAS
        return asset_tool_schemas_for_strategy(
            job.strategy_requested,
            sub_creator_fast=self.config.sub_creator_fast,
        )

    def _dispatch(
        self,
        job: AssetJob,
        loop: _LoopState,
        *,
        tool: str,
        args: dict[str, Any],
        round_idx: int,
    ) -> ToolResult:
        # v2 public tools
        if tool in {"set_asset_plan", "set_plan"}:
            return self._set_asset_plan(job, loop, args, tool_name=tool)
        if tool == "target_mask":
            return self._target_mask(job, loop, args)
        if tool == "generate_clean_view":
            return self._generate_clean_view(job, loop, args)
        if tool == "image2mesh":
            return self._image2mesh(job, loop, args, round_idx=round_idx)
        if tool == "reference_to_mesh":
            result = self._reference_to_mesh(job, loop, args, round_idx=round_idx)
            return self._fast_after_generation(job, loop, result, round_idx=round_idx)
        if tool == "text2mesh":
            result = self._text2mesh(job, loop, args, round_idx=round_idx)
            return self._fast_after_generation(job, loop, result, round_idx=round_idx)
        if tool == "generate_3d":
            return self._generate_3d(job, loop, args)
        if tool == "select_candidate":
            return self._select_candidate(job, loop, args)
        if tool == "execute_code":
            result = self._execute(job, loop, args)
            result.tool = "execute_code"
            if result.ok and loop.generation_source == "3d_gen":
                loop.postprocessed_by_execute_code = True
            elif result.ok and job.strategy_resolved in {None, "auto"}:
                job.strategy_resolved = "procedural"
                job.strategy_reason = "procedural execute_code"
                loop.generation_source = "procedural"
            if (
                result.ok
                and self.config.sub_creator_fast
                and _workflow(job) == "procedural"
                and not (result.data or {}).get("readonly")
            ):
                try:
                    verified = self._verify_v2(
                        job,
                        loop,
                        {"focus_notes": "fast creator auto verify after execute_code"},
                        round_idx=round_idx,
                    )
                    result.summary = (result.summary or "") + " | " + verified.summary[:240]
                    result.data = {
                        **(result.data or {}),
                        "auto_verify_verdict": (
                            loop.latest_visual.verdict if loop.latest_visual else None
                        ),
                    }
                except ToolFailure as exc:
                    result.warnings = list(result.warnings or []) + [exc.error.message[:240]]
            return result
        if tool == "finish_asset":
            result = self._finish(
                job,
                loop,
                args,
                require_visual_pass=bool(self.config.require_visual_pass_on_finish),
            )
            result.tool = "finish_asset"
            return result

        # legacy tools
        if tool == "manage_asset_work":
            return self._manage_work(job, loop, args)
        if tool == "execute_asset_code":
            result = self._execute(job, loop, args)
            if (
                result.ok
                and self.config.auto_render_verify_after_execute
                and loop.rebuild_cycles <= self.config.max_rebuild_cycles
            ):
                result = self._auto_render_and_verify(
                    job, loop, exec_result=result, round_idx=round_idx
                )
            return result
        if tool == "inspect_asset":
            return self._inspect(job, loop, args)
        if tool == "render_asset":
            return self._render(job, loop, args)
        if tool == "verify_asset":
            if self.config.tool_profile == "v2":
                return self._verify_v2(job, loop, args, round_idx=round_idx)
            return self._verify(job, loop, args, round_idx=round_idx)
        raise ToolFailure.of("E_INVALID_ARGUMENT", f"Unknown asset tool: {tool}")

    def _parse_geometry_relations(
        self, raw: Any
    ) -> tuple[list[Any], list[dict[str, str]]]:
        """Parse geometry_relations; return (specs, issues)."""
        from assets.geometry_relations import GeometryRelationSpec

        specs: list[Any] = []
        issues: list[dict[str, str]] = []
        if raw is None:
            return specs, issues
        if not isinstance(raw, list):
            issues.append(
                {"path": "/geometry_relations", "message": "must be an array"}
            )
            return specs, issues
        seen: set[str] = set()
        for i, item in enumerate(raw):
            if not isinstance(item, dict):
                issues.append(
                    {
                        "path": f"/geometry_relations/{i}",
                        "message": "must be an object",
                    }
                )
                continue
            try:
                spec = GeometryRelationSpec.model_validate(item)
            except Exception as e:  # noqa: BLE001
                issues.append(
                    {
                        "path": f"/geometry_relations/{i}",
                        "message": str(e)[:240],
                    }
                )
                continue
            if spec.relation_id in seen:
                issues.append(
                    {
                        "path": f"/geometry_relations/{i}/relation_id",
                        "message": f"duplicate relation_id={spec.relation_id}",
                    }
                )
                continue
            if spec.relation != "repetition" and spec.target is None:
                issues.append(
                    {
                        "path": f"/geometry_relations/{i}/target",
                        "message": "target required for non-repetition relations",
                    }
                )
                continue
            seen.add(spec.relation_id)
            specs.append(spec)
        return specs, issues

    def _fixed_fast_initial(self,job,loop):
        """Execute the unambiguous primary route; true failures retain expert choice.

        This removes only a generator scheduling decision. Both clean-image and
        independent mesh quality checks, their thresholds and fallback rules are
        the same methods used by the exploratory route.
        """
        if loop.fast_gen.image_failures or loop.fast_gen.successes or loop.fast_gen.text_attempts:
            return None
        self._check_task_deadline()
        self.scheduler.check_run_budget(job)
        args={'target_description':job.description or job.display_name,
              'prompt':job.description or job.display_name,'view_strategy':self.config.clean_view_strategy,
              'provider':self.config.mesh_provider}
        from native3d.creator_correction import fixed_arguments
        job_dir=self.store.job_dir(job.job_id)
        args=fixed_arguments(job_dir,args)
        route_path=job_dir/'creator_route.json'
        if route_path.is_file() and not (job_dir/'correction/route.json').is_file():
            from native3d.creator_routes import arguments
            args=arguments(job_dir,job,args,json.loads(route_path.read_text(encoding='utf-8')))
        refs=[]
        for ref in job.reference_images:
            p=Path(ref.uri)
            refs.append({'uri':ref.uri,'sha256':hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None})
        signature=hashlib.sha256(json.dumps({'arguments':args,'references':refs,
            'dimensions':job.constraints.target_dimensions_m},sort_keys=True).encode()).hexdigest()
        folder=self.generator_dir(job.job_id)/'fixed_fast';folder.mkdir(parents=True,exist_ok=True)
        path=folder/'operation.json'
        operation=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        if operation and operation['signature']!=signature:
            raise ToolFailure.of('E_PROVIDER_PENDING','Retained Creator specification changed; inspect the original operation')
        operation=operation or {'signature':signature,'arguments':args,'status':'prepared','generator_model_calls':0}
        atomic_write_json(path,operation)
        saved_result=ToolResult.model_validate(operation['result']) if operation.get('result') else None
        # Reuse completed quality decisions. Technical recovery re-enters the
        # SAME immutable operation; image/mesh clients prohibit a second POST
        # when an outcome is unknown and resume known IDs/downloads instead.
        if saved_result is not None and not (saved_result.data or {}).get('fast_do_not_count'):
            result=saved_result
        else:
            operation['status']='running';atomic_write_json(path,operation)
            try:
                if args.get('input_mode') in ('direct','text'):
                    from native3d.creator_routes import generate
                    result=generate(self,job,loop,args)
                else:
                    result=self._reference_to_mesh(job,loop,args,round_idx=job.usage.rounds)
            except ToolFailure as exc:
                result=ToolResult(ok=False,tool='reference_to_mesh',summary=exc.error.message,error=exc.error)
            result=self._fast_after_generation(job,loop,result,round_idx=job.usage.rounds)
            operation['status']='completed'
            operation['result']=result.model_dump(mode='json');atomic_write_json(path,operation)
            self.store.append_event(job,'fixed_primary_completed',result.summary[:400],
                {'ok':result.ok,'generator_model_calls':0,'quality_checks_unchanged':True})
        loop.recent_results.append(result)
        if not (result.data or {}).get('fast_do_not_count'):
            record_fast_generation(loop.fast_gen,'text2mesh' if args.get('input_mode')=='text' else 'reference_to_mesh',
                ok=result.ok or bool((result.data or {}).get('fast_mesh_generated')),
                fallback_allowed=bool((result.data or {}).get('fast_fallback_allowed')))
        if loop.finished or job.status not in {'RUNNING','LEASED'}:
            self.store.save(job);return job
        if (result.data or {}).get('fast_fallback_allowed'):
            # Actual generation/quality failure: keep the expert's bounded text
            # fallback decision, rather than silently compiling a lossy prompt.
            return None
        if not result.ok:
            job.status='FAILED_RETRYABLE'
            job.error_code=result.error.code if result.error else 'E_FAST_PRIMARY'
            job.error_message=result.summary[:800]
        self.store.save(job)
        return job

    def _ensure_3d_gen_contract(self, job: AssetJob, loop: _LoopState) -> None:
        """Runtime-only whole_asset contract for publish/validate; not an LLM step."""
        if job.internal_plan is not None and job.internal_plan.parts:
            loop.initialized = True
            return
        size = None
        if job.constraints.target_dimensions_m and len(job.constraints.target_dimensions_m) >= 3:
            w, h, d = job.constraints.target_dimensions_m
            size = [float(w), float(d), float(h)]
        pose = build_canonical_pose(size_wdh=size, notes="3d_gen_auto_contract")
        loop.canonical_pose = pose.model_dump()
        job.internal_plan = AssetPlan(
            target_localization=job.description or job.display_name,
            overall_approach="3d_gen whole_asset (runtime contract)",
            parts=[
                AssetPlanPart(
                    part_id="whole_asset",
                    role="body",
                    notes="generated mesh; not a procedural parts plan",
                )
            ],
            modeling_order=["whole_asset"],
        )
        job.resolved_required_parts = ["whole_asset"]
        loop.initialized = True
        atomic_write_json(
            self.store.job_dir(job.job_id) / "internal_plan.json",
            job.internal_plan,
        )
        try:
            desc = pose_descriptor_from_canonical(pose)
            atomic_write_json(
                self.store.job_dir(job.job_id) / "canonical_pose.json",
                loop.canonical_pose,
            )
            atomic_write_json(
                self.store.job_dir(job.job_id) / "pose_descriptor.json",
                desc,
            )
        except Exception:  # noqa: BLE001
            pass

    def _masks_dir(self, job: AssetJob) -> Path:
        d = self.generator_dir(job.job_id) / "masks"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _resolve_perception_provider(self):
        from providers.unavailable import UnavailableGenerationProvider

        if self.providers is None:
            return None
        try:
            return self.providers.resolve_perception("layout_http")
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _usable_reference_uri(value: Any) -> str | None:
        raw = str(value or "").strip()
        if not raw:
            return None
        lowered = raw.lower()
        if lowered.startswith(("http://", "https://", "data:")):
            return raw
        try:
            path = Path(raw).expanduser()
            if path.is_file():
                return str(path.resolve())
        except OSError:
            return None
        return None

    def _resolve_job_reference_uri(self, job: AssetJob, args: dict[str, Any]) -> str | None:
        candidates: list[Any] = [args.get("reference_image_uri")]
        candidates.extend(ref.uri for ref in job.reference_images)
        try:
            run_dir = self.store.jobs_root.parent
            from state.run_state import RunState

            st = RunState.load(run_dir / "state" / "run_state.json")
            if st.goal and st.goal.reference_image_uri:
                candidates.append(st.goal.reference_image_uri)
        except Exception:  # noqa: BLE001
            pass
        for candidate in candidates:
            resolved = self._usable_reference_uri(candidate)
            if resolved:
                return resolved
        return None

    def _target_mask(
        self, job: AssetJob, loop: _LoopState, args: dict[str, Any]
    ) -> ToolResult:
        from tools.asset.target_mask import run_target_mask

        target_description = str(args.get("target_description") or "").strip()
        if not target_description:
            raise ToolFailure.of("E_INVALID_ARGUMENT", "target_description required")
        ref_uri = self._resolve_job_reference_uri(job, args)
        if not ref_uri:
            raise ToolFailure.of("E_INVALID_ARGUMENT", "reference_image_uri required")

        perception = self._resolve_perception_provider()
        rec = run_target_mask(
            job_asset_id=job.asset_id,
            parent_run_id=job.parent_run_id,
            jobs_root=self.store.jobs_root,
            masks_dir=self._masks_dir(job),
            target_description=target_description,
            reference_image_uri=ref_uri,
            refinement=str(args.get("refinement") or "").strip() or None,
            perception_provider=perception,
        )
        job.mask_records.append(rec)
        if rec.quality == "usable":
            job.active_mask_id = rec.mask_id

        images = []
        from state.tool_result import ImageRef

        if rec.overlay_path and Path(rec.overlay_path).is_file():
            images.append(ImageRef(path=rec.overlay_path, pass_name="mask_overlay"))
        if rec.crop_path and Path(rec.crop_path).is_file():
            images.append(ImageRef(path=rec.crop_path, pass_name="mask_crop"))

        return ToolResult(
            ok=rec.quality == "usable",
            tool="target_mask",
            summary=(
                f"target_mask mask_id={rec.mask_id} quality={rec.quality} "
                f"area_ratio={rec.area_ratio:.4f} source={rec.source}"
            ),
            data=rec.model_dump(),
            images=images,
            warnings=(
                ["Mask quality=retry — refine target_description or use text2mesh"]
                if rec.quality != "usable"
                else []
            ),
        )

    def _resolve_image_gen_client(self):
        if self.image_gen_client is not None:
            return self.image_gen_client
        raise RuntimeError("Image generation is not configured; no fixture fallback is allowed")

    @timed_job_stage('reference_preparation')
    def _generate_clean_view(
        self, job: AssetJob, loop: _LoopState, args: dict[str, Any]
    ) -> ToolResult:
        from tools.asset.generate_clean_view import (
            CleanViewRejectedError,
            CleanViewReviewUnavailable,
            run_generate_clean_view_set,
        )

        target_description = str(args.get("target_description") or "").strip()
        if not target_description:
            raise ToolFailure.of("E_INVALID_ARGUMENT", "target_description required")

        image_cfg = {}
        if self.providers is not None and hasattr(self.providers, "config"):
            gen_root = getattr(self.providers, "config", {}) or {}
            image_cfg = dict((gen_root.get("generation") or {}).get("image") or {})

        client = self._resolve_image_gen_client()
        ref_uri = self._resolve_job_reference_uri(job, args)
        if job.reference_images and not ref_uri:
            raise ToolFailure.of(
                "E_REFERENCE_UNRESOLVED",
                (
                    "AssetJob declares appearance reference(s), but none can be resolved "
                    "to a readable local file or supported remote URI."
                ),
            )

        view_strategy = str(args.get("view_strategy") or self.config.clean_view_strategy).strip()
        if view_strategy not in {"front_only", "single_3q", "front_lr", "front_lr_top"}:
            raise ToolFailure.of(
                "E_INVALID_ARGUMENT",
                f"unsupported view_strategy={view_strategy}",
            )
        base_prompt = str(args.get("prompt") or "").strip()
        # A resumed download must address the same generated image and metadata.
        request_key=hashlib.sha256(json.dumps([target_description,base_prompt,ref_uri,view_strategy,
            args.get('aspect_ratio') or image_cfg.get('aspect_ratio') or '1:1'],sort_keys=True).encode()).hexdigest()[:20]
        mask_hash = args.get('conditioning_mask_sha256') if args.get('input_mode')=='refine_mask' else None
        if mask_hash:
            request_key = hashlib.sha256((request_key+mask_hash+args['input_sha256']).encode()).hexdigest()[:20]
        resume_file=self._masks_dir(job)/'clean_view_state.json'
        prior=json.loads(resume_file.read_text(encoding='utf-8')) if resume_file.exists() else None
        if prior and prior.get('status')=='pending' and prior.get('request_key')!=request_key:
            raise ToolFailure.of('E_IMAGE_OUTCOME_UNKNOWN','Resume the pending clean-view request before changing its specification')
        atomic_write_json(resume_file,{'request_key':request_key,'output_id':'mask_'+request_key,'status':'pending'})
        anchor_gate = None
        if self.clean_view_verifier is not None and ref_uri:

            def _verify_anchor(
                *,
                candidate_path: str,
                anchor_view: str,
                attempt_index: int,
                prompt: str,
            ) -> dict[str, Any]:
                self._check_task_deadline()
                if job.usage.verifier_calls >= job.budget.max_verifier_calls:
                    self.store.append_event(
                        job,
                        "clean_view_gate_unavailable",
                        "verifier call budget exhausted; final 3D verifier remains required",
                    )
                    return {
                        "classification": "unavailable",
                        "verdict": "fail",
                        "error": "verifier call budget exhausted",
                        "score_total": 0.0,
                        "correction_prompt": "",
                    }
                try:
                    report = self.clean_view_verifier.verify(
                        asset_id=job.asset_id,
                        display_name=job.display_name,
                        target_description=target_description,
                        base_prompt=base_prompt,
                        anchor_view=anchor_view,
                        reference_image_uri=str(ref_uri),
                        candidate_image_uri=candidate_path,
                        attempt_index=attempt_index,
                    )
                    total_tokens = int(report.usage.get("total_tokens") or 0)
                    self.scheduler.record_usage(
                        job,
                        llm_tokens=total_tokens,
                        verifier_calls=1,
                    )
                    self.store.append_event(
                        job,
                        "clean_view_anchor_verified",
                        (
                            f"attempt={attempt_index} "
                            f"classification={report.classification} "
                            f"score={report.score_total:.2f}"
                        ),
                        report.model_dump(mode="json"),
                    )
                    self.store.save(job)
                    return report.model_dump(mode="json")
                except Exception as exc:  # noqa: BLE001
                    self.scheduler.record_usage(job, verifier_calls=1)
                    self.store.append_event(
                        job,
                        "clean_view_gate_unavailable",
                        f"{type(exc).__name__}: {str(exc)[:400]}",
                    )
                    self.store.save(job)
                    return {
                        "classification": "unavailable",
                        "verdict": "fail",
                        "error": f"{type(exc).__name__}: {str(exc)[:400]}",
                        "score_total": 0.0,
                        "correction_prompt": "",
                    }

            anchor_gate = _verify_anchor
            if self.config.cache_clean_view_reviews:
                from native3d.creator_review_cache import cached_anchor_gate
                anchor_gate=cached_anchor_gate(anchor_gate,reviewer=self.clean_view_verifier,
                    folder=self.store.job_dir(job.job_id)/'review_cache',
                    request={'reference_image_uri':str(ref_uri),'asset_id':job.asset_id,
                             'display_name':job.display_name,'target_description':target_description,
                             'base_prompt':base_prompt},
                    on_hit=lambda evidence:self.store.append_event(job,'clean_view_review_reused',
                        'Identical images, task and review policy; no new model call',evidence))

        try:
            view_set = run_generate_clean_view_set(
                masks_dir=self._masks_dir(job),
                target_description=target_description,
                prompt=base_prompt or None,
                image_client=client,
                view_strategy=view_strategy,
                reference_image_uri=ref_uri,
                mask_id=str(args.get("mask_id") or "").strip() or None,
                aspect_ratio=str(
                    args.get("aspect_ratio")
                    or image_cfg.get("aspect_ratio")
                    or "1:1"
                ),
                resolution=str(image_cfg.get("resolution") or "1K"),
                anchor_gate=anchor_gate,
                max_anchor_attempts=2,
                output_id='mask_'+request_key,
                **({'conditioning_mask_sha256':mask_hash} if mask_hash else {}),
            )
        except Exception as exc:
            from providers.tokenhub_image import ImageOutcomeUnknown,ImageDownloadPending
            if getattr(exc,'native3d_error_code',None):
                atomic_write_json(resume_file,{'request_key':request_key,'output_id':'mask_'+request_key,'status':'provider_blocked'})
                raise ToolFailure.of(exc.native3d_error_code,str(exc)) from None
            if isinstance(exc,TimeoutError):
                raise ToolFailure.of('E_BUDGET_EXCEEDED','Creator deadline exceeded before image submission') from None
            if isinstance(exc,ImageOutcomeUnknown):
                code='E_IMAGE_DOWNLOAD_PENDING' if isinstance(exc,ImageDownloadPending) else 'E_IMAGE_OUTCOME_UNKNOWN'
                raise ToolFailure.of(code,str(exc)) from None
            if isinstance(exc,CleanViewReviewUnavailable):
                atomic_write_json(resume_file,{'request_key':request_key,'output_id':'mask_'+request_key,'status':'review_blocked'})
                raise ToolFailure.of('E_CLEAN_VIEW_REVIEW_UNAVAILABLE',str(exc),multiview_manifest_path=exc.manifest_path) from exc
            atomic_write_json(resume_file,{'request_key':request_key,'output_id':'mask_'+request_key,'status':'rejected'})
            if not isinstance(exc,CleanViewRejectedError):raise
            raise ToolFailure.of('E_CLEAN_VIEW_REJECTED',str(exc),multiview_manifest_path=exc.manifest_path) from exc
        atomic_write_json(resume_file,{'request_key':request_key,'output_id':'mask_'+request_key,'status':'completed'})
        if job.reference_images:
            try:
                manifest = json.loads(
                    Path(view_set.manifest_path).read_text(encoding="utf-8")
                )
                source_references = list(manifest.get("source_references") or [])
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                source_references = []
            if not source_references:
                raise ToolFailure.of(
                    "E_REFERENCE_NOT_APPLIED",
                    (
                        "Clean-view generation completed without a recorded source "
                        "reference; stop before image-to-3D provider invocation."
                    ),
                )
        rec = view_set.primary_record
        job.mask_records.append(rec)
        job.active_mask_id = rec.mask_id
        job.generation_reference_uri = rec.crop_path
        self.store.save(job)

        images = []
        from state.tool_result import ImageRef

        if rec.overlay_path and Path(rec.overlay_path).is_file():
            images.append(ImageRef(path=rec.overlay_path, pass_name="clean_view"))
        if rec.crop_path and Path(rec.crop_path).is_file():
            images.append(ImageRef(path=rec.crop_path, pass_name="clean_view_crop"))
        for view_type, path in view_set.view_paths.items():
            if view_type != "front" and Path(path).is_file():
                images.append(ImageRef(path=path, pass_name=f"clean_view_{view_type}"))

        return ToolResult(
            ok=True,
            tool="generate_clean_view",
            summary=(
                f"generate_clean_view mask_id={rec.mask_id} quality={rec.quality} "
                f"source={rec.source} strategy={view_set.strategy}; next: image2mesh"
            ),
            data={
                **rec.model_dump(),
                "view_strategy": view_set.strategy,
                "requested_view_strategy": view_strategy,
                "view_paths": view_set.view_paths,
                "multiview_manifest_path": view_set.manifest_path,
                "clean_view_gate_status": view_set.gate_status,
            },
            images=images,
        )

    def _image2mesh(
        self,
        job: AssetJob,
        loop: _LoopState,
        args: dict[str, Any],
        *,
        round_idx: int,
    ) -> ToolResult:
        from tools.asset.target_mask import load_mask_record

        mask_id = str(args.get("mask_id") or job.active_mask_id or "").strip()
        if not mask_id:
            raise ToolFailure.of("E_INVALID_ARGUMENT", "mask_id required")
        rec = load_mask_record(self._masks_dir(job), mask_id)
        if rec is None:
            raise ToolFailure.of("E_INVALID_ARGUMENT", f"unknown mask_id={mask_id}")
        if rec.quality != "usable":
            raise ToolFailure.of(
                "E_MASK_NOT_USABLE",
                f"mask_id={mask_id} quality={rec.quality}; redo target_mask or use text2mesh",
            )
        ref_uri = rec.crop_path or rec.masked_rgba_path
        if not ref_uri or not Path(ref_uri).is_file():
            raise ToolFailure.of("E_MASK_NOT_USABLE", "mask crop/rgba missing")
        staged_texture = loop.workspace.stage_texture_image(ref_uri)
        job.generation_reference_uri = str(ref_uri)
        self.store.save(job)
        multiview_manifest_path = self._masks_dir(job) / mask_id / "multiview_manifest.json"
        reference_views: list[dict[str, str]] = []
        multiview_manifest: dict[str, Any] = {}
        if multiview_manifest_path.is_file():
            try:
                from tools.asset.generate_clean_view import view_types_for_strategy

                multiview_manifest = json.loads(
                    multiview_manifest_path.read_text(encoding="utf-8")
                )
                if (multiview_manifest.get('anchor_gate') or {}).get('status') == 'unavailable':
                    raise ToolFailure.of('E_CLEAN_VIEW_REVIEW_UNAVAILABLE',
                        'Retained clean image has no available review; resume review before mesh submission',
                        multiview_manifest_path=str(multiview_manifest_path))
                view_paths = dict(multiview_manifest.get("view_paths") or {})
                manifest_strategy = str(
                    multiview_manifest.get("view_strategy") or ""
                ).strip()
                expected_views = view_types_for_strategy(manifest_strategy)
                if set(view_paths) != set(expected_views):
                    raise ToolFailure.of(
                        "E_MULTIVIEW_SET_MISMATCH",
                        (
                            f"manifest views={sorted(view_paths)} do not exactly match "
                            f"strategy={manifest_strategy} expected={expected_views}"
                        ),
                    )
                missing = [
                    view_type
                    for view_type in expected_views
                    if not Path(str(view_paths.get(view_type) or "")).is_file()
                ]
                if missing:
                    raise ToolFailure.of(
                        "E_MULTIVIEW_SET_MISMATCH",
                        f"manifest view files missing: {missing}",
                    )
                for view_type in expected_views:
                    if view_type == "front":
                        continue
                    reference_views.append(
                        {
                            "view_type": view_type,
                            "image_uri": str(view_paths[view_type]),
                        }
                    )
            except ToolFailure:
                raise
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                raise ToolFailure.of(
                    "E_MULTIVIEW_SET_MISMATCH",
                    "multiview manifest is unreadable or invalid",
                )
        gen_args = {
            "mode": "image_to_3d",
            "provider": args.get("provider") or "auto",
            "prompt": args.get("prompt") or "",
            "negative_prompt": args.get("negative_prompt") or "",
            "reference_image_uri": ref_uri,
            "reference_views": reference_views,
        }
        result = self._run_mesh_generation(
            job,
            loop,
            gen_args,
            tool_name="image2mesh",
            round_idx=round_idx,
            require_plan=False,
        )
        if multiview_manifest:
            metadata = dict((result.data or {}).get("metadata") or {})
            multiview_manifest["provider"] = {
                "name": (result.data or {}).get("provider"),
                "task_id": metadata.get("task_id"),
                "task_status": metadata.get("task_status"),
                "request_fingerprint": metadata.get("request_fingerprint"),
            }
            atomic_write_json(multiview_manifest_path, multiview_manifest)
        result.data = {
            **(result.data or {}),
            "generation_reference_uri": str(ref_uri),
            "reference_views": reference_views,
            "multiview_manifest_path": (
                str(multiview_manifest_path) if multiview_manifest else None
            ),
            "clean_view_gate_status": (
                str((multiview_manifest.get("anchor_gate") or {}).get("status") or "disabled")
                if multiview_manifest
                else "disabled"
            ),
            "workspace_texture_image": str(staged_texture),
        }
        return result

    def _text2mesh(
        self,
        job: AssetJob,
        loop: _LoopState,
        args: dict[str, Any],
        *,
        round_idx: int,
    ) -> ToolResult:
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            raise ToolFailure.of("E_INVALID_ARGUMENT", "prompt required for text2mesh")
        gen_args = {
            "mode": "text_to_3d",
            "provider": args.get("provider") or "auto",
            "prompt": prompt,
            "negative_prompt": args.get("negative_prompt") or "",
        }
        return self._run_mesh_generation(
            job,
            loop,
            gen_args,
            tool_name="text2mesh",
            round_idx=round_idx,
            require_plan=False,
        )

    def _reference_to_mesh(
        self,
        job: AssetJob,
        loop: _LoopState,
        args: dict[str, Any],
        *,
        round_idx: int,
    ) -> ToolResult:
        """Clean view then image-to-3d. A failed step is returned to the model."""
        self._check_task_deadline()
        if args.get('retained_mesh_input'):
            from native3d.creator_correction import retained_mesh
            return retained_mesh(self,job,loop,args,round_idx)
        if self.replay_glb_path is not None:
            prompt = str(args.get("prompt") or job.description or job.display_name or "").strip()
            return self._run_mesh_generation(
                job,
                loop,
                {
                    "mode": "text_to_3d",
                    "provider": "replay",
                    "prompt": prompt or "replay existing mesh",
                },
                tool_name="reference_to_mesh",
                round_idx=round_idx,
                require_plan=False,
            )
        operation_path=self.generator_dir(job.job_id)/'reference_operation.json'
        operation=json.loads(operation_path.read_text(encoding='utf-8')) if operation_path.exists() else None
        signature=hashlib.sha256(json.dumps(args,sort_keys=True).encode()).hexdigest()
        if operation and operation.get('status')=='pending' and operation.get('signature')!=signature:
            return ToolResult(ok=False,tool='reference_to_mesh',
                summary='Resume the original reference operation before changing its specification',
                error=ToolError.of('E_IMAGE_OUTCOME_UNKNOWN','Pending operation parameters are immutable'),
                data={'fast_do_not_count':True,'fast_fallback_allowed':False})
        resume_mesh=bool(operation and operation.get('signature')==signature and
            operation.get('stage')=='mesh' and operation.get('mask_id'))
        operation={**(operation if resume_mesh else {}),'schema_version':1,
            'operation_id':(operation or {}).get('operation_id') or 'ref_'+signature[:20],
            'signature':signature,'arguments':dict(args),'round_idx':round_idx,
            'stage':'mesh' if resume_mesh else 'clean_view','status':'pending'}
        atomic_write_json(operation_path,operation)
        try:
            clean = (ToolResult(ok=True,tool='generate_clean_view',summary='Reuse checked immutable view set',
                     data={'mask_id':operation['mask_id']}) if resume_mesh else
                     self._generate_clean_view(job, loop, args))
        except ToolFailure as exc:
            if exc.error.code not in {'E_IMAGE_DOWNLOAD_PENDING','E_IMAGE_OUTCOME_UNKNOWN'}:
                atomic_write_json(operation_path,{**operation,'status':'failed','error_code':exc.error.code})
            return ToolResult(
                ok=False,
                tool="reference_to_mesh",
                summary=exc.error.message[:500],
                error=exc.error,
            )
        if not clean.ok:
            atomic_write_json(operation_path,{**operation,'status':'failed'})
            clean.tool = "reference_to_mesh"
            return clean
        operation.update(stage='mesh',mask_id=(clean.data or {}).get('mask_id') or job.active_mask_id)
        atomic_write_json(operation_path,operation)
        mesh_args = {
            "mask_id": (clean.data or {}).get("mask_id") or job.active_mask_id,
            "prompt": args.get("prompt") or "",
            "negative_prompt": args.get("negative_prompt") or "",
            "provider": args.get("provider") or "auto",
        }
        try:
            self._check_task_deadline()
            mesh = self._image2mesh(job, loop, mesh_args, round_idx=round_idx)
        except ToolFailure as exc:
            atomic_write_json(operation_path,{**operation,'status':'failed','error_code':exc.error.code})
            return ToolResult(
                ok=False,
                tool="reference_to_mesh",
                summary=exc.error.message[:500],
                error=exc.error,
            )
        mesh.tool = "reference_to_mesh"
        atomic_write_json(operation_path,{**operation,'status':'completed' if mesh.ok else 'failed'})
        return mesh

    @staticmethod
    def _check_task_deadline():
        from native3d.execution_limits import check_deadline
        try:check_deadline()
        except TimeoutError as exc:raise ToolFailure.of('E_BUDGET_EXCEEDED','Creator task deadline exceeded; no further generation submitted') from exc

    @staticmethod
    def _non_generation_error(result):
        """Protocol/recovery errors do not consume the one image attempt."""
        code=result.error.code if result.error else ''
        return code in {'E_CLEAN_VIEW_REVIEW_UNAVAILABLE','E_IMAGE_DOWNLOAD_PENDING','E_MESH_DOWNLOAD_PENDING','E_IMAGE_OUTCOME_UNKNOWN','E_PROVIDER_PENDING',
            'E_PROVIDER_QUOTA','E_PROVIDER_REJECTED','E_CREATOR_RESOURCE_WAIT',
            'E_INVALID_ARGUMENT','E_REFERENCE_UNRESOLVED','E_REFERENCE_NOT_APPLIED',
            'E_UNAVAILABLE_ACTION','E_BUDGET_EXCEEDED','E_PROMPT_TOO_LONG','E_LOCK_TIMEOUT'} or (
            not code and any(c in (result.summary or '') for c in ('E_IMAGE_DOWNLOAD_PENDING','E_IMAGE_OUTCOME_UNKNOWN')))

    def _resume_retained_candidate(self,job,loop):
        if not self.config.sub_creator_fast or _workflow(job)!='3d_gen' or job.current_revision() is not None:
            return False
        self._restore_candidates_from_disk(job,loop)
        usable=[c for c in loop.candidates if c.blend_path and Path(c.blend_path).is_file()]
        if not usable:return False
        # Prefer a completed normalization, then the latest retained raw mesh.
        candidate=max(usable,key=lambda c:(Path(c.blend_path).suffix.lower()=='.blend',c.candidate_id))
        source=Path(candidate.blend_path)
        completed_joint=None
        if self.config.joint_quality_front and source.suffix.lower()=='.blend':
            from native3d.creator_joint_flow import completed_joint_report
            completed_joint=completed_joint_report(self,job,source)
        recovery=self.generator_dir(job.job_id)/'recovery'/candidate.candidate_id
        target=recovery/'normalize/candidate.blend'
        self._check_task_deadline()
        if not target.is_file():
            if source.suffix.lower()=='.blend':
                atomic_copy(source,target)
            else:
                from assets.strategy import normalize_generated_glb
                from native3d.execution_limits import remaining_timeout
                self.scheduler.acquire_blender(timeout_seconds=remaining_timeout(120))
                try:
                    normalized=normalize_generated_glb(job=job,generated_glb=source,
                        work_dir=target.parent,empty_scene=self.empty_scene,blender_command=self.blender_command,
                        provider_name=candidate.provider,
                        part_id=job.internal_plan.parts[0].part_id if job.internal_plan and job.internal_plan.parts else 'whole_asset',
                        footprint_axis_snap=self.footprint_axis_snap,capture_manifest=self.config.fused_normalization)
                finally:self.scheduler.release_blender()
                job.usage.blender_internal_execs+=1;self.store.save(job)
                if not normalized.ok or not normalized.candidate_blend:
                    raise ToolFailure.of(normalized.error_code or 'E_BLENDER_EXEC',normalized.error_message or 'Retained mesh normalization failed')
        # Recovery writes to its own folder; raw meshes, normalized candidates
        # and earlier orientation/quality evidence remain untouched.
        if self.front_yaw_picker is not None:
            from native3d.execution_limits import remaining_timeout
            pick_dir=target.parent/'front_pick'
            if completed_joint is not None:
                _,evidence=completed_joint
                candidate.metadata['front_pick']=dict(evidence['front_result'])
                candidate.metadata['quality_recovery']=evidence['record_path']
            elif self.config.joint_quality_front:
                from native3d.creator_joint_flow import prepare_front
                candidate.metadata['front_pick']=prepare_front(self,job,target,pick_dir)
            elif not (pick_dir/'front_pick.json').is_file():
                self.front_yaw_picker.run(blend_path=target,out_dir=pick_dir,
                    display_name=job.display_name or job.asset_id,description=job.description or '',empty_scene=self.empty_scene,
                    blender_guard=self.scheduler.blender_slot)
                job.usage.blender_internal_execs+=1;self.store.save(job)
        candidate.blend_path=str(target)
        self._select_candidate(job,loop,{'candidate_id':candidate.candidate_id,'reason':'resume retained provider result'})
        result=ToolResult(ok=True,tool='recover_retained_mesh',summary='Retained mesh; no generation request',
            data={'candidate_id':candidate.candidate_id,'source_path':str(source),'new_generation_requests':0})
        prior_checks=[int(p.name[4:]) for p in (self.generator_dir(job.job_id)/'renders').glob('vfy_*')
            if p.name[4:].isdigit()]
        check_index=max(job.usage.rounds,max(prior_checks,default=-1)+1)
        result=self._fast_after_generation(job,loop,result,round_idx=check_index)
        result.data={**(result.data or {}),'candidate_id':candidate.candidate_id,
            'source_path':str(source),'new_generation_requests':0}
        atomic_write_json(recovery/f'result_{time.time_ns()}.json',result.model_dump(mode='json'))
        atomic_write_json(recovery/'result.json',result.model_dump(mode='json'))
        self.store.append_event(job,'retained_mesh_resumed',result.summary[:400],
            {'candidate_id':candidate.candidate_id,'source_path':str(source),'new_generation_requests':0,'ok':result.ok})
        # Even a failed quality/publication gate stops here. Recovery cannot
        # silently open the paid text fallback or a new model decision.
        if not result.ok and job.status in {'RUNNING','LEASED'}:
            job.status='FAILED_RETRYABLE';job.error_code=result.error.code if result.error else 'E_ASSET_VALIDATION'
            job.error_message=result.summary[:800]
        loop.finished=True;self.store.save(job)
        return True

    def _resume_reference_operation(self,job,loop,prompts_root):
        path=self.generator_dir(job.job_id)/'reference_operation.json'
        operation=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
        clean_state=self._masks_dir(job)/'clean_view_state.json'
        pending=json.loads(clean_state.read_text(encoding='utf-8')) if clean_state.exists() else {}
        if not operation and pending.get('status')=='pending':
            for folder in sorted(prompts_root.glob('round_*')):
                decision=folder/'decision.json'
                if not decision.is_file():continue
                saved=json.loads(decision.read_text(encoding='utf-8'))
                if saved.get('tool')=='reference_to_mesh':
                    operation={'status':'pending','stage':'clean_view','arguments':saved['arguments']};break
        if not operation or operation.get('status')!='pending' or operation.get('stage')!='clean_view':return False
        # Completed PNGs are reconciled by the image client's signature/hash cache;
        # the normal anchor gate and remaining views still run.
        args=operation['arguments'];idx=int(operation.get('round_idx',max(0,job.usage.rounds-1)))
        result=self._reference_to_mesh(job,loop,args,round_idx=idx)
        result=self._fast_after_generation(job,loop,result,round_idx=idx)
        folder=self.generator_dir(job.job_id)/'recovery'
        folder.mkdir(parents=True,exist_ok=True)
        atomic_write_json(folder/'last_result.json',result.model_dump(mode='json'))
        self.store.append_event(job,'reference_operation_resumed',result.summary[:400],
            {'model_decisions':0,'ok':result.ok,'operation_id':operation.get('operation_id')})
        loop.recent_results.append(result)
        if not (result.data or {}).get('fast_do_not_count'):
            record_fast_generation(loop.fast_gen,'reference_to_mesh',
                ok=bool((result.data or {}).get('fast_mesh_generated')) or result.ok,
                fallback_allowed=bool((result.data or {}).get('fast_fallback_allowed')))
        self.store.save(job)
        return True

    def _fast_after_generation(
        self,
        job: AssetJob,
        loop: _LoopState,
        result: ToolResult,
        *,
        round_idx: int,
    ) -> ToolResult:
        """Return pass/revise candidates; image failure permits one text fallback."""
        if not self.config.sub_creator_fast:
            return result
        is_image = result.tool == "reference_to_mesh"

        def failed(message, code="E_FAST_VERIFY_REJECTED"):
            budget_left = job.budget.max_provider_calls-job.usage.provider_calls if hasattr(job, 'budget') else 1
            if is_image and (not getattr(self,'native_text_fallback',True) or budget_left <= 0):
                result.ok=False;result.error=ToolError.of(code,message);result.summary=message
                result.data={**(result.data or {}),'fast_fallback_allowed':False,'fast_next':'stop',
                    'stop_reason':'native_text_fallback_disabled_or_budget_exhausted'}
                self._mark_fast_failed(job,loop,code=code,message=message+'; no automatic text regeneration is available')
                return result
            result.ok = False
            result.summary = message
            result.error = ToolError.of(code, message)
            result.data = {**(result.data or {}), "fast_verify_verdict": "fail",
                           "fast_fallback_allowed": is_image,
                           "fast_next": "text2mesh_once" if is_image else "stop"}
            if is_image:
                self.store.append_event(job, "fast_text_fallback_available", message)
                self.store.save(job)
            else:
                self._mark_fast_failed(job, loop, code=code, message=message)
            return result

        def recover(message,code):
            result.ok=False;result.summary=message;result.error=ToolError.of(code,message)
            result.data={**(result.data or {}),'fast_do_not_count':True,
                         'fast_fallback_allowed':False,'fast_next':'resume_retained_operation'}
            job.status='FAILED_RETRYABLE';job.error_code=code;job.error_message=message[:800]
            loop.finished=True
            self.store.append_event(job,'creator_processing_blocked',message[:500],{'error_code':code})
            self.store.save(job)
            return result

        if not result.ok:
            error_code=result.error.code if result.error else ''
            from native3d.local_mesh_runtime import LOCAL_MESH_ERRORS
            if error_code in LOCAL_MESH_ERRORS:
                return recover(result.summary,error_code)
            if error_code in {'E_PROVIDER_QUOTA','E_PROVIDER_REJECTED','E_CREATOR_RESOURCE_WAIT',
                              'E_CLEAN_VIEW_REVIEW_UNAVAILABLE',
                              'E_BLENDER_EXEC','E_BLENDER_TIMEOUT','E_BLENDER_NOT_FOUND','E_BLENDER_NO_SUCCESS_MARKER',
                              'E_BLEND_PROMOTE','E_MANIFEST_INSPECT','E_MANIFEST_INVALID_JSON',
                              'E_ASSET_MISSING','E_ASSET_NOT_FOUND',
                              'E_FAST_PUBLISH_GATE','E_FRONT_PROCESSING_INCOMPLETE'}:
                return recover(result.summary,error_code)
            if error_code in {'E_IMAGE_DOWNLOAD_PENDING','E_MESH_DOWNLOAD_PENDING'} or (not error_code and 'E_IMAGE_DOWNLOAD_PENDING' in (result.summary or '')):
                job.status='FAILED_RETRYABLE';job.error_code=error_code or 'E_IMAGE_DOWNLOAD_PENDING';job.error_message=result.summary
                self.store.append_event(job,'image_download_pending',result.summary);self.store.save(job);loop.finished=True
                result.data={**(result.data or {}),'fast_do_not_count':True,'fast_next':'resume_image_download',
                    'fast_fallback_allowed':False}
                return result
            if error_code in {'E_IMAGE_OUTCOME_UNKNOWN','E_PROVIDER_PENDING'} or (not error_code and any(code in (result.summary or '') for code in ('E_IMAGE_OUTCOME_UNKNOWN','E_IMAGE_DOWNLOAD_PENDING'))):
                self._mark_fast_failed(job,loop,code='E_PROVIDER_PENDING',message=result.summary)
                result.data={**(result.data or {}),'fast_next':'inspect_pending_task','fast_fallback_allowed':False}
                result.data['fast_do_not_count']=True
                return result
            if self._non_generation_error(result):
                result.data={**(result.data or {}),'fast_do_not_count':True,
                    'fast_fallback_allowed':False,'fast_next':'correct_arguments_or_stop'}
                return result
            # A timed-out upstream task may still be running. Do not submit a
            # different-mode task and overwrite its pending-task recovery record.
            pending = None
            try:
                provider = self._resolve_generation_provider("hunyuan3d")
                pending = provider._load_pending_task(job.asset_id)
            except (AttributeError, KeyError):
                pass
            if pending and pending.get("status") not in {"failed", "completed", "rejected"}:
                self._mark_fast_failed(job, loop, code="E_PROVIDER_PENDING",
                    message="Provider outcome unknown; inspect existing task before retry: " + str(pending.get("task_id")))
                result.error=ToolError.of('E_PROVIDER_PENDING','Provider outcome unknown; inspect the retained task before retrying')
                result.data = {**(result.data or {}), "fast_next": "inspect_pending_task",'fast_do_not_count':True,'fast_fallback_allowed':False}
                return result
            return failed(result.summary or "Generation failed", "E_FAST_GENERATION_FAILED")

        result.data = {**(result.data or {}), "fast_mesh_generated": True}
        try:
            verified = self._verify_v2(
                job,
                loop,
                {
                    "focus_notes": (
                        "fast creator auto verify after mesh; "
                        "return revise candidates to the main agent"
                    )
                },
                round_idx=round_idx,
            )
        except ToolFailure as exc:
            return recover(f"Fast final verification incomplete: {exc.error.message[:500]}", "E_FAST_VERIFY")
        verdict = loop.latest_visual.verdict if loop.latest_visual else None
        evidence = dict(verified.data or {})
        result.data = {**(result.data or {}), "fast_verify_verdict": verdict,
                       "fast_verification": evidence, "fast_verify_summary": verified.summary}
        if not verified.ok or evidence.get('technical_status')=='error':
            return recover('Asset verification processing did not complete: '+verified.summary,'E_FAST_VERIFY')
        hard_failure = any(
            c.get("status") == "fail" and c.get("blocking")
            for c in evidence.get("checks", []) if isinstance(c, dict))
        if hard_failure:
            return failed("Asset verification could not produce a valid observable candidate: " + verified.summary, "E_FAST_VERIFY")
        if verdict in {"pass", "revise"}:
            binary = getattr(loop.latest_visual,'delivery_policy','legacy') == 'binary_v1'
            if binary and (verdict!='pass' or getattr(loop.latest_visual,'assessment_status','incomplete')!='complete'):
                return recover('Binary Creator assessment did not reach a complete keep/reject outcome','E_VERIFY_UNAVAILABLE')
            try:
                finished = self._finish(
                    job,
                    loop,
                    {"final_summary": ('Creator keep; disclosed differences are non-blocking, continue batch handoff' if binary else f"fast creator visual={verdict}; main agent review required"),
                     "review_feedback": evidence},
                    require_visual_pass=verdict == "pass",
                )
                finished.tool = "finish_asset"
                finished.data = {**(finished.data or {}), "fast_mesh_generated": True,
                                 "fast_verify_verdict": verdict, "fast_verification": evidence,
                                 "fast_next": "batch_handoff" if binary else "main_agent_review"}
                return finished
            except ToolFailure as exc:
                message = (
                    "Fast final verification passed but publish gate failed: "
                    f"{exc.error.message[:500]}"
                )
                return recover(message, "E_FAST_PUBLISH_GATE")
        if verdict is None:
            return recover('No independent visual verdict was produced; retain the mesh for review','E_VERIFY_UNAVAILABLE')
        return failed(f"Asset visual verification failed (verdict={verdict}); {job.latest_verifier_feedback}")

    @timed_job_stage('mesh_normalize_front_pipeline')
    def _run_mesh_generation(
        self,
        job: AssetJob,
        loop: _LoopState,
        args: dict[str, Any],
        *,
        tool_name: str,
        round_idx: int,
        require_plan: bool = True,
    ) -> ToolResult:
        from providers.contracts import GenerationReferenceView, GenerationRequest
        from providers.unavailable import ProviderUnavailableError
        from assets.strategy import normalize_generated_glb

        if require_plan and not loop.initialized:
            raise ToolFailure.of(
                "E_PLAN_REQUIRED",
                "Call set_plan before mesh generation",
            )

        mode = str(args.get("mode") or "auto").strip()
        provider_name = str(args.get("provider") or "auto").strip()
        prompt = str(args.get("prompt") or "").strip()
        negative = str(args.get("negative_prompt") or "").strip()
        ref_uri = str(args.get("reference_image_uri") or "").strip() or None
        reference_views: list[GenerationReferenceView] = []
        for raw_view in args.get("reference_views") or []:
            if not isinstance(raw_view, dict):
                raise ToolFailure.of(
                    "E_INVALID_ARGUMENT", "reference_views entries must be objects"
                )
            try:
                reference_views.append(GenerationReferenceView.model_validate(raw_view))
            except Exception as exc:  # noqa: BLE001
                raise ToolFailure.of(
                    "E_INVALID_ARGUMENT", f"invalid reference view: {exc}"
                ) from exc

        if not ref_uri and job.reference_images and mode != "text_to_3d":
            ref_uri = job.reference_images[0].uri
        if mode == "auto":
            mode = "image_to_3d" if ref_uri else "text_to_3d"
        if mode == "image_to_3d" and not ref_uri:
            raise ToolFailure.of(
                "E_INVALID_ARGUMENT",
                "image_to_3d requires reference_image_uri or mask crop",
            )
        description = prompt or job.description or job.display_name or job.asset_id
        if mode == 'text_to_3d' and provider_name in {'hunyuan3d', 'auto'} and len(description) >= 900:
            raise ToolFailure.of('E_PROMPT_TOO_LONG',
                f'Text-to-3D prompt has {len(description)} characters; it must be fewer than 900 (maximum 899). '
                'Stopped this asset text fallback immediately. No provider request, automatic retry or truncation.',
                prompt_characters=len(description), max_characters=899, provider_submitted=False, retry_allowed=False)
        replay_path = self.replay_glb_path
        if replay_path is not None:
            from providers.contracts import GeneratedAsset

            replay = Path(replay_path)
            if not replay.is_file():
                raise ToolFailure.of(
                    "E_PROVIDER_FAILED",
                    f"replay glb missing: {replay}",
                )
            provider = None
            generated = GeneratedAsset(
                asset_id=job.asset_id,
                provider="replay",
                glb_path=str(replay),
                metadata={"reused": True, "replay": True},
            )
            job.usage.provider_cache_hits += 1
            billed_http = False
            candidate_id = f"cand_{loop.action_seq + 1:03d}_{mode}"
            cand_dir = self._candidates_root(job) / candidate_id
            cand_dir.mkdir(parents=True, exist_ok=True)
        else:
            if self._fixture_forbidden_for_3d_gen(job, provider_name):
                raise ToolFailure(
                    ToolError(
                        code="E_INVALID_ARGUMENT",
                        message=(
                            "fixture is disabled for every 3d_gen production job; "
                            "use Hunyuan3D or stop"
                        ),
                        retryable=False,
                    )
                )
            provider = self._resolve_generation_provider(provider_name)
            route_file = self.store.job_dir(job.job_id) / 'creator_route.json'
            if route_file.is_file():
                from native3d.creator_mesh_fallback import MeshFallbackProvider
                selected = json.loads(route_file.read_text(encoding='utf-8'))['resolved']
                if selected['locked_provider']:
                    if provider_name != selected['mesh_provider']:
                        raise ToolFailure.of('E_INVALID_ARGUMENT', 'Provider is locked for this job')
                    if isinstance(provider, MeshFallbackProvider):
                        provider = provider.primary
            caps = {c.name: c for c in provider.capabilities()}
            need = "image_to_3d" if mode == "image_to_3d" else "text_to_3d"
            if need not in caps or not caps[need].available:
                raise ToolFailure.of(
                    "E_PROVIDER_UNAVAILABLE",
                    f"provider cannot do {need}: {getattr(caps.get(need), 'reason', 'unavailable')}",
                )

            candidate_id = f"cand_{loop.action_seq + 1:03d}_{mode}"
            cand_dir = self._candidates_root(job) / candidate_id
            cand_dir.mkdir(parents=True, exist_ok=True)

            gen_request = GenerationRequest(
                asset_id=job.asset_id,
                display_name=job.display_name,
                description=description,
                negative_prompt=negative,
                reference_type="image" if mode == "image_to_3d" else "text",
                reference_image_uri=ref_uri,
                reference_views=reference_views if mode == "image_to_3d" else [],
                target_dimensions_m=job.constraints.target_dimensions_m,
            )


            cached = self._load_provider_cache(provider, job.asset_id, gen_request)
            billed_http = False
            if cached is not None:
                generated = cached
                job.usage.provider_cache_hits += 1
            elif job.usage.provider_calls >= job.budget.max_provider_calls:
                raise ToolFailure(
                    ToolError(
                        code="E_BUDGET_EXCEEDED",
                        message=(
                            f"asset job provider budget exceeded "
                            f"({job.budget.max_provider_calls}); no cached mesh to reuse"
                        ),
                        retryable=False,
                    )
                )
            else:
                from native3d.execution_limits import remaining_timeout
                self.scheduler.acquire_provider(timeout_seconds=remaining_timeout(job.budget.deadline_seconds))
                try:
                    self._check_task_deadline()
                    if hasattr(provider, 'generate_with_budget'):
                        generated = provider.generate_with_budget(gen_request,
                            job.budget.max_provider_calls-job.usage.provider_calls)
                    else:
                        generated = provider.generate(gen_request)
                except ToolFailure:
                    raise
                except ProviderUnavailableError as e:
                    raise ToolFailure(
                        ToolError(
                            code="E_PROVIDER_UNAVAILABLE",
                            message=str(e)[:600],
                            retryable=False,
                        )
                    ) from e
                except Exception as e:  # noqa: BLE001
                    from native3d.local_mesh_runtime import LOCAL_MESH_ERRORS
                    local_code=getattr(e,'native3d_error_code',None)
                    if local_code in LOCAL_MESH_ERRORS:
                        raise ToolFailure(ToolError(code=local_code,message=str(e)[:600],retryable=True)) from e
                    if getattr(e,'submission_rejected',False):
                        code='E_PROVIDER_QUOTA' if getattr(e,'quota_exceeded',False) else 'E_PROVIDER_REJECTED'
                        raise ToolFailure(ToolError(code=code,message=str(e)[:600],
                                                    retryable=bool(getattr(e,'quota_exceeded',False)))) from e
                    loader=getattr(provider,'_load_pending_task',None)
                    pending=loader(job.asset_id) if loader else None
                    if pending and pending.get('status')=='cloud_completed':
                        raise ToolFailure.of('E_MESH_DOWNLOAD_PENDING','Cloud mesh completed; resume retained download, never submit another generation') from e
                    if pending and pending.get('status') in {'submitting','submitted','polling','unknown'}:
                        raise ToolFailure.of('E_PROVIDER_PENDING','Retained mesh request may still be running; preserve its identity, never switch generation modes') from e
                    if isinstance(e,TimeoutError) and 'E_CREATOR_RESOURCE_WAIT' in str(e):
                        raise ToolFailure.of('E_CREATOR_RESOURCE_WAIT',str(e)[:600]) from e
                    self.scheduler.record_usage(job, provider_calls=getattr(e,'native3d_provider_attempts',1))
                    raise ToolFailure(
                        ToolError(
                            code="E_PROVIDER_FAILED",
                            message=str(e)[:600],
                            retryable=False,
                        )
                    ) from e
                finally:
                    self.scheduler.release_provider()
                billed_http = not bool((generated.metadata or {}).get("reused"))

        if billed_http:
            self.scheduler.record_usage(job, provider_calls=int((generated.metadata or {}).get('provider_attempts',1)))
        if not generated.glb_path:
            raise ToolFailure.of("E_PROVIDER_FAILED", "generation returned no glb_path")

        route_file = self.store.job_dir(job.job_id) / 'creator_route.json'
        if route_file.exists():
            plan = json.loads(route_file.read_text(encoding='utf-8'))
            plan['executed'] = [{'brick':'mesh','provider':generated.provider,'mode':mode}]
            plan['consumed'] = [{'input':ref_uri,'sha256':hashlib.sha256(Path(ref_uri).read_bytes()).hexdigest()
                                 if ref_uri and Path(ref_uri).is_file() else None}]
            plan['skipped'] = [] if plan['resolved']['refine'] else ['clean_view']
            atomic_write_json(route_file,plan)
        raw_meta = {
            "candidate_id": candidate_id,
            "mode": mode,
            "tool": tool_name,
            "provider_requested": provider_name,
            "generated": generated.model_dump(),
        }
        atomic_write_json(cand_dir / "generation.json", raw_meta)
        glb_src = Path(generated.glb_path)
        glb_dst = cand_dir / glb_src.name
        try:
            if glb_src.resolve() != glb_dst.resolve():
                atomic_copy(glb_src, glb_dst)
        except Exception:
            glb_dst = glb_src
        preview_dst = None
        if generated.preview_path and Path(generated.preview_path).is_file():
            preview_dst = cand_dir / Path(generated.preview_path).name
            try:
                atomic_copy(Path(generated.preview_path), preview_dst)
            except Exception:
                preview_dst = Path(generated.preview_path)

        part_id = "whole_asset"
        if job.internal_plan and job.internal_plan.parts:
            part_id = job.internal_plan.parts[0].part_id

        self.scheduler.acquire_blender(timeout_seconds=120)
        try:
            normalized = normalize_generated_glb(
                job=job,
                generated_glb=glb_dst,
                work_dir=cand_dir / "normalize",
                empty_scene=self.empty_scene,
                blender_command=self.blender_command,
                provider_name=generated.provider,
                part_id=part_id,
                footprint_axis_snap=self.footprint_axis_snap,
                capture_manifest=self.config.fused_normalization,
            )
        finally:
            self.scheduler.release_blender()
        job.usage.blender_internal_execs += 1

        if not normalized.ok or not normalized.candidate_blend:
            raise ToolFailure.of(
                normalized.error_code or "E_BLENDER_EXEC",
                normalized.error_message or "normalize_generated_glb failed",
            )

        front_pick_meta: dict[str, Any] = {}
        front_pick_dir = cand_dir / "normalize" / "front_pick"
        if self.front_yaw_picker is not None:
            try:
                if self.config.joint_quality_front:
                    from native3d.creator_joint_flow import prepare_front
                    front_pick_meta=prepare_front(self,job,normalized.candidate_blend,front_pick_dir)
                else:
                    pick = self.front_yaw_picker.run(
                        blend_path=normalized.candidate_blend,
                        out_dir=front_pick_dir,
                        display_name=job.display_name or job.asset_id,
                        description=job.description or "",
                        empty_scene=self.empty_scene,
                        blender_guard=self.scheduler.blender_slot,
                    )
                    front_pick_meta = pick.to_dict()
            except Exception as e:  # noqa: BLE001
                if self.config.joint_quality_front:
                    raise ToolFailure.of('E_FRONT_PROCESSING_INCOMPLETE',
                        'Joint front evidence preparation did not complete: '+str(e)[:400]) from e
                front_pick_meta = {"ok": False, "skip_reason": f"picker_crash: {e}"}
                atomic_write_json(front_pick_dir / "front_pick.json", front_pick_meta)
            finally:
                job.usage.blender_internal_execs += int(front_pick_meta.get('render_invocations_this_call',1))
        elif _requires_verified_front(job):
            front_pick_meta = {
                "ok": False,
                "choice": "none",
                "skip_reason": "front_yaw_picker_not_wired",
            }
            atomic_write_json(front_pick_dir / "front_pick.json", front_pick_meta)

        self._sync_workspace_manifest(loop, blend_path=normalized.candidate_blend)
        try:
            man = loop.workspace.load_manifest()
            atomic_write_json(cand_dir / "manifest.json", man.model_dump(mode="json"))
        except Exception:
            pass

        rec = _CandidateRecord(
            candidate_id=candidate_id,
            provider=generated.provider,
            mode=mode,
            dir=str(cand_dir),
            blend_path=str(normalized.candidate_blend),
            glb_path=str(glb_dst),
            preview_path=str(preview_dst) if preview_dst else None,
            metadata={
                **(generated.metadata or {}),
                "normalize_notes": normalized.notes,
                "tool": tool_name,
                "front_pick": front_pick_meta,
            },
        )
        loop.candidates.append(rec)
        loop.active_candidate_id = candidate_id
        loop.generation_source = "3d_gen"
        loop.postprocessed_by_execute_code = False
        loop.latest_visual = None
        loop.latest_validation_ok = False
        loop.renders_stale = True
        loop.rebuild_cycles += 1
        loop.action_seq += 1
        loop.last_geometry_action_id = loop.action_seq
        job.strategy_resolved = "3d_gen"
        job.strategy_reason = f"{tool_name} via {generated.provider}/{mode}"
        job.provider = generated.provider

        if loop.canonical_pose:
            try:
                from assets.canonical_pose import (
                    CanonicalPose,
                    pose_descriptor_from_canonical,
                )

                pose = CanonicalPose.model_validate(loop.canonical_pose)
                desc = pose_descriptor_from_canonical(pose, source_type="3d_gen")
                from assets.front_yaw_picker import is_verified_front_pick

                if is_verified_front_pick(front_pick_meta):
                    from assets.pose_descriptor import AxisCandidate

                    desc.up_axis = "+Z"
                    desc.front_axis_candidates = [
                        AxisCandidate(
                            axis="+Y",
                            confidence=0.85,
                            evidence="front_yaw_picker_applied",
                        )
                    ]
                atomic_write_json(
                    loop.workspace.paths.state_dir / "pose_descriptor.json",
                    desc.model_dump(mode="json"),
                )
            except Exception:
                pass

        images = []
        if preview_dst and Path(preview_dst).is_file():
            from state.tool_result import ImageRef

            images.append(ImageRef(path=str(preview_dst), pass_name="gen_preview"))

        reused = bool((generated.metadata or {}).get("reused"))
        return ToolResult(
            ok=True,
            tool=tool_name,
            summary=(
                f"{tool_name} ok candidate={candidate_id} provider={generated.provider} "
                f"mode={mode}{' reused_cache' if reused else ''}; next: verify_asset"
            ),
            data={
                "candidate_id": candidate_id,
                "provider": generated.provider,
                "mode": mode,
                "glb_path": str(glb_dst),
                "preview_path": str(preview_dst) if preview_dst else None,
                "active_candidate_id": candidate_id,
                "last_geometry_action_id": loop.last_geometry_action_id,
                "provider_calls": job.usage.provider_calls,
                "metadata": generated.metadata,
            },
            images=images,
        )

    def _set_asset_plan(
        self, job: AssetJob, loop: _LoopState, args: dict[str, Any], *, tool_name: str = "set_asset_plan"
    ) -> ToolResult:
        geo_specs = None
        geo_issues: list[dict[str, str]] = []
        if "geometry_relations" in args:
            geo_specs, geo_issues = self._parse_geometry_relations(
                args.get("geometry_relations")
            )
            if geo_issues:
                return ToolResult(
                    ok=False,
                    tool="set_asset_plan",
                    summary="Asset plan validation failed (geometry_relations)",
                    data={"validation": {"ok": False, "issues": geo_issues}},
                    error=ToolError.of(
                        "E_PLAN_INVALID",
                        "geometry_relations validation failed",
                        issues=geo_issues,
                    ),
                )

        if job.internal_plan is None:
            parts = [
                AssetPlanPart(
                    part_id=str(p.get("part_id")),
                    role=str(p.get("role") or "other"),
                    notes=str(p.get("notes") or ""),
                )
                for p in (args.get("parts") or [])
                if isinstance(p, dict) and p.get("part_id")
            ]
            plan = AssetPlan(
                target_localization=str(args.get("target_localization") or ""),
                overall_approach=str(args.get("overall_approach") or ""),
                parts=parts,
                modeling_order=[str(x) for x in (args.get("modeling_order") or [])],
                style_notes=str(args.get("style_notes") or ""),
                geometry_relations=list(geo_specs or []),
                updated_at=utc_now(),
            )
            job.internal_plan = plan
            if parts:
                job.resolved_required_parts = [p.part_id for p in parts]
            loop.initialized = True
            initialized = True
        else:
            plan = job.internal_plan
            if args.get("target_localization"):
                plan.target_localization = str(args["target_localization"])
            if args.get("overall_approach"):
                plan.overall_approach = str(args["overall_approach"])
            if args.get("style_notes"):
                plan.style_notes = str(args["style_notes"])
            if args.get("modeling_order") is not None:
                plan.modeling_order = [str(x) for x in args["modeling_order"]]
            if args.get("parts") is not None:
                plan.parts = [
                    AssetPlanPart(
                        part_id=str(p.get("part_id")),
                        role=str(p.get("role") or "other"),
                        notes=str(p.get("notes") or ""),
                    )
                    for p in (args.get("parts") or [])
                    if isinstance(p, dict) and p.get("part_id")
                ]
                job.resolved_required_parts = [p.part_id for p in plan.parts]
            if geo_specs is not None:
                plan.geometry_relations = list(geo_specs)
            plan.updated_at = utc_now()
            job.internal_plan = plan
            loop.initialized = True
            initialized = False

        sym = args.get("symmetry") or "none"
        notes = str(args.get("canonical_notes") or "")
        size = None
        if job.constraints.target_dimensions_m and len(job.constraints.target_dimensions_m) >= 3:
            w, h, d = job.constraints.target_dimensions_m
            size = [float(w), float(d), float(h)]  # WHD -> WDH
        pose = build_canonical_pose(
            size_wdh=size,
            symmetry=sym,  # type: ignore[arg-type]
            notes=notes,
        )
        loop.canonical_pose = pose.model_dump()
        # Persist pose descriptor for publish/import
        try:
            desc = pose_descriptor_from_canonical(pose)
            atomic_write_json(
                self.store.job_dir(job.job_id) / "canonical_pose.json",
                loop.canonical_pose,
            )
            atomic_write_json(
                self.store.job_dir(job.job_id) / "pose_descriptor.json",
                desc,
            )
        except Exception:  # noqa: BLE001
            pass

        atomic_write_json(
            self.store.job_dir(job.job_id) / "internal_plan.json", job.internal_plan
        )
        n_rel = len(job.internal_plan.geometry_relations or [])
        return ToolResult(
            ok=True,
            tool=tool_name,
            summary=(
                f"Asset plan {'initialized' if initialized else 'updated'}; "
                f"parts={len(job.internal_plan.parts)}; "
                f"geometry_relations={n_rel}; symmetry={sym}"
            ),
            data={
                "initialized": initialized,
                "plan": job.internal_plan.model_dump(),
                "canonical_pose": loop.canonical_pose,
            },
        )

    def _verification_facts(self,job,loop):
        # Gather facts from workspace manifest
        facts: dict[str, Any] = {"parts": [], "has_meshes": False}
        try:
            man = loop.workspace.load_manifest()
            mesh_count = int(getattr(man.scene, "mesh_count", 0) or 0) if man.scene else 0
            facts["has_meshes"] = bool(man.assets or mesh_count > 0)
            if job.internal_plan:
                facts["parts"] = [p.part_id for p in job.internal_plan.parts]
            mats = getattr(man, "materials", None) or []
            facts["material_count"] = len(mats)
            # bbox if available
            if hasattr(man, "assets") and man.assets:
                a0 = man.assets[0]
                bbox = getattr(a0, "bbox", None)
                if bbox is not None and hasattr(bbox, "size"):
                    facts["bbox_size"] = list(bbox.size)
                if bbox is not None and hasattr(bbox, "model_dump"):
                    facts["bbox"] = bbox.model_dump()
            objs = getattr(man, "objects", None) or []
            if objs:
                facts["mesh_count"] = len(objs)
                facts["object_names"] = [
                    str(getattr(o, "name", o) if not isinstance(o, dict) else o.get("name"))
                    for o in objs
                ][:64]
        except Exception:  # noqa: BLE001
            pass
        if loop.canonical_pose:
            facts["canonical_pose"] = loop.canonical_pose
            facts["size_wdh"] = loop.canonical_pose.get("size_wdh")

        return facts

    @timed_job_stage('final_asset_verification')
    def _verify_v2(
        self,
        job: AssetJob,
        loop: _LoopState,
        args: dict[str, Any],
        *,
        round_idx: int,
    ) -> ToolResult:
        """Return view evidence and geometry facts for a single candidate."""
        from tools.scene_harness.orchestrators.verify_pipeline import (
            resolve_asset_verify_checks,
            run_asset_verify_pipeline,
        )
        from tools.verification.relation_3d import project_plan_geometry_relations

        facts=self._verification_facts(job,loop)

        checks = resolve_asset_verify_checks(
            args.get("checks"),
            include_external_visual=bool(
                self.config.include_external_visual_default
            ),
            verifier_available=self.verifier is not None,
            include_orientation_visual=bool(
                self.config.include_orientation_visual_default
                and _workflow(job) == "3d_gen"
            ),
            orientation_verifier_available=self.orientation_verifier is not None,
        )
        from native3d.creator_quick_review import enabled as quick_review_enabled
        if quick_review_enabled(self.verifier):
            checks=['artifact_integrity','observability','geometry_facts','external_visual']
        want_external = "external_visual" in checks
        want_orientation = "orientation_visual" in checks
        external_fn = None
        orientation_fn = None
        joint_state={'used':False,'evidence':None}
        studio_renderer=None
        if self.config.joint_quality_front and self.config.fused_review_rendering and self.front_yaw_picker is not None:
            candidate=next((c for c in loop.candidates if c.candidate_id==loop.active_candidate_id),None)
            front=(candidate.metadata.get('front_pick') or {}) if candidate is not None else {}
            if front.get('deferred_joint_review'):
                def studio_renderer(*a,**kw):
                    from native3d.creator_render_bundle import render_review_bundle
                    images=render_review_bundle(front,self.front_yaw_picker,*a,**kw)
                    if not kw.get('include_world_axes'):
                        job.usage.blender_internal_execs+=int(front.get('render_invocations_this_call',0))
                    return images
        verifier_budget_ok = job.usage.verifier_calls < job.budget.max_verifier_calls
        recovery_candidate=next((c for c in loop.candidates if c.candidate_id==loop.active_candidate_id),None)
        cached_quality_available=bool(recovery_candidate and recovery_candidate.metadata.get('quality_recovery'))
        external_budget_ok=verifier_budget_ok or cached_quality_available
        visual_budget_skipped = want_external and self.verifier is not None and not external_budget_ok
        orientation_budget_skipped = (
            want_orientation and self.orientation_verifier is not None and not verifier_budget_ok
        )
        if visual_budget_skipped:
            checks = [c for c in checks if c != "external_visual"]
            want_external = False
        if orientation_budget_skipped:
            checks = [c for c in checks if c != "orientation_visual"]
            want_orientation = False
        if want_external and self.verifier is not None and external_budget_ok:

            def _ext(**kw):
                candidate=next((c for c in loop.candidates if c.candidate_id==loop.active_candidate_id),None)
                if candidate is not None and candidate.metadata.get('quality_recovery'):
                    from native3d.creator_joint_flow import completed_joint_report
                    report,evidence=completed_joint_report(self,job,candidate.blend_path,
                        record_path=candidate.metadata['quality_recovery'])
                    joint_state.update(used=True,evidence=evidence)
                    return report
                if (self.config.joint_quality_front and self.front_yaw_picker is not None and candidate is not None
                        and (candidate.metadata.get('front_pick') or {}).get('deferred_joint_review')):
                    from native3d.creator_joint_flow import review_and_apply
                    report,evidence=review_and_apply(self,job,loop,candidate,kw.get('render_paths') or [],
                                                    round_index=job.usage.verifier_calls)
                    joint_state.update(used=True,evidence=evidence)
                    return report
                return self.verifier.verify(
                    job,
                    render_paths=kw.get("render_paths") or [],
                    focus_notes=str(args.get("focus_notes") or ""),
                    round_index=job.usage.verifier_calls,
                )

            external_fn = _ext
        if want_orientation and self.orientation_verifier is not None and verifier_budget_ok:

            def _orient(**kw):
                return self.orientation_verifier.verify(
                    job,
                    front_render_path=str(kw.get("front_render_path") or ""),
                    top_render_path=str(kw.get("top_render_path") or ""),
                    back_render_path=str(kw.get("back_render_path") or ""),
                    focus_notes=str(args.get("focus_notes") or ""),
                    round_index=job.usage.verifier_calls,
                )

            orientation_fn = _orient

        geometry_relations: list[dict[str, Any]] = []
        if job.internal_plan is not None:
            geometry_relations = project_plan_geometry_relations(job.internal_plan)

        size_wdh = None
        if job.constraints.target_dimensions_m and len(
            job.constraints.target_dimensions_m
        ) >= 3:
            w, h, d = job.constraints.target_dimensions_m
            size_wdh = [float(w), float(d), float(h)]

        out_dir = (
            self.store.job_dir(job.job_id)
            / "generator"
            / "renders"
            / f"vfy_{round_idx:02d}"
        )
        working = self.store.job_dir(job.job_id) / "workspace" / "working_verify.blend"
        try:
            bundle = run_asset_verify_pipeline(
                blender_command=loop.workspace.blender_command,
                workspace_blend=loop.workspace.current_candidate_path(),
                out_dir=out_dir,
                working_copy=working,
                checks=checks,
                views=args.get("views"),
                asset_id=job.asset_id,
                facts=facts,
                external_visual_fn=external_fn,
                orientation_visual_fn=orientation_fn,
                reference_image_uri=(
                    job.reference_images[0].uri if job.reference_images else None
                ),
                resolution=args.get("resolution") or [512, 512],
                last_geometry_action_id=loop.last_geometry_action_id,
                geometry_relations=geometry_relations,
                target_size_wdh=size_wdh,
                render_guard=self.scheduler.blender_slot,
                after_visual_fn=(lambda:{**self._verification_facts(job,loop),
                    'joint_quality_front':joint_state['evidence']}) if self.config.joint_quality_front else None,
                studio_renderer=studio_renderer,
            )
        except Exception as e:  # noqa: BLE001
            return _tool_exception_to_result("verify_asset", e)

        loop.latest_render_paths = list(bundle.image_paths)
        loop.renders_stale = False
        loop.consecutive_executes = 0
        loop.latest_verification_id = bundle.verification_id
        if loop.active_candidate_id:
            for c in loop.candidates:
                if c.candidate_id == loop.active_candidate_id:
                    c.verification_id = bundle.verification_id
                    break
        if bundle.verified_action_id is not None:
            loop.last_verified_action_id = int(bundle.verified_action_id)
        else:
            loop.last_verified_action_id = loop.last_geometry_action_id
        if (bundle.external_visual or bundle.external_orientation) and not joint_state['used']:
            self.scheduler.record_usage(job, verifier_calls=1)
        if bundle.external_visual:
            # Keep legacy visual field for finish snapshots when present
            try:
                loop.latest_visual = VisualVerificationReport.model_validate(
                    bundle.external_visual
                )
            except Exception:  # noqa: BLE001
                pass
            if loop.latest_visual is not None:
                job.verifier_reports.append(loop.latest_visual)
                job.latest_verifier_feedback = _visual_feedback(loop.latest_visual)
        if bundle.external_orientation:
            try:
                loop.latest_orientation = OrientationVerificationReport.model_validate(
                    bundle.external_orientation
                )
            except Exception:  # noqa: BLE001
                pass
            if loop.latest_orientation is not None:
                if loop.latest_orientation.verdict != "pass":
                    loop.orientation_revise_rounds += 1
                orient_line = (
                    f"orientation_verdict={loop.latest_orientation.verdict} "
                    f"suggested_yaw={loop.latest_orientation.suggested_delta_yaw_deg:.1f} "
                    f"up_fix={loop.latest_orientation.suggested_up_fix} "
                    f"evidence={loop.latest_orientation.evidence[:200]}"
                )
                job.latest_verifier_feedback = (
                    orient_line + "\n" + (job.latest_verifier_feedback or "")
                )

        atomic_write_json(
            self.store.job_dir(job.job_id) / "generator" / f"{bundle.verification_id}.json",
            bundle,
        )
        warnings = [c.summary for c in bundle.checks if c.status in {"fail", "warn"}][:6]
        if visual_budget_skipped:
            warnings.insert(
                0,
                "external_visual skipped: verifier budget exceeded",
            )
        if orientation_budget_skipped:
            warnings.insert(
                0,
                "orientation_visual skipped: verifier budget exceeded",
            )
        tool_data = bundle.to_tool_result()
        summary = bundle.summary
        orient_line = tool_data.get("external_orientation")
        if orient_line and loop.latest_orientation is not None:
            summary = (
                f"orientation_verdict={loop.latest_orientation.verdict} "
                f"suggested_yaw={loop.latest_orientation.suggested_delta_yaw_deg:.1f}; "
                + summary
            )
            if loop.latest_orientation.verdict == "revise":
                yaw = loop.latest_orientation.suggested_delta_yaw_deg
                remaining = max(
                    0,
                    int(self.config.max_orientation_apply_count)
                    - loop.orientation_apply_count,
                )
                tool_data["guidance"] = (
                    f"orientation_visual=revise. Next: call apply_orientation_yaw("
                    f"delta_yaw_deg={yaw:.0f}) then verify_asset. "
                    f"Discrete yaw only (0/90/-90/180). "
                    f"Remaining apply_orientation_yaw calls: {remaining}. "
                    "Do NOT hand-write rotation bpy in execute_code."
                )
        visual_line = tool_data.get("visual_verdict_summary")
        if visual_line:
            summary = f"{visual_line}; {summary}"
        try:
            self._record_scored_snapshot(job, loop)
        except Exception:  # noqa: BLE001
            pass
        return ToolResult(
            ok=bundle.technical_status != "error",
            tool="verify_asset",
            summary=summary,
            data=tool_data,
            images=[],  # paths in data; context manager attaches files
            artifacts=[ArtifactRef(kind="validation", path=str(out_dir))],
            warnings=warnings,
        )

    def _manage_work(
        self, job: AssetJob, loop: _LoopState, args: dict[str, Any]
    ) -> ToolResult:
        action = args.get("action")
        if action == "initialize":
            parts = [
                AssetPlanPart(
                    part_id=str(p.get("part_id")),
                    role=str(p.get("role") or "other"),
                    notes=str(p.get("notes") or ""),
                )
                for p in (args.get("parts") or [])
                if isinstance(p, dict) and p.get("part_id")
            ]
            plan = AssetPlan(
                target_localization=str(args.get("target_localization") or ""),
                overall_approach=str(args.get("overall_approach") or ""),
                parts=parts,
                modeling_order=[str(x) for x in (args.get("modeling_order") or [])],
                style_notes=str(args.get("style_notes") or ""),
                updated_at=utc_now(),
            )
            job.internal_plan = plan
            if parts:
                job.resolved_required_parts = [p.part_id for p in parts]
            loop.initialized = True
            atomic_write_json(
                self.store.job_dir(job.job_id) / "internal_plan.json", plan
            )
            return ToolResult(
                ok=True,
                tool="manage_asset_work",
                summary=(
                    f"Initialized plan localization='{(plan.target_localization or '')[:80]}' "
                    f"parts={len(plan.parts)}"
                ),
                data={"plan": plan.model_dump()},
            )

        if action == "update_plan":
            if job.internal_plan is None:
                raise ToolFailure.of("E_INVALID_ARGUMENT", "Call initialize before update_plan")
            plan = job.internal_plan
            if args.get("target_localization"):
                plan.target_localization = str(args["target_localization"])
            if args.get("overall_approach"):
                plan.overall_approach = str(args["overall_approach"])
            if args.get("style_notes"):
                plan.style_notes = str(args["style_notes"])
            if args.get("modeling_order") is not None:
                plan.modeling_order = [str(x) for x in args["modeling_order"]]
            if args.get("parts") is not None:
                plan.parts = [
                    AssetPlanPart(
                        part_id=str(p.get("part_id")),
                        role=str(p.get("role") or "other"),
                        notes=str(p.get("notes") or ""),
                    )
                    for p in (args.get("parts") or [])
                    if isinstance(p, dict) and p.get("part_id")
                ]
                job.resolved_required_parts = [p.part_id for p in plan.parts]
            plan.updated_at = utc_now()
            job.internal_plan = plan
            atomic_write_json(
                self.store.job_dir(job.job_id) / "internal_plan.json", plan
            )
            return ToolResult(
                ok=True,
                tool="manage_asset_work",
                summary=f"Updated plan parts={len(plan.parts)}",
                data={"plan": plan.model_dump()},
            )

        if action == "finish":
            return self._finish(job, loop, args)

        raise ToolFailure.of("E_INVALID_ARGUMENT", f"Unknown manage_asset_work action: {action}")

    def _candidates_root(self, job: AssetJob) -> Path:
        root = self.generator_dir(job.job_id) / "candidates"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _fixture_forbidden_for_3d_gen(self, job: AssetJob, provider_name: str) -> bool:
        if str(provider_name or "").strip() != "fixture":
            return False
        strategy = str(job.strategy_resolved or job.strategy_requested or "").strip()
        return strategy == "3d_gen"

    def _load_provider_cache(
        self, provider: Any, asset_id: str, request: Any | None = None
    ):
        loader = getattr(provider, "load_cached", None)
        if not callable(loader):
            return None
        try:
            fingerprinter = getattr(provider, "request_fingerprint", None)
            if request is not None and callable(fingerprinter):
                return loader(
                    asset_id,
                    request_fingerprint=fingerprinter(request),
                )
            return loader(asset_id)
        except Exception:
            return None

    def _resolve_generation_provider(self, requested: str):
        from providers.unavailable import UnavailableGenerationProvider

        name = (requested or "auto").strip() or "auto"
        if name=='auto':name=self.config.mesh_provider
        if self.providers is None:
            return UnavailableGenerationProvider("no ProviderRegistry attached to AssetSubagent")
        return self.providers.resolve_generation(name)

    def _generate_3d(
        self, job: AssetJob, loop: _LoopState, args: dict[str, Any]
    ) -> ToolResult:
        """Legacy unified generate_3d tool (replay / auto strategy)."""
        return self._run_mesh_generation(
            job,
            loop,
            args,
            tool_name="generate_3d",
            round_idx=0,
            require_plan=True,
        )

    def _select_candidate(
        self, job: AssetJob, loop: _LoopState, args: dict[str, Any]
    ) -> ToolResult:
        cid = str(args.get("candidate_id") or "").strip()
        reason = str(args.get("reason") or "").strip()
        if not cid:
            raise ToolFailure.of("E_INVALID_ARGUMENT", "candidate_id required")
        match = next((c for c in loop.candidates if c.candidate_id == cid), None)
        if match is None:
            raise ToolFailure.of(
                "E_INVALID_ARGUMENT",
                f"unknown candidate_id={cid}; known={[c.candidate_id for c in loop.candidates]}",
            )
        blend = Path(match.blend_path)
        if not blend.is_file():
            raise ToolFailure.of("E_ASSET_MISSING", f"candidate blend missing: {blend}")
        self._sync_workspace_manifest(loop, blend_path=blend)
        loop.active_candidate_id = cid
        loop.generation_source = "3d_gen"
        loop.latest_visual = None
        loop.latest_validation_ok = False
        loop.renders_stale = True
        loop.action_seq += 1
        loop.last_geometry_action_id = loop.action_seq
        if job.strategy_resolved in {None, "auto", "procedural"}:
            job.strategy_resolved = "3d_gen"
            job.strategy_reason = f"select_candidate {cid}"
        return ToolResult(
            ok=True,
            tool="select_candidate",
            summary=(
                f"activated candidate={cid}"
                + (f" ({reason})" if reason else "")
                + "; next: verify_asset"
            ),
            data={
                "candidate_id": cid,
                "reason": reason or None,
                "last_geometry_action_id": loop.last_geometry_action_id,
                "candidates": [
                    {
                        "candidate_id": c.candidate_id,
                        "provider": c.provider,
                        "mode": c.mode,
                        "active": c.candidate_id == cid,
                        "verification_id": c.verification_id,
                    }
                    for c in loop.candidates
                ],
            },
        )

    def _execute(
        self, job: AssetJob, loop: _LoopState, args: dict[str, Any]
    ) -> ToolResult:
        if job.usage.blender_execs >= job.budget.max_blender_execs:
            raise ToolFailure.of("E_BUDGET_EXCEEDED", "asset job blender exec budget exceeded")
        intent = str(args.get("intent") or "")
        code = str(args.get("code") or "")
        timeout = int(args.get("timeout_seconds") or 300)
        prior_account = (
            loop.latest_visual,
            loop.latest_orientation,
            loop.latest_validation_ok,
            loop.renders_stale,
            loop.consecutive_executes,
            loop.rebuild_cycles,
            loop.action_seq,
            loop.last_geometry_action_id,
        )
        self.scheduler.acquire_blender(timeout_seconds=120)
        try:
            result = loop.workspace.execute_code(
                intent=intent, code=code, timeout_seconds=timeout
            )
        finally:
            self.scheduler.release_blender()
        self.scheduler.record_usage(job, blender_execs=1)
        readonly = (
            self.config.sub_creator_fast
            and _workflow(job) == "procedural"
            and not script_mutates_geometry(code)
        )
        if readonly:
            (
                loop.latest_visual,
                loop.latest_orientation,
                loop.latest_validation_ok,
                loop.renders_stale,
                loop.consecutive_executes,
                loop.rebuild_cycles,
                loop.action_seq,
                loop.last_geometry_action_id,
            ) = prior_account
        else:
            # Invalidate visual pass / renders after geometry or material change
            loop.latest_visual = None
            loop.latest_orientation = None
            loop.latest_validation_ok = False
            loop.renders_stale = True
            loop.consecutive_executes += 1
            loop.rebuild_cycles += 1
            loop.action_seq += 1
            loop.last_geometry_action_id = loop.action_seq
            if self.config.sub_creator_fast and _workflow(job) == "procedural":
                loop.fast_mutating_executes += 1
        # Read-only material audit (does not modify blend)
        try:
            man = loop.workspace.load_manifest()
            warnings = audit_material_colors(
                man,
                intent=intent,
                verifier_feedback=job.latest_verifier_feedback or "",
            )
            if warnings:
                result.warnings = list(result.warnings or []) + warnings
                result.summary = (result.summary or "") + " | " + warnings[0][:200]
        except Exception:  # noqa: BLE001
            pass
        result.data = {
            **(result.data or {}),
            "rebuild_cycle": loop.rebuild_cycles,
            "last_geometry_action_id": loop.last_geometry_action_id,
            "readonly": readonly,
        }
        return result

    def _apply_orientation_yaw(
        self, job: AssetJob, loop: _LoopState, args: dict[str, Any]
    ) -> ToolResult:
        if _workflow(job) != "3d_gen":
            raise ToolFailure.of(
                "E_INVALID_ARGUMENT",
                "apply_orientation_yaw is only available in 3d_gen workflow",
            )
        max_apply = int(self.config.max_orientation_apply_count)
        if loop.orientation_apply_count >= max_apply:
            raise ToolFailure.of(
                "E_ORIENTATION",
                (
                    f"apply_orientation_yaw limit reached ({max_apply}). "
                    "Call verify_asset and finish_asset if orientation passes, "
                    "or use best_effort finish."
                ),
            )
        try:
            raw_yaw = float(args.get("delta_yaw_deg"))
        except (TypeError, ValueError) as e:
            raise ToolFailure.of(
                "E_INVALID_ARGUMENT", "delta_yaw_deg must be a number"
            ) from e
        yaw = quantize_yaw_deg(raw_yaw)
        from assets.apply_yaw import build_apply_yaw_z_code

        code = build_apply_yaw_z_code(yaw)
        result = self._execute(
            job,
            loop,
            {
                "intent": f"apply_orientation_yaw {yaw:.0f}deg (raw={raw_yaw:.1f})",
                "code": code,
                "timeout_seconds": int(args.get("timeout_seconds") or 300),
            },
        )
        if result.ok:
            loop.orientation_apply_count += 1
            result.data = {
                **(result.data or {}),
                "delta_yaw_deg": yaw,
                "delta_yaw_deg_raw": raw_yaw,
                "orientation_apply_count": loop.orientation_apply_count,
            }
        return result

    def _auto_render_and_verify(
        self,
        job: AssetJob,
        loop: _LoopState,
        *,
        exec_result: ToolResult,
        round_idx: int,
    ) -> ToolResult:
        notes: list[str] = [
            f"auto_render_verify after rebuild_cycle={loop.rebuild_cycles}"
        ]
        try:
            rr = self._render(job, loop, {"resolution": [512, 512]})
            notes.append(rr.summary[:160])
            if not rr.ok:
                exec_result.warnings = list(exec_result.warnings or []) + notes
                exec_result.summary = (exec_result.summary or "") + " | " + "; ".join(notes)
                return exec_result
            vr = self._verify(
                job,
                loop,
                {"focus_notes": f"auto verify after rebuild cycle {loop.rebuild_cycles}"},
                round_idx=round_idx,
            )
            notes.append(vr.summary[:160])
            self._record_scored_snapshot(job, loop)
            if loop.latest_visual and loop.latest_visual.verdict == "pass":
                notes.append("visual=pass — prefer manage_asset_work(finish)")
        except ToolFailure as e:
            notes.append(f"auto_render_verify failed: {e.error.message[:200]}")
            exec_result.warnings = list(exec_result.warnings or []) + notes
        except Exception as e:  # noqa: BLE001
            notes.append(f"auto_render_verify error: {str(e)[:200]}")
            exec_result.warnings = list(exec_result.warnings or []) + notes
        exec_result.summary = (exec_result.summary or "") + " | " + "; ".join(notes)
        exec_result.data = {
            **(exec_result.data or {}),
            "auto_render_verify_notes": notes,
            "latest_visual_verdict": (
                loop.latest_visual.verdict if loop.latest_visual else None
            ),
            "latest_visual_avg": (
                loop.latest_visual.average_score if loop.latest_visual else None
            ),
            "scored_snapshots": len(loop.scored_snapshots),
        }
        return exec_result

    def _record_scored_snapshot(self, job: AssetJob, loop: _LoopState) -> None:
        if loop.latest_visual and loop.latest_visual.average_score is None:return
        cand = loop.workspace.current_candidate_path()
        if not cand.is_file():
            return
        score = float(loop.latest_visual.average_score) if loop.latest_visual else -1.0
        verdict = loop.latest_visual.verdict if loop.latest_visual else "none"
        snap_dir = (
            self.store.job_dir(job.job_id)
            / "best_of"
            / f"cycle_{loop.rebuild_cycles:02d}_snap_{len(loop.scored_snapshots):02d}"
        )
        snap_dir.mkdir(parents=True, exist_ok=True)
        cand_dst = snap_dir / "candidate.blend"
        atomic_copy(cand, cand_dst)
        render_dst = snap_dir / "renders"
        render_dst.mkdir(parents=True, exist_ok=True)
        preview_paths: list[str] = []
        for src in loop.latest_render_paths or []:
            sp = Path(src)
            if sp.is_file():
                tp = render_dst / sp.name
                shutil.copy2(sp, tp)
                preview_paths.append(str(tp))
        if loop.latest_visual is not None:
            atomic_write_json(snap_dir / "visual.json", loop.latest_visual)
        snap = _ScoredSnapshot(
            cycle=loop.rebuild_cycles,
            score=score,
            verdict=str(verdict),
            candidate=str(cand_dst),
            render_paths=preview_paths,
            visual=loop.latest_visual,
        )
        loop.scored_snapshots.append(snap)
        atomic_write_json(
            self.store.job_dir(job.job_id) / "best_of" / "scores.json",
            [
                {
                    "cycle": s.cycle,
                    "score": s.score,
                    "verdict": s.verdict,
                    "candidate": s.candidate,
                }
                for s in loop.scored_snapshots
            ],
        )

    def _promote_best_scored(self, job: AssetJob, loop: _LoopState) -> bool:
        if not loop.scored_snapshots:
            return False
        best = max(loop.scored_snapshots, key=lambda s: (s.score, s.cycle))
        cand = Path(best.candidate)
        if not cand.is_file():
            return False
        try:
            atomic_copy(cand, loop.workspace.current_candidate_path())
        except Exception:
            return False
        loop.latest_render_paths = list(best.render_paths or [])
        loop.latest_visual = best.visual
        loop.renders_stale = False
        note = (
            f"Promoted best-of rebuild cycle={best.cycle} "
            f"score={best.score:.2f} verdict={best.verdict} "
            f"among {len(loop.scored_snapshots)} snapshots"
        )
        self.store.append_event(job, "best_score_selected", note)
        if self.config.allow_best_effort_finish:
            try:
                self._finish(
                    job,
                    loop,
                    {"final_summary": note},
                    require_visual_pass=False,
                    skip_required_part_names=True,
                    allow_stale_renders=True,
                )
                job.error_message = note
                self.store.save(job)
                return True
            except ToolFailure as e:
                self.store.append_event(
                    job, "best_score_finish_failed", e.error.message[:400]
                )
        # fallback force promote with restored candidate
        ok = self._force_promote_staging(job, loop)
        if ok:
            job.error_message = note
            self.store.save(job)
        return ok

    def _inspect(
        self, job: AssetJob, loop: _LoopState, args: dict[str, Any]
    ) -> ToolResult:
        query = str(args.get("query") or "overview")
        refresh = bool(args.get("refresh", True))
        if query == "plan":
            return ToolResult(
                ok=True,
                tool="inspect_asset",
                summary="inspect_asset query=plan",
                data={
                    "query": "plan",
                    "result": job.internal_plan.model_dump() if job.internal_plan else {},
                },
            )
        if query == "action_code":
            scripts = sorted(loop.workspace.paths.scripts_dir.glob("*.py"))
            latest = scripts[-1] if scripts else None
            text = latest.read_text(encoding="utf-8")[-4000:] if latest else ""
            return ToolResult(
                ok=True,
                tool="inspect_asset",
                summary="inspect_asset query=action_code",
                data={
                    "query": "action_code",
                    "result": {
                        "path": str(latest) if latest else None,
                        "tail": text,
                    },
                },
            )
        if query == "runtime_api":
            from tools.blender.asset_modeling_runtime import runtime_api_inspect_payload

            payload = runtime_api_inspect_payload(job.asset_id)
            return ToolResult(
                ok=True,
                tool="inspect_asset",
                summary="inspect_asset query=runtime_api",
                data={"query": "runtime_api", "result": payload},
            )
        result = loop.workspace.inspect(query=query, refresh=refresh)
        if query == "overview":
            loop.latest_structural = dict(result.data.get("result") or {})
        return result

    def _render(
        self, job: AssetJob, loop: _LoopState, args: dict[str, Any]
    ) -> ToolResult:
        if job.usage.renders >= job.budget.max_renders:
            raise ToolFailure.of("E_BUDGET_EXCEEDED", "asset job render budget exceeded")
        rev_hint = job.revision + 1
        out_dir = (
            self.store.job_dir(job.job_id)
            / "revisions"
            / f"{rev_hint:03d}"
            / "renders"
        )
        work_copy = loop.workspace.paths.working_copies_dir / f"render_{job.usage.renders + 1:02d}.blend"
        res = args.get("resolution") or [512, 512]
        self.scheduler.acquire_blender(timeout_seconds=120)
        try:
            images = render_asset_candidate(
                self.blender_command,
                loop.workspace.current_candidate_path(),
                work_copy,
                out_dir,
                resolution=list(res),
            )
        finally:
            self.scheduler.release_blender()
        self.scheduler.record_usage(job, renders=1)
        paths = [img.path for img in images]
        loop.latest_render_paths = paths
        loop.renders_stale = False
        loop.consecutive_executes = 0
        # Fresh renders invalidate prior visual pass until re-verified
        loop.latest_visual = None
        return ToolResult(
            ok=True,
            tool="render_asset",
            summary=f"Rendered {len(paths)} asset views to {out_dir}",
            images=images,
            artifacts=[ArtifactRef(kind="asset_render", path=p) for p in paths],
            data={"render_paths": paths, "out_dir": str(out_dir), "renders_stale": False},
        )

    def _verify(
        self,
        job: AssetJob,
        loop: _LoopState,
        args: dict[str, Any],
        *,
        round_idx: int,
    ) -> ToolResult:
        if job.usage.verifier_calls >= job.budget.max_verifier_calls:
            raise ToolFailure.of("E_BUDGET_EXCEEDED", "asset job verifier budget exceeded")
        if not loop.latest_render_paths:
            raise ToolFailure.of(
                "E_INVALID_ARGUMENT",
                "Call render_asset before verify_asset",
            )
        if loop.renders_stale:
            raise ToolFailure.of(
                "E_INVALID_ARGUMENT",
                "Renders are stale after execute_asset_code; call render_asset before verify_asset",
            )
        focus = str(args.get("focus_notes") or "")
        report = self.verifier.verify(
            job,
            render_paths=loop.latest_render_paths,
            structural_summary=loop.latest_structural,
            focus_notes=focus,
            round_index=job.usage.verifier_calls,
        )
        self.scheduler.record_usage(job, verifier_calls=1)
        job.verifier_reports.append(report)
        job.latest_verifier_feedback = _visual_feedback(report)
        loop.latest_visual = report
        return ToolResult(
            ok=True,
            tool="verify_asset",
            summary=(
                f"Independent verifier verdict={report.verdict} "
                + _visual_feedback(report)
            ),
            data={"report": report.model_dump()},
        )

    def _force_promote_staging(self, job: AssetJob, loop: _LoopState) -> bool:
        from assets.contracts import AssetRevision, ValidationReport

        cand = loop.workspace.current_candidate_path()
        staging = loop.workspace.paths.staging_dir
        if staging.is_dir():
            blends = sorted(p for p in staging.glob("*/candidate.blend") if p.is_file())
            if blends:
                cand = blends[-1]
        if not cand.is_file():
            return False
        strategy = str(job.strategy_resolved or job.strategy_requested or "")
        provider_calls = int(getattr(job.usage, "provider_calls", 0) or 0)
        if strategy == "3d_gen" and provider_calls == 0:
            self.store.append_event(
                job,
                "force_promote_skipped",
                "skipped: 3d_gen with provider_calls=0",
            )
            return False
        if job.internal_plan is None:
            job.internal_plan = AssetPlan(
                target_localization="auto",
                overall_approach="force-promoted last staging",
                parts=[AssetPlanPart(part_id="body", role="body", notes="promoted")],
                modeling_order=["body"],
            )
            job.resolved_required_parts = ["body"]
        try:
            from assets.canonicalize import canonicalize_blend_in_place

            canon = canonicalize_blend_in_place(
                self.blender_command, cand, job.asset_id
            )
            if not canon.ok:
                self.store.append_event(
                    job,
                    "canonicalize_failed",
                    (canon.error_message or "canonicalize failed")[:400],
                )
                return False
            report = self.validator.validate_blend(
                cand,
                asset_id=job.asset_id,
                required_parts=list(job.resolved_required_parts or ["body"]),
                target_dimensions_m=None,
                poly_budget=job.constraints.poly_budget,
            )
            if not report.ok:
                msgs = "; ".join(i.message for i in report.hard_failures)[:400]
                self.store.append_event(
                    job,
                    "force_promote_rejected",
                    f"validation failed: {msgs}",
                )
                return False
            report.details = {**(report.details or {}), "force_promoted": True}
            if (
                self.config.require_orientation_pass_on_finish
                and _workflow(job) == "3d_gen"
                and self.orientation_verifier is not None
                and (
                    loop.latest_orientation is None
                    or loop.latest_orientation.verdict != "pass"
                )
            ):
                report.details["orientation_unverified"] = True
            job.revision += 1
            rev_dir = self.store.revision_dir(job.job_id, job.revision)
            cand_dst = rev_dir / "candidate.blend"
            atomic_copy(cand, cand_dst)
            preview_paths: list[str] = []
            render_dst = rev_dir / "renders"
            render_dst.mkdir(parents=True, exist_ok=True)
            for src in loop.latest_render_paths or []:
                sp = Path(src)
                if sp.is_file():
                    tp = render_dst / sp.name
                    shutil.copy2(sp, tp)
                    preview_paths.append(str(tp))
            rev = AssetRevision(
                revision=job.revision,
                strategy_used=job.strategy_resolved or "procedural",
                strategy_reason="force_promote_after_budget",
                candidate_blend=str(cand_dst),
                candidate_sha256=file_sha256(cand_dst),
                preview_paths=preview_paths,
                validation=report,
                visual_verification=loop.latest_visual,
                notes="Force-promoted last staging after budget exhaustion",
            )
            job.revisions.append(rev)
            job.status = "REVIEW_READY"
            job.error_code = None
            job.error_message = "Force-promoted last candidate after budget; quality may be imperfect."
            loop.finished = True
            self.store.append_event(job, "review_ready", "force-promoted last staging")
            self.store.save(job)
            return True
        except Exception as e:  # noqa: BLE001
            self.store.append_event(job, "force_promote_failed", str(e)[:400])
            return False

    def _try_best_effort_finish(self, job: AssetJob, loop: _LoopState) -> bool:
        if job.internal_plan is None or not job.internal_plan.parts:
            return False
        if not loop.latest_render_paths:
            discovered: list[str] = []
            rev_root = self.store.job_dir(job.job_id) / "revisions"
            if rev_root.is_dir():
                for p in sorted(rev_root.glob("*/renders/*")):
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and p.is_file():
                        discovered.append(str(p))
            if discovered:
                loop.latest_render_paths = discovered[-4:]
                loop.renders_stale = True
            else:
                return False
        if loop.latest_visual is not None and loop.latest_visual.verdict == "fail":
            return False
        if (
            self.config.require_orientation_pass_on_finish
            and self.orientation_verifier is not None
            and (
                loop.latest_orientation is None
                or loop.latest_orientation.verdict != "pass"
            )
        ):
            return False
        try:
            self._finish(
                job,
                loop,
                {
                    "final_summary": (
                        "Best-effort finish after budget exhaustion "
                        f"(visual={loop.latest_visual.verdict if loop.latest_visual else None})"
                    )
                },
                require_visual_pass=False,
                skip_required_part_names=True,
                allow_stale_renders=True,
            )
            self.store.append_event(
                job,
                "best_effort_review_ready",
                "Promoted to REVIEW_READY after budget exhaustion",
            )
            return True
        except ToolFailure as e:
            self.store.append_event(job, "best_effort_finish_failed", str(e)[:400])
            return False

    @timed_job_stage('asset_finish')
    def _finish(
        self,
        job: AssetJob,
        loop: _LoopState,
        args: dict[str, Any],
        *,
        require_visual_pass: bool = True,
        skip_required_part_names: bool = False,
        allow_stale_renders: bool = False,
    ) -> ToolResult:
        wf = _workflow(job)
        if wf == "3d_gen":
            skip_required_part_names = True
            if not loop.active_candidate_id:
                raise ToolFailure.of(
                    "E_INVALID_ARGUMENT",
                    "Cannot finish_asset in 3d_gen workflow without an active generated candidate",
                )
        if job.internal_plan is None or not job.internal_plan.parts:
            raise ToolFailure.of(
                "E_INVALID_ARGUMENT",
                "Cannot finish without an internal plan that includes parts",
            )
        # Native runtime: actual geometry and independent current evidence are mandatory.
        if loop.last_geometry_action_id <= 0:
            raise ToolFailure.of("E_ASSET_EMPTY", "No successful geometry action has been recorded")
        if require_visual_pass and (loop.latest_visual is None or loop.latest_visual.verdict != "pass"):
            raise ToolFailure.of("E_VERIFY_REQUIRED", "Current candidate has no independent visual pass")
        # Version freshness is checked separately below.
        if self.config.tool_profile == "v2":
            if loop.last_geometry_action_id > 0 and (
                loop.last_verified_action_id < loop.last_geometry_action_id
            ):
                raise ToolFailure.of(
                    "E_VERIFY_STALE",
                    (
                        f"Cannot finish_asset: last_geometry_action_id="
                        f"{loop.last_geometry_action_id} newer than "
                        f"last_verified_action_id={loop.last_verified_action_id}. "
                        "Call verify_asset after the latest execute_code."
                    ),
                )
            if not loop.canonical_pose:
                # auto-write default canonical pose from constraints
                size = None
                if job.constraints.target_dimensions_m and len(
                    job.constraints.target_dimensions_m
                ) >= 3:
                    w, h, d = job.constraints.target_dimensions_m
                    size = [float(w), float(d), float(h)]
                pose = build_canonical_pose(size_wdh=size, notes="auto_on_finish")
                loop.canonical_pose = pose.model_dump()
            if not loop.latest_render_paths and loop.last_geometry_action_id > 0:
                raise ToolFailure.of(
                    "E_INVALID_ARGUMENT",
                    "Cannot finish_asset without a prior verify_asset (no images/facts).",
                )
            if (
                self.config.require_orientation_pass_on_finish
                and wf == "3d_gen"
                and self.orientation_verifier is not None
            ):
                if (
                    loop.latest_orientation is None
                    or loop.latest_orientation.verdict != "pass"
                ):
                    yaw = (
                        loop.latest_orientation.suggested_delta_yaw_deg
                        if loop.latest_orientation
                        else 0.0
                    )
                    raise ToolFailure.of(
                        "E_ORIENTATION",
                        (
                            "Cannot finish_asset until orientation_visual passes. "
                            f"current={loop.latest_orientation.verdict if loop.latest_orientation else None}; "
                            f"suggested_yaw={yaw:.1f}. "
                            "Call apply_orientation_yaw then verify_asset."
                        ),
                    )
        else:
            if not loop.latest_render_paths:
                raise ToolFailure.of(
                    "E_INVALID_ARGUMENT",
                    "Cannot finish without render_asset previews",
                )
            if loop.renders_stale and not allow_stale_renders:
                raise ToolFailure.of(
                    "E_INVALID_ARGUMENT",
                    "Cannot finish: renders are stale after execute; call render_asset then verify_asset",
                )
            if require_visual_pass and (
                loop.latest_visual is None or loop.latest_visual.verdict != "pass"
            ):
                raise ToolFailure.of(
                    "E_INVALID_ARGUMENT",
                    "Cannot finish until independent verify_asset returns pass "
                    f"(current={loop.latest_visual.verdict if loop.latest_visual else None})",
                )

        candidate = loop.workspace.current_candidate_path()
        if not candidate.exists():
            raise ToolFailure.of("E_ASSET_NOT_FOUND", "workspace candidate blend missing")

        if skip_required_part_names:
            required: list[str] = []
        else:
            required = list(job.resolved_required_parts or []) or [
                p.part_id for p in job.internal_plan.parts
            ]
        if self.config.fused_finalization and wf == '3d_gen':
            from native3d.creator_finalization import canonicalize_and_validate
            report=canonicalize_and_validate(self.blender_command,candidate,asset_id=job.asset_id,
                validator=self.validator,required_parts=required,
                target_dimensions_m=job.constraints.target_dimensions_m,poly_budget=job.constraints.poly_budget)
        else:
            from assets.canonicalize import canonicalize_blend_in_place
            canon = canonicalize_blend_in_place(self.blender_command, candidate, job.asset_id)
            if not canon.ok:
                raise ToolFailure.of('E_ASSET_VALIDATION',
                    f'canonicalize failed before finish: {canon.error_message or canon.error_code}')
            report = self.validator.validate_blend(candidate,asset_id=job.asset_id,required_parts=required,
                target_dimensions_m=job.constraints.target_dimensions_m,poly_budget=job.constraints.poly_budget)
        if wf == "3d_gen":
            from assets.front_yaw_picker import (
                is_verified_front_pick,
                load_job_front_pick,
            )
            from assets.pose_descriptor import AxisCandidate

            front_pick = load_job_front_pick(self.store.job_dir(job.job_id))
            front_verified = is_verified_front_pick(front_pick)
            if _requires_verified_front(job) and not front_verified:
                reason = (
                    str((front_pick or {}).get("skip_reason") or "missing_front_pick")
                )
                raise ToolFailure.of(
                    "E_ORIENTATION",
                    (
                        "Cannot finish wall-attached 3d_gen asset without a verified "
                        f"semantic front (reason={reason})."
                    ),
                )
            if front_verified and report.pose_descriptor is not None:
                report.pose_descriptor.up_axis = "+Z"
                report.pose_descriptor.front_axis_candidates = [
                    AxisCandidate(
                        axis="+Y",
                        confidence=0.85,
                        evidence="front_yaw_picker_verified",
                    )
                ]
                report.pose_descriptor.evidence.append("front_yaw_picker_verified")
        loop.latest_validation_ok = report.ok
        loop.latest_structural = {
            "validation": report.model_dump(),
            "part_ids": report.part_ids,
        }
        if not report.ok:
            msgs = "; ".join(i.message for i in report.hard_failures)[:500]
            raise ToolFailure.of(
                "E_ASSET_VALIDATION",
                f"Structural gate failed: {msgs}",
            )

        # Snapshot revision
        job.revision += 1
        rev_dir = self.store.revision_dir(job.job_id, job.revision)
        cand_dst = rev_dir / "candidate.blend"
        atomic_copy(candidate, cand_dst)
        atomic_write_json(rev_dir / "structural_validation.json", report)
        atomic_write_json(
            rev_dir / "visual_verification.json",
            loop.latest_visual,
        )
        if self.config.fused_review_rendering:
            from native3d.creator_finish_cache import write_canonical_receipt
            write_canonical_receipt(cand_dst,job,report)
        # Copy renders into revision if needed
        render_dst = rev_dir / "renders"
        render_dst.mkdir(parents=True, exist_ok=True)
        preview_paths: list[str] = []
        for view_index, src in enumerate(loop.latest_render_paths):
            sp = Path(src)
            if sp.exists():
                tp = render_dst / f"view_{view_index:02d}_{sp.name}"
                if sp.resolve() != tp.resolve():
                    shutil.copy2(sp, tp)
                preview_paths.append(str(tp))

        visual_label = (
            loop.latest_visual.verdict if loop.latest_visual else "none"
        )
        rev = AssetRevision(
            revision=job.revision,
            strategy_used=job.strategy_resolved or "procedural",
            strategy_reason=job.strategy_reason,
            candidate_blend=str(cand_dst),
            candidate_sha256=file_sha256(cand_dst),
            preview_paths=preview_paths,
            validation=report,
            visual_verification=loop.latest_visual,
            notes=str(args.get("final_summary") or "Asset Generator finished"),
            feedback=json.dumps(args["review_feedback"], ensure_ascii=False) if args.get("review_feedback") else None,
        )
        job.revisions.append(rev)
        job.status = "REVIEW_READY"
        job.error_code = None
        job.error_message = None
        loop.finished = True
        self.store.append_event(
            job,
            "review_ready",
            f"LLM asset revision {job.revision} ready",
            {
                "validation": report.model_dump(),
                "visual": loop.latest_visual.model_dump() if loop.latest_visual else {},
                "require_visual_pass": require_visual_pass,
            },
        )
        warn_n = len(report.warnings or [])
        warn_txt = ""
        if warn_n:
            first = "; ".join(i.message for i in report.warnings[:3])[:300]
            warn_txt = f" structural_warnings={warn_n} ({first})"
        return ToolResult(
            ok=True,
            tool="finish_asset",
            summary=(
                f"Finished asset '{job.asset_id}' revision={job.revision} "
                f"status=REVIEW_READY visual={visual_label} structural=ok{warn_txt}"
            ),
            data=job.compact_summary(),
            artifacts=[
                ArtifactRef(
                    kind="candidate_blend",
                    path=str(cand_dst),
                    sha256=rev.candidate_sha256,
                )
            ],
            warnings=[i.message for i in (report.warnings or [])][:8],
        )
