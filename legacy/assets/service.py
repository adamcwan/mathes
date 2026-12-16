from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

from assets.contracts import (
    AssetBudget,
    AssetConstraints,
    AssetJob,
    AssetRevision,
    AssetStrategyName,
    ReferenceImageRef,
    ReviseAssetRequest,
    SubmitAssetRequest,
    ValidationReport,
    new_id,
    utc_now,
)
from assets.importer import AssetImporter, build_import_bpy
from assets.library import AssetLibrary
from assets.scheduler import AssetScheduler, SchedulerConfig
from assets.task_store import AssetTaskStore
from assets.validator import AssetValidator
from assets.worker import AssetWorker
from providers.registry import ProviderRegistry
from state.atomic_io import atomic_copy, file_sha256
from state.manifest_inspector import ManifestInspector
from state.tool_result import ArtifactRef, ImageRef, StateChanges, ToolFailure, ToolResult
from native3d.creator_local import with_scheduler_local_pool
from native3d.creator_publication import with_publication_guard


def accept_missing_provider_mesh(job: AssetJob) -> str | None:
    """Reject 3d_gen accept when no provider mesh was generated.

    Procedural force-promote is allowed: provider_calls=0 is normal there.
    """
    strategy = str(job.strategy_resolved or job.strategy_requested or "").strip()
    provider_calls = int(getattr(job.usage, "provider_calls", 0) or 0)
    provider_cache_hits = int(
        getattr(job.usage, "provider_cache_hits", 0) or 0
    )
    if strategy == "3d_gen" and provider_calls == 0 and provider_cache_hits == 0:
        return "cannot accept 3d_gen without provider mesh"
    return None


def accept_unverified_wall_front(job: AssetJob, job_dir: Path) -> str | None:
    """Reject wall-attached generated assets whose semantic front was never verified."""
    strategy = str(job.strategy_resolved or job.strategy_requested or "").strip()
    placement = dict(getattr(job.constraints, "placement_hint", None) or {})
    if strategy != "3d_gen" or not placement.get("wall_attachment"):
        return None
    from assets.front_yaw_picker import is_verified_front_pick, load_job_front_pick

    if not is_verified_front_pick(load_job_front_pick(job_dir)):
        return "cannot accept wall-attached 3d_gen asset without verified semantic front"
    cur = job.current_revision()
    pose = cur.validation.pose_descriptor if cur and cur.validation else None
    if pose is None or pose.primary_front() == "unknown":
        return "cannot accept wall-attached 3d_gen asset with unknown published front"
    return None


class AssetTaskService:
    def __init__(
        self,
        *,
        run_id: str,
        jobs_root: Path,
        library_root: Path,
        blender_command: Path,
        empty_scene: Path,
        providers: ProviderRegistry | None = None,
        inspector: ManifestInspector | None = None,
        scheduler_config: SchedulerConfig | None = None,
        allowed_strategies: list[str] | None = None,
        default_mode: str = "fixture",
        llm_runner: Any = None,
        default_wait_seconds: float = 900.0,
        default_job_budget: dict[str, Any] | None = None,
        max_revises_per_job: int = 2,
        max_create_attempts_per_asset: int = 3,
    ):
        self.run_id = run_id
        self.store = AssetTaskStore(jobs_root)
        self.library = AssetLibrary(library_root)
        self.scheduler = AssetScheduler(scheduler_config)
        self.validator = AssetValidator(
            blender_command=blender_command,
            inspector=inspector or ManifestInspector(blender_command),
        )
        self.importer = AssetImporter(self.library)
        self.providers = providers
        self.allowed_strategies = [
            s for s in (allowed_strategies or ["auto", "procedural", "hybrid", "3d_gen"])
        ]
        self.default_mode = default_mode
        self.default_wait_seconds = float(default_wait_seconds)
        self.default_job_budget = dict(default_job_budget or {})
        self.max_revises_per_job = int(max_revises_per_job)
        self.max_create_attempts_per_asset = int(max_create_attempts_per_asset)
        self.worker = AssetWorker(
            store=self.store,
            library=self.library,
            scheduler=self.scheduler,
            validator=self.validator,
            blender_command=blender_command,
            empty_scene=empty_scene,
            providers=providers,
            allowed_strategies=self.allowed_strategies,  # type: ignore[arg-type]
            llm_runner=llm_runner,
            default_mode=default_mode,
        )
        self.blender_command = Path(blender_command)
        self.empty_scene = Path(empty_scene)

    def attach_llm_runner(self, runner: Any) -> None:
        self.worker.llm_runner = runner

    def recover_interrupted_jobs(
        self,
        *,
        force: bool = False,
        parent_run_id: str | None = None,
    ) -> list[str]:
        """Requeue expired leases, or explicitly reclaim this run after a restart."""
        jobs = self.store.list_jobs()
        recovered: list[AssetJob] = []
        if force:
            target_run = str(parent_run_id or self.run_id)
            for job in jobs:
                if (
                    job.parent_run_id == target_run
                    and job.status in {"LEASED", "RUNNING"}
                ):
                    job.status = "QUEUED"
                    job.lease_owner = None
                    job.lease_until = None
                    recovered.append(job)
        else:
            recovered = self.scheduler.recover_expired_leases(jobs)

        event_type = "interrupted_requeued" if force else "lease_expired"
        for job in recovered:
            self.store.append_event(
                job,
                event_type,
                "re-queued for interrupted run recovery"
                if force
                else "re-queued after lease expiry",
                {"parent_run_id": job.parent_run_id},
            )
        return [job.job_id for job in recovered]

    @staticmethod
    def _preview_images(data: dict[str, Any] | None) -> list[ImageRef]:
        if not data:
            return []
        images: list[ImageRef] = []
        for p in data.get("preview_paths") or []:
            path = Path(str(p))
            if path.is_file():
                images.append(ImageRef(path=str(path), pass_name="asset_preview"))
        return images

    def _result_from_job(
        self,
        *,
        tool: str,
        summary: str,
        job: AssetJob,
        artifacts: list[ArtifactRef] | None = None,
        warnings: list[str] | None = None,
    ) -> ToolResult:
        data = job.compact_summary()
        scene_usage = data.get("scene_usage") or {}
        instr = scene_usage.get("instructions") or ""
        if job.status == "REVIEW_READY":
            revision_available=not (getattr(self,'fast_generation_single_attempt',False) and job.strategy_requested=='3d_gen')
            data['revision_available']=revision_available
            if not revision_available:data['next_allowed_actions']=[a for a in data['next_allowed_actions'] if a!='revise']
            summary = (
                f"{summary} Creator retained this asset; use the existing batch handoff for publication/import. "
                "Differences are non-blocking information; do not request another asset acceptance decision. "
                "Evaluate their scene impact in the later scene Verifier."
            ) if data.get('delivery_policy')=='binary_v1' and data.get('delivery_decision')=='keep' else (
                (
                f"{summary} visual_verdict=revise: inspect candidate and evidence; "
                + ("the main agent decides revise, accept, or cancel. " if revision_available else "the main agent decides accept or cancel; this fast candidate cannot be revised in-place. ")
                + "This is not a visual pass."
            ) if data.get("review_required") else (
                f"{summary} NEXT: manage_asset(action=accept) then import_asset. "
                "Do not revise for minor polish when visual_verdict=pass."
            )
            )
        if job.status=='FAILED_RETRYABLE' and job.error_code=='E_IMAGE_DOWNLOAD_PENDING':
            data['next_allowed_actions']=['status','resume','cancel']
        if instr and job.status in {
            "REVIEW_READY",
            "PUBLISHED",
            "FAILED_RETRYABLE",
        }:
            summary = f"{summary} {instr}"
        return ToolResult(
            ok=True,
            tool=tool,
            summary=summary,
            data=data,
            artifacts=artifacts or [],
            warnings=warnings or [],
            images=self._preview_images(data),
        )

    def _revise_count(self, job_id: str) -> int:
        path = self.store.events_path(job_id)
        if not path.is_file():
            return 0
        n = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if '"event_type": "revise"' in line or '"event_type":"revise"' in line:
                n += 1
        return n

    def _latest_staging_candidate(self, job_id: str) -> Path | None:
        staging = self.store.job_dir(job_id) / "workspace" / "staging"
        if not staging.is_dir():
            alt = self.store.job_dir(job_id) / "workspace" / "scene.blend"
            return alt if alt.is_file() else None
        blends = sorted(staging.glob("*/candidate.blend"))
        blends = [p for p in blends if p.is_file()]
        return blends[-1] if blends else None

    def _latest_preview_paths(self, job_id: str) -> list[str]:
        rev_root = self.store.job_dir(job_id) / "revisions"
        found: list[str] = []
        if rev_root.is_dir():
            for p in sorted(rev_root.glob("*/renders/*")):
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and p.is_file():
                    found.append(str(p))
        if found:
            return found[-4:]
        # staging sibling renders rarely exist; fall back empty
        return []

    def promote_last_candidate(self, job_id: str, *, reason: str = "accept_last") -> AssetJob:
        job = self.store.load(job_id)
        cand = self._latest_staging_candidate(job_id)
        if cur := job.current_revision():
            if cur.candidate_blend and Path(cur.candidate_blend).is_file() and cand is None:
                cand = Path(cur.candidate_blend)
        if cand is None or not cand.is_file():
            raise ToolFailure.of(
                "E_ASSET_NOT_FOUND",
                f"no staging candidate.blend to promote for job {job_id}",
            )
        report = self.validator.validate_blend(
            cand,
            asset_id=job.asset_id,
            required_parts=[],
            target_dimensions_m=None,
            poly_budget=None,
        )
        report = ValidationReport(
            ok=True,
            hard_failures=[],
            warnings=list(report.warnings or []),
            part_ids=list(report.part_ids or []),
            bbox_m=report.bbox_m,
            poly_count=report.poly_count,
            details={
                **dict(report.details or {}),
                "promoted_relaxed": True,
                "reason": reason,
            },
        )

        job.revision += 1
        rev_dir = self.store.revision_dir(job.job_id, job.revision)
        cand_dst = rev_dir / "candidate.blend"
        atomic_copy(cand, cand_dst)
        preview_src = self._latest_preview_paths(job_id)
        render_dst = rev_dir / "renders"
        render_dst.mkdir(parents=True, exist_ok=True)
        preview_paths: list[str] = []
        for src in preview_src:
            sp = Path(src)
            if sp.exists():
                tp = render_dst / sp.name
                if sp.resolve() != tp.resolve():
                    shutil.copy2(sp, tp)
                preview_paths.append(str(tp))

        rev = AssetRevision(
            revision=job.revision,
            strategy_used=job.strategy_resolved or "procedural",
            strategy_reason=job.strategy_reason or reason,
            candidate_blend=str(cand_dst),
            candidate_sha256=file_sha256(cand_dst),
            preview_paths=preview_paths,
            validation=report,
            visual_verification=job.verifier_reports[-1] if job.verifier_reports else None,
            notes=f"Promoted last staging candidate ({reason})",
        )
        job.revisions.append(rev)
        job.status = "REVIEW_READY"
        job.error_code = None
        job.error_message = (
            f"Promoted last candidate after {reason}; visual may be imperfect."
        )
        self.store.append_event(
            job,
            "review_ready",
            f"promoted last candidate ({reason})",
            {"candidate": str(cand_dst), "reason": reason},
        )
        self.store.save(job)
        return job

    def _create_attempt_count(self, asset_id: str) -> int:
        base = asset_id
        for suffix in ("_v2", "_v3", "_v4", "_v5"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        n = 0
        for j in self.store.list_jobs():
            aid = j.asset_id or ""
            if aid == base or aid.startswith(base + "_"):
                n += 1
        return n

    def submit(self, **kwargs: Any) -> ToolResult:
        self.recover_interrupted_jobs()
        if kwargs.get("procedural_code"):
            raise ToolFailure.of(
                "E_INVALID_ARGUMENT",
                (
                    "create_asset does not accept procedural_code. "
                    "Submit an async asset job; the Asset Subagent builds the blend. "
                    "Use manage_asset(accept) then import_asset to place it in the scene."
                ),
            )

        asset_id = kwargs.get("asset_id")
        display_name = kwargs.get("display_name") or asset_id
        if not asset_id or not display_name:
            raise ToolFailure.of("E_INVALID_ARGUMENT", "asset_id and display_name required")

        # Accept size_wdh=[W,D,H] (v2) or legacy target_dimensions_m=[W,H,D].
        dims = kwargs.get("target_dimensions_m")
        size_wdh = kwargs.get("size_wdh")
        if (not isinstance(dims, (list, tuple)) or len(dims) != 3) and isinstance(
            size_wdh, (list, tuple)
        ) and len(size_wdh) == 3:
            try:
                w, d, h = [float(x) for x in size_wdh]
            except (TypeError, ValueError) as e:
                raise ToolFailure.of(
                    "E_INVALID_ARGUMENT",
                    f"size_wdh must be 3 numbers: {e}",
                    invalid_fields=[
                        {
                            "path": "size_wdh",
                            "received": size_wdh,
                            "expected": "[W,D,H] meters",
                        }
                    ],
                    retryable=True,
                ) from e
            dims = [w, h, d]
        unsized=bool(getattr(self,'allow_unsized_requests',False) and dims is None and size_wdh is None)
        if not unsized and (not isinstance(dims, (list, tuple)) or len(dims) != 3):
            raise ToolFailure.of(
                "E_INVALID_ARGUMENT",
                "size_wdh [W,D,H] (or legacy target_dimensions_m [W,H,D]) is REQUIRED for create_asset",
                invalid_fields=[
                    {
                        "path": "size_wdh",
                        "received": kwargs.get("size_wdh") or kwargs.get("target_dimensions_m"),
                        "expected": "[W,D,H] positive meters",
                        "suggested_patch": {"size_wdh": [0.5, 0.4, 0.3]},
                    }
                ],
                retryable=True,
            )
        try:
            dims_f = None if unsized else [float(x) for x in dims]
        except (TypeError, ValueError) as e:
            raise ToolFailure.of(
                "E_INVALID_ARGUMENT",
                f"target_dimensions_m must be 3 numbers: {e}",
                invalid_fields=[
                    {
                        "path": "target_dimensions_m",
                        "received": dims,
                        "expected": "[W,H,D] numbers",
                    }
                ],
                retryable=True,
            ) from e
        if dims_f is not None and any(x <= 0 for x in dims_f):
            raise ToolFailure.of(
                "E_INVALID_ARGUMENT",
                "dimension values must be positive meters",
                invalid_fields=[
                    {
                        "path": "size_wdh|target_dimensions_m",
                        "received": dims_f,
                        "expected": "positive meters",
                    }
                ],
                retryable=True,
            )
        kwargs["target_dimensions_m"] = dims_f

        idem = kwargs.get("idempotency_key") or f"{self.run_id}:{asset_id}:create"
        existing = self.store.find_by_idempotency(idem)
        if existing is not None:
            # Idempotent recovery must remain available after the attempt cap:
            # resuming/importing an existing job is not a new generation attempt.
            if existing.status in {"QUEUED", "REVISION_QUEUED"} and kwargs.get(
                "auto_start", True
            ):
                self.worker.pump(max_jobs=1)
                existing = self.store.load(existing.job_id)
            warnings = (
                [existing.error_message or "build failed"]
                if existing.status in {"FAILED_RETRYABLE", "FAILED_FINAL", "CANCELLED"}
                else []
            )
            return self._result_from_job(
                tool="create_asset",
                summary=f"Idempotent hit: job {existing.job_id} status={existing.status}",
                job=existing,
                artifacts=[
                    ArtifactRef(
                        kind="asset_job",
                        path=str(self.store.job_path(existing.job_id)),
                    )
                ],
                warnings=warnings,
            )

        attempts = self._create_attempt_count(str(asset_id))
        if attempts >= self.max_create_attempts_per_asset:
            prior = [
                j
                for j in self.store.list_jobs()
                if j.asset_id == asset_id
                or str(j.asset_id).startswith(str(asset_id).split("_v")[0] + "_")
                or j.asset_id == str(asset_id).split("_v")[0]
            ]
            prior = sorted(prior, key=lambda j: j.created_at or "")
            hint_id = prior[-1].job_id if prior else None
            raise ToolFailure.of(
                "E_BUDGET_EXCEEDED",
                (
                    f"create_asset attempts for '{asset_id}' reached limit "
                    f"({self.max_create_attempts_per_asset}). "
                    "Do not retry create_asset for this id. Proxy a simple stand-in "
                    "with execute_code, skip this unit, or finish if remaining work is "
                    f"camera/layout. last_job_id={hint_id}."
                ),
            )

        strategy = kwargs.get("strategy") or "auto"
        if strategy not in self.allowed_strategies and strategy != "auto":
            # allow auto always if procedural available
            if "auto" not in self.allowed_strategies and strategy not in self.allowed_strategies:
                raise ToolFailure.of(
                    "E_INVALID_ARGUMENT",
                    f"strategy '{strategy}' disabled (allowed={self.allowed_strategies})",
                )

        refs: list[ReferenceImageRef] = []
        for item in kwargs.get("reference_images") or []:
            if isinstance(item, str):
                refs.append(ReferenceImageRef(uri=item))
            elif isinstance(item, dict):
                refs.append(ReferenceImageRef.model_validate(item))
        # backward-compatible single uri
        if not refs and kwargs.get("reference_image_uri"):
            refs.append(ReferenceImageRef(uri=str(kwargs["reference_image_uri"])))

        constraints = AssetConstraints(
            target_dimensions_m=kwargs.get("target_dimensions_m"),
            style=kwargs.get("style"),
            poly_budget=kwargs.get("poly_budget"),
            # Native delegation preserves explicit required parts as constraints.
            required_parts=list(kwargs.get("required_parts") or []),
            placement_hint=dict(kwargs.get("placement_hint") or {}),
            physics_hint=dict(kwargs.get("physics_hint") or {}),
        )
        warnings: list[str] = []
        budget_raw = dict(self.default_job_budget)
        budget_raw.update(dict(kwargs.get("budget") or {}))
        budget = AssetBudget.model_validate(budget_raw)

        active = self.store.list_active_for_asset(asset_id)
        if active:
            raise ToolFailure.of(
                "E_ASSET_CONFLICT",
                f"asset_id '{asset_id}' already has active job {active[0].job_id} ({active[0].status})",
            )

        self.scheduler.reserve_run_job(self.run_id)
        mode = kwargs.get("mode") or self.default_mode
        if mode not in {"fixture", "llm"}:
            mode = self.default_mode
        job = AssetJob(
            job_id=new_id("job_"),
            request_id=kwargs.get("request_id") or new_id("req_"),
            idempotency_key=idem,
            parent_run_id=self.run_id,
            asset_id=asset_id,
            display_name=display_name,
            description=kwargs.get("description") or "",
            strategy_requested=strategy,  # type: ignore[arg-type]
            reference_images=refs,
            constraints=constraints,
            budget=budget,
            provider=kwargs.get("provider") or "auto",
            priority=int(kwargs.get("priority") or 0),
            seed_procedural_code=kwargs.get("seed_procedural_code"),
            mode=mode,  # type: ignore[arg-type]
            status="QUEUED",
        )
        self.store.save(job)
        self.store.append_event(job, "queued", f"asset job queued (mode={mode})")

        if kwargs.get("auto_start", True):
            try:
                self.worker.pump(max_jobs=1)
                job = self.store.load(job.job_id)
            except Exception as e:  # noqa: BLE001
                self.store.append_event(job, "pump_error", str(e))

        return self._result_from_job(
            tool="create_asset",
            summary=(
                f"Submitted asset job {job.job_id} for '{asset_id}' "
                f"(status={job.status}, mode={mode}). Scene unchanged; use manage_asset/import_asset."
            ),
            job=job,
            artifacts=[ArtifactRef(kind="asset_job", path=str(self.store.job_path(job.job_id)))],
            warnings=warnings
            + ([] if job.status != "FAILED_RETRYABLE" else [job.error_message or "build failed"]),
        )

    @with_scheduler_local_pool
    @with_publication_guard
    def manage(self, **kwargs: Any) -> ToolResult:
        self.recover_interrupted_jobs()
        action = kwargs.get("action")
        if not action:
            raise ToolFailure.of("E_INVALID_ARGUMENT", "manage_asset requires action")

        if action == "list":
            jobs = [j.compact_summary() for j in self.store.list_jobs()]
            return ToolResult(
                ok=True,
                tool="manage_asset",
                summary=f"Listed {len(jobs)} asset job(s)",
                data={"jobs": jobs, "scheduler": self.scheduler.summary()},
            )

        job_id = kwargs.get("job_id")
        if not job_id:
            raise ToolFailure.of("E_INVALID_ARGUMENT", "job_id required")
        if not self.store.exists(job_id):
            raise ToolFailure.of("E_ASSET_NOT_FOUND", f"job not found: {job_id}")

        if action == "status":
            job = self.store.load(job_id)
            return self._result_from_job(
                tool="manage_asset",
                summary=f"job {job_id} status={job.status}",
                job=job,
            )

        if action == "wait":
            timeout = float(kwargs.get("timeout_seconds") or self.default_wait_seconds)
            terminal = {"REVIEW_READY", "PUBLISHED", "FAILED_FINAL", "CANCELLED", "FAILED_RETRYABLE"}
            deadline = time.time() + timeout
            job = self.store.load(job_id)
            while time.time() < deadline and job.status not in terminal | {"REVIEW_READY", "PUBLISHED"}:
                self.worker.pump(max_jobs=1)
                job = self.store.load(job_id)
                if job.status in {"REVIEW_READY", "PUBLISHED", "FAILED_FINAL", "CANCELLED"}:
                    break
                if job.status in {"QUEUED", "REVISION_QUEUED", "FAILED_RETRYABLE"}:
                    # try again
                    self.worker.pump(max_jobs=1)
                    job = self.store.load(job_id)
                if job.status in terminal | {"REVIEW_READY"}:
                    break
                time.sleep(0.2)
            return self._result_from_job(
                tool="manage_asset",
                summary=f"wait finished: job {job_id} status={job.status}",
                job=job,
            )

        if action == "cancel":
            job = self.store.load(job_id)
            if job.status in {"PUBLISHED", "CANCELLED"}:
                return self._result_from_job(
                    tool="manage_asset",
                    summary=f"job already {job.status}",
                    job=job,
                )
            job.status = "CANCELLED"
            self.store.append_event(job, "cancelled", "cancelled by main agent")
            return self._result_from_job(
                tool="manage_asset",
                summary=f"cancelled job {job_id}",
                job=job,
            )

        if action == "revise":
            job = self.store.load(job_id)
            if getattr(self,'fast_generation_single_attempt',False) and job.strategy_requested=='3d_gen' and job.current_revision() is not None:
                result=self._result_from_job(tool='manage_asset',summary='Fast generation is complete; candidate retained. Accept, cancel, or create a separately budgeted candidate. No revision was queued.',job=job)
                result.ok=False;result.data['revision_available']=False
                result.data['revision_error']='E_FAST_REVISION_UNAVAILABLE'
                return result
            if self._revise_count(job_id) >= self.max_revises_per_job:
                job = self.promote_last_candidate(
                    job_id, reason="revise_limit_reached"
                )
                return self._result_from_job(
                    tool="manage_asset",
                    summary=(
                        f"revise limit ({self.max_revises_per_job}) reached for {job_id}; "
                        f"promoted last candidate -> status={job.status}. "
                        "Call manage_asset(accept) then import_asset; do not revise again."
                    ),
                    job=job,
                )
            cur = job.current_revision()
            if (
                job.status == "REVIEW_READY"
                and cur is not None
                and cur.visual_verification is not None
                and cur.visual_verification.verdict == "pass"
            ):
                raise ToolFailure.of(
                    "E_INVALID_ARGUMENT",
                    (
                        "Job is already REVIEW_READY with visual_verdict=pass. "
                        "Call manage_asset(action=accept) then import_asset. "
                        "Do not revise for polish suggestions."
                    ),
                )
            expected = kwargs.get("expected_revision")
            if expected is None:
                expected = job.revision
            if int(expected) != job.revision:
                raise ToolFailure.of(
                    "E_STALE_RUN_STATE",
                    f"revision mismatch: expected {expected}, current {job.revision}",
                )
            if job.status not in {"REVIEW_READY", "FAILED_RETRYABLE", "PUBLISHED"}:
                raise ToolFailure.of(
                    "E_INVALID_ARGUMENT",
                    f"cannot revise job in status={job.status}",
                )
            instructions = kwargs.get("instructions") or ""
            if not instructions.strip():
                raise ToolFailure.of("E_INVALID_ARGUMENT", "revise requires instructions")
            if job.revisions:
                job.revisions[-1].feedback = instructions
            job.description = (job.description or "") + f"\n\n[REVISION FEEDBACK]\n{instructions}"
            if kwargs.get("budget_increment"):
                inc = AssetBudget.model_validate(kwargs["budget_increment"])
                job.budget.max_rounds += inc.max_rounds
                job.budget.max_llm_tokens += inc.max_llm_tokens
                job.budget.max_blender_execs += inc.max_blender_execs
                job.budget.max_renders += inc.max_renders
                job.budget.max_provider_calls += inc.max_provider_calls
                job.budget.max_cost_usd += inc.max_cost_usd
            else:
                job.budget.max_rounds = max(job.budget.max_rounds, job.usage.rounds + 8)
                job.budget.max_llm_tokens = max(
                    job.budget.max_llm_tokens, job.usage.llm_tokens + 120000
                )
                job.budget.max_blender_execs = max(
                    job.budget.max_blender_execs, job.usage.blender_execs + 6
                )
                job.budget.max_renders = max(job.budget.max_renders, job.usage.renders + 4)
                job.budget.max_verifier_calls = max(
                    job.budget.max_verifier_calls, job.usage.verifier_calls + 3
                )
                # Do not bump max_provider_calls: one successful (or failed) Hunyuan3D
                # call is enough; reuse the cached mesh instead of billing again.
            job.status = "REVISION_QUEUED"
            job.error_code = None
            job.error_message = None
            self.store.append_event(
                job,
                "revise",
                instructions[:500],
                {"expected_revision": expected},
            )
            if kwargs.get("auto_start", True):
                self.worker.pump(max_jobs=1)
                job = self.store.load(job_id)
            return self._result_from_job(
                tool="manage_asset",
                summary=f"revision queued for {job_id}; status={job.status}",
                job=job,
            )

        if action == "accept_last":
            self.promote_last_candidate(job_id, reason="accept_last")
            return self.manage(action="accept", job_id=job_id)

        if action == "accept":
            job = self.store.load(job_id)
            if job.status in {"FAILED_RETRYABLE", "CANCELLED", "RUNNING", "FAILED_FINAL"}:
                job = self.promote_last_candidate(job_id, reason="accept_from_failed")
            if job.status not in {"REVIEW_READY", "ACCEPTED", "PUBLISHING"}:
                raise ToolFailure.of(
                    "E_INVALID_ARGUMENT",
                    f"accept requires REVIEW_READY, got {job.status}",
                )
            cur = job.current_revision()
            if cur is None or not cur.candidate_blend:
                raise ToolFailure.of("E_ASSET_NOT_FOUND", "no candidate revision to accept")
            if cur.validation is None or not cur.validation.ok:
                raise ToolFailure.of("E_INVALID_ARGUMENT", "cannot accept failed validation")
            missing_mesh = accept_missing_provider_mesh(job)
            if missing_mesh:
                raise ToolFailure.of("E_INVALID_ARGUMENT", missing_mesh)
            missing_front = accept_unverified_wall_front(
                job, self.store.job_dir(job.job_id)
            )
            if missing_front:
                raise ToolFailure.of("E_ORIENTATION", missing_front)

            from assets.canonicalize import canonicalize_blend_in_place

            cand_path = Path(cur.candidate_blend)
            if cur.candidate_sha256 and file_sha256(cand_path)!=cur.candidate_sha256:
                raise ToolFailure.of('E_ASSET_CHANGED','Reviewed revision changed; verify a new revision before accepting it')
            from native3d.creator_publication import begin_processing
            begin_processing()
            job.status = "PUBLISHING"
            self.store.append_event(job, "publishing", "publishing accepted revision")
            from native3d.creator_finish_cache import canonical_receipt_current
            reuse_canonical=(getattr(self,'trusted_canonical_receipts',False)
                             and canonical_receipt_current(cand_path,job,cur.validation))
            if not reuse_canonical:
                canon = canonicalize_blend_in_place(
                    self.blender_command, cand_path, job.asset_id
                )
                if not canon.ok:
                    raise ToolFailure.of(
                        "E_ASSET_VALIDATION",
                        f"canonicalize before publish failed: {canon.error_message or canon.error_code}",
                    )
                # This known service mutation must not masquerade as a later
                # external edit if publication is interrupted after the save.
                cur.candidate_sha256=file_sha256(cand_path)
                if getattr(self,'trusted_canonical_receipts',False):
                    from native3d.creator_finish_cache import write_canonical_receipt
                    write_canonical_receipt(cand_path,job,cur.validation)
            else:
                self.store.append_event(job,'canonicalization_reused','Unchanged reviewed revision; no second Blender canonicalization')

            # Persist the exact known canonical bytes before copying to the library.
            self.store.save(job)
            published = self.library.publish(
                asset_key=job.asset_id,
                candidate_blend=Path(cur.candidate_blend),
                validation=cur.validation,  # type: ignore[arg-type]
                provenance={
                    "job_id": job.job_id,
                    "parent_run_id": job.parent_run_id,
                    "strategy": job.strategy_resolved,
                    "strategy_reason": job.strategy_reason,
                    "revision": job.revision,
                    "description": job.description,
                },
                preview_paths=[Path(p) for p in cur.preview_paths],
                part_ids=cur.validation.part_ids if cur.validation else [],
                pose_descriptor=(
                    cur.validation.pose_descriptor if cur.validation else None
                ),
                expected_sha256=cur.candidate_sha256 or None,
            )
            job.published = published
            job.status = "PUBLISHED"
            self.store.append_event(
                job,
                "published",
                f"published {published.asset_key}@{published.version_id}",
                published.model_dump(),
            )
            return self._result_from_job(
                tool="manage_asset",
                summary=(
                    f"Published {published.asset_key}@{published.version_id} to asset library. "
                    f"Call import_asset to place into scene. "
                    f"SCENE_USAGE: after import, move object '{published.asset_key}' only "
                    f"(collection ASSET__{published.asset_key}); pass placement_hint.location."
                ),
                job=job,
                artifacts=[
                    ArtifactRef(kind="asset_blend", path=published.blend_path, sha256=published.sha256)
                ],
            )

        raise ToolFailure.of("E_INVALID_ARGUMENT", f"unknown manage_asset action: {action}")

    def import_published(self, **kwargs: Any) -> tuple[str, Any]:
        from assets.contracts import PublishRecord

        asset_key = kwargs.get("asset_key") or kwargs.get("asset_id")
        version_id = kwargs.get("version_id")
        job_id = kwargs.get("job_id")
        if job_id and (not asset_key or not version_id):
            job = self.store.load(job_id)
            if not job.published:
                raise ToolFailure.of("E_INVALID_ARGUMENT", "job has no published version yet")
            asset_key = job.published.asset_key
            version_id = job.published.version_id
        if not asset_key or not version_id:
            raise ToolFailure.of("E_INVALID_ARGUMENT", "asset_key and version_id required (or job_id)")

        publish: PublishRecord = self.importer.resolve(str(asset_key), str(version_id))
        code = build_import_bpy(
            publish=publish,
            placement_hint=kwargs.get("placement_hint"),
            staging=bool(kwargs.get("staging")),
            transform_provenance=kwargs.get("transform_provenance"),
            target_size_wdh=kwargs.get("target_size_wdh"),
            fit_to_plan_size=bool(kwargs.get("fit_to_plan_size", True)),
            fit_mode=str(kwargs.get("fit_mode") or "axis_wdh"),
            pending_front_yaw_deg=float(kwargs.get("pending_front_yaw_deg") or 0.0),
        )
        return code, publish
