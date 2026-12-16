from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from assets.contracts import AssetJob, AssetRevision, AssetStrategyName
from assets.library import AssetLibrary
from assets.scheduler import AssetScheduler
from assets.strategy import (
    HybridStrategy,
    ProceduralStrategy,
    ThreeDGenStrategy,
    decide_strategy,
)
from assets.task_store import AssetTaskStore
from assets.validator import AssetValidator
from providers.registry import ProviderRegistry
from state.manifest_inspector import ManifestInspector


class AssetWorker:
    def __init__(
        self,
        *,
        store: AssetTaskStore,
        library: AssetLibrary,
        scheduler: AssetScheduler,
        validator: AssetValidator,
        blender_command: Path,
        empty_scene: Path,
        providers: ProviderRegistry | None = None,
        allowed_strategies: list[AssetStrategyName] | None = None,
        worker_id: str = "worker-0",
        llm_runner: Callable[[str], AssetJob] | None = None,
        default_mode: str = "fixture",
    ):
        self.store = store
        self.library = library
        self.scheduler = scheduler
        self.validator = validator
        self.blender_command = Path(blender_command)
        self.empty_scene = Path(empty_scene)
        self.providers = providers
        self.allowed_strategies = allowed_strategies or ["auto", "procedural", "hybrid", "3d_gen"]
        self.worker_id = worker_id
        self.llm_runner = llm_runner
        self.default_mode = default_mode
        self.procedural = ProceduralStrategy()
        gen_provider = None
        if providers is not None:
            try:
                gen_provider = providers.resolve_generation("fixture")
            except Exception:
                try:
                    gen_provider = providers.resolve_generation("auto")
                except Exception:
                    gen_provider = None
        self.three_d = ThreeDGenStrategy(gen_provider)
        self.hybrid = HybridStrategy(self.three_d, self.procedural)

    def _generation_available(self) -> bool:
        if self.providers is None:
            return False
        try:
            caps = self.providers.capability_summary()
            return any(c.name == "generation" and c.available for c in caps.values())
        except Exception:
            return False

    def process_job(self, job_id: str) -> AssetJob:
        job = self.store.load(job_id)
        if job.status not in {"QUEUED", "REVISION_QUEUED", "LEASED"}:
            return job

        mode = job.mode or self.default_mode
        if mode == "llm":
            if self.llm_runner is None:
                job.status = "FAILED_RETRYABLE"
                job.error_code = "E_ASSET_GENERATOR"
                job.error_message = (
                    "job.mode=llm but AssetWorker has no llm_runner "
                    "(wire AssetSubagent or set mode=fixture)"
                )
                self.store.append_event(job, "failed", job.error_message)
                return job
            return self.llm_runner(job_id)

        if job.status != "LEASED":
            if not self.scheduler.try_lease(job, worker_id=self.worker_id):
                return job
            self.store.append_event(job, "leased", f"leased by {self.worker_id}")

        try:
            self.scheduler.check_job_budget(job)
            job.status = "RUNNING"
            self.store.append_event(job, "running", "fixture build started")

            decision = decide_strategy(
                job,
                allowed=[s for s in self.allowed_strategies if s != "auto"] or ["procedural"],
                generation_available=self._generation_available(),
            )
            resolved = decision.strategy
            if resolved == "auto":
                resolved = "procedural"
            job.strategy_resolved = resolved  # type: ignore[assignment]
            job.strategy_reason = decision.reason

            work = self.store.revision_dir(job.job_id, job.revision + 1)
            self.scheduler.acquire_blender(timeout_seconds=120)
            try:
                strategy = {
                    "procedural": self.procedural,
                    "3d_gen": self.three_d,
                    "hybrid": self.hybrid,
                }[resolved]
                build = strategy.build(
                    job,
                    work_dir=work,
                    empty_scene=self.empty_scene,
                    blender_command=self.blender_command,
                )
                self.scheduler.record_usage(
                    job,
                    rounds=1,
                    blender_execs=1,
                    provider_calls=1 if resolved in {"3d_gen", "hybrid"} else 0,
                )
            finally:
                self.scheduler.release_blender()

            if not build.ok or not build.candidate_blend:
                job.status = "FAILED_RETRYABLE"
                job.error_code = build.error_code or "E_BLENDER_EXEC"
                job.error_message = build.error_message or "build failed"
                self.store.append_event(
                    job,
                    "failed",
                    job.error_message,
                    {"error_code": job.error_code, "metadata": build.metadata or {}},
                )
                return job

            report = self.validator.validate_blend(
                build.candidate_blend,
                asset_id=job.asset_id,
                required_parts=job.constraints.required_parts,
                target_dimensions_m=job.constraints.target_dimensions_m,
                poly_budget=job.constraints.poly_budget,
            )
            job.revision += 1
            rev = AssetRevision(
                revision=job.revision,
                strategy_used=resolved,  # type: ignore[arg-type]
                strategy_reason=decision.reason,
                candidate_blend=str(build.candidate_blend),
                preview_paths=[str(p) for p in (build.preview_paths or [])],
                validation=report,
                notes=build.notes,
            )
            job.revisions.append(rev)
            if report.ok:
                job.status = "REVIEW_READY"
                job.error_code = None
                job.error_message = None
                self.store.append_event(
                    job,
                    "review_ready",
                    f"revision {job.revision} ready",
                    {"validation": report.model_dump()},
                )
            else:
                job.status = "FAILED_RETRYABLE"
                job.error_code = "E_ASSET_VALIDATION"
                job.error_message = "; ".join(i.message for i in report.hard_failures)[:500]
                self.store.append_event(
                    job,
                    "validation_failed",
                    job.error_message,
                    {"validation": report.model_dump()},
                )
            return job
        except Exception as e:  # noqa: BLE001
            job.status = "FAILED_RETRYABLE"
            job.error_code = getattr(getattr(e, "error", None), "code", None) or "E_BLENDER_EXEC"
            job.error_message = str(e)[:800]
            self.store.append_event(job, "failed", job.error_message, {"error_code": job.error_code})
            return job
        finally:
            self.scheduler.release_lease(job)
            self.store.save(job)

    def pump(self, *, max_jobs: int = 1) -> list[AssetJob]:
        done: list[AssetJob] = []
        # recover expired
        for job in self.scheduler.recover_expired_leases(self.store.list_jobs()):
            self.store.append_event(job, "lease_expired", "re-queued after lease expiry")

        queued = [
            j
            for j in self.store.list_jobs()
            if j.status in {"QUEUED", "REVISION_QUEUED"}
        ]
        queued.sort(key=lambda j: (-j.priority, j.created_at))
        for job in queued[:max_jobs]:
            done.append(self.process_job(job.job_id))
        return done
