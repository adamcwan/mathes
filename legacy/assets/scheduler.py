from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from typing import Any

from assets.contracts import AssetBudget, AssetBudgetUsage, AssetJob, utc_now
from state.tool_result import ToolFailure


@dataclass
class SchedulerConfig:
    max_concurrent_jobs: int = 2
    max_blender_processes: int = 1
    max_llm_calls: int = 2
    max_provider_calls: int = 1
    lease_seconds: int = 600
    # run-level budgets
    run_max_jobs: int = 32
    run_max_llm_tokens: int = 200000
    run_max_cost_usd: float = 10.0


@dataclass
class _Counters:
    jobs: int = 0
    blender: int = 0
    llm: int = 0
    provider: int = 0
    run_jobs: dict[str, int] = field(default_factory=dict)
    run_tokens: dict[str, int] = field(default_factory=dict)
    run_cost: dict[str, float] = field(default_factory=dict)


class AssetScheduler:

    def __init__(self, config: SchedulerConfig | None = None):
        self.config = config or SchedulerConfig()
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._counters = _Counters()
        self.local_compute_pool = None
        self._local_guards = threading.local()

    def recover_expired_leases(self, jobs: list[AssetJob]) -> list[AssetJob]:
        now = datetime.now(timezone.utc)
        recovered: list[AssetJob] = []
        for job in jobs:
            if job.status not in {"LEASED", "RUNNING"}:
                continue
            if not job.lease_until:
                continue
            try:
                until = datetime.fromisoformat(job.lease_until)
            except ValueError:
                until = now
            if until.tzinfo is None:
                until = until.replace(tzinfo=timezone.utc)
            if until <= now:
                job.status = "QUEUED"
                job.lease_owner = None
                job.lease_until = None
                recovered.append(job)
        return recovered

    def try_lease(self, job: AssetJob, *, worker_id: str) -> bool:
        with self._cv:
            if self._counters.jobs >= self.config.max_concurrent_jobs:
                return False
            run_count = self._counters.run_jobs.get(job.parent_run_id, 0)
            if run_count >= self.config.run_max_jobs and job.status == "QUEUED":
                # already counted at submit; leasing still ok if previously reserved
                pass
            self._counters.jobs += 1
            job.status = "LEASED"
            job.lease_owner = worker_id
            job.lease_until = (
                datetime.now(timezone.utc) + timedelta(seconds=self.config.lease_seconds)
            ).isoformat()
            job.touch()
            return True

    def release_lease(self, job: AssetJob) -> None:
        with self._cv:
            if self._counters.jobs > 0:
                self._counters.jobs -= 1
            job.lease_owner = None
            job.lease_until = None
            self._cv.notify_all()

    def acquire_blender(self, timeout_seconds: float = 30.0) -> None:
        deadline = time.time() + timeout_seconds
        with self._cv:
            while self._counters.blender >= self.config.max_blender_processes:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise ToolFailure.of("E_LOCK_TIMEOUT", "blender process slot unavailable")
                self._cv.wait(timeout=remaining)
            self._counters.blender += 1
        if self.local_compute_pool is not None:
            guard = self.local_compute_pool.slot(timeout=max(0, deadline-time.time()))
            try:
                guard.__enter__()
            except BaseException:
                with self._cv:
                    self._counters.blender -= 1
                    self._cv.notify_all()
                raise
            self._local_guards.blender = guard

    def release_blender(self) -> None:
        guard = getattr(self._local_guards, 'blender', None)
        try:
            if guard is not None:
                del self._local_guards.blender
                guard.__exit__(None, None, None)
        finally:
            with self._cv:
                if self._counters.blender > 0:
                    self._counters.blender -= 1
                self._cv.notify_all()

    @contextmanager
    def blender_slot(self, timeout_seconds: float = 120.0):
        self.acquire_blender(timeout_seconds=timeout_seconds)
        try:
            yield
        finally:
            self.release_blender()

    def acquire_provider(self, timeout_seconds: float = 120.0) -> None:
        deadline=time.time()+timeout_seconds
        with self._cv:
            while self._counters.provider>=self.config.max_provider_calls:
                remaining=deadline-time.time()
                if remaining<=0:raise ToolFailure.of('E_LOCK_TIMEOUT','provider request slot unavailable')
                self._cv.wait(timeout=remaining)
            self._counters.provider+=1

    def release_provider(self) -> None:
        with self._cv:
            self._counters.provider=max(0,self._counters.provider-1);self._cv.notify_all()

    def reserve_run_job(self, run_id: str) -> None:
        with self._lock:
            cur = self._counters.run_jobs.get(run_id, 0)
            if cur >= self.config.run_max_jobs:
                raise ToolFailure.of(
                    "E_BUDGET_EXCEEDED",
                    f"run job budget exceeded ({self.config.run_max_jobs})",
                )
            self._counters.run_jobs[run_id] = cur + 1

    def restore_run_usage(self,jobs) -> None:
        """Restore persisted budgets on process startup; leases remain separate."""
        with self._cv:
            for run_id in {j.parent_run_id for j in jobs}:
                selected=[j for j in jobs if j.parent_run_id==run_id]
                self._counters.run_jobs[run_id]=len(selected)
                self._counters.run_tokens[run_id]=sum(j.usage.llm_tokens for j in selected)
                self._counters.run_cost[run_id]=sum(j.usage.cost_usd for j in selected)

    def reset_worker_resources(self) -> None:
        """Only after exclusive dispatcher ownership proves no old futures live."""
        with self._cv:
            self._counters.jobs=self._counters.blender=self._counters.llm=self._counters.provider=0
            self._cv.notify_all()

    def check_job_budget(self, job: AssetJob) -> None:
        u, b = job.usage, job.budget
        if u.rounds >= b.max_rounds:
            raise ToolFailure.of("E_BUDGET_EXCEEDED", "asset job max_rounds exceeded")
        if u.llm_tokens >= b.max_llm_tokens:
            raise ToolFailure.of("E_BUDGET_EXCEEDED", "asset job llm token budget exceeded")
        if u.blender_execs >= b.max_blender_execs:
            raise ToolFailure.of("E_BUDGET_EXCEEDED", "asset job blender exec budget exceeded")
        if u.renders >= b.max_renders:
            raise ToolFailure.of("E_BUDGET_EXCEEDED", "asset job render budget exceeded")
        if getattr(u, "verifier_calls", 0) >= getattr(b, "max_verifier_calls", 10**9):
            raise ToolFailure.of("E_BUDGET_EXCEEDED", "asset job verifier budget exceeded")
        if u.provider_calls >= b.max_provider_calls:
            raise ToolFailure.of("E_BUDGET_EXCEEDED", "asset job provider call budget exceeded")
        if u.cost_usd >= b.max_cost_usd:
            raise ToolFailure.of("E_BUDGET_EXCEEDED", "asset job cost budget exceeded")

        self.check_run_budget(job)

    def check_run_budget(self,job) -> None:
        with self._lock:
            tokens = self._counters.run_tokens.get(job.parent_run_id, 0)
            cost = self._counters.run_cost.get(job.parent_run_id, 0.0)
            if tokens >= self.config.run_max_llm_tokens:
                raise ToolFailure.of("E_BUDGET_EXCEEDED", "run llm token budget exceeded")
            if cost >= self.config.run_max_cost_usd:
                raise ToolFailure.of("E_BUDGET_EXCEEDED", "run cost budget exceeded")

    def record_usage(
        self,
        job: AssetJob,
        *,
        rounds: int = 0,
        llm_tokens: int = 0,
        blender_execs: int = 0,
        renders: int = 0,
        verifier_calls: int = 0,
        provider_calls: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        job.usage.rounds += rounds
        job.usage.llm_tokens += llm_tokens
        job.usage.blender_execs += blender_execs
        job.usage.renders += renders
        job.usage.verifier_calls += verifier_calls
        job.usage.provider_calls += provider_calls
        job.usage.cost_usd += cost_usd
        with self._lock:
            rid = job.parent_run_id
            self._counters.run_tokens[rid] = self._counters.run_tokens.get(rid, 0) + llm_tokens
            self._counters.run_cost[rid] = self._counters.run_cost.get(rid, 0.0) + cost_usd

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "config": {
                    "max_concurrent_jobs": self.config.max_concurrent_jobs,
                    "max_blender_processes": self.config.max_blender_processes,
                    "max_llm_calls": self.config.max_llm_calls,
                    "max_provider_calls": self.config.max_provider_calls,
                },
                "in_flight_jobs": self._counters.jobs,
                "in_flight_blender": self._counters.blender,
                "run_jobs": dict(self._counters.run_jobs),
                "run_tokens": dict(self._counters.run_tokens),
                "run_cost": dict(self._counters.run_cost),
            }
