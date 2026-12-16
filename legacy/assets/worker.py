from __future__ import annotations

from typing import Callable

from assets.contracts import AssetJob
from assets.scheduler import AssetScheduler
from assets.task_store import AssetTaskStore


class AssetWorker:
    def __init__(
        self,
        *,
        store: AssetTaskStore,
        scheduler: AssetScheduler,
        llm_runner: Callable[[str], AssetJob] | None = None,
    ):
        self.store = store
        self.scheduler = scheduler
        self.llm_runner = llm_runner

    def process_job(self, job_id: str) -> AssetJob:
        job = self.store.load(job_id)
        if job.status not in {"QUEUED", "REVISION_QUEUED", "LEASED"}:
            return job
        if self.llm_runner is None:
            job.status = "FAILED_RETRYABLE"
            job.error_code = "E_ASSET_GENERATOR"
            job.error_message = "Attach the Creator runner before processing asset jobs"
            self.store.append_event(job, "failed", job.error_message)
            return job
        return self.llm_runner(job_id)

    def pump(self, *, max_jobs: int = 1) -> list[AssetJob]:
        done: list[AssetJob] = []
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
