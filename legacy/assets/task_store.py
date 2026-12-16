from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from assets.contracts import AssetJob, AssetJobEvent, utc_now
from native3d.runtime.storage import locked
from state.atomic_io import append_jsonl, atomic_write_json, read_json


class AssetTaskStore:

    def __init__(self, jobs_root: Path):
        self.jobs_root = Path(jobs_root)
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.jobs_root / "index.json"

    def job_dir(self, job_id: str) -> Path:
        d = self.jobs_root / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def job_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "job.json"

    def events_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "events.jsonl"

    def revision_dir(self, job_id: str, revision: int) -> Path:
        d = self.job_dir(job_id) / "revisions" / f"{revision:03d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(self, job: AssetJob) -> None:
        with locked(self.jobs_root / "store.lock"):
            job.touch()
            atomic_write_json(self.job_path(job.job_id), job)
            self._update_index(job)

    def load(self, job_id: str) -> AssetJob:
        path = self.job_path(job_id)
        if not path.exists():
            raise KeyError(f"asset job not found: {job_id}")
        return AssetJob.model_validate(read_json(path))

    def exists(self, job_id: str) -> bool:
        return self.job_path(job_id).exists()

    def append_event(
        self,
        job: AssetJob,
        event_type: str,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> AssetJobEvent:
        seq = job.append_event_seq()
        event = AssetJobEvent(
            sequence=seq,
            event_type=event_type,
            message=message,
            data=data or {},
        )
        append_jsonl(self.events_path(job.job_id), event)
        self.save(job)
        return event

    def find_by_idempotency(self, key: str) -> AssetJob | None:
        for job in self.list_jobs():
            if job.idempotency_key == key:
                return job
        return None

    def list_jobs(self) -> list[AssetJob]:
        jobs: list[AssetJob] = []
        if not self.jobs_root.exists():
            return jobs
        for child in sorted(self.jobs_root.iterdir()):
            if child.is_dir() and (child / "job.json").exists():
                try:
                    jobs.append(AssetJob.model_validate(read_json(child / "job.json")))
                except Exception:
                    continue
        return jobs

    def list_active_for_asset(self, asset_id: str) -> list[AssetJob]:
        active = {
            "CREATED",
            "QUEUED",
            "LEASED",
            "RUNNING",
            "REVIEW_READY",
            "REVISION_QUEUED",
            "ACCEPTED",
            "PUBLISHING",
        }
        return [j for j in self.list_jobs() if j.asset_id == asset_id and j.status in active]

    def compact_index(self) -> list[dict[str, Any]]:
        return [j.compact_summary() for j in self.list_jobs()]

    def _update_index(self, job: AssetJob) -> None:
        items = {j["job_id"]: j for j in self.compact_index() if j.get("job_id") != job.job_id}
        items[job.job_id] = job.compact_summary()
        atomic_write_json(
            self.index_path,
            {"updated_at": utc_now(), "jobs": list(items.values())},
        )
