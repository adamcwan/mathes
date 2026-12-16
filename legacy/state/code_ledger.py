"""Append-only CodeLedger for action audit."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from state.atomic_io import append_jsonl
from state.schemas import LedgerStatus


class ManifestDiff(BaseModel):
    added_objects: list[str] = Field(default_factory=list)
    removed_objects: list[str] = Field(default_factory=list)
    renamed_objects: list[dict[str, str]] = Field(default_factory=list)
    changed_paths: list[str] = Field(default_factory=list)
    asset_status_changes: dict[str, str] = Field(default_factory=dict)
    added_assets: list[str] = Field(default_factory=list)
    removed_assets: list[str] = Field(default_factory=list)
    # Structured camera/light before→after for Agent observability
    camera_changes: list[dict[str, Any]] = Field(default_factory=list)
    light_changes: list[dict[str, Any]] = Field(default_factory=list)


class LedgerEntry(BaseModel):
    seq: int
    action_id: int
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tool: str
    intent: str = ""
    status: LedgerStatus
    script_path: str | None = None
    script_sha256: str | None = None
    checkpoint_before: int
    checkpoint_after: int
    manifest_version_before: int = 0
    manifest_version_after: int = 0
    manifest_diff: ManifestDiff | None = None
    stdout_tail: str = ""
    stderr_tail: str = ""
    duration_ms: int = 0
    error_code: str | None = None
    artifact_refs: list[str] = Field(default_factory=list)
    undo_of_action_id: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Page(BaseModel):
    items: list[LedgerEntry]
    next_cursor: int | None = None
    total_estimate: int


class CodeLedger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: list[LedgerEntry] | None = None

    def _load(self) -> list[LedgerEntry]:
        if self._entries is not None:
            return self._entries
        entries: list[LedgerEntry] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                entries.append(LedgerEntry.model_validate_json(line))
        # Rebuild soft undo state from append-only compensation markers.
        undone: dict[int, int] = {}
        for marker in entries:
            one = marker.metadata.get("marks_undone")
            many = marker.metadata.get("marks_undone_many") or []
            if one is not None:
                many = [*many, one]
            for action_id in many:
                try:
                    undone[int(action_id)] = int(marker.action_id)
                except (TypeError, ValueError):
                    continue
        for entry in entries:
            if entry.action_id in undone:
                entry.status = "undone"
                entry.metadata["undone_by"] = undone[entry.action_id]
        self._entries = entries
        return entries

    def append(self, entry: LedgerEntry) -> LedgerEntry:
        entries = self._load()
        if entry.seq <= 0:
            entry.seq = len(entries) + 1
        append_jsonl(self.path, entry)
        entries.append(entry)
        return entry

    def get(self, action_id: int) -> LedgerEntry | None:
        for e in reversed(self._load()):
            if e.action_id == action_id:
                return e
        return None

    def current_head(self, *, exclude_undone: bool = True) -> int:
        head = 0
        for e in self._load():
            if exclude_undone and e.status == "undone":
                continue
            head = max(head, e.action_id)
        return head

    def mark_undone(self, action_id: int, undo_action_id: int) -> None:
        """Append an undo marker and rewrite status of original entry in memory.

        Historical JSONL lines are never deleted. We append a compensating entry
        and keep an in-memory override map via metadata rewrite file.
        """
        target = self.get(action_id)
        if target is None:
            raise KeyError(f"action_id not found: {action_id}")
        # Append compensating entry; status of original remains in file for audit.
        self.append(
            LedgerEntry(
                seq=0,
                action_id=undo_action_id,
                tool="manage_run",
                intent=f"undo action {action_id}",
                status="success",
                checkpoint_before=target.checkpoint_after,
                checkpoint_after=target.checkpoint_before,
                undo_of_action_id=action_id,
                metadata={"marks_undone": action_id},
            )
        )
        # Soft-mark in memory for queries
        for e in self._load():
            if e.action_id == action_id and e.status != "undone":
                e.status = "undone"
                e.metadata["undone_by"] = undo_action_id

    def list_page(
        self,
        *,
        cursor: int | None = None,
        limit: int = 20,
        exclude_undone: bool = False,
    ) -> Page:
        items = list(reversed(self._load()))
        if exclude_undone:
            items = [e for e in items if e.status != "undone"]
        if cursor is not None:
            items = [e for e in items if e.action_id <= cursor]
        page_items = items[:limit]
        next_cursor = None
        if len(items) > limit:
            next_cursor = page_items[-1].action_id - 1
            if next_cursor < 1:
                next_cursor = None
        return Page(items=page_items, next_cursor=next_cursor, total_estimate=len(items))
