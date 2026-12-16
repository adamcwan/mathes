"""Canonical run directory layout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunPaths:
    root: Path

    @classmethod
    def from_output_dir(cls, output_dir: str | Path) -> "RunPaths":
        root = Path(output_dir).resolve()
        return cls(root=root)

    @classmethod
    def create(cls, output_dir: str | Path) -> "RunPaths":
        paths = cls.from_output_dir(output_dir)
        paths.ensure()
        return paths

    def ensure(self) -> None:
        for p in [
            self.root,
            self.state_dir,
            self.checkpoints_dir,
            self.scripts_dir,
            self.assets_dir,
            self.asset_jobs_dir,
            self.renders_dir,
            self.perception_dir,
            self.validations_dir,
            self.simulations_dir,
            self.staging_dir,
            self.working_copies_dir,
            self.logs_dir,
            self.manifest_history_dir,
            self.recovery_dir,
            self.main_view_dir,
            self.memory_dir,
            self.harness_verifications_dir,
        ]:
            p.mkdir(parents=True, exist_ok=True)

    @property
    def scene_blend(self) -> Path:
        return self.root / "scene.blend"

    @property
    def lock_path(self) -> Path:
        return self.root / "scene.blend.lock"

    @property
    def state_dir(self) -> Path:
        return self.root / "state"

    @property
    def run_state(self) -> Path:
        return self.state_dir / "run_state.json"

    @property
    def scene_manifest(self) -> Path:
        return self.state_dir / "scene_manifest.json"

    @property
    def asset_registry(self) -> Path:
        return self.state_dir / "asset_registry.json"

    @property
    def code_ledger(self) -> Path:
        return self.state_dir / "code_ledger.jsonl"

    @property
    def sync_journal(self) -> Path:
        return self.state_dir / "sync_journal.jsonl"

    @property
    def versions(self) -> Path:
        return self.state_dir / "versions.json"

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "checkpoints"

    @property
    def scripts_dir(self) -> Path:
        return self.root / "scripts" / "actions"

    @property
    def assets_dir(self) -> Path:
        return self.root / "assets"

    @property
    def asset_jobs_dir(self) -> Path:
        return self.root / "asset_jobs"

    @property
    def project_root(self) -> Path:
        """Parent of the runs directory, shared by the asset library."""
        return self.root.parent.parent if self.root.parent.name == "runs" else self.root.parent

    @property
    def asset_library_dir(self) -> Path:
        return self.project_root / "asset_library"

    @property
    def renders_dir(self) -> Path:
        return self.root / "renders"

    @property
    def perception_dir(self) -> Path:
        return self.root / "perception"

    @property
    def validations_dir(self) -> Path:
        return self.root / "validations"

    @property
    def simulations_dir(self) -> Path:
        return self.root / "simulations"

    @property
    def staging_dir(self) -> Path:
        return self.root / "staging"

    @property
    def working_copies_dir(self) -> Path:
        return self.root / "working_copies"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def manifest_history_dir(self) -> Path:
        return self.root / "scene_manifest_history"

    @property
    def recovery_dir(self) -> Path:
        return self.root / "recovery" / "orphans"

    @property
    def main_view_dir(self) -> Path:
        return self.state_dir / "main_view"

    @property
    def memory_dir(self) -> Path:
        return self.state_dir / "memory"

    @property
    def memory_episodes(self) -> Path:
        return self.memory_dir / "episodes.jsonl"

    @property
    def memory_entities(self) -> Path:
        return self.memory_dir / "entities.json"

    @property
    def memory_slots(self) -> Path:
        return self.memory_dir / "slots.json"

    @property
    def memory_state(self) -> Path:
        return self.memory_dir / "tool_memory.json"

    @property
    def memory_issue_registry(self) -> Path:
        return self.memory_dir / "verify_issues.json"

    @property
    def harness_verifications_dir(self) -> Path:
        return self.state_dir / "harness_verifications"

    @property
    def harness_verification_events(self) -> Path:
        return self.harness_verifications_dir / "events.jsonl"

    @property
    def harness_verification_latest(self) -> Path:
        return self.harness_verifications_dir / "latest.json"

    def harness_verification(self, verification_id: str) -> Path:
        return self.validations_dir / f"{verification_id}.json"

    def harness_verification_render_dir(self, verification_id: str) -> Path:
        return self.renders_dir / verification_id

    def main_view(self, checkpoint_id: int) -> Path:
        return self.main_view_dir / f"checkpoint_{checkpoint_id:06d}.png"

    def checkpoint(self, checkpoint_id: int) -> Path:
        return self.checkpoints_dir / f"{checkpoint_id:06d}.blend"

    def action_script(self, action_id: int) -> Path:
        return self.scripts_dir / f"{action_id:06d}.py"

    def manifest_history(self, checkpoint_id: int) -> Path:
        return self.manifest_history_dir / f"{checkpoint_id:06d}.json"

    def staging_action(self, action_id: int) -> Path:
        p = self.staging_dir / f"{action_id:06d}"
        p.mkdir(parents=True, exist_ok=True)
        return p
