from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from state.atomic_io import atomic_copy, atomic_write_json, append_jsonl, file_sha256, read_json
from state.manifest_inspector import ManifestInspector
from state.scene_manifest import SceneManifest
from state.tool_result import ArtifactRef, StateChanges, ToolFailure, ToolResult
from tools.blender.asset_modeling_runtime import build_asset_modeling_preamble
from tools.blender.candidate_exec import execute_candidate


@dataclass
class AssetWorkspacePaths:
    root: Path

    def ensure(self) -> None:
        for p in [
            self.root,
            self.state_dir,
            self.checkpoints_dir,
            self.scripts_dir,
            self.staging_dir,
            self.renders_dir,
            self.references_dir,
            self.manifest_history_dir,
            self.working_copies_dir,
        ]:
            p.mkdir(parents=True, exist_ok=True)

    @property
    def scene_blend(self) -> Path:
        return self.root / "scene.blend"

    @property
    def state_dir(self) -> Path:
        return self.root / "state"

    @property
    def workspace_state(self) -> Path:
        return self.state_dir / "workspace_state.json"

    @property
    def scene_manifest(self) -> Path:
        return self.state_dir / "scene_manifest.json"

    @property
    def ledger(self) -> Path:
        return self.state_dir / "code_ledger.jsonl"

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "checkpoints"

    @property
    def scripts_dir(self) -> Path:
        return self.root / "scripts" / "actions"

    @property
    def staging_dir(self) -> Path:
        return self.root / "staging"

    @property
    def renders_dir(self) -> Path:
        return self.root / "renders"

    @property
    def references_dir(self) -> Path:
        return self.root / "references"

    @property
    def manifest_history_dir(self) -> Path:
        return self.root / "manifest_history"

    @property
    def working_copies_dir(self) -> Path:
        return self.root / "working_copies"

    def checkpoint(self, checkpoint_id: int) -> Path:
        return self.checkpoints_dir / f"{checkpoint_id:06d}.blend"

    def action_script(self, action_id: int) -> Path:
        return self.scripts_dir / f"{action_id:06d}.py"


class AssetWorkspace:

    def __init__(
        self,
        root: Path,
        *,
        blender_command: Path,
        empty_scene: Path,
        asset_id: str,
        inspector: ManifestInspector | None = None,
    ):
        self.paths = AssetWorkspacePaths(Path(root))
        self.paths.ensure()
        self.blender_command = Path(blender_command)
        self.empty_scene = Path(empty_scene)
        self.asset_id = asset_id
        self.inspector = inspector or ManifestInspector(self.blender_command)
        if not self.paths.workspace_state.exists():
            self._bootstrap()

    def _bootstrap(self) -> None:
        if not self.empty_scene.exists():
            raise ToolFailure.of("E_INVALID_ARGUMENT", f"empty_scene missing: {self.empty_scene}")
        atomic_copy(self.empty_scene, self.paths.scene_blend)
        atomic_copy(self.empty_scene, self.paths.checkpoint(0))
        state = {
            "asset_id": self.asset_id,
            "current_checkpoint_id": 0,
            "next_checkpoint_id": 1,
            "last_action_id": 0,
            "next_action_id": 1,
            "manifest_version": 0,
        }
        atomic_write_json(self.paths.workspace_state, state)
        man = SceneManifest.empty(checkpoint_id=0, blend_sha256=file_sha256(self.paths.scene_blend))
        man.save(self.paths.scene_manifest)

    def load_state(self) -> dict[str, Any]:
        return read_json(self.paths.workspace_state)

    def save_state(self, state: dict[str, Any]) -> None:
        atomic_write_json(self.paths.workspace_state, state)

    def load_manifest(self) -> SceneManifest:
        return SceneManifest.load(self.paths.scene_manifest)

    def stage_texture_image(self, source: str | Path) -> Path:
        """Copy the selected generation reference to one stable Blender-visible path."""
        src = Path(source)
        if not src.is_file():
            raise ToolFailure.of(
                "E_ASSET_MISSING",
                f"clean-view texture source missing: {src}",
            )
        dest = self.paths.references_dir / "clean_view.png"
        atomic_copy(src, dest)
        return dest

    def execute_code(
        self,
        *,
        intent: str,
        code: str,
        timeout_seconds: int = 300,
    ) -> ToolResult:
        if not intent or not code:
            raise ToolFailure.of("E_INVALID_ARGUMENT", "intent and code required")
        state = self.load_state()
        action_id = int(state["next_action_id"])
        checkpoint_id = int(state["next_checkpoint_id"])
        staging = self.paths.staging_dir / f"{action_id:06d}"
        staging.mkdir(parents=True, exist_ok=True)
        candidate = staging / "candidate.blend"
        script_path = self.paths.action_script(action_id)
        script_path.write_text(code, encoding="utf-8")

        source = self.paths.checkpoint(int(state["current_checkpoint_id"]))
        if not source.exists():
            source = self.paths.scene_blend

        result = execute_candidate(
            self.blender_command,
            source,
            candidate,
            code,
            timeout_seconds=timeout_seconds,
            runtime_preamble=build_asset_modeling_preamble(
                self.asset_id,
                texture_image=self.paths.references_dir / "clean_view.png",
            ),
        )
        if not result.ok:
            append_jsonl(
                self.paths.ledger,
                {
                    "action_id": action_id,
                    "intent": intent,
                    "ok": False,
                    "error_code": result.error_code,
                    "error_message": result.error_message,
                },
            )
            raise ToolFailure.of(
                result.error_code or "E_BLENDER_EXEC",
                result.error_message or "asset execute failed",
                stdout_tail=(result.stdout or "")[-2000:],
                stderr_tail=(result.stderr or "")[-2000:],
            )

        man = self.inspector.inspect_blend(
            candidate,
            checkpoint_id=checkpoint_id,
            manifest_version=int(state["manifest_version"]) + 1,
        )
        # promote
        atomic_copy(candidate, self.paths.checkpoint(checkpoint_id))
        atomic_copy(candidate, self.paths.scene_blend)
        man.save(self.paths.scene_manifest)
        atomic_write_json(
            self.paths.manifest_history_dir / f"{checkpoint_id:06d}.json",
            man,
        )
        state["current_checkpoint_id"] = checkpoint_id
        state["next_checkpoint_id"] = checkpoint_id + 1
        state["last_action_id"] = action_id
        state["next_action_id"] = action_id + 1
        state["manifest_version"] = man.manifest_version
        self.save_state(state)
        append_jsonl(
            self.paths.ledger,
            {
                "action_id": action_id,
                "intent": intent,
                "ok": True,
                "checkpoint_id": checkpoint_id,
                "script_path": str(script_path),
                "candidate_sha256": file_sha256(candidate),
            },
        )
        return ToolResult(
            ok=True,
            tool="execute_asset_code",
            action_id=action_id,
            summary=(
                f"Asset execute ok action={action_id} checkpoint={checkpoint_id}; "
                f"assets={len(man.assets)} "
                f"objects={man.scene.object_count if man.scene else '?'}"
            ),
            artifacts=[
                ArtifactRef(kind="candidate_blend", path=str(candidate), sha256=file_sha256(candidate)),
                ArtifactRef(kind="script", path=str(script_path)),
            ],
            state_changes=StateChanges(
                checkpoint_id=checkpoint_id,
                manifest_version=man.manifest_version,
            ),
            data={
                "manifest_overview": {
                    "assets": [
                        {
                            "asset_id": a.asset_id,
                            "parts": [p.part_id for p in a.parts],
                            "bbox": a.bbox.model_dump() if a.bbox else None,
                        }
                        for a in man.assets
                    ],
                    "checkpoint_id": checkpoint_id,
                }
            },
        )

    def inspect(self, *, query: str = "overview", refresh: bool = True) -> ToolResult:
        if refresh or not self.paths.scene_manifest.exists():
            state = self.load_state()
            man = self.inspector.inspect_blend(
                self.paths.scene_blend,
                checkpoint_id=int(state["current_checkpoint_id"]),
                manifest_version=int(state["manifest_version"]),
            )
            man.save(self.paths.scene_manifest)
        else:
            man = self.load_manifest()

        if query == "overview":
            data = {
                "summary": man.summary.model_dump() if man.summary else {},
                "assets": [
                    {
                        "asset_id": a.asset_id,
                        "root_collection": a.root_collection,
                        "parts": [p.part_id for p in a.parts],
                        "bbox": a.bbox.model_dump() if a.bbox else None,
                    }
                    for a in man.assets
                ],
                "checkpoint_id": man.checkpoint_id,
            }
        elif query == "parts":
            data = [
                {"asset_id": a.asset_id, "parts": [p.model_dump() for p in a.parts]}
                for a in man.assets
            ]
        elif query == "objects":
            data = []
            for a in man.assets:
                for p in a.parts:
                    data.append({"asset_id": a.asset_id, **p.model_dump()})
            data.extend([o.model_dump() for o in man.orphan_objects])
        elif query == "materials":
            data = [m.model_dump() for m in man.materials]
        else:
            data = {"query": query, "note": "use overview/parts/objects/materials"}
        return ToolResult(
            ok=True,
            tool="inspect_asset",
            summary=f"inspect_asset query={query}",
            data={"query": query, "result": data},
        )

    def current_candidate_path(self) -> Path:
        return self.paths.scene_blend
