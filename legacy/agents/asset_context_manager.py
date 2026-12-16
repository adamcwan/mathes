"""Compose the context for a single Creator tool decision."""

from __future__ import annotations

import base64
import json
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.skill_loader import SkillLoadContext, SkillLoader
from agents.prompt_contracts import (
    ASSET_3D_GEN_FAST_SUFFIX,
    ASSET_3D_GEN_SYSTEM,
    ASSET_PROCEDURAL_FAST_SUFFIX,
    ASSET_PROCEDURAL_SYSTEM,
)
from assets.contracts import AssetJob, TargetMaskRecord
from state.code_context import extract_recent_code_context, format_code_context_markdown
from state.code_ledger import CodeLedger
from state.tool_result import ToolResult
from tools.asset.target_mask import get_active_mask

ASSET_GENERATOR_SYSTEM = ASSET_PROCEDURAL_SYSTEM  # backward-compatible import

ASSET_USER_EXAMPLES = """Asset workflow examples (examples only):
- Clean-view prompt: preserve the visible board face and frame; remove neighboring room objects; do not add cords, hooks, or brackets unless visible.
- Image2mesh prompt: match the selected clean view's material, parts, pose, and visible decorations; exclude unrelated furniture.
- Blender texture repair: image = ca3d_load_texture_image(). Never load the full-scene reference as a material."""


@dataclass
class AssetContextConfig:
    attach_reference_image: bool = True
    attach_latest_renders: bool = True
    attach_mask_overlay: bool = True
    recent_tool_results: int = 5
    max_tool_result_chars: int = 1800
    code_char_budget: int = 4000


def _workflow_for_job(job: AssetJob) -> str:
    s = (job.strategy_requested or "").strip()
    if s == "3d_gen":
        return "3d_gen"
    if s == "procedural":
        return "procedural"
    return "legacy"


class AssetContextManager:
    def __init__(
        self,
        config: AssetContextConfig | None = None,
        *,
        skill_loader: SkillLoader | None = None,
    ):
        self.config = config or AssetContextConfig()
        self.skill_loader = skill_loader if skill_loader is not None else SkillLoader()

    def _image_part(self, uri: str) -> dict[str, Any] | None:
        path = Path(uri)
        if not path.is_file():
            return None
        mime = mimetypes.guess_type(str(path))[0] or "image/png"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
        }

    def _compact_tool_observation(self, r: ToolResult) -> str:
        parts = [f"ok={r.ok} tool={r.tool}"]
        summary = (r.summary or "").strip().replace("\n", " ")
        limit = 1400 if not r.ok else 320
        if len(summary) > limit:
            summary = summary[: limit - 3] + "..."
        if summary:
            parts.append(summary)
        if r.tool == "verify_asset" and isinstance(r.data, dict):
            vid = r.data.get("verification_id")
            overall = r.data.get("overall")
            visual = r.data.get("visual_verdict_summary")
            if vid is not None:
                parts.append(f"verification_id={vid}")
            if overall is not None:
                parts.append(f"overall={overall}")
            if visual:
                parts.append(str(visual))
        if r.tool == "target_mask" and isinstance(r.data, dict):
            parts.append(f"mask_id={r.data.get('mask_id')} quality={r.data.get('quality')}")
        if r.tool in {"image2mesh", "text2mesh"} and isinstance(r.data, dict):
            parts.append(f"candidate_id={r.data.get('candidate_id')}")
        for w in (r.warnings or [])[:2]:
            parts.append(f"warning={w}")
        return ": ".join(parts)

    def _mask_block(
        self,
        mask: TargetMaskRecord | None,
        user_parts: list[dict[str, Any]],
    ) -> None:
        if mask is None:
            return
        user_parts.append(
            {
                "type": "text",
                "text": (
                    f"Active target mask: mask_id={mask.mask_id} quality={mask.quality} "
                    f"area_ratio={mask.area_ratio:.4f} source={mask.source}\n"
                    f"target_description: {mask.target_description}"
                ),
            }
        )
        if self.config.attach_mask_overlay and mask.overlay_path:
            img = self._image_part(mask.overlay_path)
            if img:
                user_parts.append({"type": "text", "text": "Mask overlay (judge segmentation):"})
                user_parts.append(img)
        if self.config.attach_mask_overlay and mask.crop_path:
            img = self._image_part(mask.crop_path)
            if img:
                generated_clean = mask.source in ('generated_image','generated_image_multiview','openrouter_image','openrouter_image_multiview')
                user_parts.append(
                    {
                        "type": "text",
                        "text": (
                            "Generated clean view on solid white background "
                            "(image2mesh input and allowed repair texture source):"
                            if generated_clean
                            else "Segmented crop on black background (image2mesh input):"
                        ),
                    }
                )
                user_parts.append(img)

    def _candidate_summary_block(
        self,
        workspace: Any | None,
        user_parts: list[dict[str, Any]],
    ) -> None:
        if workspace is None:
            return
        try:
            man = workspace.load_manifest()
            objs = getattr(man, "objects", None) or []
            names = [
                str(getattr(o, "name", o) if not isinstance(o, dict) else o.get("name"))
                for o in objs
            ][:48]
            if names:
                user_parts.append(
                    {
                        "type": "text",
                        "text": "Active candidate objects in workspace:\n"
                        + json.dumps(names, ensure_ascii=False),
                    }
                )
        except Exception:  # noqa: BLE001
            pass

    def build_messages(
        self,
        job: AssetJob,
        *,
        recent_results: list[ToolResult] | None = None,
        latest_render_paths: list[str] | None = None,
        renders_stale: bool = False,
        consecutive_executes: int = 0,
        tool_schemas: list[dict[str, Any]] | None = None,
        workspace: Any | None = None,
        last_geometry_action_id: int = 0,
        last_verified_action_id: int = -1,
        masks_dir: Path | None = None,
        sub_creator_fast: bool = False,
    ) -> list[dict[str, Any]]:
        workflow = _workflow_for_job(job)
        skill_ctx = SkillLoadContext(
            audience="asset_generator",
            workflow=workflow,
            verifier_feedback=job.latest_verifier_feedback or "",
            renders_stale=renders_stale,
            consecutive_executes=consecutive_executes,
            has_plan_parts=bool(job.internal_plan and job.internal_plan.parts),
            physics_hint=dict(job.constraints.physics_hint or {}),
            description=job.description or "",
        )
        skills_block = self.skill_loader.format_block(skill_ctx)
        system = ASSET_3D_GEN_SYSTEM if workflow == "3d_gen" else ASSET_PROCEDURAL_SYSTEM
        if sub_creator_fast and workflow == "3d_gen":
            system = ASSET_3D_GEN_FAST_SUFFIX
        elif sub_creator_fast and workflow == "procedural":
            system = system + "\n\n" + ASSET_PROCEDURAL_FAST_SUFFIX
        if skills_block:
            system = system + "\n\n" + skills_block

        stored_dimensions = job.constraints.target_dimensions_m
        size_wdh = ([stored_dimensions[0], stored_dimensions[2], stored_dimensions[1]]
                    if stored_dimensions and len(stored_dimensions) == 3 else None)
        runtime_state = {
            "plan_exists": bool(job.internal_plan and job.internal_plan.parts),
            "successful_geometry_action_id": last_geometry_action_id,
            "verified_geometry_action_id": last_verified_action_id,
            "renders_stale": renders_stale,
            "has_current_render": bool(latest_render_paths) and not renders_stale,
            "recorded_visual_verdict": (job.verifier_reports[-1].verdict
                                         if job.verifier_reports else None),
        }
        loop_hint = (
            f"Workflow: {workflow}; strategy_requested={job.strategy_requested}; "
            f"renders_stale={renders_stale}; "
            f"consecutive_executes_without_verify={consecutive_executes}; "
            f"last_geometry_action_id={last_geometry_action_id}; "
            f"last_verified_action_id={last_verified_action_id}. "
            + (
                "Geometry changed since last verify — call verify_asset before finish_asset."
                if last_geometry_action_id > last_verified_action_id and not sub_creator_fast
                else "Verify freshness OK (or no geometry yet)."
            )
        )
        user_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Asset task: {job.display_name} ({job.asset_id})\n"
                    f"job_id: {job.job_id}\n"
                    f"description: {job.description}\n"
                    f"planned size_wdh (scene occupancy, reference only): "
                    f"{size_wdh}\n"
                    "size_wdh is the scene footprint: width x depth x standing height. "
                    "It is NOT a hard requirement that every mesh bbox equals those three numbers. "
                    "A tabletop-only / thin-board asset should use board thickness, not standing height, "
                    "as local Z. If the reference image conflicts with the planned size, prefer the image. "
                    "Size deviation is reported as a verify/finish warning and does not block finish_asset.\n"
                    f"physics_hint: {json.dumps(job.constraints.physics_hint or {}, ensure_ascii=False)}\n"
                    f"{loop_hint}\n"
                ),
            }
        ]
        user_parts.append({"type": "text", "text":
            "AUTHORITATIVE EXECUTION STATE (actual harness records, not a plan):\n"
            + json.dumps(runtime_state, ensure_ascii=False)
            + "\nChoose one next external action. No operation happens until the harness executes it. "
              "Do not claim geometry or verification exists when these records show none."})
        if not recent_results and workflow != "procedural" and not sub_creator_fast:
            user_parts.append({"type": "text", "text": ASSET_USER_EXAMPLES})

        if workflow == "procedural" and job.internal_plan is not None:
            user_parts.append(
                {
                    "type": "text",
                    "text": "Internal plan:\n"
                    + json.dumps(job.internal_plan.model_dump(), ensure_ascii=False, indent=2),
                }
            )

        if workflow == "3d_gen":
            active_mask = None
            if masks_dir is not None and job.active_mask_id:
                active_mask = get_active_mask(masks_dir, job.active_mask_id)
            elif job.mask_records:
                for rec in reversed(job.mask_records):
                    if rec.mask_id == job.active_mask_id:
                        active_mask = rec
                        break
            self._mask_block(active_mask, user_parts)
            if job.generation_reference_uri and not sub_creator_fast:
                user_parts.append(
                    {
                        "type": "text",
                        "text": (
                            "Stable Blender texture source: "
                            "CA3D_TEXTURE_IMAGE = workspace/references/clean_view.png. "
                            "Load it only with ca3d_load_texture_image(); do not guess "
                            "attachment paths or use the full-scene reference as texture. "
                            f"Selected source: {job.generation_reference_uri}"
                        ),
                    }
                )
            self._candidate_summary_block(workspace, user_parts)

        if job.latest_verifier_feedback:
            user_parts.append(
                {
                    "type": "text",
                    "text": "Latest verifier feedback:\n" + job.latest_verifier_feedback,
                }
            )
        if self.config.attach_reference_image and job.reference_images:
            ref = job.reference_images[0].uri
            user_parts.append(
                {
                    "type": "text",
                    "text": (
                        "Full reference scene image below, for visual comparison only. "
                        "Never use this full image as a material or texture source. "
                        f"(uri={ref})"
                    ),
                }
            )
            img = self._image_part(ref)
            if img:
                user_parts.append(img)

        if workspace is not None:
            try:
                ledger_path = getattr(getattr(workspace, "paths", None), "ledger", None)
                if ledger_path is None:
                    ledger_path = getattr(workspace, "code_ledger", None)
                if ledger_path is not None and not sub_creator_fast:
                    try:
                        ledger = CodeLedger(Path(ledger_path))
                        ctx = extract_recent_code_context(
                            ledger,
                            char_budget=self.config.code_char_budget,
                            scope_label=f"asset:{job.asset_id}",
                        )
                    except Exception:  # noqa: BLE001
                        entries = []
                        p = Path(ledger_path)
                        if p.is_file():
                            for line in p.read_text(encoding="utf-8").splitlines():
                                line = line.strip()
                                if line:
                                    entries.append(json.loads(line))
                        ctx = extract_recent_code_context(
                            entries,
                            char_budget=self.config.code_char_budget,
                            scope_label=f"asset:{job.asset_id}",
                        )
                    md = format_code_context_markdown(ctx)
                    if md:
                        user_parts.append({"type": "text", "text": md})
            except Exception:  # noqa: BLE001
                pass

        if recent_results:
            lines = ["Recent actions and observations:"]
            for r in recent_results[-self.config.recent_tool_results :]:
                lines.append("- " + self._compact_tool_observation(r))
            user_parts.append({"type": "text", "text": "\n".join(lines)})

        if (
            self.config.attach_latest_renders
            and latest_render_paths
            and not renders_stale
        ):
            user_parts.append(
                {"type": "text", "text": "Latest asset multi-view renders:"}
            )
            for p in latest_render_paths[:4]:
                img = self._image_part(p)
                if img:
                    user_parts.append({"type": "text", "text": f"render: {Path(p).name}"})
                    user_parts.append(img)
        elif renders_stale and latest_render_paths:
            user_parts.append(
                {
                    "type": "text",
                    "text": (
                        "Previous renders exist but are STALE after execute. "
                        "Call verify_asset (it will re-render). "
                        f"(stale paths: {[Path(p).name for p in latest_render_paths[:4]]})"
                    ),
                }
            )

        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user_parts},
        ]
