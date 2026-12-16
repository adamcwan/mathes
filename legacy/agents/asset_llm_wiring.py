"""Bind generation, review and orientation clients for an asset workspace."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agents.asset_context_manager import AssetContextConfig, AssetContextManager
from agents.asset_subagent import AssetSubagent, AssetSubagentConfig
from agents.asset_verifier import AssetVerifier, AssetVerifierConfig
from agents.clean_view_verifier import CleanViewVerifier, CleanViewVerifierConfig
from agents.llm_model import LLMDecisionModel, load_api_key
from agents.skill_loader import SkillLoader
from assets.service import AssetTaskService
from providers.openrouter_image import build_image_client


def _image_api_key(
    cfg: dict[str, Any],
    *,
    project_root: Path,
    fallback: str,
) -> str:
    """Resolve an optional image-provider key without reusing it for LLMs."""
    import os
    image_cfg = dict(((cfg.get("generation") or {}).get("image") or {}))
    if image_cfg.get("enabled") is False:
        return ""
    if cfg.get('mathes'):
        from native3d.creator.resources import configured_accounts
        return configured_accounts(cfg,stage='image')[0]['key']
    if image_cfg.get('provider')=='tokenhub_hy_image':
        key=os.environ.get('NATIVE3D_HY_IMAGE_API_KEY') or os.environ.get('HUNYUAN3D_API_KEY')
        if not key and cfg.get('creator_resources',{}).get('enabled'):
            from native3d.creator.resources import configured_accounts
            key=configured_accounts(cfg)[0]['key']
        if not key:raise ValueError('Set NATIVE3D_HY_IMAGE_API_KEY or HUNYUAN3D_API_KEY for TokenHub images')
        return key
    key = os.environ.get("NATIVE3D_IMAGE_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    if not key and image_cfg.get("enabled") is True:
        raise ValueError("Set NATIVE3D_IMAGE_API_KEY for image generation; use a separate image credential")
    return key or ""


def wire_asset_llm_subagent(
    service: AssetTaskService,
    cfg: dict[str, Any],
    *,
    project_root: Path,
    output_dir: Path,
) -> AssetSubagent | None:
    as_cfg = cfg.get("asset_subagent") or {}
    mode = str(as_cfg.get("mode") or service.default_mode or "llm")
    if mode != "llm":
        raise ValueError(f"Unsupported asset mode: {mode}")
    if as_cfg.get('joint_quality_front') and not cfg.get('front_yaw_picker',{}).get('enabled',True):
        raise ValueError('joint_quality_front requires the semantic front picker')

    from native3d.providers.language import key_for
    def llm_key(binding):
        return key_for(binding) if binding.get('transport') else load_api_key()

    gen_cfg = cfg.get("asset_generator") or cfg.get("generator") or cfg.get("llm") or {}
    ver_cfg = cfg.get("asset_verifier") or cfg.get("verifier") or gen_cfg
    base_url = str(
        gen_cfg.get("base_url")
        or (cfg.get("llm") or {}).get("base_url")
        or "https://openrouter.ai/api/v1"
    )
    api_key = llm_key(gen_cfg)
    gen_model = gen_cfg.get("model") or (cfg.get("llm") or {}).get("model")
    if not gen_model:
        raise ValueError("Configure the Creator model before starting an asset job")
    ver_model = str(ver_cfg.get("model") or gen_model)

    gen_log = Path(output_dir) / "asset_generator_llm"
    ver_log = Path(output_dir) / "asset_verifier_llm"
    generator = LLMDecisionModel(
        api_key=api_key,
        base_url=base_url,
        model=gen_model,
        max_retries=int(gen_cfg.get("max_retries", 0)),
        max_completion_tokens=int(gen_cfg.get("max_completion_tokens") or 8192),
        temperature=float(gen_cfg.get("temperature") if gen_cfg.get("temperature") is not None else 0.25),
        log_dir=gen_log,
        reasoning_effort=str(gen_cfg.get("reasoning_effort") or "minimal"),
        timeout_seconds=float(gen_cfg.get("timeout_seconds") or 300),
    )
    verifier_backend = LLMDecisionModel(
        api_key=llm_key(ver_cfg) if ver_cfg.get('transport') else api_key,
        base_url=str(ver_cfg.get("base_url") or base_url),
        model=ver_model,
        max_retries=int(ver_cfg.get("max_retries", 0)),
        max_completion_tokens=int(ver_cfg.get("max_completion_tokens") or 4096),
        temperature=float(ver_cfg.get("temperature") if ver_cfg.get("temperature") is not None else 0.0),
        log_dir=ver_log,
        reasoning_effort=str(ver_cfg.get("reasoning_effort") or "minimal"),
        timeout_seconds=float(ver_cfg.get("timeout_seconds") or 300),
    )
    gates = cfg.get("verifier_gates") or {}
    verifier = AssetVerifier(
        verifier_backend,
        config=AssetVerifierConfig(
            review_mode=str(ver_cfg.get('review_mode','full')),
            delivery_policy=str(gates.get('delivery_policy','legacy')),
            reject_reference_below=float(gates.get('reject_reference_below',2.5)),
            reject_identity_below=float(gates.get('reject_identity_below',3.0)),
            confidence_min=float(gates.get("confidence_min", 0.55)),
            identity_min=float(gates.get("identity_min", 3.5)),
            parts_min=float(gates.get("parts_min", 3.5)),
            proportion_min=float(gates.get("proportion_min", 3.0)),
            average_min=float(gates.get("average_min", 3.2)),
            allow_soft_pass=bool(gates.get("allow_soft_pass", False)),
            soft_pass_average_min=float(gates.get("soft_pass_average_min", 4.0)),
            soft_pass_identity_min=float(gates.get("soft_pass_identity_min", 4.5)),
            soft_pass_parts_min=float(gates.get("soft_pass_parts_min", 4.5)),
        ),
        log_dir=ver_log,
    )
    gate_raw = cfg.get("clean_view_gate") or {}
    clean_view_verifier = None
    if bool(gate_raw.get("enabled", True)):
        gate_log = Path(output_dir) / "clean_view_verifier_llm"
        gate_backend = LLMDecisionModel(
            api_key=llm_key(gate_raw) if gate_raw.get('transport') else api_key,
            base_url=str(gate_raw.get("base_url") or ver_cfg.get("base_url") or base_url),
            model=str(gate_raw.get("model") or ver_model),
            max_retries=int(gate_raw.get("max_retries", 0)),
            max_completion_tokens=int(gate_raw.get("max_completion_tokens") or 2048),
            temperature=float(
                gate_raw.get("temperature")
                if gate_raw.get("temperature") is not None
                else 0.0
            ),
            log_dir=gate_log,
            reasoning_effort=str(gate_raw.get("reasoning_effort") or "minimal"),
            timeout_seconds=float(gate_raw.get("timeout_seconds") or 300),
        )
        clean_view_verifier = CleanViewVerifier(
            gate_backend,
            config=CleanViewVerifierConfig(
                confidence_pass_min=float(
                    gate_raw.get("confidence_pass_min", 0.55)
                ),
                identity_pass_min=float(gate_raw.get("identity_pass_min", 3.5)),
                topology_pass_min=float(gate_raw.get("topology_pass_min", 3.5)),
                parts_pass_min=float(gate_raw.get("parts_pass_min", 3.0)),
                boundary_pass_min=float(gate_raw.get("boundary_pass_min", 3.5)),
                confidence_borderline_min=float(
                    gate_raw.get("confidence_borderline_min", 0.45)
                ),
                identity_borderline_min=float(
                    gate_raw.get("identity_borderline_min", 3.0)
                ),
                topology_borderline_min=float(
                    gate_raw.get("topology_borderline_min", 3.0)
                ),
                parts_borderline_min=float(
                    gate_raw.get("parts_borderline_min", 2.5)
                ),
                boundary_borderline_min=float(
                    gate_raw.get("boundary_borderline_min", 3.0)
                ),
                correction_max_chars=int(
                    gate_raw.get("correction_max_chars") or 600
                ),
            ),
            log_dir=gate_log,
        )
    ori_cfg = cfg.get("orientation_verifier") or {}
    orientation_verifier = None
    # Legacy orientation verifier is off by default; front_yaw_picker replaces it.
    if bool(ori_cfg.get("enabled", False)):
        from agents.asset_orientation_verifier import (
            AssetOrientationVerifier,
            AssetOrientationVerifierConfig,
        )

        orientation_verifier = AssetOrientationVerifier(
            verifier_backend,
            config=AssetOrientationVerifierConfig(
                confidence_min=float(ori_cfg.get("confidence_min", 0.45)),
            ),
            log_dir=Path(output_dir) / "asset_orientation_verifier_llm",
        )
    snap_raw = cfg.get("footprint_axis_snap") or {}
    from assets.footprint_axis_snap import FootprintAxisSnapConfig

    footprint_axis_snap = FootprintAxisSnapConfig(
        enabled=bool(snap_raw.get("enabled", True)),
        min_aspect=float(snap_raw.get("min_aspect", 1.25)),
        min_aabb_obb_area_ratio=float(snap_raw.get("min_aabb_obb_area_ratio", 1.12)),
        min_abs_delta_deg=float(snap_raw.get("min_abs_delta_deg", 8.0)),
        max_abs_delta_deg=float(snap_raw.get("max_abs_delta_deg", 45.0)),
    )
    pick_raw = cfg.get("front_yaw_picker") or {}
    from assets.front_yaw_picker import FrontYawPicker, FrontYawPickerConfig

    front_yaw_picker = None
    if bool(pick_raw.get("enabled", True)):
        front_yaw_picker = FrontYawPicker(
            verifier_backend,
            blender_command=service.blender_command,
            config=FrontYawPickerConfig(
                enabled=True,
                elevation_deg=float(pick_raw.get("elevation_deg", 22.0)),
            ),
        )
    skill_loader = SkillLoader.from_dict(cfg.get("skills") or {}, project_root=project_root)
    ctx_cfg = cfg.get("context") or {}
    providers = getattr(service, "providers", None)
    if providers is None:
        providers = getattr(getattr(service, "worker", None), "providers", None)
    gen_cfg_root = cfg.get("generation") or {}
    image_client = build_image_client(
        gen_cfg_root,
        api_key=_image_api_key(
            cfg,
            project_root=project_root,
            fallback=api_key,
        ),
    )
    if (cfg.get('creator_resources',{}).get('enabled') and image_client is not None
            and (cfg.get('mathes') or getattr(image_client,'provider',None)=='tokenhub_hy_image')):
        from native3d.creator.generation.provider_pool import PooledImageClient
        image_client=PooledImageClient(image_client,cfg)
    resources=cfg.get('creator_resources',{})
    slots=resources.get('inference_slots',1)
    from native3d.creator.queues import enabled as stage_queues_enabled
    unbounded=slots is None and stage_queues_enabled(cfg)
    if not cfg.get('mathes') and not unbounded and (isinstance(slots,bool) or not isinstance(slots,int) or not 1<=slots<=32):
        raise ValueError('Creator inference_slots must be between 1 and 32')
    if not cfg.get('mathes') and not unbounded and slots>1 and not resources.get('inference_parallelism_confirmed',False):
        raise ValueError('Confirm actual gateway concurrency before enabling parallel Creator inference')
    for backend,binding in [(generator,gen_cfg),(verifier_backend,ver_cfg),(getattr(clean_view_verifier,'backend',None),gate_raw)]:
        if backend is None:continue
        if binding.get('transport'):backend.client._mathes_transport=binding
        backend.client._native3d_gateway_slots=slots
        backend.client._native3d_inference_unbounded=unbounded
        if resources.get('gateway_state_root'):
            backend.client._native3d_gateway_state=resources['gateway_state_root']
    sub = AssetSubagent(
        service.store,
        blender_command=service.blender_command,
        empty_scene=service.empty_scene,
        scheduler=service.scheduler,
        validator=service.validator,
        generator_backend=generator,
        verifier=verifier,
        orientation_verifier=orientation_verifier,
        config=AssetSubagentConfig(
            max_rounds=int(as_cfg.get("job_max_rounds") or 14),
            max_rebuild_cycles=int(as_cfg.get("max_rebuild_cycles") or 5),
            auto_render_verify_after_execute=bool(
                as_cfg.get("auto_render_verify_after_execute", False)
            ),
            publish_on_finish=False,
            allow_best_effort_finish=bool(
                as_cfg.get("allow_best_effort_finish", True)
            ),
            promote_best_score_on_exhaust=bool(
                as_cfg.get("promote_best_score_on_exhaust", True)
            ),
            tool_profile=str(as_cfg.get("tool_profile") or "v2"),
            require_visual_pass_on_finish=bool(
                as_cfg.get("require_visual_pass_on_finish", False)
            ),
            require_orientation_pass_on_finish=bool(
                as_cfg.get("require_orientation_pass_on_finish", False)
            ),
            max_orientation_revise_rounds=int(
                as_cfg.get("max_orientation_revise_rounds", 2)
            ),
            max_orientation_apply_count=int(
                as_cfg.get("max_orientation_apply_count", 2)
            ),
            include_orientation_visual_default=bool(
                as_cfg.get("include_orientation_visual_default", False)
            ),
            sub_creator_fast=bool(
                as_cfg.get("sub_creator_fast", as_cfg.get("fast_creator", False))
            ),
            deterministic_fast_path=bool(as_cfg.get('deterministic_fast_path',False)),
            clean_view_strategy=str((gen_cfg_root.get('image') or {}).get('view_strategy','front_lr')),
            mesh_provider=str(gen_cfg_root.get('mesh_provider') or 'hunyuan3d'),
            cache_clean_view_reviews=bool(as_cfg.get('cache_clean_view_reviews',False)),
            joint_quality_front=bool(as_cfg.get('joint_quality_front',False)),
            fused_review_rendering=bool(as_cfg.get('fused_review_rendering',False)),
            fused_finalization=bool(as_cfg.get('fused_finalization',False)),
            fused_normalization=bool(as_cfg.get('fused_normalization',False)),
            fused_pose_inspection=bool(as_cfg.get('fused_pose_inspection',False)),
        ),
        context=AssetContextManager(
            skill_loader=skill_loader,
            config=AssetContextConfig(
                attach_reference_image=bool(ctx_cfg.get("attach_reference_image", True)),
                attach_latest_renders=bool(ctx_cfg.get("attach_latest_render", True)),
                attach_mask_overlay=bool(ctx_cfg.get("attach_mask_overlay", True)),
            ),
        ),
        providers=providers,
        image_gen_client=image_client,
        clean_view_verifier=clean_view_verifier,
        footprint_axis_snap=footprint_axis_snap,
        front_yaw_picker=front_yaw_picker,
    )
    service.attach_llm_runner(sub.run_job)
    service.trusted_canonical_receipts=sub.config.fused_review_rendering
    service.default_mode = "llm"
    return sub
