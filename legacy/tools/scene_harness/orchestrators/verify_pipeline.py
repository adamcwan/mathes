"""Asset checks shared by the Creator and asset review tools."""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from tools.scene.observation_planner import bbox_center_from_entry, orbit_pose
from tools.scene.asset_studio_render import render_asset_studio
from tools.scene.axis_overlay import annotate_orientation_image
from tools.verification.contracts import (
    CheckResult,
    ObservationSpec,
    VerificationBundle,
    ViewSpec,
    compute_asset_overall,
)

DEFAULT_ASSET_CHECKS = [
    "artifact_integrity",
    "observability",
    "geometry_facts",
    "geometry_3d",
    "reference_3d",
    "external_visual",
]

MANDATORY_ASSET_CHECKS_WHEN_VERIFIER = (
    "artifact_integrity",
    "observability",
    "external_visual",
)

MANDATORY_ORIENTATION_CHECKS_WHEN_VERIFIER = ("orientation_visual",)

CHECK_ALIASES = {
    "visual": "external_visual",
    "structure": "artifact_integrity",
    "render_sanity": "observability",
    "bbox": "geometry_facts",
    "parts": "geometry_facts",
    "materials": "geometry_facts",
    "grounding": "grounding",
    "collision": "collision",
    "plan_relations": "scene_relations",
    "scene_relations": "scene_relations",
    "orientation": "orientation",
    "orientation_visual": "orientation_visual",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_checks(checks: list[str] | None, *, defaults: list[str]) -> list[str]:
    raw = list(checks or defaults)
    out: list[str] = []
    for c in raw:
        name = CHECK_ALIASES.get(str(c), str(c))
        if name not in out:
            out.append(name)
    return out


def resolve_asset_verify_checks(
    requested: list[str] | None,
    *,
    defaults: list[str] | None = None,
    include_external_visual: bool = True,
    verifier_available: bool = False,
    include_orientation_visual: bool = False,
    orientation_verifier_available: bool = False,
) -> list[str]:
    """Merge model-requested checks with asset defaults and mandatory visual gate."""
    base_defaults = list(defaults or DEFAULT_ASSET_CHECKS)
    checks = _normalize_checks(requested, defaults=base_defaults)
    if include_external_visual and verifier_available:
        for name in MANDATORY_ASSET_CHECKS_WHEN_VERIFIER:
            if name not in checks:
                checks.append(name)
    if include_orientation_visual and orientation_verifier_available:
        for name in MANDATORY_ORIENTATION_CHECKS_WHEN_VERIFIER:
            if name not in checks:
                checks.append(name)
    return checks


def _xyz3(value: Any) -> list[float] | None:
    """Parse [x,y,z] numbers; ignore strings like canonical origin='support_center'."""
    if isinstance(value, str) or not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    try:
        return [float(value[0]), float(value[1]), float(value[2])]
    except (TypeError, ValueError):
        return None


def _bbox_center_from_facts(facts: dict[str, Any]) -> list[float]:
    """Orbit target: measured bbox first; numeric pose.center only.

    canonical_pose.origin is the token 'support_center', never XYZ.
    """
    bbox = facts.get("bbox")
    if isinstance(bbox, dict) and (
        bbox.get("center") or (bbox.get("min") and bbox.get("max"))
    ):
        return bbox_center_from_entry(bbox)
    pose = facts.get("canonical_pose")
    if isinstance(pose, dict):
        center = _xyz3(pose.get("center"))
        if center is not None:
            return center
    return [0.0, 0.0, 0.0]


def _orbit_radius_from_facts(facts: dict[str, Any], distance_scale: float | None) -> float:
    bbox_size = _xyz3(facts.get("bbox_size")) or _xyz3(facts.get("size_wdh"))
    if bbox_size is not None:
        extent = max(bbox_size[0], bbox_size[1], bbox_size[2], 0.2)
        return extent * 2.2 * float(distance_scale or 1.0)
    return 2.5 * float(distance_scale or 1.0)


def run_asset_verify_pipeline(
    *,
    blender_command: Any,
    workspace_blend: Path,
    out_dir: Path,
    working_copy: Path,
    checks: list[str] | None = None,
    views: list[dict[str, Any] | ViewSpec] | None = None,
    asset_id: str,
    facts: dict[str, Any] | None = None,
    external_visual_fn: Callable[..., Any] | None = None,
    orientation_visual_fn: Callable[..., Any] | None = None,
    reference_image_uri: str | None = None,
    resolution: list[int] | None = None,
    last_geometry_action_id: int | None = None,
    geometry_relations: list[dict[str, Any]] | None = None,
    target_size_wdh: list[float] | None = None,
    render_guard=None,
    after_visual_fn=None,
    studio_renderer=None,
) -> VerificationBundle:
    """Inspect a candidate without writing to the host scene."""
    from tools.verification.geometry_3d import run_geometry_3d_check

    from contextlib import nullcontext

    def guarded_render(*args, **kwargs):
        with (render_guard or nullcontext)():
            return (studio_renderer or render_asset_studio)(*args, **kwargs)

    check_names = _normalize_checks(checks, defaults=DEFAULT_ASSET_CHECKS)
    check_names = [c for c in check_names if c != "orientation"]
    want_external = "external_visual" in check_names
    want_orientation = "orientation_visual" in check_names
    want_observability = "observability" in check_names or want_external
    want_geometry = "geometry_facts" in check_names
    want_geometry_3d = "geometry_3d" in check_names

    view_models: list[ViewSpec] = []
    for v in views or [
        {"type": "orbit", "azimuth_deg": 0, "elevation_deg": 20},
        {"type": "orbit", "azimuth_deg": 90, "elevation_deg": 20},
        {"type": "orbit", "azimuth_deg": 180, "elevation_deg": 15},
        {"type": "orbit", "azimuth_deg": 45, "elevation_deg": 30},
    ]:
        view_models.append(v if isinstance(v, ViewSpec) else ViewSpec.model_validate(v))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fact_dump = dict(facts or {})
    check_results: list[CheckResult] = []
    external_payload = None
    orientation_payload = None
    technical_status = "ok"
    verified_action_id = last_geometry_action_id

    blend_ok = Path(workspace_blend).is_file()
    mesh_ok = bool(fact_dump.get("has_meshes", True)) and blend_ok
    if "artifact_integrity" in check_names:
        check_results.append(
            CheckResult(
                name="artifact_integrity",
                status="pass" if mesh_ok else "fail",
                summary=(
                    "artifact readable with meshes"
                    if mesh_ok
                    else "missing blend and/or meshes"
                ),
                details={
                    "has_meshes": bool(fact_dump.get("has_meshes", True)),
                    "blend_exists": blend_ok,
                    "blend_path": str(workspace_blend),
                },
                blocking=not mesh_ok,
            )
        )
    integrity_failed = any(
        c.name == "artifact_integrity" and c.status == "fail" and c.blocking
        for c in check_results
    )

    all_paths: list[str] = []
    identity_render_paths: list[str] = []
    camera_metadata: list[dict[str, Any]] = []
    observations: list[ObservationSpec] = []
    observability_payload: dict[str, Any] = {}

    if integrity_failed:
        if want_observability:
            check_results.append(
                CheckResult(
                    name="observability",
                    status="not_evaluated",
                    summary="skipped: artifact integrity failed",
                )
            )
        if want_geometry:
            check_results.append(
                CheckResult(
                    name="geometry_facts",
                    status="not_evaluated",
                    summary="skipped: artifact integrity failed",
                )
            )
        if want_external:
            check_results.append(
                CheckResult(
                    name="external_visual",
                    status="not_evaluated",
                    summary="skipped: artifact integrity failed",
                )
            )
        verified_action_id = None
    else:
        try:
            bbox_center = _bbox_center_from_facts(fact_dump)
            radius = _orbit_radius_from_facts(fact_dump, None)

            if want_orientation:
                orient_dir = out_dir / "orientation"
                orient_dir.mkdir(parents=True, exist_ok=True)
                orient_plan = [
                    ("canonical_front", math.radians(90.0), math.radians(22.0)),
                    ("canonical_top", math.radians(90.0), math.radians(86.0)),
                    ("canonical_back", math.radians(270.0), math.radians(22.0)),
                ]
                orient_paths: dict[str, str] = {}
                orient_cams: list[dict[str, Any]] = []
                for label, th, ph in orient_plan:
                    cam = orbit_pose(bbox_center, radius, th, ph)
                    orient_cams.append(cam)
                orient_images = guarded_render(
                    blender_command,
                    Path(workspace_blend),
                    Path(working_copy),
                    orient_dir,
                    resolution=resolution or [512, 512],
                    views=orient_cams,
                    include_world_axes=True,
                )
                orient_labels = {
                    "canonical_front": "camera on +Y (front)",
                    "canonical_top": "top: +X red / +Y green",
                    "canonical_back": "camera on -Y (back)",
                }
                for idx, (label, _, _) in enumerate(orient_plan):
                    paths = [
                        img.path
                        for img in orient_images
                        if getattr(img, "path", None) and f"v{idx:02d}" in img.path
                    ]
                    if not paths and idx < len(orient_images):
                        paths = [orient_images[idx].path]
                    if paths:
                        annotate_orientation_image(paths[0], orient_labels.get(label, label))
                        orient_paths[label] = paths[0]
                        all_paths.append(paths[0])
                        camera_metadata.append(
                            {
                                "index": f"orient_{label}",
                                "purpose": label,
                                "camera": orient_cams[idx],
                                "paths": paths,
                            }
                        )
                if want_orientation and orientation_visual_fn is not None:
                    front_p = orient_paths.get("canonical_front")
                    top_p = orient_paths.get("canonical_top")
                    back_p = orient_paths.get("canonical_back")
                    if front_p and top_p and back_p:
                        try:
                            report = orientation_visual_fn(
                                front_render_path=front_p,
                                top_render_path=top_p,
                                back_render_path=back_p,
                            )
                            dump = (
                                report.model_dump()
                                if hasattr(report, "model_dump")
                                else dict(report or {})
                            )
                            orientation_payload = dump
                            verdict = str(dump.get("verdict") or "revise")
                            ori_status = (
                                "pass"
                                if verdict == "pass"
                                else ("warn" if verdict == "revise" else "fail")
                            )
                            check_results.append(
                                CheckResult(
                                    name="orientation_visual",
                                    status=ori_status,  # type: ignore[arg-type]
                                    summary=(
                                        f"orientation_verdict={verdict}; "
                                        f"suggested_yaw={dump.get('suggested_delta_yaw_deg')}"
                                    ),
                                    details=dump,
                                    blocking=True,
                                )
                            )
                        except Exception as e:  # noqa: BLE001
                            check_results.append(
                                CheckResult(
                                    name="orientation_visual",
                                    status="fail",
                                    summary=str(e),
                                    blocking=True,
                                )
                            )
                    else:
                        check_results.append(
                            CheckResult(
                                name="orientation_visual",
                                status="fail",
                                summary="missing canonical front/top/back renders",
                                blocking=True,
                            )
                        )
                elif want_orientation:
                    check_results.append(
                        CheckResult(
                            name="orientation_visual",
                            status="skipped",
                            summary="orientation verifier not provided",
                        )
                    )

            cam_plan: list[tuple[ViewSpec, dict[str, Any]]] = []
            for vs in view_models[:4]:
                th = math.radians(
                    float(vs.azimuth_deg if vs.azimuth_deg is not None else 45.0)
                )
                ph = math.radians(
                    float(vs.elevation_deg if vs.elevation_deg is not None else 25.0)
                )
                radius = _orbit_radius_from_facts(fact_dump, vs.distance_scale)
                cam_plan.append((vs, orbit_pose(bbox_center, radius, th, ph)))

            studio_views = [cam for _, cam in cam_plan]
            images = guarded_render(
                blender_command,
                Path(workspace_blend),
                Path(working_copy),
                out_dir,
                resolution=resolution or [512, 512],
                views=studio_views,
            )
            for idx, (vs, cam) in enumerate(cam_plan):
                sub = out_dir / f"v{idx:02d}"
                paths = [
                    img.path
                    for img in images
                    if getattr(img, "path", None) and f"v{idx:02d}" in img.path
                ]
                if not paths and idx < len(images):
                    paths = [images[idx].path]
                if paths:
                    identity_render_paths.extend(paths)
                all_paths.extend(paths)
                camera_metadata.append(
                    {
                        "index": idx,
                        "purpose": vs.purpose or vs.type,
                        "view": vs.model_dump(),
                        "camera": cam,
                        "paths": paths,
                    }
                )
                observations.append(
                    ObservationSpec(
                        view_id=f"v{idx:02d}",
                        mode=vs.type,
                        purpose=vs.purpose or vs.type,
                        camera=cam,
                        expected_visible=[asset_id],
                    )
                )
        except Exception as e:  # noqa: BLE001
            technical_status = "error"
            observability_payload = {
                "observable": False,
                "findings": [f"render_failed:{type(e).__name__}:{e}"],
            }
            verified_action_id = None

        observable = bool(all_paths) and technical_status != "error"
        if not observability_payload:
            observability_payload = {
                "observable": observable,
                "image_count": len(all_paths),
                "findings": [] if observable else ["no_render_images"],
            }
        if want_observability:
            check_results.append(
                CheckResult(
                    name="observability",
                    status="pass" if observable else "fail",
                    summary=(
                        "renders observable"
                        if observable
                        else "renders not observable; fidelity not evaluated"
                    ),
                    details=observability_payload,
                    blocking=not observable,
                )
            )

        if want_geometry:
            mesh_count = int(fact_dump.get("mesh_count") or 0)
            has_meshes = bool(fact_dump.get("has_meshes", mesh_ok))
            conflict = bool(fact_dump.get("facts_conflict")) or (
                has_meshes and mesh_count <= 0 and "mesh_count" in fact_dump
            )
            geom = {
                "object_names": list(fact_dump.get("object_names") or []),
                "part_ids_observed": list(fact_dump.get("part_ids_observed") or []),
                "part_ids_planned": list(fact_dump.get("parts") or []),
                "mesh_count": mesh_count or (1 if has_meshes else 0),
                "has_meshes": has_meshes,
                "material_count": fact_dump.get("material_count"),
                "materials": fact_dump.get("materials"),
                "bbox_size": fact_dump.get("bbox_size") or fact_dump.get("size_wdh"),
                "canonical_pose": fact_dump.get("canonical_pose"),
                "facts_conflict": conflict,
            }
            fact_dump["geometry_facts"] = geom
            check_results.append(
                CheckResult(
                    name="geometry_facts",
                    status="warn" if conflict else "pass",
                    summary=(
                        f"meshes={geom.get('mesh_count')}; "
                        f"parts_planned={len(geom['part_ids_planned'])}; "
                        f"bbox={geom.get('bbox_size')}"
                    ),
                    details=geom,
                    blocking=False,
                )
            )

        if not observable:
            verified_action_id = None
            if want_external:
                check_results.append(
                    CheckResult(
                        name="external_visual",
                        status="not_evaluated",
                        summary="skipped: observability failed",
                    )
                )
        elif want_external and external_visual_fn is not None:
            try:
                report = external_visual_fn(
                    reference_image_uri=reference_image_uri,
                    render_paths=identity_render_paths or all_paths,
                )
                if after_visual_fn is not None:
                    # Joint review may apply one recorded canonical rigid yaw.
                    # The 3D checker below must inspect the updated mesh/facts,
                    # never the pre-correction bbox used to render observations.
                    fact_dump.update(after_visual_fn())
                    for observed_check in check_results:
                        if observed_check.name!='geometry_facts':continue
                        details=dict(observed_check.details or {})
                        for key in ['mesh_count','has_meshes','material_count','object_names','bbox_size','canonical_pose']:
                            if key in fact_dump:details[key]=fact_dump[key]
                        conflict=bool(fact_dump.get('facts_conflict')) or (
                            bool(fact_dump.get('has_meshes',mesh_ok)) and int(fact_dump.get('mesh_count') or 0)<=0
                            and 'mesh_count' in fact_dump)
                        details['facts_conflict']=conflict
                        observed_check.details=details
                        observed_check.status='warn' if conflict else 'pass'
                        observed_check.summary=f"meshes={details.get('mesh_count')}; bbox={details.get('bbox_size')}; refreshed after canonical yaw"
                        fact_dump['geometry_facts']=details
                dump = (
                    report.model_dump()
                    if hasattr(report, "model_dump")
                    else dict(report or {})
                )
                external_payload = dump
                if dump.get('assessment_status')=='incomplete':
                    technical_status='error';verified_action_id=None
                    raise RuntimeError('E_CREATOR_ASSESSMENT_INCOMPLETE: '+str(dump.get('edit_suggestions') or 'quality evidence incomplete'))
                verdict = str(dump.get("verdict") or "revise")
                ext_status = (
                    "pass"
                    if verdict == "pass"
                    else ("warn" if verdict == "revise" else "fail")
                )
                check_results.append(
                    CheckResult(
                        name="external_visual",
                        status=ext_status,  # type: ignore[arg-type]
                        summary=f"supervisor_verdict={verdict} (text evidence only)",
                        details=dump,
                        blocking=False,
                    )
                )
            except Exception as e:  # noqa: BLE001
                if after_visual_fn is not None:
                    technical_status='error';verified_action_id=None
                check_results.append(
                    CheckResult(
                        name="external_visual",
                        status="warn",
                        summary=str(e),
                        blocking=False,
                    )
                )
        elif want_external:
            check_results.append(
                CheckResult(
                    name="external_visual",
                    status="skipped",
                    summary="external verifier not provided",
                )
            )

    if want_geometry_3d and not integrity_failed:
        size_wdh = _xyz3(target_size_wdh) or _xyz3(fact_dump.get("size_wdh")) or _xyz3(
            fact_dump.get("bbox_size")
        )
        try:
            g_check, g_facts = run_geometry_3d_check(
                blender_command=Path(blender_command)
                if not isinstance(blender_command, Path)
                else blender_command,
                blend_path=Path(workspace_blend),
                work_dir=out_dir / "three_d" / "geometry",
                scope="asset",
                asset_ids=[asset_id],
                target_size_wdh=size_wdh,
                relation_specs=geometry_relations,
            )
            check_results.append(g_check)
            for k, v in g_facts.items():
                if k == "verification_3d" and isinstance(v, dict):
                    from tools.verification.three_d_contracts import Verification3DFacts

                    fact_dump = Verification3DFacts.model_validate(v).merge_into(
                        fact_dump
                    )
                else:
                    fact_dump[k] = v
        except Exception as e:  # noqa: BLE001
            check_results.append(
                CheckResult(
                    name="geometry_3d",
                    status="warn",
                    summary=f"geometry_3d error: {e}",
                    details={"error": str(e)},
                    blocking=False,
                )
            )
    elif want_geometry_3d and integrity_failed:
        check_results.append(
            CheckResult(
                name="geometry_3d",
                status="not_evaluated",
                summary="skipped: artifact integrity failed",
            )
        )

    if "reference_3d" in check_names and not integrity_failed:
        try:
            from tools.verification.reference_3d import run_reference_3d_check

            size_wdh = _xyz3(target_size_wdh) or _xyz3(fact_dump.get("size_wdh")) or _xyz3(
                fact_dump.get("bbox_size")
            )
            r_check, r_facts = run_reference_3d_check(
                scope="asset",
                work_dir=out_dir / "reference_3d",
                asset_id=asset_id,
                target_ids=[asset_id],
                run_dir=None,
                reference_image_uri=reference_image_uri,
                studio_image_paths=image_paths,
                target_size_wdh=size_wdh,
                allow_fetch=False,
            )
            check_results.append(r_check)
            for k, v in (r_facts or {}).items():
                if k == "verification_3d" and isinstance(v, dict):
                    from tools.verification.three_d_contracts import Verification3DFacts

                    fact_dump = Verification3DFacts.model_validate(v).merge_into(
                        fact_dump
                    )
                else:
                    fact_dump[k] = v
        except Exception as e:  # noqa: BLE001
            check_results.append(
                CheckResult(
                    name="reference_3d",
                    status="warn",
                    summary=f"reference_3d error: {e}",
                    details={"error": str(e)},
                    blocking=False,
                )
            )

    fact_dump["observability"] = observability_payload
    verification_id = f"avfy_{uuid.uuid4().hex[:10]}"
    overall = compute_asset_overall(
        check_results,
        external_visual=external_payload,
        external_orientation=orientation_payload,
    )
    mechanical = [
        f"{c.name}:{c.status}"
        for c in check_results
        if c.name not in {"external_visual", "orientation_visual"}
        and c.status in {"fail", "warn"}
    ]
    visual_bits: list[str] = []
    if orientation_payload:
        verdict = orientation_payload.get("verdict")
        yaw = orientation_payload.get("suggested_delta_yaw_deg")
        visual_bits.append(f"orientation_verdict={verdict}")
        if yaw is not None:
            try:
                visual_bits.append(f"suggested_yaw={float(yaw):.1f}")
            except (TypeError, ValueError):
                pass
    if external_payload:
        visual_bits.append(
            f"visual_verdict={external_payload.get('verdict') or 'unknown'}"
        )
        avg = external_payload.get("average_score")
        if avg is not None:
            try:
                visual_bits.append(f"avg={float(avg):.2f}")
            except (TypeError, ValueError):
                pass
    summary_parts = list(visual_bits)
    summary_parts.append(f"overall={overall}")
    if mechanical:
        summary_parts.append("mechanical=" + ",".join(mechanical))
    summary_parts.append(f"views={len(camera_metadata)}")
    summary_parts.append(
        f"checks={[c.name + ':' + c.status for c in check_results]}"
    )
    return VerificationBundle(
        verification_id=verification_id,
        scope="asset",
        focus=[asset_id],
        views=view_models,
        observations=observations,
        image_paths=all_paths,
        facts=fact_dump,
        checks=check_results,
        overall=overall,
        technical_status=technical_status,  # type: ignore[arg-type]
        summary="; ".join(summary_parts),
        camera_meta=camera_metadata,
        evidence_ids=[verification_id],
        verified_action_id=verified_action_id,
        created_at=_utc_now(),
        external_visual=external_payload,
        external_orientation=orientation_payload,
    )
