"""Host adapter: Blender mesh probe → CheckResult + verification_3d facts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from tools.verification.analyze_on_copy import analyze_on_copy
from tools.verification.contracts import CheckResult
from tools.verification.relation_3d import evaluate_geometry_relations
from tools.verification.three_d_contracts import (
    Measurement3D,
    RecommendedAdjustment,
    Relation3D,
    Verification3DFacts,
    aggregate_check_status,
)


def _status_from_bool(ok: bool, *, soft: bool = True) -> str:
    if ok:
        return "pass"
    return "warn" if soft else "fail"


def _measurements_from_probe(
    report: dict[str, Any],
    *,
    scope: Literal["scene", "asset"],
) -> tuple[list[Measurement3D], list[Relation3D], list[RecommendedAdjustment]]:
    measurements: list[Measurement3D] = []
    relations: list[Relation3D] = []
    adjustments: list[RecommendedAdjustment] = []

    for obj in report.get("objects") or []:
        integ = obj.get("integrity") or {}
        aid = str(obj.get("asset_id") or obj.get("name") or "")
        part = obj.get("part_id")
        nan = int(integ.get("nan_coords") or 0)
        measurements.append(
            Measurement3D(
                target_id=aid,
                part_id=part,
                metric="nan_coords",
                observed=nan,
                expected=0,
                delta=nan,
                confidence=0.95,
                status="fail" if nan > 0 else "pass",
                applicability="measured",
                notes="NaN/Inf vertex coordinates",
            )
        )
        if nan > 0:
            adjustments.append(
                RecommendedAdjustment(
                    kind="fix_topology",
                    target_id=aid,
                    values={"issue": "nan_coords", "count": nan},
                    confidence=0.9,
                    rationale="Mesh contains non-finite coordinates",
                )
            )

        faces = int(integ.get("faces") or 0)
        if integ.get("face_budget_exceeded"):
            measurements.append(
                Measurement3D(
                    target_id=aid,
                    part_id=part,
                    metric="face_budget",
                    observed=faces,
                    expected=report.get("face_budget"),
                    confidence=0.8,
                    status="skipped",
                    applicability="not_evaluated",
                    notes="Topology deep-scan skipped due to face budget",
                )
            )
            continue

        nm = int(integ.get("non_manifold_edges") or 0)
        deg = int(integ.get("degenerate_faces") or 0)
        zero = int(integ.get("zero_area_faces") or 0)
        for metric, observed in (
            ("non_manifold_edges", nm),
            ("degenerate_faces", deg),
            ("zero_area_faces", zero),
        ):
            measurements.append(
                Measurement3D(
                    target_id=aid,
                    part_id=part,
                    metric=metric,
                    observed=observed,
                    expected=0,
                    delta=observed,
                    confidence=0.75,
                    status=_status_from_bool(observed == 0, soft=True),
                    applicability="measured",
                )
            )
            if observed > 0:
                adjustments.append(
                    RecommendedAdjustment(
                        kind="fix_topology",
                        target_id=aid,
                        values={"issue": metric, "count": observed},
                        confidence=0.7,
                        rationale=f"{metric}={observed}",
                    )
                )

        uv_app = (integ.get("applicability") or {}).get("uv", "not_applicable")
        if uv_app == "measured":
            has_uv = bool(integ.get("has_uv"))
            tex = int(integ.get("image_texture_slots") or 0)
            zero_uv = int(integ.get("zero_uv_area_faces") or 0)
            ok_uv = (not tex) or (has_uv and zero_uv == 0)
            measurements.append(
                Measurement3D(
                    target_id=aid,
                    part_id=part,
                    metric="uv_coverage",
                    observed={
                        "has_uv": has_uv,
                        "image_textures": tex,
                        "zero_uv_area_faces": zero_uv,
                    },
                    expected={"has_uv": True if tex else None, "zero_uv_area_faces": 0},
                    confidence=0.7,
                    status=_status_from_bool(ok_uv, soft=True),
                    applicability="measured",
                )
            )
            if not ok_uv:
                adjustments.append(
                    RecommendedAdjustment(
                        kind="repair_uv",
                        target_id=aid,
                        values={"has_uv": has_uv, "zero_uv_area_faces": zero_uv},
                        confidence=0.65,
                        rationale="Textured mesh missing UV or has zero-area UV faces",
                    )
                )
            empty_slots = int(integ.get("empty_material_slots") or 0)
            if empty_slots > 0:
                measurements.append(
                    Measurement3D(
                        target_id=aid,
                        part_id=part,
                        metric="empty_material_slots",
                        observed=empty_slots,
                        expected=0,
                        confidence=0.6,
                        status="warn",
                        applicability="measured",
                    )
                )
                adjustments.append(
                    RecommendedAdjustment(
                        kind="repair_material",
                        target_id=aid,
                        values={"empty_material_slots": empty_slots},
                        confidence=0.6,
                        rationale="Empty material slots present",
                    )
                )
        else:
            measurements.append(
                Measurement3D(
                    target_id=aid,
                    part_id=part,
                    metric="uv_coverage",
                    observed=None,
                    status="skipped",
                    applicability="not_applicable",
                    notes="No image textures; UV/PBR check skipped",
                )
            )

    can = report.get("canonical")
    if scope == "asset" and isinstance(can, dict):
        target_id = ""
        assets = report.get("assets") or []
        if assets:
            target_id = str(assets[0].get("asset_id") or "")
        for ax in can.get("axis_ratios") or []:
            ratio = ax.get("ratio")
            if ratio is None:
                continue
            ok = 0.85 <= float(ratio) <= 1.15
            measurements.append(
                Measurement3D(
                    target_id=target_id,
                    metric=f"size_ratio_{ax.get('axis')}",
                    observed=ax.get("observed"),
                    expected=ax.get("target"),
                    delta={"ratio": ratio},
                    tolerance={"ratio_min": 0.85, "ratio_max": 1.15},
                    confidence=0.7,
                    status=_status_from_bool(ok, soft=True),
                    applicability="measured",
                )
            )
            if not ok:
                adjustments.append(
                    RecommendedAdjustment(
                        kind="scale_wdh_ratio",
                        target_id=target_id,
                        values={"axis": ax.get("axis"), "ratio": ratio},
                        confidence=0.65,
                        rationale=f"Size ratio off for {ax.get('axis')}: {ratio}",
                    )
                )
        zmin = can.get("z_min")
        if zmin is not None:
            ok = abs(float(zmin)) <= 0.02
            measurements.append(
                Measurement3D(
                    target_id=target_id,
                    metric="z_min_to_ground",
                    observed=zmin,
                    expected=0.0,
                    delta=zmin,
                    tolerance=0.02,
                    confidence=0.75,
                    status=_status_from_bool(ok, soft=True),
                    applicability="measured",
                )
            )
            if not ok:
                adjustments.append(
                    RecommendedAdjustment(
                        kind="ground_root",
                        target_id=target_id,
                        values={"dz": -float(zmin)},
                        confidence=0.7,
                        rationale="Root not near z=0; suggest ground_root",
                    )
                )

    if scope == "scene":
        for p in report.get("pairs") or []:
            hits = int(p.get("triangle_pair_hits") or 0)
            status = "fail" if hits > 8 else ("warn" if hits > 0 else "pass")
            relations.append(
                Relation3D(
                    pair=[str(p.get("a")), str(p.get("b"))],
                    relation=str(p.get("relation") or "near_contact"),
                    status=status,
                    confidence=float(p.get("confidence") or 0.5),
                    details={
                        "triangle_pair_hits": hits,
                        "bbox_intersection_volume": p.get("bbox_intersection_volume"),
                        "min_distance_proxy_m": p.get("min_distance_proxy_m"),
                    },
                )
            )
            if hits > 0:
                adjustments.append(
                    RecommendedAdjustment(
                        kind="separate_pair",
                        pair=[str(p.get("a")), str(p.get("b"))],
                        values={"triangle_pair_hits": hits},
                        confidence=float(p.get("confidence") or 0.5),
                        rationale="BVH triangle overlap suggests penetration",
                    )
                )
        for s in report.get("supports") or []:
            gap = float(s.get("gap_m") or 0.0)
            rel = str(s.get("relation") or "")
            status = "pass" if rel == "supported_by" else "warn"
            measurements.append(
                Measurement3D(
                    target_id=str(s.get("asset_id") or ""),
                    metric="support_gap_z0",
                    observed=gap,
                    expected=0.0,
                    delta=gap,
                    tolerance=0.005,
                    confidence=float(s.get("confidence") or 0.5),
                    status=status,
                    applicability="estimated",
                    notes="Heuristic vs z=0 plane (anchor may differ)",
                )
            )
            if status != "pass":
                adjustments.append(
                    RecommendedAdjustment(
                        kind="ground_to_support",
                        target_id=str(s.get("asset_id") or ""),
                        values={"dz": -gap, "support": s.get("support")},
                        confidence=0.55,
                        rationale=f"Support relation={rel}",
                    )
                )
        for st in report.get("stability") or []:
            inside = bool(st.get("com_projection_inside_footprint"))
            measurements.append(
                Measurement3D(
                    target_id=str(st.get("asset_id") or ""),
                    metric="static_stability_proxy",
                    observed={
                        "com_inside_footprint": inside,
                        "com_source": st.get("com_source"),
                    },
                    expected={"com_inside_footprint": True},
                    confidence=float(st.get("confidence") or 0.4),
                    status=_status_from_bool(inside, soft=True),
                    applicability="estimated",
                    notes="COM approximated by bbox center; not rigid-body sim",
                )
            )

    return measurements, relations, adjustments


def run_geometry_3d_check(
    *,
    blender_command: Path,
    blend_path: Path,
    work_dir: Path,
    scope: Literal["scene", "asset"],
    asset_ids: list[str] | None = None,
    target_size_wdh: list[float] | None = None,
    request_id: str = "",
    relation_specs: list[dict[str, Any]] | None = None,
) -> tuple[CheckResult, dict[str, Any]]:
    """Run opt-in geometry_3d check. Returns CheckResult and facts delta."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    working = work_dir / f"geometry_3d_{scope}.blend"
    report_path = work_dir / f"geometry_3d_{scope}_report.json"

    try:
        report = analyze_on_copy(
            Path(blender_command),
            Path(blend_path),
            working,
            report_path,
            scope=scope,
            asset_ids=asset_ids,
            target_size_wdh=target_size_wdh,
            include_bvh_pairs=(scope == "scene"),
            include_uv=True,
        )
    except Exception as e:
        code = getattr(getattr(e, "error", None), "code", None) or getattr(e, "code", None) or "E_GEOMETRY_3D"
        msg = getattr(getattr(e, "error", None), "message", None) or getattr(e, "message", None) or str(e)
        check = CheckResult(
            name="geometry_3d",
            status="fail",
            summary=f"geometry_3d failed: {msg}",
            details={"error_code": str(code), "error": msg},
            blocking=True,
        )
        facts = Verification3DFacts(
            scope=scope,
            extras={"error": msg, "error_code": str(code)},
        ).merge_into({})
        return check, facts

    measurements, relations, adjustments = _measurements_from_probe(report, scope=scope)
    plan_relations, plan_adjustments = evaluate_geometry_relations(
        report, relation_specs or []
    )
    relations.extend(plan_relations)
    adjustments.extend(plan_adjustments)
    agg = aggregate_check_status(measurements, relations)
    has_nan_fail = any(
        m.metric == "nan_coords" and m.status == "fail" for m in measurements
    )
    hard_relation_fail = any(
        r.status == "fail"
        and str((r.details or {}).get("severity") or "hard") == "hard"
        for r in plan_relations
    )
    if has_nan_fail or hard_relation_fail:
        status = "fail"
    elif agg in {"fail", "warn"}:
        status = "warn"
    elif agg == "pass":
        status = "pass"
    else:
        status = "skipped"

    v3d = Verification3DFacts(
        scope=scope,
        measurements=measurements,
        relations=relations,
        recommended_adjustments=adjustments,
        artifacts={"mesh_report": str(report_path)},
        probe_report_path=str(report_path),
        extras={
            "object_count": report.get("object_count"),
            "mesh_object_count": report.get("mesh_object_count"),
            "total_faces": report.get("total_faces"),
            "request_id": request_id,
        },
    )
    summary_bits = [
        f"objects={report.get('mesh_object_count')}",
        f"faces={report.get('total_faces')}",
        f"meas={len(measurements)}",
        f"rel={len(relations)}",
    ]
    check = CheckResult(
        name="geometry_3d",
        status=status,  # type: ignore[arg-type]
        summary=f"geometry_3d {status}: " + ", ".join(summary_bits),
        details={
            "aggregate": agg,
            "report_path": str(report_path),
            "measurement_count": len(measurements),
            "relation_count": len(relations),
            "adjustment_count": len(adjustments),
            "plan_relation_count": len(plan_relations),
            "plan_relation_failures": [
                {
                    "relation_id": (r.details or {}).get("relation_id"),
                    "relation": r.relation,
                    "pair": r.pair,
                    "details": r.details,
                }
                for r in plan_relations
                if r.status == "fail"
            ],
        },
        blocking=bool(has_nan_fail or hard_relation_fail),
    )
    sidecar = work_dir / f"verification_3d_{scope}_geometry.json"
    full_dump = v3d.model_dump()
    sidecar.write_text(
        json.dumps(full_dump, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    from tools.verification.three_d_contracts import compact_verification_3d

    compact = compact_verification_3d(full_dump, full_report_path=str(sidecar))
    return check, {"verification_3d": compact}
