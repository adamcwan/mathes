"""Evaluate plan-conditioned geometric relations from Blender probe facts."""

from __future__ import annotations

import fnmatch
import math
from typing import Any

from assets.geometry_relations import GeometryRelationSpec, GeometrySelector
from tools.verification.three_d_contracts import Relation3D, RecommendedAdjustment


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(float(x) ** 2 for x in v))
    return [float(x) / n for x in v] if n > 1e-9 else [0.0, 0.0, 1.0]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(float(a[i]) * float(b[i]) for i in range(3))


def _selector_match(obj: dict[str, Any], selector: GeometrySelector) -> bool:
    if selector.component_id:
        observed_component = str(obj.get("component_id") or "")
        observed_asset = str(obj.get("asset_id") or "")
        observed_part = str(obj.get("part_id") or "")
        observed_role = str(obj.get("role") or "")
        if selector.component_id not in {
            observed_component,
            observed_asset,
            observed_part,
            observed_role,
        }:
            return False
    if selector.part_id and str(obj.get("part_id") or "") != selector.part_id:
        return False
    if selector.role and str(obj.get("role") or "").lower() != selector.role.lower():
        return False
    if selector.name_pattern:
        name = str(obj.get("name") or "")
        pat = selector.name_pattern
        if not fnmatch.fnmatch(name.lower(), pat.lower()):
            return False
    return True


def _resolve(report: dict[str, Any], selector: GeometrySelector | None) -> list[dict[str, Any]]:
    if selector is None:
        return []
    effective = selector
    has_component_metadata = any(
        bool((obj or {}).get("component_id")) for obj in (report.get("objects") or [])
    )
    if (
        selector.component_id
        and not has_component_metadata
        and any((selector.part_id, selector.role, selector.name_pattern))
    ):
        # Older/generated component workspaces may not stamp ca3d_component_id.
        # Node scoping already selected the blend, so retain the semantic selector.
        effective = selector.model_copy(update={"component_id": None})
    return [
        obj
        for obj in (report.get("objects") or [])
        if isinstance(obj, dict) and _selector_match(obj, effective)
    ]


def _bbox_gap(a: dict[str, Any], b: dict[str, Any]) -> tuple[float, list[float], float]:
    ba, bb = a.get("bbox_world") or {}, b.get("bbox_world") or {}
    amin, amax = ba.get("min") or [0, 0, 0], ba.get("max") or [0, 0, 0]
    bmin, bmax = bb.get("min") or [0, 0, 0], bb.get("max") or [0, 0, 0]
    axis_gap = [
        max(float(bmin[i]) - float(amax[i]), float(amin[i]) - float(bmax[i]), 0.0)
        for i in range(3)
    ]
    gap = math.sqrt(sum(x * x for x in axis_gap))
    overlap = [
        max(0.0, min(float(amax[i]), float(bmax[i])) - max(float(amin[i]), float(bmin[i])))
        for i in range(3)
    ]
    inter = overlap[0] * overlap[1] * overlap[2]
    return gap, overlap, inter


def _volume(obj: dict[str, Any]) -> float:
    size = (obj.get("bbox_world") or {}).get("size") or [0, 0, 0]
    return max(0.0, float(size[0]) * float(size[1]) * float(size[2]))


def _normal(obj: dict[str, Any]) -> list[float]:
    matrix = obj.get("matrix_world") or []
    try:
        # Blender matrix columns are local axes in world space. Thin object's
        # smallest local dimension is not available, so builders should set
        # ca3d_surface_normal_local; default to local Z.
        local = obj.get("surface_normal_local") or [0.0, 0.0, 1.0]
        return _norm(
            [
                sum(float(matrix[row][col]) * float(local[col]) for col in range(3))
                for row in range(3)
            ]
        )
    except (IndexError, TypeError, ValueError):
        return [0.0, 0.0, 1.0]


def _normal_angle_deg(a: dict[str, Any], b: dict[str, Any]) -> float:
    cosv = max(-1.0, min(1.0, abs(_dot(_normal(a), _normal(b)))))
    return math.degrees(math.acos(cosv))


def _within(value: float, bounds: list[float] | None, default_max: float) -> bool:
    lo, hi = (bounds or [0.0, default_max])[:2]
    return float(lo) - 1e-9 <= value <= float(hi) + 1e-9


def _evaluate_pair(
    spec: GeometryRelationSpec,
    subject: dict[str, Any],
    target: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    gap, overlap, inter = _bbox_gap(subject, target)
    svol, tvol = _volume(subject), _volume(target)
    penetration_ratio = inter / max(min(svol, tvol), 1e-12)
    angle = _normal_angle_deg(subject, target)
    sb = subject.get("bbox_world") or {}
    tb = target.get("bbox_world") or {}
    smin, smax = sb.get("min") or [0, 0, 0], sb.get("max") or [0, 0, 0]
    tmin, tmax = tb.get("min") or [0, 0, 0], tb.get("max") or [0, 0, 0]
    contained = all(
        float(tmin[i]) - 1e-6 <= float(smin[i])
        and float(smax[i]) <= float(tmax[i]) + 1e-6
        for i in range(3)
    )
    target_size = tb.get("size") or [0, 0, 0]
    normal_axis = min(range(3), key=lambda i: float(target_size[i]))
    tangent_axes = [i for i in range(3) if i != normal_axis]
    projected_subject_area = max(
        1e-12,
        (float(smax[tangent_axes[0]]) - float(smin[tangent_axes[0]]))
        * (float(smax[tangent_axes[1]]) - float(smin[tangent_axes[1]])),
    )
    projected_overlap = overlap[tangent_axes[0]] * overlap[tangent_axes[1]]
    projected_containment_ratio = min(1.0, projected_overlap / projected_subject_area)
    metrics = {
        "gap_m": gap,
        "axis_gap_m": axis_gap if (axis_gap := [
            max(float(tmin[i]) - float(smax[i]), float(smin[i]) - float(tmax[i]), 0.0)
            for i in range(3)
        ]) else [],
        "bbox_overlap_xyz_m": overlap,
        "bbox_intersection_volume_m3": inter,
        "penetration_ratio": penetration_ratio,
        "normal_angle_deg": angle,
        "contained": contained,
        "projected_containment_ratio": projected_containment_ratio,
    }
    rel = spec.relation
    if rel in {"contact", "supported_by"}:
        ok = _within(gap, spec.gap_range_m, 0.005)
        if rel == "supported_by":
            ok = ok and float((sb.get("center") or [0, 0, 0])[2]) >= float(
                (tb.get("center") or [0, 0, 0])[2]
            )
    elif rel == "on_surface":
        ok = (
            _within(gap, spec.gap_range_m, 0.005)
            and angle <= spec.normal_angle_max_deg
            and projected_containment_ratio
            >= max(0.9, spec.projected_containment_min)
        )
    elif rel == "clearance":
        ok = _within(gap, spec.clearance_range_m, float("inf"))
    elif rel == "contained_in":
        ok = contained
    elif rel == "interpenetrates":
        ok = inter > 0 and penetration_ratio > 0
    elif rel == "disjoint":
        ok = inter <= spec.penetration_max_m + 1e-12
    elif rel == "aligned":
        ok = angle <= math.degrees(spec.angular_tolerance_rad)
    else:
        ok = False
    return ok, metrics


def evaluate_geometry_relations(
    report: dict[str, Any],
    specs: list[GeometryRelationSpec | dict[str, Any]],
) -> tuple[list[Relation3D], list[RecommendedAdjustment]]:
    results: list[Relation3D] = []
    adjustments: list[RecommendedAdjustment] = []
    for raw in specs:
        spec = (
            raw
            if isinstance(raw, GeometryRelationSpec)
            else GeometryRelationSpec.model_validate(raw)
        )
        subjects = _resolve(report, spec.subject)
        targets = _resolve(report, spec.target)
        if spec.relation == "repetition":
            observed = len(subjects)
            expected = int(spec.expected_count or 0)
            ok = observed == expected
            results.append(
                Relation3D(
                    pair=[spec.subject.role or spec.subject.name_pattern or "subject"],
                    relation=spec.relation,
                    status="pass" if ok else ("warn" if spec.severity != "hard" else "fail"),
                    confidence=0.95,
                    details={
                        "relation_id": spec.relation_id,
                        "observed_count": observed,
                        "expected_count": expected,
                        "source": spec.source,
                    },
                )
            )
            continue
        if not subjects or not targets:
            results.append(
                Relation3D(
                    pair=[
                        spec.subject.role or spec.subject.name_pattern or "subject",
                        (spec.target.role if spec.target else None)
                        or (spec.target.name_pattern if spec.target else None)
                        or "target",
                    ],
                    relation=spec.relation,
                    status="fail" if spec.severity == "hard" else "warn",
                    confidence=0.95,
                    details={
                        "relation_id": spec.relation_id,
                        "selector_resolution": {
                            "subject_count": len(subjects),
                            "target_count": len(targets),
                        },
                        "source": spec.source,
                    },
                    notes="Selector did not resolve required geometry.",
                )
            )
            continue
        # Requirement passes only when every selected subject has a passing target.
        per_subject: list[dict[str, Any]] = []
        all_ok = True
        for subject in subjects:
            candidates = []
            for target in targets:
                if subject is target:
                    continue
                ok, metrics = _evaluate_pair(spec, subject, target)
                candidates.append((ok, metrics, target))
            passing = next((x for x in candidates if x[0]), None)
            best = passing or (min(candidates, key=lambda x: x[1]["gap_m"]) if candidates else None)
            if best is None:
                all_ok = False
                continue
            ok, metrics, target = best
            all_ok = all_ok and ok
            per_subject.append(
                {"subject": subject.get("name"), "target": target.get("name"), **metrics}
            )
            if not ok:
                kind = "rotate_to_align" if spec.relation == "aligned" else "place_on_surface"
                adjustments.append(
                    RecommendedAdjustment(
                        kind=kind,
                        target_id=str(subject.get("part_id") or subject.get("name") or ""),
                        pair=[str(subject.get("name")), str(target.get("name"))],
                        values=metrics,
                        confidence=0.85,
                        rationale=f"{spec.relation} relation {spec.relation_id} failed",
                    )
                )
        results.append(
            Relation3D(
                pair=[
                    str(subjects[0].get("name") or ""),
                    str(targets[0].get("name") or ""),
                ],
                relation=spec.relation,
                status="pass" if all_ok else ("warn" if spec.severity != "hard" else "fail"),
                confidence=0.9,
                details={
                    "relation_id": spec.relation_id,
                    "severity": spec.severity,
                    "source": spec.source,
                    "measurements": per_subject,
                },
                notes=spec.notes,
            )
        )
    return results, adjustments


def project_plan_geometry_relations(plan: Any) -> list[dict[str, Any]]:
    """Return explicit plan relations plus optional parts-driven role defaults.

    Whole-asset only: no assembly.links / component batch recipe projection.
    """
    explicit = [
        x.model_dump() if hasattr(x, "model_dump") else dict(x)
        for x in (getattr(plan, "geometry_relations", None) or [])
    ]
    known = {str(x.get("relation_id")) for x in explicit}
    projected: list[dict[str, Any]] = list(explicit)
    role_texts = [
        f"{getattr(x, 'role', '')} {getattr(x, 'part_id', '')} "
        f"{getattr(x, 'notes', '')}".lower()
        for x in (getattr(plan, "parts", None) or [])
    ]
    joined = " ".join(role_texts)
    if any("screen" in r or "display" in r for r in role_texts) and any(
        token in joined for token in ("ui", "interface", "screen line", "display line")
    ):
        for relation, rid in (
            ("aligned", "role:screen_ui_aligned"),
            ("on_surface", "role:screen_ui_on_surface"),
        ):
            if rid in known:
                continue
            projected.append(
                {
                    "relation_id": rid,
                    "relation": relation,
                    "subject": {"role": "screen_ui"},
                    "target": {"role": "screen_surface"},
                    "severity": "hard",
                    "gap_range_m": [0.0, 0.006],
                    "penetration_ratio_max": 0.15,
                    "normal_angle_max_deg": 7.0,
                    "angular_tolerance_rad": math.radians(7.0),
                    "source": "role_default",
                    "notes": (
                        "Screen UI must be coplanar with and attached to the "
                        "display surface."
                    ),
                }
            )
            known.add(rid)
    return projected
