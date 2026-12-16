"""reference_3d: reference-conditioned 2.5D consistency (opt-in)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

from tools.verification.alignment import (
    Point2,
    fit_se2_sim2,
    infer_metric_policy,
    transform_xy,
)
from tools.verification.evidence_resolver import resolve_or_fetch_evidence
from tools.verification.contracts import CheckResult
from tools.verification.three_d_contracts import (
    CoordinateAlignment,
    Measurement3D,
    RecommendedAdjustment,
    Relation3D,
    Verification3DFacts,
    aggregate_check_status,
)


def _mask_iou(path_a: Path, path_b: Path) -> float | None:
    try:
        from PIL import Image
        import numpy as np
    except Exception:
        return None
    try:
        a = Image.open(path_a).convert("L")
        b = Image.open(path_b).convert("L")
        # resize b to a
        if a.size != b.size:
            b = b.resize(a.size, Image.NEAREST)
        ma = np.asarray(a) > 127
        mb = np.asarray(b) > 127
        inter = float(np.logical_and(ma, mb).sum())
        union = float(np.logical_or(ma, mb).sum())
        if union <= 0:
            return None
        return inter / union
    except Exception:
        return None


def _normalize_binary_mask(path: Path, out: Path, size: tuple[int, int] = (256, 256)) -> Path | None:
    try:
        from PIL import Image
        import numpy as np
    except Exception:
        return None
    try:
        im = Image.open(path).convert("L")
        arr = np.asarray(im) > 127
        if not arr.any():
            return None
        ys, xs = np.where(arr)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = arr[y0:y1, x0:x1]
        crop_im = Image.fromarray((crop.astype("uint8") * 255))
        # letterbox to square
        crop_im.thumbnail(size, Image.NEAREST)
        canvas = Image.new("L", size, 0)
        ox = (size[0] - crop_im.width) // 2
        oy = (size[1] - crop_im.height) // 2
        canvas.paste(crop_im, (ox, oy))
        out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out)
        return out
    except Exception:
        return None


def _entity_xy(entity: dict[str, Any]) -> tuple[float, float] | None:
    pose = entity.get("pose") or {}
    # Prefer canonical origin (support center) over visible center.
    for key in ("canonical_origin_delta", "origin_xyz", "center_dxyz"):
        v = pose.get(key)
        if isinstance(v, (list, tuple)) and len(v) >= 2:
            return float(v[0]), float(v[1])
    return None


def _manifest_xy(asset: Any) -> tuple[float, float] | None:
    if isinstance(asset, dict):
        pose = asset.get("pose") or {}
        bbox = asset.get("bbox")
    else:
        pose = getattr(asset, "pose", None) or {}
        bbox = getattr(asset, "bbox", None)
    if isinstance(pose, dict):
        loc = pose.get("location") or pose.get("translation") or pose.get("position")
        if isinstance(loc, (list, tuple)) and len(loc) >= 2:
            return float(loc[0]), float(loc[1])
    if bbox is not None:
        center = getattr(bbox, "center", None) if not isinstance(bbox, dict) else bbox.get("center")
        if isinstance(center, (list, tuple)) and len(center) >= 2:
            return float(center[0]), float(center[1])
    return None


def _kendall_tau(order_a: list[str], values_b: dict[str, float]) -> tuple[float | None, int]:
    ids = [i for i in order_a if i in values_b]
    if len(ids) < 2:
        return None, 0
    agree = 0
    total = 0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            total += 1
            # order_a is ascending depth; values_b compared in same direction
            if values_b[a] <= values_b[b]:
                agree += 1
    if total == 0:
        return None, 0
    # tau-like in [0,1] agreement ratio
    return agree / total, total


def _depth_order_consistency(
    entities: list[dict[str, Any]],
    manifest_assets: list[Any],
) -> Measurement3D:
    """Report perception depth order and weak consistency vs radial XY distance."""
    depth_pairs: list[tuple[str, float]] = []
    for e in entities:
        pose = e.get("pose") or {}
        d = pose.get("median_depth_m")
        if d is None:
            continue
        depth_pairs.append((str(e.get("entity_id")), float(d)))
    if len(depth_pairs) < 2:
        return Measurement3D(
            metric="depth_order",
            status="skipped",
            applicability="not_evaluated",
            notes="need >=2 entities with median_depth_m",
        )

    depth_pairs.sort(key=lambda t: t[1])
    order = [i for i, _ in depth_pairs]
    asset_r: dict[str, float] = {}
    for a in manifest_assets:
        aid = getattr(a, "asset_id", None) or (
            a.get("asset_id") if isinstance(a, dict) else None
        )
        xy = _manifest_xy(a)
        if aid and xy:
            asset_r[str(aid)] = math.hypot(xy[0], xy[1])

    agree, total = _kendall_tau(order, asset_r)
    return Measurement3D(
        metric="depth_order_pairs",
        observed={
            "depth_order": order,
            "depths": {i: d for i, d in depth_pairs},
            "radial_agreement_ratio": agree,
            "pairs": total,
        },
        confidence=0.35,
        status="pass" if (agree is not None and agree >= 0.5) else ("warn" if agree is not None else "skipped"),
        applicability="estimated",
        notes=(
            "Pairwise depth order vs radial XY distance (weak proxy). "
            "Absolute depth RMSE not evaluated without scene camera / raw depth pass."
        ),
    )


def _scene_layout_measurements(
    evidence: dict[str, Any],
    manifest_assets: list[Any],
) -> tuple[
    list[Measurement3D],
    list[Relation3D],
    list[RecommendedAdjustment],
    Any,
]:
    entities = [e for e in (evidence.get("entities") or []) if isinstance(e, dict)]
    by_id = {}
    for a in manifest_assets:
        if isinstance(a, dict):
            aid = str(a.get("asset_id") or "")
        else:
            aid = str(getattr(a, "asset_id", None) or "")
        if aid:
            by_id[aid] = a
    src: list[Point2] = []
    dst: list[Point2] = []
    matched: list[str] = []
    for e in entities:
        eid = str(e.get("entity_id") or "")
        if not eid or eid not in by_id:
            continue
        pxy = _entity_xy(e)
        wxy = _manifest_xy(by_id[eid])
        if pxy is None or wxy is None:
            continue
        conf = float(e.get("confidence") or 0.5)
        src.append(Point2(pxy[0], pxy[1], weight=conf, entity_id=eid))
        dst.append(Point2(wxy[0], wxy[1], weight=1.0, entity_id=eid))
        matched.append(eid)

    metric, metric_reason = infer_metric_policy(evidence)
    # Fit without the point under evaluation influence via leave-one-out residual later
    align = fit_se2_sim2(src, dst, allow_scale=not metric, metric_scale=metric)
    if metric:
        align = fit_se2_sim2(src, dst, allow_scale=False, metric_scale=True)

    measurements: list[Measurement3D] = []
    relations: list[Relation3D] = []
    adjustments: list[RecommendedAdjustment] = []

    measurements.append(
        Measurement3D(
            metric="coordinate_alignment",
            observed={
                "mode": align.mode,
                "yaw_delta_deg": align.yaw_delta_deg,
                "scale": align.scale,
                "residual_m": align.residual_m,
                "pairwise_distance_residual": align.pairwise_distance_residual,
                "matched": matched,
                "metric_reason": metric_reason,
            },
            confidence=0.7 if align.mode not in {"unavailable"} else 0.0,
            status="pass" if align.mode not in {"unavailable"} else "skipped",
            applicability="measured" if matched else "not_evaluated",
            notes=align.notes,
        )
    )

    if align.mode == "unavailable" or not matched:
        return measurements, relations, adjustments, align

    yaw = float(align.yaw_delta_deg or 0.0)
    scale = float(align.scale or 1.0)
    for e in entities:
        eid = str(e.get("entity_id") or "")
        if eid not in by_id:
            continue
        pxy = _entity_xy(e)
        wxy = _manifest_xy(by_id[eid])
        if pxy is None or wxy is None:
            continue
        ox, oy = transform_xy(pxy[0], pxy[1], yaw_deg=yaw, scale=scale, tx=align.tx, ty=align.ty)
        dx, dy = wxy[0] - ox, wxy[1] - oy
        dist = math.hypot(dx, dy)
        conf = float(e.get("confidence") or 0.5)
        tol = 0.05 if metric else None
        status = "pass"
        if tol is not None:
            status = "pass" if dist <= tol else ("warn" if dist <= 2 * tol else "fail")
        else:
            # relative_only: report delta in aligned frame but mark estimated
            status = "warn" if dist > 0.08 * max(scale, 1e-6) else "pass"
        measurements.append(
            Measurement3D(
                target_id=eid,
                metric="layout_xy_delta",
                observed={
                    "observed_world_xy": [wxy[0], wxy[1]],
                    "expected_world_xy": [ox, oy] if metric else None,
                    "aligned_perception_xy": [ox, oy],
                    "delta_world_xy": [dx, dy] if metric else None,
                    "delta_aligned_xy": [dx, dy],
                    "distance": dist,
                },
                expected={"distance_max": tol} if tol else None,
                delta={"dx": dx, "dy": dy, "distance": dist},
                tolerance=tol,
                confidence=conf * 0.8,
                status=status,
                applicability="measured" if metric else "estimated",
                evidence_ids=[str(evidence.get("evidence_id") or "")],
                notes="yaw not evaluated (perception has no yaw)",
            )
        )
        if status in {"warn", "fail"} and metric:
            adjustments.append(
                RecommendedAdjustment(
                    kind="translate_world_xyz",
                    target_id=eid,
                    values={"dx": -dx, "dy": -dy, "dz": 0.0, "frame": "world"},
                    confidence=conf * 0.7,
                    rationale=f"Aligned perception vs manifest XY distance={dist:.3f}m",
                    evidence_ids=[str(evidence.get("evidence_id") or "")],
                )
            )
        elif status in {"warn", "fail"} and not metric:
            adjustments.append(
                RecommendedAdjustment(
                    kind="translate_world_xyz",
                    target_id=eid,
                    values={
                        "dx": -dx,
                        "dy": -dy,
                        "dz": 0.0,
                        "frame": "aligned_relative",
                        "absolute_meters": False,
                    },
                    confidence=conf * 0.45,
                    rationale="Relative-only layout delta; do not treat as absolute meters",
                    evidence_ids=[str(evidence.get("evidence_id") or "")],
                )
            )

        # size_wdh soft compare
        pose = e.get("pose") or {}
        vis = pose.get("size_wdh")
        bbox = getattr(by_id[eid], "bbox", None)
        man_size = None
        if bbox is not None:
            man_size = getattr(bbox, "size", None)
            if man_size is None and isinstance(bbox, dict):
                man_size = bbox.get("size")
        if isinstance(vis, (list, tuple)) and len(vis) >= 3 and isinstance(man_size, (list, tuple)):
            ratios = []
            for i in range(3):
                if float(vis[i]) > 1e-6:
                    ratios.append(float(man_size[i]) / float(vis[i]))
            if ratios:
                med = sorted(ratios)[len(ratios) // 2]
                ok = 0.7 <= med <= 1.4
                measurements.append(
                    Measurement3D(
                        target_id=eid,
                        metric="visible_size_wdh_ratio",
                        observed={"visible_size_wdh": list(vis), "manifest_size": list(man_size), "median_ratio": med},
                        confidence=0.45,
                        status="pass" if ok else "warn",
                        applicability="estimated",
                        notes="visible bbox ≠ full asset size",
                    )
                )
                if not ok:
                    adjustments.append(
                        RecommendedAdjustment(
                            kind="scale_wdh_ratio",
                            target_id=eid,
                            values={"median_ratio": med},
                            confidence=0.4,
                            rationale="Visible size vs manifest size diverge",
                        )
                    )

        # mask IoU when both available (object-id pass may be absent → skip)
        mask_uri = e.get("mask_uri")
        # Scene object-id masks are optional artifacts named object_id_<entity>.png
        # compared only if caller placed them under work_dir; handled by caller via extras.

    measurements.append(_depth_order_consistency(entities, manifest_assets))
    return measurements, relations, adjustments, align


def _asset_silhouette_measurements(
    evidence: dict[str, Any],
    *,
    asset_id: str,
    studio_image_paths: list[str],
    work_dir: Path,
    target_size_wdh: list[float] | None,
) -> tuple[list[Measurement3D], list[RecommendedAdjustment], dict[str, str]]:
    measurements: list[Measurement3D] = []
    adjustments: list[RecommendedAdjustment] = []
    artifacts: dict[str, str] = {}

    entity = None
    for e in evidence.get("entities") or []:
        if not isinstance(e, dict):
            continue
        if str(e.get("entity_id") or "") == asset_id or asset_id in str(e.get("label") or ""):
            entity = e
            break
    if entity is None and (evidence.get("entities") or []):
        # single-entity evidence
        ents = [e for e in evidence["entities"] if isinstance(e, dict)]
        if len(ents) == 1:
            entity = ents[0]

    if entity is None:
        measurements.append(
            Measurement3D(
                target_id=asset_id,
                metric="silhouette_iou",
                status="skipped",
                applicability="not_evaluated",
                notes="no matching entity in evidence",
            )
        )
        return measurements, adjustments, artifacts

    mask_uri = entity.get("mask_uri")
    if not mask_uri or not Path(mask_uri).is_file():
        measurements.append(
            Measurement3D(
                target_id=asset_id,
                metric="silhouette_iou",
                status="skipped",
                applicability="not_evaluated",
                notes=f"mask missing: {mask_uri}",
            )
        )
    else:
        ref_norm = _normalize_binary_mask(
            Path(mask_uri), work_dir / "ref_silhouette_norm.png"
        )
        best_iou = None
        best_view = None
        if ref_norm is not None:
            for p in studio_image_paths:
                # Use beauty alpha-ish: convert luminance threshold as crude silhouette
                cand = _normalize_binary_mask(Path(p), work_dir / f"cand_{Path(p).stem}.png")
                if cand is None:
                    continue
                iou = _mask_iou(ref_norm, cand)
                if iou is None:
                    continue
                if best_iou is None or iou > best_iou:
                    best_iou = iou
                    best_view = p
        if best_iou is None:
            measurements.append(
                Measurement3D(
                    target_id=asset_id,
                    metric="silhouette_iou",
                    status="skipped",
                    applicability="not_evaluated",
                    notes="could not compute silhouette IoU (PIL/numpy or empty masks)",
                )
            )
        else:
            status = "pass" if best_iou >= 0.45 else ("warn" if best_iou >= 0.25 else "fail")
            measurements.append(
                Measurement3D(
                    target_id=asset_id,
                    metric="silhouette_iou",
                    observed={"iou": best_iou, "best_view": best_view},
                    expected={"iou_min": 0.45},
                    confidence=0.55,
                    status=status,
                    applicability="estimated",
                    notes="normalized tight-crop silhouette; studio beauty proxy",
                    evidence_ids=[str(evidence.get("evidence_id") or "")],
                )
            )
            artifacts["ref_silhouette"] = str(ref_norm)
            if best_view:
                artifacts["best_view"] = best_view
            if status in {"warn", "fail"}:
                adjustments.append(
                    RecommendedAdjustment(
                        kind="refine_silhouette",
                        target_id=asset_id,
                        values={"iou": best_iou, "best_view": best_view},
                        confidence=0.5,
                        rationale="Normalized silhouette IoU below threshold",
                    )
                )

    pose = entity.get("pose") or {}
    vis = pose.get("size_wdh")
    if isinstance(vis, (list, tuple)) and len(vis) >= 3 and target_size_wdh:
        ratios = []
        for i in range(3):
            if float(target_size_wdh[i]) > 1e-6:
                ratios.append(float(vis[i]) / float(target_size_wdh[i]))
        if ratios:
            med = sorted(ratios)[len(ratios) // 2]
            ok = 0.7 <= med <= 1.35
            measurements.append(
                Measurement3D(
                    target_id=asset_id,
                    metric="visible_vs_target_size_wdh",
                    observed={"visible": list(vis), "target": list(target_size_wdh), "median_ratio": med},
                    confidence=0.4,
                    status="pass" if ok else "warn",
                    applicability="estimated",
                    notes="visible size is not full asset size",
                )
            )
            if not ok:
                adjustments.append(
                    RecommendedAdjustment(
                        kind="resize_dimension",
                        target_id=asset_id,
                        values={"median_ratio": med},
                        confidence=0.4,
                        rationale="Visible size vs target_size_wdh diverge",
                    )
                )

    return measurements, adjustments, artifacts


def run_reference_3d_check(
    *,
    scope: Literal["scene", "asset"],
    work_dir: Path,
    manifest_assets: list[Any] | None = None,
    asset_id: str | None = None,
    target_ids: list[str] | None = None,
    run_dir: Path | None = None,
    evidence_refs: list[str] | None = None,
    reference_image_uri: str | None = None,
    studio_image_paths: list[str] | None = None,
    target_size_wdh: list[float] | None = None,
    allow_fetch: bool = True,
    prompts: dict[str, str] | None = None,
) -> tuple[CheckResult, dict[str, Any]]:
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = work_dir / "evidence_cache"

    evidence, meta = resolve_or_fetch_evidence(
        run_dir=run_dir,
        evidence_refs=evidence_refs,
        cache_dir=cache_dir,
        target_ids=target_ids or ([asset_id] if asset_id else None),
        reference_image_uri=reference_image_uri,
        prompts=prompts,
        allow_fetch=allow_fetch,
    )
    if evidence is None:
        check = CheckResult(
            name="reference_3d",
            status="skipped",
            summary=f"reference_3d skipped: {meta.get('reuse_miss') or meta.get('fetch_miss')}",
            details={"resolver": meta},
            blocking=False,
        )
        facts = Verification3DFacts(
            scope=scope,
            extras={"reference_3d_resolver": meta},
        ).merge_into({})
        return check, facts

    measurements: list[Measurement3D] = []
    relations: list[Relation3D] = []
    adjustments: list[RecommendedAdjustment] = []
    artifacts: dict[str, str] = {}
    align_dump: dict[str, Any] = {}

    if scope == "scene":
        measurements, relations, adjustments, align = _scene_layout_measurements(
            evidence, list(manifest_assets or [])
        )
        align_dump = {
            "mode": align.mode,
            "yaw_delta_deg": align.yaw_delta_deg,
            "scale": align.scale,
            "residual_m": align.residual_m,
            "pairwise_distance_residual": align.pairwise_distance_residual,
            "scale_policy": align.scale_policy,
            "notes": align.notes,
        }
        # Optional mask IoU if service masks exist and object-id passes were rendered
        for e in evidence.get("entities") or []:
            if not isinstance(e, dict):
                continue
            eid = str(e.get("entity_id") or "")
            mask_uri = e.get("mask_uri")
            oid = work_dir / f"object_id_{eid}.png"
            if mask_uri and Path(mask_uri).is_file() and oid.is_file():
                iou = _mask_iou(Path(mask_uri), oid)
                if iou is not None:
                    measurements.append(
                        Measurement3D(
                            target_id=eid,
                            metric="mask_iou",
                            observed=iou,
                            expected=0.4,
                            confidence=0.6,
                            status="pass" if iou >= 0.4 else "warn",
                            applicability="measured",
                            evidence_ids=[str(evidence.get("evidence_id") or "")],
                        )
                    )
    else:
        measurements, adjustments, artifacts = _asset_silhouette_measurements(
            evidence,
            asset_id=str(asset_id or ""),
            studio_image_paths=list(studio_image_paths or []),
            work_dir=work_dir,
            target_size_wdh=target_size_wdh,
        )

    agg = aggregate_check_status(measurements, relations)
    status_map = {
        "pass": "pass",
        "warn": "warn",
        "fail": "warn",  # soft by default — Agent adjudicates
        "skipped": "skipped",
        "not_evaluated": "skipped",
    }
    status = status_map.get(agg, "skipped")
    eid = str(evidence.get("evidence_id") or "")
    coord = CoordinateAlignment()
    if align_dump:
        coord = CoordinateAlignment(
            mode=align_dump.get("mode") or "unavailable",
            yaw_delta_deg=align_dump.get("yaw_delta_deg"),
            scale=align_dump.get("scale"),
            residual_m=align_dump.get("residual_m"),
            pairwise_distance_residual=align_dump.get("pairwise_distance_residual"),
            scale_policy=align_dump.get("scale_policy") or "unknown",
            notes=align_dump.get("notes") or "",
        )
    v3d = Verification3DFacts(
        scope=scope,
        source_evidence_ids=[eid] if eid else [],
        coordinate_alignment=coord,
        measurements=measurements,
        relations=relations,
        recommended_adjustments=adjustments,
        artifacts=artifacts,
        extras={"reference_3d_resolver": meta, "alignment": align_dump},
    )

    sidecar = work_dir / f"verification_3d_{scope}_reference.json"
    sidecar.write_text(json.dumps(v3d.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

    check = CheckResult(
        name="reference_3d",
        status=status,  # type: ignore[arg-type]
        summary=(
            f"reference_3d {status}: evidence={eid or 'n/a'}; "
            f"meas={len(measurements)}; src={meta.get('source')}"
        ),
        details={
            "aggregate": agg,
            "resolver": meta,
            "evidence_id": eid,
            "measurement_count": len(measurements),
            "adjustment_count": len(adjustments),
        },
        blocking=False,
    )
    return check, v3d.merge_into({})
