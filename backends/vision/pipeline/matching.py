"""Query-aware NMS + target↔detection matching for layout perception v2."""

from __future__ import annotations

import re
from typing import Any


def targets_to_prompt(targets: list[dict[str, Any]] | list[Any]) -> str:
    """Join target queries into a GroundingDINO caption."""
    queries: list[str] = []
    for t in targets:
        if isinstance(t, dict):
            q = str(t.get("query") or t.get("instance_id") or "").strip()
        else:
            q = str(getattr(t, "query", "") or getattr(t, "instance_id", "")).strip()
        if q and q not in queries:
            queries.append(q)
    return " . ".join(queries)


def _box_area(xyxy: list[float]) -> float:
    x0, y0, x1, y1 = xyxy
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def bbox_iou(a: list[float], b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return float(inter / union) if union > 0 else 0.0


def mask_iou(a: Any, b: Any) -> float:
    import numpy as np

    aa = np.asarray(a).astype(bool)
    bb = np.asarray(b).astype(bool)
    if aa.shape != bb.shape:
        return 0.0
    inter = float(np.logical_and(aa, bb).sum())
    union = float(np.logical_or(aa, bb).sum())
    return inter / union if union > 0 else 0.0


def _normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9_\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def text_match_score(query: str, label: str) -> float:
    """Soft text overlap between LLM query and detector phrase."""
    q = _normalize_text(query)
    lab = _normalize_text(label)
    if not q or not lab:
        return 0.0
    if q == lab:
        return 1.0
    if q in lab or lab in q:
        return 0.9
    qt = set(q.split())
    lt = set(lab.split())
    if not qt or not lt:
        return 0.0
    inter = len(qt & lt)
    union = len(qt | lt)
    jacc = inter / union
    # Prefer containing the main noun
    bonus = 0.15 if any(t in lab for t in qt if len(t) > 3) else 0.0
    return float(min(1.0, jacc + bonus))


def nms_detections(
    detections: list[dict[str, Any]],
    *,
    iou_thresh: float = 0.55,
    mask_iou_thresh: float = 0.6,
) -> list[dict[str, Any]]:
    """Greedy NMS. Prefer keeping higher score; merge near-duplicates."""
    if not detections:
        return []
    ordered = sorted(
        detections,
        key=lambda d: float(d.get("score") or 0.0),
        reverse=True,
    )
    keep: list[dict[str, Any]] = []
    for det in ordered:
        bbox = det.get("bbox_xyxy")
        if not bbox or len(bbox) != 4:
            continue
        suppressed = False
        for k in keep:
            iou = bbox_iou(list(map(float, bbox)), list(map(float, k["bbox_xyxy"])))
            miou = 0.0
            if det.get("mask") is not None and k.get("mask") is not None:
                miou = mask_iou(det["mask"], k["mask"])
            # Same-ish box OR high mask overlap → duplicate
            same_labelish = text_match_score(
                str(det.get("label") or ""), str(k.get("label") or "")
            ) >= 0.5
            # Same phrase family OR very high IoU (duplicate boxes of one object)
            if (iou >= iou_thresh and same_labelish) or miou >= mask_iou_thresh or iou >= 0.85:
                suppressed = True
                break
        if not suppressed:
            keep.append(det)
    return keep


def match_targets_to_detections(
    targets: list[dict[str, Any]],
    detections: list[dict[str, Any]],
    *,
    min_text_score: float = 0.25,
    ambiguous_margin: float = 0.08,
) -> list[dict[str, Any]]:
    """One-to-one greedy matching. Returns one result dict per target.

    Result keys:
      instance_id, query, asset_id?, match_status, detection?, alternatives, match_score
    """
    dets = nms_detections(detections)
    used: set[int] = set()
    results: list[dict[str, Any]] = []

    # Rank targets by how unique their query is (longer / rarer first)
    indexed = list(enumerate(targets))
    indexed.sort(key=lambda it: -len(str(it[1].get("query") or "")))

    pending: list[dict[str, Any]] = []
    for _, t in indexed:
        inst = str(t["instance_id"])
        query = str(t.get("query") or inst)
        asset_id = t.get("asset_id")
        scored: list[tuple[float, int, dict[str, Any]]] = []
        for di, det in enumerate(dets):
            if di in used:
                continue
            ts = text_match_score(query, str(det.get("label") or ""))
            if ts < min_text_score:
                continue
            det_score = float(det.get("score") or 0.0)
            mask_score = float(det.get("mask_score") or det_score)
            total = 0.55 * ts + 0.30 * det_score + 0.15 * mask_score
            scored.append((total, di, det))
        scored.sort(key=lambda x: -x[0])

        if not scored:
            pending.append(
                {
                    "instance_id": inst,
                    "query": query,
                    "asset_id": asset_id,
                    "match_status": "not_found",
                    "detection": None,
                    "alternatives": [],
                    "match_score": 0.0,
                }
            )
            continue

        best_score, best_di, best_det = scored[0]
        alts = [
            {
                "label": s[2].get("label"),
                "score": float(s[2].get("score") or 0.0),
                "match_score": float(s[0]),
                "bbox_xyxy": s[2].get("bbox_xyxy"),
            }
            for s in scored[1:4]
        ]
        if len(scored) > 1 and (best_score - scored[1][0]) < ambiguous_margin:
            pending.append(
                {
                    "instance_id": inst,
                    "query": query,
                    "asset_id": asset_id,
                    "match_status": "ambiguous",
                    "detection": best_det,
                    "alternatives": alts,
                    "match_score": float(best_score),
                }
            )
            used.add(best_di)
            continue

        used.add(best_di)
        pending.append(
            {
                "instance_id": inst,
                "query": query,
                "asset_id": asset_id,
                "match_status": "matched",
                "detection": best_det,
                "alternatives": alts,
                "match_score": float(best_score),
            }
        )

    # Preserve original target order
    by_id = {r["instance_id"]: r for r in pending}
    results = [by_id[str(t["instance_id"])] for t in targets if str(t["instance_id"]) in by_id]
    return results


def matched_detections_for_sam(
    match_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten matched/ambiguous detections with stable instance_id for SAM2."""
    out: list[dict[str, Any]] = []
    for m in match_results:
        det = m.get("detection")
        if det is None:
            continue
        d = dict(det)
        d["instance_id"] = m["instance_id"]
        d["label"] = m.get("query") or det.get("label")
        d["asset_id"] = m.get("asset_id") or m["instance_id"]
        d["_match_status"] = m["match_status"]
        d["_match_score"] = m.get("match_score")
        d["_alternatives"] = m.get("alternatives") or []
        d["_query"] = m.get("query")
        out.append(d)
    return out
