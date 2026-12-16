"""Resolve perception evidence for reference_3d: reuse first, optional layout_http."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _evidence_score(
    data: dict[str, Any],
    *,
    target_ids: set[str],
    reference_sha256: str | None,
) -> float:
    score = 0.0
    if data.get("provider") in {"layout_http", "layout"}:
        score += 1.0
    schema = str(data.get("schema_version") or "")
    if schema.startswith("2."):
        score += 1.0
    entities = data.get("entities") or []
    ent_ids = {
        str(e.get("entity_id") or e.get("asset_id") or "")
        for e in entities
        if isinstance(e, dict)
    }
    if target_ids:
        overlap = len(target_ids & ent_ids)
        score += overlap * 2.0
        if overlap == 0:
            score -= 5.0
    else:
        score += min(3.0, 0.3 * len(ent_ids))
    completed = set(data.get("completed_tasks") or [])
    for t in ("object_layout", "canonical_origin_delta", "detect_segment"):
        if t in completed:
            score += 0.5
    if reference_sha256 and str(data.get("reference_sha256") or "") == reference_sha256:
        score += 2.0
    frame = data.get("coordinate_frame") or {}
    if str(frame.get("name") or "") == "anchor_plane_relative":
        score += 0.5
    return score


def list_candidate_evidence_paths(
    *,
    run_dir: Path | None,
    evidence_refs: list[str] | None,
    cache_dir: Path | None = None,
) -> list[Path]:
    paths: list[Path] = []
    for ref in evidence_refs or []:
        p = Path(ref)
        if p.is_file():
            paths.append(p)
    if run_dir is not None:
        perc = Path(run_dir) / "perception"
        if perc.is_dir():
            paths.extend(sorted(perc.glob("layout_ev_*.json"), reverse=True))
            paths.extend(sorted(perc.glob("*.json"), reverse=True))
    if cache_dir is not None and Path(cache_dir).is_dir():
        paths.extend(sorted(Path(cache_dir).glob("layout_ev_*.json"), reverse=True))
    # de-dupe preserving order
    seen: set[str] = set()
    out: list[Path] = []
    for p in paths:
        key = str(p.resolve()) if p.exists() else str(p)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def resolve_existing_evidence(
    *,
    run_dir: Path | None = None,
    evidence_refs: list[str] | None = None,
    cache_dir: Path | None = None,
    target_ids: list[str] | None = None,
    reference_sha256: str | None = None,
    min_score: float = 1.0,
) -> tuple[dict[str, Any] | None, str | None]:
    """Pick best compatible evidence JSON. Returns (data, path) or (None, reason)."""
    targets = {str(t) for t in (target_ids or []) if str(t)}
    best: tuple[float, dict[str, Any], Path] | None = None
    for path in list_candidate_evidence_paths(
        run_dir=run_dir, evidence_refs=evidence_refs, cache_dir=cache_dir
    ):
        data = _load_json(path)
        if not data:
            continue
        if not (data.get("entities") or data.get("evidence_id")):
            continue
        score = _evidence_score(
            data, target_ids=targets, reference_sha256=reference_sha256
        )
        if best is None or score > best[0]:
            best = (score, data, path)
    if best is None:
        return None, "no_evidence_candidates"
    if best[0] < min_score:
        return None, f"best_score_too_low:{best[0]:.2f}"
    data = dict(best[1])
    data["_resolved_path"] = str(best[2])
    data["_resolve_score"] = best[0]
    return data, None


def fetch_layout_evidence(
    *,
    image_uri: str,
    asset_ids: list[str] | None = None,
    prompts: dict[str, str] | None = None,
    cache_dir: Path | None = None,
    timeout_s: float = 120.0,
) -> tuple[dict[str, Any] | None, str | None]:
    """Internal provider call. Never writes plan; optional verification cache only."""
    try:
        from providers.contracts import PerceptionRequest
        from providers.layout_http import LayoutHttpPerceptionProvider
    except Exception as e:  # noqa: BLE001
        return None, f"provider_import_failed:{e}"

    provider = LayoutHttpPerceptionProvider(timeout_s=timeout_s)
    caps = provider.capabilities()
    if not any(c.name == "layout" and c.available for c in caps):
        reason = next((c.reason for c in caps if c.name == "layout"), "unavailable")
        return None, f"layout_provider_unavailable:{reason}"

    req = PerceptionRequest(
        image_uri=image_uri,
        tasks=["layout"],
        asset_ids=list(asset_ids or []),
        prompts=dict(prompts or {}),
    )
    try:
        bundle = provider.analyze(req)
    except Exception as e:  # noqa: BLE001
        return None, f"layout_provider_error:{e}"

    data = bundle.model_dump() if hasattr(bundle, "model_dump") else dict(bundle or {})
    if not data.get("entities"):
        skipped = data.get("skipped_tasks") or {}
        return None, f"layout_empty:{skipped}"

    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        eid = str(data.get("evidence_id") or "layout_ev_unknown")
        out = cache_dir / f"{eid}.json"
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        data["_resolved_path"] = str(out)
        data["_resolve_source"] = "layout_http_fetch"
    else:
        data["_resolve_source"] = "layout_http_fetch_uncached"
    return data, None


def resolve_or_fetch_evidence(
    *,
    run_dir: Path | None = None,
    evidence_refs: list[str] | None = None,
    cache_dir: Path | None = None,
    target_ids: list[str] | None = None,
    reference_image_uri: str | None = None,
    reference_sha256: str | None = None,
    prompts: dict[str, str] | None = None,
    allow_fetch: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Reuse-first resolver. meta describes skip/fetch decisions."""
    meta: dict[str, Any] = {"strategy": "reuse_first", "fetched": False}
    data, reason = resolve_existing_evidence(
        run_dir=run_dir,
        evidence_refs=evidence_refs,
        cache_dir=cache_dir,
        target_ids=target_ids,
        reference_sha256=reference_sha256,
    )
    if data is not None:
        meta["source"] = "reuse"
        meta["path"] = data.get("_resolved_path")
        meta["score"] = data.get("_resolve_score")
        return data, meta

    meta["reuse_miss"] = reason
    if not allow_fetch:
        meta["source"] = "none"
        return None, meta
    if not reference_image_uri:
        meta["source"] = "none"
        meta["fetch_miss"] = "missing_reference_image_uri"
        return None, meta

    fetched, fetch_reason = fetch_layout_evidence(
        image_uri=reference_image_uri,
        asset_ids=target_ids,
        prompts=prompts,
        cache_dir=cache_dir,
    )
    if fetched is None:
        meta["source"] = "none"
        meta["fetch_miss"] = fetch_reason
        return None, meta
    meta["source"] = "fetch"
    meta["fetched"] = True
    meta["path"] = fetched.get("_resolved_path")
    return fetched, meta
