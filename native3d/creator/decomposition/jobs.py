"""Separate, atomic run-local receipts. Nothing here advances a scene or publishes a Creator package."""

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

from .revisions import resolve
from native3d.creator.package import PACKAGE_VERSION
from native3d.creator.local import process_identity, process_running
from native3d.runtime.storage import digest, locked, read, write

SCHEMA = "native3d_decomposition.v1"
PENDING = {"queued", "running"}


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def options(service):
    config = getattr(service.specialists, "config", {})
    if not config.get("decomposition", {}).get("enabled"):
        raise ValueError("E_DECOMPOSITION_DISABLED")
    return config


def sources(path, batch_id):
    data = read(path, {})
    if (
        data.get("schema_version") != PACKAGE_VERSION
        or data.get("batch_id") != batch_id
    ):
        raise ValueError("E_DECOMPOSITION_PACKAGE_NOT_READY")
    keep = {}
    for item in data.get("assets", []):
        if item["asset_id"] in keep:
            raise ValueError("E_DECOMPOSITION_AMBIGUOUS")
        if (
            item.get("quality_status") == "keep"
            and item.get("collection") == "N3D_ASSET"
            and item.get("root_object") == "N3D_ROOT"
            and re.fullmatch("[a-f0-9]{64}", item.get("sha256", ""))
        ):
            keep[item["asset_id"]] = item
    return keep


def describe(job, path):
    fields = (
        "asset_id",
        "status",
        "reason",
        "stage",
        "error_type",
        "part_count",
        "cached",
        "elapsed_s",
        "review_views",
        "inspection",
        "preview_path",
        "flags",
        "large_fill",
        "review_parts",
        "source_revision",
        "instance_id",
        "coverage",
        "retained_groups",
    )
    return dict(
        ok=True,
        run_id=job["run_id"],
        decomposition_id=job["decomposition_id"],
        source_batch_id=job["source_batch_id"],
        status=job["status"],
        index_path=str(path),
        items=[{k: r[k] for k in fields if k in r} for r in job["items"]],
        next="Continue modeling immediately. For original packages use import_assets(asset_package.index_path, placements, decomposition_index=index_path). For prepared revisions use enroll_refined_decomposition(root, asset_index, index_path) on the existing refined root. Keep the latest usable instance on any failure. At a normal checkpoint inspect flagged preview_path sheets before applying. Use apply_ready_decompositions(index_path, instance_ids=approved_instances) and save as usual. Keep one root and its original members. Never wait or swap after final verification.",
    )


def finalize(job, reason):
    for row in job["items"]:
        if row["status"] in PENDING:
            row.update(
                status="retained",
                stage="done",
                reason=reason,
                elapsed_s=round(time.time() - job["started_at"], 3),
            )
    job.update(status="completed", elapsed_s=round(time.time() - job["started_at"], 3))


def current(path):
    job = read(path)
    if not job:
        raise ValueError("E_DECOMPOSITION_UNKNOWN")
    if job["status"] in PENDING:
        expired = time.time() >= job["expires_at"]
        if expired or process_running(job["owner"]) is False:
            finalize(job, "deadline" if expired else "interrupted")
            write(path, job)
    return job


def get(service, run_id, decomposition_id):
    options(service)
    if not re.fullmatch(r"D[0-9a-f]{24}", decomposition_id):
        raise ValueError("Invalid decomposition_id")
    path = (
        service.paths(run_id).root / "decompositions" / decomposition_id / "index.json"
    )
    if not path.is_file():
        raise ValueError("E_DECOMPOSITION_UNKNOWN")
    with locked(path.with_suffix(".lock")):
        return describe(current(path), path)


def submit(service, run_id, source_batch_id, items, idempotency_key):
    config = options(service)
    opts = config["decomposition"]
    if (
        not isinstance(idempotency_key, str)
        or not idempotency_key.strip()
        or len(idempotency_key) > 256
    ):
        raise ValueError("E_DECOMPOSITION_KEY")
    if not isinstance(items, list) or not 1 <= len(items) <= opts["max_assets"]:
        raise ValueError("E_DECOMPOSITION_COUNT")
    if any(
        not isinstance(r, dict)
        or set(r) not in ({"asset_id"}, {"asset_id", "instance_id", "source_revision"})
        or (
            "source_revision" in r
            and (
                not isinstance(r["instance_id"], str)
                or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", r["instance_id"])
                or not isinstance(r["source_revision"], str)
                or not re.fullmatch(r"R[0-9a-f]{32}", r["source_revision"])
            )
        )
        or not isinstance(r["asset_id"], str)
        for r in items
    ):
        raise ValueError("Select reviewed asset_id values only")
    ids = [r["asset_id"] for r in items]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate asset_id")
    paths = service.paths(run_id)
    state = read(paths.state)
    if not state or state.get("harness_protocol") != config.get("harness_protocol"):
        raise ValueError("E_DECOMPOSITION_RUN_PROFILE")
    source = (
        service._asset_batches().folder(run_id, source_batch_id) / "asset_index.json"
    )
    keep = sources(source, source_batch_id)
    if not set(ids) <= keep.keys():
        raise ValueError("E_DECOMPOSITION_NOT_DELIVERED")
    key = "D" + identity([run_id, idempotency_key])[:24]
    path = paths.root / "decompositions" / key / "index.json"
    rows = [
        dict(
            asset_id=name,
            source_sha256=keep[name]["sha256"],
            source_version=str(keep[name].get("version") or ""),
            status="queued",
        )
        for name in ids
    ]
    for row, spec in zip(rows, items):
        if "source_revision" in spec:
            row.update(
                instance_id=spec["instance_id"], source_revision=spec["source_revision"]
            )
    signature = identity([source_batch_id, rows])
    with locked(path.with_suffix(".lock")):
        if path.is_file():
            job = current(path)
            if job["signature"] != signature:
                raise ValueError("E_DECOMPOSITION_KEY_CONFLICT")
            return describe(job, path)
        start = time.time()
        job = dict(
            schema_version=SCHEMA,
            run_id=run_id,
            decomposition_id=key,
            source_batch_id=source_batch_id,
            source_index=str(source),
            status="queued",
            started_at=start,
            expires_at=start + opts["deadline_seconds"],
            owner=dict(pid=os.getpid(), birth=process_identity(os.getpid())),
            signature=signature,
            items=rows,
        )
        write(path, job)
        try:
            threading.Thread(
                target=run, args=(config, path), name="creator-" + key, daemon=True
            ).start()
        except Exception:
            finalize(job, "dispatch_failed")
            write(path, job)
        return describe(job, path)


def reusable(path, config, job, row):
    opts = config["decomposition"]
    # Cache keys are run-local and cover all selected algorithms, models and repair policy.
    here = Path(__file__).parent
    code = [digest(p) for p in sorted(here.rglob("*.py"))]
    files = {
        k: [v, Path(v).stat().st_mtime_ns]
        for k, v in opts["paths"].items()
        if Path(v).exists()
    }
    api = opts["api"]
    cache_id = identity(
        [
            code,
            files,
            opts["repair_review"],
            api["model"],
            api.get("provider_id"),
            api["reasoning_effort"],
            job["source_batch_id"],
            row["asset_id"],
            row["source_sha256"],
            row["source_version"],
            row.get("source_revision"),
        ]
    )
    pointer = path.parent.parent / "cache" / (cache_id + ".json")
    if opts["cache"]:
        hit = read(pointer, {})
        if hit and all(
            Path(hit[k + "_path"]).is_file()
            and Path(hit[k + "_path"]).resolve().is_relative_to(path.parent.parent)
            and digest(Path(hit[k + "_path"])) == hit[k + "_sha256"]
            for k in ("assembled", "support")
        ):
            return pointer, hit
    return pointer, None


def run(config, path):
    pointers = {}
    guard = path.with_suffix(".lock")
    job = read(path)
    deadline = job["expires_at"]
    opts = config["decomposition"]

    def update(name, **data):
        with locked(guard):
            latest = current(path)
            row = next(x for x in latest["items"] if x["asset_id"] == name)
            if row["status"] not in PENDING:
                return
            row.update(data, elapsed_s=round(time.time() - job["started_at"], 3))
            latest["status"] = "running"
            if all(x["status"] not in PENDING for x in latest["items"]):
                finalize(latest, "finished")
            write(path, latest)
            if (
                data.get("status") == "ready"
                and opts["cache"]
                and not data.get("cached")
            ):
                write(pointers[name], data)

    failure = "worker_failed"
    try:
        from .pipeline import Pipeline

        # Serialize waves across sessions, while unrelated generation, building and verification remain independent.
        with locked(
            Path(config["mathes"]["workspace"]) / "limits/decomposition.lock",
            timeout=max(0, deadline - time.time()),
        ):
            tasks = []
            assets = sources(Path(job["source_index"]), job["source_batch_id"])
            for n, row in enumerate(job["items"]):
                if time.time() >= deadline:
                    raise TimeoutError
                name = row["asset_id"]
                asset = assets.get(name)
                try:
                    valid = (
                        asset
                        and asset["sha256"] == row["source_sha256"]
                        and str(asset.get("version") or "") == row["source_version"]
                        and digest(Path(asset["blend_path"])) == asset["sha256"]
                    )
                except (OSError, KeyError):
                    valid = False
                if not valid:
                    update(name, status="retained", reason="source_changed")
                    continue
                try:
                    asset = resolve(Path(job["source_index"]), row, asset)
                except (OSError, ValueError, KeyError, TypeError):
                    update(name, status="retained", reason="revision_unavailable")
                    continue
                try:
                    pointers[name], hit = reusable(path, config, job, row)
                except (OSError, ValueError, KeyError, TypeError):
                    update(name, status="retained", reason="cache_invalid")
                    continue
                if hit:
                    update(name, cached=True, **hit)
                else:
                    tasks.append((path.parent / f"asset_{n:03d}", asset))
            if tasks:
                paths = opts["paths"]
                if any(not Path(v).exists() for v in paths.values()):
                    failure = "missing_dependencies"
                    return
                Pipeline(config, time.monotonic() + deadline - time.time(), update).run(
                    tasks
                )
    except TimeoutError:
        failure = "deadline"
    except Exception as exc:
        failure = "worker_" + type(exc).__name__
    finally:
        with locked(guard):
            latest = read(path)
            if latest["status"] in PENDING:
                finalize(latest, "deadline" if time.time() >= deadline else failure)
                write(path, latest)
