"""Content-addressed snapshots. The service never accepts user-provided source paths."""

import hashlib
import json
import re
import uuid
from pathlib import Path

from native3d.runtime.storage import read, write, digest


def folder(index):
    path = Path(index).resolve()
    if (
        path.name != "asset_index.json"
        or path.parents[1].name != "batches"
        or path.parents[2].name != "assets"
    ):
        raise ValueError("Expected a run-local Creator package index")
    root = path.parents[3]
    directory = root / "decompositions" / "sources"
    if not directory.resolve().is_relative_to(root):
        raise ValueError("Source outside run")
    return directory


def identity(spec):
    return (
        "R" + hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:32]
    )


def publish(index, manifest, save):
    base = folder(index)
    pending = base / (".preparing-" + uuid.uuid4().hex)
    pending.mkdir(parents=True)
    file = pending / "asset.blend"
    save(file)
    data = dict(manifest, sha256=digest(file))
    key = identity(data)
    write(pending / "manifest.json", data)
    if not (base / key).exists():
        pending.rename(base / key)
    else:
        file.unlink()
        (pending / "manifest.json").unlink()
        pending.rmdir()
    return key


def resolve(index, row, asset):
    key = row.get("source_revision")
    if key is None:
        return asset
    if not re.fullmatch(r"R[0-9a-f]{32}", key):
        raise ValueError("Bad revision ID")
    base = folder(index)
    path = base / key
    file = path / "asset.blend"
    manifest = path / "manifest.json"
    if any(p.resolve().parent != base.resolve() / key for p in (file, manifest)):
        raise ValueError("Invalid revision path")
    data = read(manifest)
    if (
        not data
        or identity(data) != key
        or data["original"] != asset["sha256"]
        or data["batch_id"] != Path(index).parent.name
        or data["asset_id"] != row["asset_id"]
        or data["instance_id"] != row["instance_id"]
        or digest(file) != data["sha256"]
    ):
        raise ValueError("Stale revision")
    return dict(asset, blend_path=str(file), sha256=data["sha256"], stamp=data["stamp"])
