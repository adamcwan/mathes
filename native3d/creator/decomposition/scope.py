"""Recognize Creator assemblies without relying on names, categories or scene content."""

import re
from pathlib import Path

from native3d.runtime.storage import read


def approved_instances(task):
    """Only actual instances with a matching publication in this run can opt out of component gaps."""
    objects = task["manifest"].get("objects", {})
    run = Path(task["run_root"])
    approved = {}
    jobs = {}
    for binding in task["asset_bindings"]:
        iid = binding["instance_id"]
        names = binding.get("objects", [])
        roots = [
            name for name in names if objects.get(name, {}).get("native3d_is_root")
        ]
        if len(roots) != 1:
            continue
        root = objects[roots[0]]
        key = root.get("native3d_decomposition_id")
        if not key or not re.fullmatch(r"D[0-9a-f]{24}", str(key)):
            continue
        try:
            if key not in jobs:
                jobs[key] = read(run / "decompositions" / key / "index.json", {})
            job = jobs[key]
            if (
                job.get("schema_version") != "native3d_decomposition.v1"
                or job.get("run_id") != run.name
                or job.get("decomposition_id") != key
                or root.get("instance_id") != iid
            ):
                continue
            for r in job["items"]:
                if (
                    r["status"] == "ready"
                    and r["asset_id"] == root.get("native3d_source_asset_id")
                    and r["source_sha256"] == root.get("native3d_asset_sha256")
                    and r.get("instance_id", iid) == iid
                    and r["part_count"] > 0
                ):
                    approved[iid] = dict(
                        id=key,
                        root=roots[0],
                        source=r["source_sha256"],
                        asset_id=r["asset_id"],
                        sha256=r["assembled_sha256"],
                        count=r["part_count"],
                    )
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return approved


def assembly_members(binding, objects, receipt):
    """Recognize published members. Rebuilt support and added meshes stay measurable."""
    root = objects.get(receipt["root"])
    iid = binding["instance_id"]
    if (
        root is None
        or root.type != "EMPTY"
        or not root.get("native3d_segmented_assembly")
        or not root.get("native3d_is_root")
        or root.get("native3d_instance_id") != iid
        or not root.get("native3d_import_signature")
        or root.get("native3d_decomposition_request") != receipt["id"]
        or root.get("native3d_decomposition_id") != receipt["id"]
        or root.get("native3d_decomposition_sha256") != receipt["sha256"]
        or root.get("native3d_asset_sha256") != receipt["source"]
        or root.get("native3d_source_asset_id") != receipt["asset_id"]
    ):
        return frozenset()
    bound = set(binding["objects"])
    if root.name not in bound:
        return frozenset()
    members = {}
    replacement = False
    for child in root.children:
        k = child.get("native3d_part_id")
        if k is None and not child.get("native3d_decomposition_id"):
            if child.get("decomposition_role"):
                return frozenset()
            if (
                child.name in bound
                and child.type == "MESH"
                and not child.get("native3d_is_root")
                and child.get("native3d_instance_id") == iid
                and child.get("native3d_source_asset_id") == receipt["asset_id"]
                and not getattr(child, "hide_render", False)
                and len(getattr(getattr(child, "data", None), "polygons", ()))
            ):
                replacement = True
            continue
        if (
            child.name not in bound
            or child.type != "MESH"
            or child.get("native3d_is_root")
            or type(k) is not int
            or k in members
            or child.get("native3d_instance_id") != iid
            or child.get("native3d_decomposition_id") != receipt["id"]
            or child.get("native3d_source_asset_id") != receipt["asset_id"]
            or child.get("decomposition_role") != ("support" if k == 0 else "part")
        ):
            return frozenset()
        members[k] = child.name
    # Slot zero is the original support. Only its replacement is allowed
    # to be unnumbered. Every published movable part must still be present.
    first = 1 if replacement and 0 not in members else 0
    if set(members) != set(range(first, receipt["count"] + 1)):
        return frozenset()
    return frozenset(members.values())


def is_assembly(binding, objects, receipt):
    """True only when the entire binding qualifies for the fast path."""
    members = assembly_members(binding, objects, receipt)
    return bool(members) and set(binding["objects"]) == members | {receipt["root"]}
