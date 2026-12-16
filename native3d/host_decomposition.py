"""Host-only optional conversion of an imported asset to editable children.

No service, dependency on ML libraries, scene save or waiting. The original root
is the stable instance. Children are in package coordinates, never world coordinates.
"""

import hashlib
import re
from pathlib import Path

from native3d.runtime.storage import digest, read
from native3d.creator.decomposition.revisions import resolve


def _receipt(index_path):
    path = Path(index_path).resolve()
    data = read(path, {})
    if (
        data.get("schema_version") != "native3d_decomposition.v1"
        or path.name != "index.json"
        or path.parent.parent.name != "decompositions"
        or path.parent.name != data.get("decomposition_id")
        or not re.fullmatch("D[0-9a-f]{24}", path.parent.name)
        or data.get("run_id") != path.parent.parent.parent.name
    ):
        raise ValueError("E_DECOMPOSITION_INDEX")
    return data


def get_ready_decompositions(index_path):
    """Read one atomic snapshot. Pending and retained items are never candidates."""
    return [r for r in _receipt(index_path)["items"] if r["status"] == "ready"]


def _signature(root):
    """Fingerprint descendants in local space. Root pose and root-level editing stay independent."""
    import numpy as np

    h = hashlib.sha256()

    def add(*values):
        h.update(repr(values).encode("utf8"))

    def array(data, field, width, dtype="f"):
        x = np.empty(len(data) * width, dtype)
        data.foreach_get(field, x)
        h.update(x.tobytes())

    def sockets(node):
        for socket in node.inputs:
            v = getattr(socket, "default_value", None)
            add(
                socket.identifier,
                tuple(v) if hasattr(v, "__iter__") and not isinstance(v, str) else v,
            )

    add(
        root.get("native3d_instance_id"),
        root.get("native3d_import_signature"),
        root.get("native3d_source_asset_id"),
        root.get("native3d_members_json"),
    )
    for o in sorted(root.children_recursive, key=lambda x: x.name):
        if (
            o.type not in ("MESH", "EMPTY")
            or o.modifiers
            or o.constraints
            or o.animation_data
            or o.library
            or o.instance_collection
            or o.get("native3d_instance_id") != root.get("native3d_instance_id")
            or o.get("native3d_is_root")
            or o.hide_render
            or o.hide_viewport
            or len(o.users_collection) != 1
        ):
            raise ValueError("Unmanaged descendant")
        add(
            o.name,
            o.type,
            o.parent.name if o.parent != root else "",
            o.color[:],
            sorted(c.name for c in o.users_collection),
            o.get("native3d_source_asset_id"),
        )
        for mat in (o.matrix_basis, o.matrix_parent_inverse):
            add(np.round(np.array(mat), 5).tolist())
        if o.type != "MESH":
            continue
        mesh = o.data
        if mesh.shape_keys or mesh.animation_data:
            raise ValueError("Animated mesh")
        add(mesh.name, len(mesh.vertices), len(mesh.polygons), len(mesh.loops))
        array(mesh.vertices, "co", 3)
        array(mesh.loops, "vertex_index", 1, "i")
        array(mesh.polygons, "material_index", 1, "i")
        array(mesh.polygons, "loop_total", 1, "i")
        array(mesh.polygons, "use_smooth", 1, "?")
        for uv in mesh.uv_layers:
            add(uv.name, uv.active_render)
            array(uv.data, "uv", 2)
        for slot in o.material_slots:
            m = slot.material
            if not m:
                raise ValueError("Missing material")
            add(m.name, m.diffuse_color[:], m.use_nodes)
            nt = m.node_tree
            if not nt:
                continue
            if nt.animation_data:
                raise ValueError("Animated material")
            for node in sorted(nt.nodes, key=lambda x: x.name):
                add(node.name, node.type, node.mute)
                sockets(node)
                image = getattr(node, "image", None)
                if image:
                    if image.is_dirty or not image.packed_file:
                        raise ValueError("Edited texture")
                    add(image.name, image.colorspace_settings.name)
                    h.update(image.packed_file.data)
            add(
                sorted(
                    (
                        l.from_node.name,
                        l.from_socket.identifier,
                        l.to_node.name,
                        l.to_socket.identifier,
                    )
                    for l in nt.links
                )
            )
    return h.hexdigest()


def enroll(root, asset_index, index_path):
    """Only freshly imported originals are eligible. Optional failure never aborts the import."""
    try:
        job = _receipt(index_path)
        if Path(job["source_index"]).resolve() != Path(asset_index).resolve():
            return
        (row,) = [
            r
            for r in job["items"]
            if r["asset_id"] == root.get("native3d_source_asset_id")
            and r["source_sha256"] == root.get("native3d_asset_sha256")
        ]
        stamp = _signature(root)
        if row.get("source_revision"):
            if (
                root.get("native3d_prepared_revision") != row["source_revision"]
                or root.get("native3d_instance_id") != row["instance_id"]
            ):
                return False
            source = resolve(asset_index, row, {"sha256": row["source_sha256"]})
            if stamp != source["stamp"]:
                return False
        root["native3d_decomposition_request"] = job["decomposition_id"]
        root["native3d_decomposition_original"] = stamp
        return True
    except Exception:
        return


def _swap(root, row, job):
    import bpy
    from mathutils import Matrix

    iid = root["native3d_instance_id"]
    if root.get("native3d_segmented_assembly"):
        return "already_applied"
    if (
        root.get("native3d_decomposition_request") != job["decomposition_id"]
        or root.get("native3d_asset_sha256") != row["source_sha256"]
        or root.get("native3d_asset_version") != row["source_version"]
        or not root.get("native3d_import_signature")
        or root.type != "EMPTY"
        or len(root.users_collection) != 1
    ):
        return "source_mismatch"
    try:
        if _signature(root) != root.get("native3d_decomposition_original"):
            return "edited"
    except Exception:
        return "edited"
    old = list(root.children_recursive)
    target = root.users_collection[0]
    if not old or any(
        o.users_collection[0] != target or o.mode != "OBJECT" for o in old
    ):
        return "edited"
    # Imported objects can be used by additional host geometry via parenting or constraints.
    # Preserve all manually created dependencies instead of unlinking references.
    users = bpy.data.user_map(subset=set(old))
    if any(
        set(refs) - set(old) - {target, root, bpy.context.scene}
        for refs in users.values()
    ):
        return "in_use"
    kinds = ("objects", "collections", "meshes", "materials", "images", "node_groups")
    before = {k: set(getattr(bpy.data, k)) for k in kinds}
    attrs = (
        "native3d_segmented_assembly",
        "native3d_decomposition_id",
        "native3d_decomposition_sha256",
    )
    try:
        with bpy.data.libraries.load(row["assembled_path"], link=False) as (src, dst):
            if "N3D_ASSET" not in src.collections:
                raise ValueError("Missing assembly")
            dst.collections = ["N3D_ASSET"]
        coll = dst.collections[0]
        objs = list(coll.all_objects)
        (proto,) = [
            o for o in objs if o.get("native3d_segmented_assembly") and o.parent is None
        ]
        parts = [o for o in objs if o.type == "MESH"]
        if (
            len(parts) != row["part_count"] + 1
            or sorted(o.get("native3d_part_id", -1) for o in parts)
            != list(range(len(parts)))
            or any(
                o.parent != proto or o.get("native3d_instance_id") or o.data is None
                for o in parts
            )
        ):
            raise ValueError("Incomplete assembly")
        for o in parts:
            k = o["native3d_part_id"]
            local = o.matrix_parent_inverse @ o.matrix_basis
            o.name = f"{iid[:22]}__{o.get('category', 'part')[:30]}__{k:03d}"
            o.parent = root
            o.matrix_parent_inverse = Matrix.Identity(4)
            o.matrix_basis = local
            o["native3d_instance_id"] = iid
            o["native3d_source_asset_id"] = row["asset_id"]
            o["native3d_is_root"] = False
            o["native3d_decomposition_id"] = job["decomposition_id"]
            target.objects.link(o)
        bpy.context.view_layer.update()
        root[attrs[0]] = True
        root[attrs[1]] = job["decomposition_id"]
        root[attrs[2]] = row["assembled_sha256"]
        # Commit after the entire replacement is bound. Never recreate the root.
        remove = (set(bpy.data.objects) - before["objects"] - set(parts)) | set(old)
        bpy.data.batch_remove(
            ids=list(remove | (set(bpy.data.collections) - before["collections"]))
        )
    except Exception:
        for attr in attrs:
            if attr in root:
                del root[attr]
        for k in kinds:
            data = getattr(bpy.data, k)
            for x in set(data) - before[k]:
                data.remove(x, do_unlink=True)
        raise
    return "applied"


def apply_ready_decompositions(index_path, instance_ids=None):
    """Replace only unchanged enrolled instances. Use before saving a snapshot for normal verification."""
    import bpy

    try:
        job = _receipt(index_path)
        base = Path(index_path).resolve().parent.parent
        rows = {r["asset_id"]: r for r in job["items"] if r["status"] == "ready"}
        if not job.get("decomposition_id"):
            raise ValueError("Missing decomposition id")
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return [dict(status="retained", reason="receipt_unavailable")]
    selected = set(instance_ids) if instance_ids is not None else None
    result = []
    if not rows:
        return result
    checked = {}
    roots = [
        o
        for o in bpy.context.scene.objects
        if o.get("native3d_is_root") and o.get("native3d_instance_id")
    ]
    for root in roots:
        iid = root["native3d_instance_id"]
        if selected is not None and iid not in selected:
            continue
        key = root.get("native3d_source_asset_id")
        if (
            key not in rows
            or root.get("native3d_decomposition_request") != job["decomposition_id"]
        ):
            continue
        row = rows[key]
        if row.get("source_revision") and (
            iid != row.get("instance_id")
            or root.get("native3d_prepared_revision") != row["source_revision"]
        ):
            result.append(dict(instance_id=iid, asset_id=key, status="source_mismatch"))
            continue
        try:
            if key not in checked:
                path = Path(row["assembled_path"]).resolve()
                source = read(Path(job["source_index"]), {})
                candidates = [
                    a
                    for a in source.get("assets", [])
                    if a["asset_id"] == key and a.get("quality_status") == "keep"
                ]
                checked[key] = (
                    len(candidates) == 1
                    and candidates[0]["sha256"] == row["source_sha256"]
                    and str(candidates[0].get("version") or "") == row["source_version"]
                    and digest(Path(candidates[0]["blend_path"]))
                    == row["source_sha256"]
                    and (
                        not row.get("source_revision")
                        or resolve(job["source_index"], row, candidates[0])["stamp"]
                        == root.get("native3d_decomposition_original")
                    )
                    and path.is_relative_to(base)
                    and digest(path) == row["assembled_sha256"]
                )
            if not checked[key]:
                state = "source_or_result_changed"
            elif sum(o.get("native3d_instance_id") == iid for o in roots) != 1:
                state = "ambiguous"
            else:
                state = _swap(root, row, job)
        except Exception as exc:
            state = "retained_" + type(exc).__name__
        result.append(dict(instance_id=iid, asset_id=key, status=state))
    bpy.context.view_layer.update()
    return result
