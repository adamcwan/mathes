"""Local, opt-in Blender edits for static Creator packages. No service or ML imports."""

import hashlib
from pathlib import Path

from native3d.runtime.storage import digest, read


def _mesh(root):
    (ob,) = [obj for obj in root.children_recursive if obj.type == "MESH"]
    if ob.mode != "OBJECT" or ob.modifiers or ob.data.shape_keys or ob.library:
        raise ValueError("Expected a static mesh in object mode")
    return ob


def _regions(mesh):
    import numpy as np

    mesh.calc_loop_triangles()
    v = np.empty((len(mesh.vertices), 3), "f")
    f = np.empty((len(mesh.loop_triangles), 3), "i")
    mesh.vertices.foreach_get("co", v.ravel())
    mesh.loop_triangles.foreach_get("vertices", f.ravel())
    if not len(f) or not np.isfinite(v).all():
        raise ValueError("Invalid source geometry")
    # Weld exact coincidences for connectivity only. Do not destroy UV seams.
    pos, rev = np.unique(v, axis=0, return_inverse=True)
    faces = rev.ravel()[f]
    edges = np.vstack((faces[:, :2], faces[:, 1:], faces[:, ::2]))
    a, b = np.sort(edges, axis=1).T
    labels = np.arange(len(pos))
    while True:
        la, lb = labels[a], labels[b]
        diff = la != lb
        if not diff.any():
            break
        np.minimum.at(
            labels, np.maximum(la[diff], lb[diff]), np.minimum(la[diff], lb[diff])
        )
        labels = labels[labels]
    groups = labels[faces[:, 0]]
    counts = np.bincount(groups)
    key = hashlib.sha256(v.tobytes() + f.tobytes()).hexdigest()
    parts = []
    ids = {}
    for k in np.argsort(-counts)[:128]:
        if not counts[k]:
            break
        idx = np.unique(f[groups == k])
        name = key[:12] + "-" + str(k)
        ids[name] = idx
        parts.append(
            dict(
                component_id=name,
                triangles=int(counts[k]),
                vertices=len(idx),
                lo=v[idx].min(0).tolist(),
                hi=v[idx].max(0).tolist(),
            )
        )
    oriented = np.vstack((faces[:, :2], faces[:, 1:], faces[:, [2, 0]]))
    _, mapping, n = np.unique(
        a.astype("int64") * len(pos) + b, return_counts=True, return_inverse=True
    )
    balance = np.bincount(
        mapping.ravel(), weights=np.where(oriented[:, 0] < oriented[:, 1], 1, -1)
    )
    tri = v[f].astype("d")
    volume = float(np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6)
    return dict(
        components=parts,
        component_count=int((counts > 0).sum()),
        fingerprint=key,
        open_edges=int((n == 1).sum()),
        nonmanifold_edges=int((n > 2).sum()),
        winding_errors=int(((n == 2) & (balance != 0)).sum()),
        volume=volume,
        uv=bool(mesh.uv_layers.active),
        materials=len(mesh.materials),
    ), ids


def inspect_asset_geometry(root):
    """Report bounds in mesh-local coordinates and component IDs valid for this edit only."""
    return _regions(_mesh(root).data)[0]


def _commit(ob, candidate, *, closed=False):
    import bpy

    try:
        candidate.update()
        audit, _ = _regions(candidate)
        if closed and (
            audit["open_edges"]
            or audit["nonmanifold_edges"]
            or audit["winding_errors"]
            or audit["volume"] <= 0
        ):
            raise ValueError("Unclosed edit")
        if not audit["uv"] or audit["materials"] != 1:
            raise ValueError("Expected the original textured material")
        ob.data = candidate
        return audit
    except Exception:
        if not candidate.users:
            bpy.data.meshes.remove(candidate)
        raise


def extract_asset_components(root, component_ids, action="remove"):
    """Remove only reviewed, disconnected geometry. Fail closed on stale IDs."""
    import bmesh
    import numpy as np

    ob = _mesh(root)
    report, components = _regions(ob.data)
    ids = set(component_ids)
    if (
        action != "remove"
        or not ids
        or ids - components.keys()
        or len(ids) >= report["component_count"]
    ):
        raise ValueError("Expected a proper subset of current component IDs")
    cut = np.concatenate([components[key] for key in ids])
    bm = bmesh.new()
    try:
        bm.from_mesh(ob.data)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.verts[int(i)] for i in cut], context="VERTS")
        edited = ob.data.copy()
        bm.to_mesh(edited)
    finally:
        bm.free()
    return _commit(ob, edited)


def cut_asset_region(root, cutter):
    """Subtract a closed local cutter in world placement, preserving the source on failure."""
    import bpy

    ob = _mesh(root)
    if cutter == ob or cutter.type != "MESH" or cutter in root.children_recursive:
        raise ValueError("Use a separate temporary mesh cutter")
    cut, _ = _regions(cutter.data)
    if (
        any(cut[k] for k in ("open_edges", "nonmanifold_edges", "winding_errors"))
        or cut["volume"] <= 0
    ):
        raise ValueError("Cutter must be closed")
    modifier = ob.modifiers.new("Local trim", "BOOLEAN")
    try:
        modifier.object = cutter
        modifier.operation = "DIFFERENCE"
        modifier.solver = "EXACT"
        modifier.material_mode = "INDEX"
        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        candidate = bpy.data.meshes.new_from_object(
            ob.evaluated_get(deps), depsgraph=deps, preserve_all_data_layers=True
        )
    finally:
        ob.modifiers.remove(modifier)
    # An untextured cutter may add an empty slot. Keep only the reviewed
    # asset material, never textures imported from the temporary cutter.
    if len(ob.data.materials) == 1 and ob.data.materials[0] is not None:
        candidate.materials.clear()
        candidate.materials.append(ob.data.materials[0])
        for polygon in candidate.polygons:
            polygon.material_index = 0
    return _commit(ob, candidate, closed=True)


def repair_asset_surface(root, *, max_edges=32, preserve_visible_surfaces=True):
    """Try small boundary fills on a copy. Defer ambiguous/large repairs to the worker."""
    import bmesh

    ob = _mesh(root)
    audit = inspect_asset_geometry(root)
    if not preserve_visible_surfaces or not 3 <= max_edges <= 128:
        raise ValueError("Use bounded local repair")
    if not audit["open_edges"] or audit["nonmanifold_edges"]:
        return audit
    bm = bmesh.new()
    try:
        bm.from_mesh(ob.data)
        # UV seams are separate vertices in many imported packages.
        if sum(e.is_boundary for e in bm.edges) != audit["open_edges"]:
            return audit
        surface = sum(face.calc_area() for face in bm.faces)
        result = bmesh.ops.holes_fill(
            bm, edges=[e for e in bm.edges if e.is_boundary], sides=max_edges
        )
        added = set(result["faces"])
        if not added or sum(face.calc_area() for face in added) > surface * 0.005:
            return audit
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        uv = bm.loops.layers.uv.active
        if uv:
            for face in added:
                for loop in face.loops:
                    other = next(
                        (l for l in loop.vert.link_loops if l.face not in added), None
                    )
                    if other:
                        loop[uv].uv = other[uv].uv
        edited = ob.data.copy()
        bm.to_mesh(edited)
    finally:
        bm.free()
    return _commit(ob, edited, closed=True)


def prepare_decomposition_source(root, asset_index):
    """Freeze a single edited placement without baking its world transform. Returns an item."""
    import bpy
    from mathutils import Matrix
    from .host_decomposition import _signature
    from native3d.creator.decomposition.revisions import publish

    path = Path(asset_index).resolve()
    data = read(path)
    name = root.get("native3d_source_asset_id")
    (src,) = [x for x in data["assets"] if x["asset_id"] == name]
    if (
        not root.get("native3d_is_root")
        or root.get("native3d_segmented_assembly")
        or not root.get("native3d_import_signature")
        or src.get("quality_status") != "keep"
        or src["sha256"] != root.get("native3d_asset_sha256")
        or str(src["version"]) != root.get("native3d_asset_version")
        or digest(Path(src["blend_path"])) != src["sha256"]
    ):
        raise ValueError("Expected an imported Creator package")
    ob = _mesh(root)
    if not ob.data.uv_layers.active or len(ob.material_slots) != 1:
        raise ValueError("Expected one static UV mesh with a single material")
    bpy.context.view_layer.update()
    stamp = _signature(root)
    iid = root["native3d_instance_id"]
    if bpy.data.objects.get("N3D_ROOT") or bpy.data.collections.get("N3D_ASSET"):
        raise ValueError("Reserved package names in use")
    coll = bpy.data.collections.new("N3D_ASSET")
    anchor = bpy.data.objects.new("N3D_ROOT", None)
    copy = bpy.data.objects.new("Surface", ob.data)
    try:
        coll.objects.link(anchor)
        coll.objects.link(copy)
        copy.parent = anchor
        copy.matrix_parent_inverse = Matrix.Identity(4)
        copy.matrix_basis = root.matrix_world.inverted() @ ob.matrix_world
        manifest = dict(
            batch_id=data["batch_id"],
            asset_id=name,
            instance_id=iid,
            original=src["sha256"],
            stamp=stamp,
        )
        key = publish(
            path,
            manifest,
            lambda out: bpy.data.libraries.write(
                str(out), {coll}, fake_user=True, compress=False
            ),
        )
    finally:
        bpy.data.objects.remove(copy, do_unlink=True)
        bpy.data.objects.remove(anchor, do_unlink=True)
        bpy.data.collections.remove(coll)
    root["native3d_prepared_revision"] = key
    return dict(asset_id=name, instance_id=iid, source_revision=key)
