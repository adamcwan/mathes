"""Validate exported meshes and verify their Blender assembly."""

import json
import time
from pathlib import Path as P

import numpy as np
import bmesh
import bpy


def scan(folder, parts):
    textures = ["tex0.png", "cap_color.png", "repair.png"]
    pieces = []
    info = {}
    native = {}
    for k, o in sorted(parts.items()):
        me = o.data
        me.calc_loop_triangles()
        n = len(me.loop_triangles)
        loops = np.empty(3 * n, "i")
        me.loop_triangles.foreach_get("loops", loops)
        loops = loops.reshape(-1, 3)
        vi = np.empty(3 * n, "i")
        me.loop_triangles.foreach_get("vertices", vi)
        vi = vi.reshape((-1, 3))
        pos = np.empty(3 * len(me.vertices), "f")
        me.vertices.foreach_get("co", pos)
        mids = np.empty(n, "i")
        me.loop_triangles.foreach_get("material_index", mids)
        M = np.array(o.matrix_world, "f")
        p = pos.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        tri = p[vi]
        native["v" + str(k)] = p
        native["f" + str(k)] = vi
        vn = np.empty(3 * len(me.loops), "f")
        me.corner_normals.foreach_get("vector", vn)
        nor = vn.reshape(-1, 3)[loops] @ np.linalg.inv(M[:3, :3])
        uv = np.zeros((len(me.loops), 2), "f")
        if me.uv_layers.active:
            me.uv_layers.active.data.foreach_get("uv", uv.ravel())
        style = np.zeros((n, 3, 4), "f")
        for j in np.unique(mids):
            mat = me.materials[j]
            nt = mat.node_tree
            node = next(a for a in nt.nodes if a.type == "BSDF_PRINCIPLED")
            links = node.inputs["Base Color"].links
            if links:
                node = links[0].from_node
                assert node.type == "TEX_IMAGE"
                name = (
                    node.image.filepath.replace(chr(92), "/").rsplit("/", 1)[-1]
                    or node.image.name
                )
                if j == 0 and not mat.name.startswith("Recovered grain"):
                    idx = 0
                elif name.startswith("cap_color"):
                    idx = 1
                elif name.startswith("repair."):
                    idx = 2
                elif name.startswith("strip"):
                    if name not in textures:
                        textures.append(name)
                    idx = 1 + textures.index(name)
                else:
                    raise ValueError(name)
            else:
                idx = 3
                x = np.array(node.inputs["Base Color"].default_value[:3])
                style[mids == j, :, :3] = np.where(
                    x < 0.0031308,
                    x * 12.92,
                    1.055 * np.maximum(0, x) ** (1 / 2.4) - 0.055,
                )
            style[mids == j, :, 3] = idx
        pieces.append(np.concatenate([tri, nor, uv[loops], style], axis=2))
        info[k] = dict(faces=n, source=int(np.sum(style[:, 0, 3] == 0)))
    joined = np.concatenate(pieces)
    assert np.isfinite(joined).all()
    np.save(folder / "reopened.npy", joined)
    np.savez(folder / "connectivity.npz", **native)
    (folder / "shader.json").write_text(
        json.dumps(dict(parts=info, textures=textures), indent=1)
    )


def check(folder):
    folder = P(folder).resolve()
    t = time.perf_counter()
    bpy.ops.wm.open_mainfile(
        filepath=str(folder / "assembled.blend"), load_ui=False, use_scripts=False
    )
    root = bpy.data.objects["N3D_ROOT"]
    a = json.loads((folder / "built.json").read_text())
    parts = {
        ob["native3d_part_id"]: ob
        for ob in root.children_recursive
        if ob.type == "MESH"
    }
    assert set(parts) == set(map(int, a["parts"])) and len(
        set(o.data for o in parts.values())
    ) == len(parts)
    assert set(parts) == {0, *a["moved_ok"]} and not a["failures"] and not a["nfail"]
    assert all(
        ob.parent == root
        and not ob.get("native3d_instance_id")
        and not root.get("native3d_instance_id")
        for ob in parts.values()
    )
    triangles = []
    report = {}
    unpacked = set()
    for k, o in parts.items():
        me = o.data
        bm = bmesh.new()
        bm.from_mesh(me)
        err = sum(not e.is_manifold for e in bm.edges)
        flip = sum(not e.is_contiguous for e in bm.edges)
        vol = bm.calc_volume(signed=True)
        bm.free()
        for mat in me.materials:
            if not mat or not mat.node_tree:
                continue
            for n in mat.node_tree.nodes:
                if (
                    n.type == "TEX_IMAGE"
                    and n.image
                    and n.image.source == "FILE"
                    and not n.image.packed_file
                ):
                    unpacked.add(n.image.name)
        v = np.empty(3 * len(me.vertices), "f")
        me.vertices.foreach_get("co", v)
        M = np.array(o.matrix_world)
        xyz = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        assert np.isfinite(xyz).all()
        me.calc_loop_triangles()
        f = np.empty(3 * len(me.loop_triangles), "i")
        me.loop_triangles.foreach_get("vertices", f)
        triangles.append(xyz[f].astype("f"))
        report[k] = dict(
            open_edges=err,
            orientation_errors=flip,
            volume=vol,
            review=o.get("inspection") == "review",
            faces=len(f) // 3,
        )

    scan(folder, parts)
    np.save(folder / "assembly_world.npy", np.concatenate(triangles))
    bpy.ops.wm.open_mainfile(
        filepath=str(folder / "support.blend"), load_ui=False, use_scripts=False
    )
    assert len([o for o in bpy.context.scene.objects if o.type == "MESH"]) == 1
    summary = dict(
        parts=report,
        unpacked_images=list(unpacked),
        reopen_s=time.perf_counter() - t,
        volume_delta=sum(row["volume"] for row in report.values()) / a["source_volume"]
        - 1,
    )
    (folder / "reopen.json").write_text(json.dumps(summary, indent=1))
    bad = [
        k
        for k, row in report.items()
        if row["open_edges"] or row["orientation_errors"] or row["volume"] <= 0
    ]
    print(
        "REOPEN",
        folder.parent.name,
        len(report) - 1,
        "bad",
        bad,
        "unpacked",
        len(unpacked),
        flush=True,
    )
    assert not bad and not unpacked
