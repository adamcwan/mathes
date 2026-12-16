"""Reopen the published Blender file and measure its actual post-modifier meshes."""

import json
import time
from pathlib import Path as P

import bmesh
import bpy
import numpy as np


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
    from exportcheck import scan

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
