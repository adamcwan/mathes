import json
import sys
import time
from pathlib import Path as P

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(P(__file__).resolve().parent))
from blender_io.mount_blender import empty, wrap

bpy.context.preferences.filepaths.save_version = 0


def pack(d, prefix="parts"):
    t = time.perf_counter()
    d = P(d).resolve()
    folder = d / prefix
    stats = json.loads((folder / "checked.json").read_text())
    spec = json.loads((d / "spec.json").read_text())
    sys.path.insert(0, str(P(__file__).resolve().parent))
    from blender_io.mount_blender import load_asset

    load_asset(d)
    root = bpy.data.objects[spec["root_object"]]
    obj = next(o for o in root.children_recursive if o.type == "MESH")
    mat = obj.data.materials[0]
    cap = mat.copy()
    cap.name = "Cut surfaces | local interpolation"
    for node in cap.node_tree.nodes:
        if node.type != "TEX_IMAGE":
            continue
        targets = [e.to_node.type for out in node.outputs for e in out.links]
        if "NORMAL_MAP" in targets:
            for out in node.outputs:
                for e in list(out.links):
                    cap.node_tree.links.remove(e)
            continue
        kind = (
            "color"
            if any(
                e.to_socket.name == "Base Color"
                for out in node.outputs
                for e in out.links
            )
            else "mr"
        )
        im = bpy.data.images.load(str(folder / f"cap_{kind}.png"))
        if kind == "mr":
            im.colorspace_settings.name = "Non-Color"
        im.pack()
        node.image = im
    for node in cap.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            for e in list(node.inputs["Normal"].links):
                cap.node_tree.links.remove(e)
    coll = obj.users_collection[0]
    bpy.data.objects.remove(obj, do_unlink=True)
    root["native3d_segmented_assembly"] = True
    root["native3d_is_root"] = True
    root.pop("native3d_instance_id", None)
    root["native3d_source_asset_id"] = spec["asset_id"]
    parts = {}
    for k in sorted(map(int, stats["parts"])):
        meta = stats["parts"][str(k)]
        info = np.load(folder / f"final{k}.npz")
        v = info["v"]
        f = info["f"]
        ct = (v.min(0) + v.max(0)) * 0.5
        ct[2] = v[:, 2].min()
        uv = info["uv"]
        norm = info["n"]
        caps = info["cap"]
        name = f"{spec['asset_id']}__{meta['category']}__{k:03d}"
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(v))
        me.vertices.foreach_set("co", (v - ct).ravel())
        me.loops.add(f.size)
        me.loops.foreach_set("vertex_index", f.astype("i").ravel())
        me.polygons.add(len(f))
        me.polygons.foreach_set("loop_start", np.arange(len(f), dtype="i") * 3)
        me.update(calc_edges=True)
        me.materials.append(mat)
        me.materials.append(cap)
        me.polygons.foreach_set("material_index", caps.astype("i"))
        uvLayer = me.uv_layers.new(name="UVMap")
        uvLayer.data.foreach_set("uv", uv.ravel())
        me.polygons.foreach_set("use_smooth", np.ones(len(f), "?"))
        me.normals_split_custom_set(norm.reshape((-1, 3)).tolist())
        ob = bpy.data.objects.new(name, me)
        coll.objects.link(ob)
        ob.parent = root
        ob.matrix_world = __import__("mathutils").Matrix.Translation(Vector(ct))
        ob["native3d_is_root"] = False
        ob["native3d_source_asset_id"] = spec["asset_id"]
        ob["native3d_part_id"] = k
        ob["category"] = meta["category"]
        ob["repaired_triangles"] = int(caps.sum())
        parts[k] = ob
    bpy.context.view_layer.update()
    wrap(folder, root, parts, stats)
    matrices = {k: np.array(o.matrix_world) for k, o in parts.items()}
    passes = []
    for k, ob in parts.items():
        if not k:
            continue
        old = ob.matrix_basis.copy()
        ob.location.x += 0.125
        ob.rotation_euler.z += 0.29
        bpy.context.view_layer.update()
        delta = max(
            np.abs(np.array(o.matrix_world) - matrices[i]).max()
            for i, o in parts.items()
            if i != k
        )
        moved = abs(ob.matrix_world.translation.x - matrices[k][0, 3])
        if delta < 1e-5 and abs(moved - 0.125) < 1e-5:
            passes.append(k)
        ob.matrix_basis = old
        bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(
        filepath=str(folder / "assembled.blend"), compress=False
    )
    empty(folder, root)
    stats["moved_ok"] = passes
    stats["pack_s"] = time.perf_counter() - t
    (folder / "built.json").write_text(json.dumps(stats, indent=1))
    from blender_io.blender_qa import check

    check(folder)
    print("BUILT", d.name, len(parts) - 1, len(passes), stats["pack_s"], flush=True)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :]
    for arg in args:
        pack(*arg.rsplit(":", 1))
