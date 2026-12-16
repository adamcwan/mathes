"""Load asset packages and build editable Blender hierarchies."""

import bpy
import numpy as np
from mathutils import Matrix, Vector


def load_asset(d):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(str(d / "original.blend"), link=False) as (src, dst):
        if "N3D_ASSET" not in src.collections:
            raise ValueError("Missing asset")
        dst.collections = ["N3D_ASSET"]
    bpy.context.scene.collection.children.link(dst.collections[0])
    bpy.context.view_layer.update()


def material(name, rgb):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1)
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*rgb, 1)
    bs.inputs["Roughness"].default_value = 0.53
    return mat


def fit(folder, ob, stats):
    if stats.get("use_local"):
        patch = np.load(folder / "patch.npz")
        a = np.load(folder / "final0.npz")
        hit = patch["mask"]
        uv = a["uv"].copy()
        uv[hit] = patch["uv"][hit]
        mat = material("Local repair", (0.2, 0.2, 0.2))
        nt = mat.node_tree
        tex = nt.nodes.new("ShaderNodeTexImage")
        im = bpy.data.images.load(str(folder / "repair.png"))
        im.pack()
        tex.image = im
        nt.links.new(
            tex.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"]
        )
        me = ob.data
        idx = len(me.materials)
        me.materials.append(mat)
        me.uv_layers.active.data.foreach_set("uv", uv.ravel())
        me.polygons.foreach_set("material_index", np.where(hit, idx, 0).astype("i"))
        me.polygons.foreach_set("use_smooth", np.ones(len(hit), "?"))
        me.normals_split_custom_set(a["n"].reshape((-1, 3)).tolist())
        ob["repair_mode"] = "local"
        ob["original_shader_area_fraction"] = stats["local_finish"]["source_area_kept"]
        return
    if not stats.get("repairs"):
        return
    rec = stats["repairs"][0]
    kind = rec["kind"]
    if stats["refitted"]:
        a = np.load(folder / "frame.npz")
        v = a["v"]
        f = a["f"]
        mesh = bpy.data.meshes.new("Fitted support")
        mesh.from_pydata(v.tolist(), [], f.tolist())
        mesh.update()
        ob.data = mesh
        ob.matrix_world = Matrix.Identity(4)
        ob["repaired_triangles"] = 0
        if kind == "strips":
            h = np.array(rec["strips"])
            tri = v[f]
            norm = np.abs(
                np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            ).argmax(1)
            uv = np.zeros((len(f), 3, 2), "f")
            mt = np.zeros(len(f), "i")
            for j in range(len(h)):
                mat = material("Recovered grain %d" % j, [0.14, 0.08, 0.06])
                nodes = mat.node_tree.nodes
                node = nodes.new("ShaderNodeTexImage")
                node.location = (-510, 150)
                im = bpy.data.images.load(str(folder / ("strip%d.png" % j)))
                im.pack()
                node.image = im
                mat.node_tree.links.new(
                    node.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"]
                )
                mesh.materials.append(mat)
            for j, t in enumerate(tri):
                c = t.mean(0)
                n = norm[j]
                q = np.argmin(abs(0.5 * (h[:, 1] + h[:, 3]) - c[1]))
                mt[j] = q
                x = 0 if n != 0 else 2
                if n == 1 and any(
                    a <= c[0] <= b and p <= c[1] <= r for a, p, b, r in rec["posts"]
                ):
                    x = 2
                y = 3 - x - n
                uv[j, :, 0] = (t[:, x] - h[q, 0]) / (h[q, 2] - h[q, 0])
                uv[j, :, 1] = (t[:, y] - h[q, 1]) / (h[q, 3] - h[q, 1])
            lay = mesh.uv_layers.new(name="UVMap")
            lay.data.foreach_set("uv", uv.ravel())
            mesh.polygons.foreach_set("material_index", mt)
            bpy.context.view_layer.objects.active = ob
            ob.select_set(True)
            m = ob.modifiers.new("Subtle bevel", "BEVEL")
            m.width = float(np.ptp(v, axis=0).max()) * 0.001
            m.segments = 3
            m.harden_normals = True
            m.angle_limit = 0.54
            bpy.ops.object.modifier_apply(modifier=m.name)
        else:
            mesh.materials.append(material("Measured finish", rec["rgb"]))
            if kind == "profile":
                mesh.polygons.foreach_set(
                    "use_smooth", np.ones(len(mesh.polygons), "?")
                )
            if kind == "post_frame":
                for c in rec["colors"][1:]:
                    mesh.materials.append(material("Measured panel", c))
                center = v[f].mean(1)
                idx = np.zeros(len(f), "i")
                idx[center[:, 2] >= rec["top"] - rec["veneer"]] = 1
                idx[center[:, 2] > rec["top"] + 0.0001] = 2
                mesh.polygons.foreach_set("material_index", idx)
            if kind in ("grid", "post_frame"):
                bpy.context.view_layer.objects.active = ob
                ob.select_set(True)
                m = ob.modifiers.new("Softened frame", "BEVEL")
                m.width = float(np.ptp(v, axis=0).max()) * 0.00082
                m.segments = 3
                m.harden_normals = True
                m.angle_limit = 0.54
                bpy.ops.object.modifier_apply(modifier=m.name)
    else:
        a = np.load(folder / "final0.npz")
        T = a["v"][a["f"]]
        C = T.mean(1)
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-14)
        mat = material("Clean support finish", rec["rgb"])
        idx = len(ob.data.materials)
        ob.data.materials.append(mat)
        polys = a["cap"].astype("i")
        for q in stats["paint"]:
            sz = np.ptp(a["v"], axis=0).max()
            new_index = idx
            if "tint" in q:
                new_index = len(ob.data.materials)
                ob.data.materials.append(material("Zone finish", q["tint"]))
            if q.get("region") == "inside":
                ok = (
                    (C > np.array(q["low"]) - 0.0028 * sz)
                    & (C < np.array(q["high"]) + 0.0028 * sz)
                ).all(1)
                polys[ok] = new_index
                continue
            k = q["axis"]
            ok = (abs(C[:, k] - q["level"]) < q.get("extent", sz * 0.00125)) & (
                n[:, k] > (-0.5 if "extent" in q else 0.8)
            )
            for j in range(3):
                if k != j:
                    ok &= (C[:, j] > q["low"][j] - 0.01 * sz) & (
                        C[:, j] < q["high"][j] + 0.01 * sz
                    )
            polys[ok] = new_index
        ob.data.polygons.foreach_set("material_index", polys)


def wrap(folder, root, parts, stats):
    fit(folder, parts[0], stats)
    for key, ob in parts.items():
        ob["decomposition_role"] = "support" if key == 0 else "part"
        if not key:
            continue
        x = stats["parts"][str(key)]
        # Existing surfaces always use the original shader. Even deep concavities may be visible.
        q = np.load(folder / f"final{key}.npz")
        m = np.empty(len(ob.data.polygons), "i")
        ob.data.polygons.foreach_get("material_index", m)
        assert np.array_equal(m, q["cap"]) and not np.any(m[q["visible"] != 0])
        ob["protected_source_faces"] = x["preserved_triangles"]
        ob["cap_area_fraction"] = x["area_fill"]
        ob["inspection"] = (
            "review"
            if x.get("review")
            or x["area_fill"] > 0.42
            or x["category"].endswith("group")
            else "candidate"
        )
        if "offset" in x:
            ob.location += Vector(x["offset"])
    bpy.context.view_layer.update()
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            sp = area.spaces.active
            sp.shading.type = "SOLID"
            sp.shading.color_type = "TEXTURE"
            sp.overlay.show_overlays = False
            sp.clip_start = 0.001
            sp.clip_end = 500
            points = np.array(
                [
                    o.matrix_world @ Vector(p)
                    for o in parts.values()
                    for p in o.bound_box
                ]
            )
            extent = np.ptp(points, axis=0)
            sp.region_3d.view_location = Vector((points.min(0) + points.max(0)) * 0.5)
            sp.region_3d.view_distance = float(max(extent[0] * 1.57, extent[2] * 2.4))
            sp.region_3d.view_rotation = Vector((0.85, -4, -0.95)).to_track_quat(
                "-Z", "Y"
            )
            sp.region_3d.view_perspective = "ORTHO"


def empty(folder, root):
    for o in list(root.children_recursive):
        if o.get("native3d_part_id", 0) != 0:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "support.blend"), compress=False)
