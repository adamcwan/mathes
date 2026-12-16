"""Serialize the actual material slots and triangles upon file reload, including fitted controls."""

import json

import numpy as np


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
