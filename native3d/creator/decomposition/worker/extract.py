"""Read the immutable package in factory Blender. Only accept the supported UV layout."""

import sys
from pathlib import Path

import bpy
import numpy as np


def array(items, key, width, dtype="f"):
    data = np.empty(len(items) * width, dtype)
    items.foreach_get(key, data)
    return data.reshape(-1, width)


def extract(d):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blender_io.mount_blender import load_asset

    load_asset(d)
    root = bpy.data.objects["N3D_ROOT"]
    pkg = bpy.data.collections["N3D_ASSET"]
    meshes = [o for o in pkg.all_objects if o.type == "MESH"]
    if (
        len(meshes) != 1
        or meshes[0] not in root.children_recursive
        or not np.allclose(np.array(root.matrix_world), np.eye(4), atol=1e-5)
    ):
        raise ValueError("Expected one normalized mesh")
    obj = meshes[0]
    m = obj.data
    if obj.modifiers or m.shape_keys or not m.uv_layers.active or len(m.materials) != 1:
        raise ValueError("Requires a static, single-material UV mesh")
    m.calc_loop_triangles()
    v = array(m.vertices, "co", 3)
    f = array(m.loop_triangles, "vertices", 3, "i")
    loops = array(m.loop_triangles, "loops", 3, "i")
    uv = array(m.uv_layers.active.data, "uv", 2)[loops]
    n = array(m.corner_normals, "vector", 3)[loops]
    M = np.array(obj.matrix_world)
    v = v @ M[:3, :3].T + M[:3, 3]
    n = n @ np.linalg.inv(M[:3, :3])
    n /= np.linalg.norm(n, axis=-1, keepdims=True).clip(1e-6)
    np.savez(d / "raw.npz", v=v.astype("f"), f=f, n=n.astype("f"), uv=uv, M=M)
    for node in m.materials[0].node_tree.nodes:
        if node.type != "TEX_IMAGE" or not node.image or not node.image.packed_file:
            continue
        targets = [e for out in node.outputs for e in out.links]
        if any(e.to_socket.name == "Base Color" for e in targets):
            index = 0
        elif any(
            e.to_node.type in ("SEPRGB", "SEPARATE_COLOR")
            or e.to_socket.name in ("Roughness", "Metallic")
            for e in targets
        ):
            index = 1
        else:
            continue
        (d / f"tex{index}.png").write_bytes(node.image.packed_file.data)
    if not (d / "tex0.png").is_file():
        raise ValueError("Expected packed base color texture")


if __name__ == "__main__":
    extract(Path(sys.argv[sys.argv.index("--") + 1]).resolve())
