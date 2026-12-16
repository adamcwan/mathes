"""Immutable local-mesh preparation; transforms and contacts remain current.

Runs inside the existing Blender worker. No cached BVH objects or scene verdicts.
Keys come from actual vertex/topology arrays, never user-editable object tags.
"""
from pathlib import Path
import hashlib
import json
import os
import uuid
import numpy as np
from native3d.runtime.storage import digest, locked, read, write

VERSION = 'local_mesh_arrays.v2'


def settings(config):
    return dict((config or {}).get('mesh_cache') or {})


def _array(collection, name, width, dtype):
    result = np.empty(len(collection) * width, dtype=dtype)
    collection.foreach_get(name, result)
    return result.reshape((-1, width)) if width > 1 else result


def fingerprint(mesh):
    vertices = _array(mesh.vertices, 'co', 3, '<f4')
    loops = _array(mesh.loops, 'vertex_index', 1, '<i4')
    starts = _array(mesh.polygons, 'loop_start', 1, '<i4')
    totals = _array(mesh.polygons, 'loop_total', 1, '<i4')
    import bpy
    h = hashlib.sha256((VERSION+'|'+bpy.app.version_string).encode())
    for array in (vertices, loops, starts, totals):
        h.update(str(array.shape).encode()); h.update(array.tobytes())
    return h.hexdigest(), vertices


def build(mesh, vertices):
    mesh.calc_loop_triangles()
    faces = _array(mesh.loop_triangles, 'vertices', 3, '<i4')
    if not len(faces):
        return dict(vertices=vertices, faces=faces, closed=np.array(False))
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return dict(vertices=vertices, faces=faces, closed=np.array(bool(len(counts) and np.all(counts == 2))))


def _valid(data):
    v, f = data['vertices'], data['faces']
    return (v.ndim == 2 and v.shape[1] == 3 and f.ndim == 2 and f.shape[1] == 3
            and np.isfinite(v).all()
            and (not len(f) or (f.min() >= 0 and f.max() < len(v))))


def prepared(mesh, config, memory=None):
    key, vertices = fingerprint(mesh)
    if memory is not None and key in memory:
        return memory[key], {'hit': True, 'memory_hit': True, 'key': key}
    root = Path(config['root']) / key[:2] / key
    hit = False; data = None; failed = None
    try:
        with locked(root / 'entry.lock', timeout=float(config.get('lock_timeout_seconds', 2))):
            path = root / 'arrays.npz'
            try:
                receipt = read(root / 'receipt.json', {})
                if receipt.get('version') == VERSION and receipt.get('key') == key and path.is_file() and digest(path) == receipt.get('sha256'):
                    with np.load(path, allow_pickle=False) as saved:
                        data = {name: saved[name] for name in ('vertices', 'faces', 'closed')}
                    if not _valid(data): data = None
            except (OSError, ValueError, KeyError, EOFError):
                data = None
            hit = data is not None
            if not hit:
                data = build(mesh, vertices)
                temp = root / ('.' + uuid.uuid4().hex + '.npz')
                try:
                    np.savez(temp, **data)
                    checksum = digest(temp)
                    os.replace(temp, path)
                    write(root / 'receipt.json', {'version': VERSION, 'key': key, 'sha256': checksum})
                finally:
                    temp.unlink(missing_ok=True)
    except (OSError, ValueError, TimeoutError) as exc:
        failed = type(exc).__name__
        if data is None: data = build(mesh, vertices)
    if memory is not None: memory[key] = data
    return data, {'hit': hit, 'memory_hit': False, 'key': key, 'cache_error': failed}


def world_data(obj, depsgraph, config, memory=None):
    evaluated = obj.evaluated_get(depsgraph)
    # Anything with shape keys or modifiers uses a freshly evaluated mesh. The
    # resulting arrays are still reusable when their actual content is equal.
    dynamic = obj.type != 'MESH' or bool(obj.modifiers) or bool(getattr(obj.data, 'shape_keys', None))
    mesh = evaluated.to_mesh() if dynamic else obj.data
    if mesh is None: return None
    try:
        data, info = prepared(mesh, config, memory)
    finally:
        if dynamic: evaluated.to_mesh_clear()
    matrix = np.array(evaluated.matrix_world, dtype=np.float32)
    linear, translation = matrix[:3, :3], matrix[:3, 3]
    # mathutils multiplies float32 components, accumulates in double, and rounds
    # the vector back to float32. Preserve that order: a plain BLAS multiply
    # changes area weights enough to select different seeded sample triangles.
    vertices = ((data['vertices'][:,None,:] * linear[None,:,:]).astype(np.float64).sum(axis=2)
                + translation).astype(np.float32)
    triangles = vertices[data['faces']]
    centers = ((triangles[:,0] + triangles[:,1]) + triangles[:,2]) * np.float32(1/3)
    cross = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    # Vector.length sums float32 squared components in double precision.
    areas = np.sqrt((cross*cross).astype(np.float64).sum(axis=1)) * .5
    gram = linear.T @ linear
    scale2 = float(np.trace(gram) / 3)
    uniform = np.allclose(gram, np.eye(3) * scale2, rtol=1e-6, atol=1e-12)
    # Match the old world-space degenerate triangle filter and sampling order.
    valid = areas > 1e-12
    return {'vertices': vertices.astype(np.float64), 'faces': data['faces'], 'centers': centers[valid].astype(np.float64),
            'areas': areas[valid], 'closed': bool(data['closed']),
            'cache': {**info, 'evaluated': dynamic, 'uniform_scale': bool(uniform)}}
