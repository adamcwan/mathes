"""Detached NumPy workers; Blender dependency-graph access stays on its main thread."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import time
import uuid
import numpy as np
from native3d.runtime.storage import digest, read, write, locked

VERSION = 'world_arrays.parallel.v1'


def transform(data, matrix):
    # Preserve world_data's float32 multiplication / float64 accumulation order.
    linear, translation = matrix[:3, :3], matrix[:3, 3]
    vertices = ((data['vertices'][:, None, :] * linear[None, :, :]).astype(np.float64).sum(2)
                + translation).astype(np.float32)
    triangles = vertices[data['faces']]
    centers = ((triangles[:, 0] + triangles[:, 1]) + triangles[:, 2]) * np.float32(1/3)
    cross = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    areas = np.sqrt((cross*cross).astype(np.float64).sum(1)) * .5
    valid = areas > 1e-12
    return dict(vertices=vertices.astype(np.float64), faces=data['faces'],
                centers=centers[valid].astype(np.float64), areas=areas[valid], closed=data['closed'])


def cached_transform(data, matrix, info, config):
    began = time.perf_counter(); hit = False
    key = hashlib.sha256(json.dumps([VERSION, info['key'], matrix.tolist()], separators=(',', ':')).encode()).hexdigest()
    root = Path(config['root']) / 'world_arrays' / key
    result = None
    if config.get('world_cache', True):
        try:
            with locked(root/'cache.lock'):
                path = root/'arrays.npz'; receipt = read(root/'receipt.json')
                if receipt and path.is_file() and digest(path) == receipt.get('sha256'):
                    with np.load(path, allow_pickle=False) as saved:
                        result = {k: saved[k] for k in saved.files}
                    hit = True
                if result is None:
                    result = transform(data, matrix); root.mkdir(parents=True, exist_ok=True)
                    temp = root/('.'+uuid.uuid4().hex+'.npz')
                    try:
                        np.savez(temp, **result); checksum = digest(temp); os.replace(temp, path)
                        write(root/'receipt.json', {'version': VERSION, 'sha256': checksum})
                    finally: temp.unlink(missing_ok=True)
        except (OSError, ValueError, KeyError, EOFError, TimeoutError):
            result = None; hit = False
    if result is None: result = transform(data, matrix)
    result['closed'] = bool(result['closed'])
    result['cache'] = {**info, 'world_hit': hit, 'world_seconds': time.perf_counter()-began}
    return result


def prepare_objects(objects, depsgraph, config):
    """Only arrays and scalar dictionaries cross the thread boundary, never bpy."""
    from .mesh_preprocess_cache import prepared
    memory = {}; futures = {}; seen = set(); read_seconds = 0.
    workers = max(1, min(8, int(config.get('workers', 4))))
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for obj in objects:
            if obj.name in seen: continue
            seen.add(obj.name); stamp = time.perf_counter()
            evaluated = obj.evaluated_get(depsgraph)
            dynamic = obj.type != 'MESH' or bool(obj.modifiers) or bool(getattr(obj.data, 'shape_keys', None))
            mesh = evaluated.to_mesh() if dynamic else obj.data
            if mesh is None: continue
            try: data, info = prepared(mesh, config, memory)
            finally:
                if dynamic: evaluated.to_mesh_clear()
            matrix = np.array(evaluated.matrix_world, dtype=np.float32)
            read_seconds += time.perf_counter()-stamp
            futures[obj.name] = pool.submit(cached_transform, data, matrix, {**info, 'evaluated': dynamic}, config)
        results = {name: future.result() for name, future in futures.items()}
    return results, {'workers': workers, 'prepare_wall_seconds': time.perf_counter()-start,
                     'main_thread_mesh_read_seconds': read_seconds,
                     'world_worker_sum_seconds': sum(x['cache']['world_seconds'] for x in results.values()),
                     'world_cache_hits': sum(x['cache']['world_hit'] for x in results.values()),
                     'object_count': len(results)}


def extraction_source(cached):
    """Reuse the original sampling/BVH/physics algorithm with contiguous assembly."""
    start = cached.index('for binding in spec[\'bindings\']:')
    prefix = """
from native3d.verifier.geometry.parallel_mesh import prepare_objects
objects=[bpy.data.objects.get(n) for b in spec['bindings'] for n in b['objects']]
objects=[o for o in objects if o is not None and not o.hide_render and o.type in ('MESH','CURVE','SURFACE','FONT')]
prepared_objects,parallel_timings=prepare_objects(objects,deps,spec['mesh_cache'])
part_bvh_seconds=0.;asset_bvh_seconds=0.;assembly_seconds=0.;sample_seconds=0.
"""
    source = cached[:start]+prefix+cached[start:]
    source = source.replace("parts=[];closed=[]", "parts=[];closed=[];vertex_offset=0")
    source = source.replace("prepared=world_data(obj,deps,spec['mesh_cache'],mesh_memory)", "prepared=prepared_objects.get(name)")
    source = source.replace("offset=len(verts);verts.extend(vs);faces.extend(fs+offset)",
                            "offset=vertex_offset;vertex_offset+=len(vs);verts.append(vs);faces.append(fs+offset)")
    source = source.replace("if is_closed:closed.append((BVHTree.FromPolygons(vs,fs,all_triangles=True),vs.min(0),vs.max(0)))", """if is_closed:
            stamp=time.perf_counter()
            closed.append((BVHTree.FromPolygons(vs.tolist(),fs.tolist(),all_triangles=True),vs.min(0),vs.max(0)))
            part_bvh_seconds+=time.perf_counter()-stamp""")
    source = source.replace("area_points.extend(prepared['centers']);area_weights.extend(prepared['areas'])",
                            "area_points.append(prepared['centers']);area_weights.append(prepared['areas'])")
    source = source.replace("arr=np.asarray(verts);lo=arr.min(0);hi=arr.max(0)", """stamp=time.perf_counter()
    arr=np.concatenate(verts);faces=np.concatenate(faces);verts=arr
    pp=np.concatenate(area_points);ww=np.concatenate(area_weights)
    assembly_seconds+=time.perf_counter()-stamp;sample_stamp=time.perf_counter()
    lo=arr.min(0);hi=arr.max(0)""")
    source = source.replace("rng=np.random.default_rng(7);pp=np.asarray(area_points);ww=np.asarray(area_weights)", "rng=np.random.default_rng(7)")
    source = source.replace("trees[iid]=BVHTree.FromPolygons(verts,faces,all_triangles=True);closed_parts[iid]=closed", """sample_seconds+=time.perf_counter()-sample_stamp;stamp=time.perf_counter()
    trees[iid]=BVHTree.FromPolygons(verts.tolist(),faces.tolist(),all_triangles=True);closed_parts[iid]=closed
    asset_bvh_seconds+=time.perf_counter()-stamp;sample_stamp=time.perf_counter()""")
    source = source.replace("sample_points[iid]=np.vstack((arr[vi],pp[pi]))", "sample_points[iid]=np.vstack((arr[vi],pp[pi]));sample_seconds+=time.perf_counter()-sample_stamp")
    source += "\nparallel_timings.update(part_bvh_seconds=part_bvh_seconds,asset_bvh_seconds=asset_bvh_seconds,assembly_seconds=assembly_seconds,sample_seconds=sample_seconds)\n"
    return source
