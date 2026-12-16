"""Bulk Blender reads with byte-identical legacy geometry hashes."""
import hashlib
import json
import numpy as np
from pathlib import Path
from native3d.runtime.storage import read,write


def geometry_digest(mesh, memory, cache_root=None):
    pointer=mesh.as_pointer()
    if pointer in memory:return memory[pointer]
    vertices=np.empty((len(mesh.vertices),3),dtype=np.float32)
    mesh.vertices.foreach_get('co',vertices.ravel())
    loops=np.empty(len(mesh.loops),dtype=np.int32);mesh.loops.foreach_get('vertex_index',loops)
    starts=np.empty(len(mesh.polygons),dtype=np.int32);mesh.polygons.foreach_get('loop_start',starts)
    counts=np.empty(len(mesh.polygons),dtype=np.int32);mesh.polygons.foreach_get('loop_total',counts)
    h=hashlib.sha256(b'legacy_json_geometry_v1')
    for array in (vertices,loops,starts,counts):h.update(str(array.shape).encode());h.update(array.tobytes())
    array_sha=h.hexdigest();path=Path(cache_root)/'legacy_geometry_hashes'/(array_sha+'.json') if cache_root else None
    if path is not None:
        try:
            entry=read(path,{})
            value=entry.get('geometry_sha256','')
            if entry.get('array_sha256')==array_sha and len(value)==64 and entry.get('checksum')==hashlib.sha256((array_sha+value).encode()).hexdigest():
                memory[pointer]=value;return value
        except (OSError,ValueError,TypeError):pass
    if len(counts) and np.all(counts==counts[0]) and np.array_equal(starts,np.arange(len(counts))*counts[0]):
        faces=loops.reshape(-1,int(counts[0])).tolist()
    else:faces=[loops[s:s+n].tolist() for s,n in zip(starts,counts)]
    # tolist produces the exact same Python floats/ints and json.dumps spacing
    # as INSPECT; existing run manifests therefore keep compatible identities.
    result=hashlib.sha256(json.dumps([vertices.tolist(),faces]).encode()).hexdigest()
    memory[pointer]=result
    if path is not None:
        write(path,{'array_sha256':array_sha,'geometry_sha256':result,'checksum':hashlib.sha256((array_sha+result).encode()).hexdigest()})
    return result


def source(original):
    original=original.replace('import hashlib',"import hashlib,sys\nsys.path.insert(0,spec['project_root'])\nfrom native3d.modeling.fast_inspect import geometry_digest\n_geometry_memory={}")
    return original.replace("geometry = [[list(v.co) for v in o.data.vertices], [list(p.vertices) for p in o.data.polygons]]\n        objects[o.name]['geometry_sha256'] = hashlib.sha256(json.dumps(geometry).encode()).hexdigest()",
                            "objects[o.name]['geometry_sha256'] = geometry_digest(o.data,_geometry_memory,spec.get('mesh_cache_root'))")
