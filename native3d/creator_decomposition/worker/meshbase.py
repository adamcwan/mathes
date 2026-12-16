import numpy as np


def meshbase(d):
    from topology import source

    return source(d)


def data(m, rid):
    r = m.to_mesh()
    vs = np.asarray(r.vert_properties)[:, :3]
    fs = np.asarray(r.tri_verts)
    owner = np.repeat(
        np.array(r.run_original_id, dtype="int64"), np.diff(r.run_index) // 3
    )
    ids = np.asarray(r.face_id).astype(int)
    ids[owner != rid] = -1
    return vs, fs, ids
