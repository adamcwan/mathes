"""Mesh ownership, loading and geometry primitives."""

import json
from pathlib import Path as P

import numpy as np
import manifold3d as md
from scipy.signal import find_peaks


def meshbase(d):
    from mesh_ops.topology import source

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


def load(d, name):
    return json.loads((P(d) / name).read_text("utf8"))


def save(d, name, o):
    path = P(d) / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            o,
            ensure_ascii=False,
            indent=1,
            default=lambda v: v.tolist(),
            allow_nan=False,
        ),
        encoding="utf8",
    )
    tmp.replace(path)


def union(parts):
    parts = [q for q in parts if not q.is_empty()]
    if not parts:
        return md.Manifold()
    if len(parts) == 1:
        return parts[0]
    return md.Manifold.batch_boolean(parts, md.OpType.Add)


def shells(m):
    return sorted(m.decompose(), key=lambda p: -p.volume())


def clip(m, lo, hi):
    lo, hi = np.array(lo), np.array(hi)
    if not (hi > lo).all():
        return md.Manifold(), m
    return m.split(md.Manifold.cube(hi - lo).translate(lo))


def slab(m, k, b, e):
    u = np.eye(3)[k]
    a, neg = m.split_by_plane(u, float(b))
    y, c = a.split_by_plane(-u, float(-e))
    return y, [neg, c]


def bounds(m):
    return np.array(m.bounding_box()).reshape(2, 3)


def view(d, k=0):
    a = np.load(P(d) / "views/camera.npz")
    p = np.load(P(d) / "views" / f"p{k}.npy").astype("f")
    return p * a["factor"] + a["center"], np.load(P(d) / "views" / f"f{k}.npy")


class Source:
    def __init__(self, d, solid=True):
        self.d = P(d)
        a = np.load(self.d / "raw.npz")
        self.v, self.f = a["v"], a["f"]
        self.t = self.v[self.f]
        self.c = self.t.mean(1)
        self.lo, self.hi = self.v.min(0), self.v.max(0)
        self.r = float((self.hi - self.lo).max())
        n = np.cross(self.t[:, 1] - self.t[:, 0], self.t[:, 2] - self.t[:, 0])
        self.w = np.linalg.norm(n, axis=1)
        self.n = n / np.maximum(self.w[:, None], 1e-18)
        self.w *= 0.5
        if solid:
            self.src, self.id = meshbase(self.d)

    def peaks(self, axis, sense, region=None, minimum=0.006):
        sel = self.n[:, axis] * sense > 0.94
        if region is not None:
            sel &= region
        if not sel.any():
            return []
        xyz = self.c[sel, axis]
        step = self.r / 1100
        idx = np.rint((xyz - self.lo[axis]) / step).astype(int) + 5
        w = self.w[sel]
        h = np.bincount(idx, weights=w, minlength=1112)
        signal = np.convolve(h, [0.24, 0.72, 1, 0.72, 0.24], "same")
        res = []
        for i in find_peaks(signal, height=minimum * self.r**2, distance=6)[0]:
            I = abs(idx - i) < 3
            if not I.any():
                continue
            loc = np.average(xyz[I], weights=w[I])
            res.append([float(loc), float(signal[i] / self.r**2)])
        return res

    def region_level(self, idx, axis, sense, near, delta=0.004):
        ii = (
            idx
            & (self.n[:, axis] * sense > 0.95)
            & (abs(self.c[:, axis] - near) < delta * self.r)
        )
        return np.average(self.c[ii, axis], weights=self.w[ii]) if np.any(ii) else near

    def faceids(self, m):
        *_, i = data(m, self.id)
        return i[i >= 0]


def world_to_canonical(points, up, front):
    z = np.asarray(up) / np.linalg.norm(up)
    x = np.cross(front, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return points @ np.array([x, y, z]).T


def safe(m, limit):
    return not m.is_empty() and m.status() == md.Error.NoError and m.volume() > limit
