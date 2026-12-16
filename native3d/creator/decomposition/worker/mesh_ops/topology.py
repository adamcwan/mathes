"""Validate solids in the worker. Preserve measured face IDs for UV transfer."""

import json
import time

import manifold3d as md
import numpy as np


def build(v, f, ids, rid=None):
    valid = ids >= 0
    n = int(valid.sum())
    if n == 0:
        raise ValueError("No measured faces")
    order = np.r_[np.flatnonzero(valid), np.flatnonzero(~valid)]
    ends = [0, 3 * n]
    rid = md.Manifold.reserve_ids(2) if rid is None else rid
    runs = [rid]
    if n < len(f):
        ends.append(3 * len(f))
        runs.append(md.Manifold.reserve_ids(1))
    m = md.Manifold(
        md.Mesh(
            np.ascontiguousarray(v, dtype="f"),
            f[order].astype("I"),
            run_index=np.uint32(ends),
            run_original_id=np.uint32(runs),
            face_id=np.maximum(ids[order], 0).astype("I"),
        )
    )
    if not m.num_tri() or not np.isfinite(m.volume()) or m.volume() <= 0:
        raise ValueError("Invalid solid")
    return m, rid


def areas(tris):
    return (
        np.linalg.norm(
            np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1
        )
        * 0.5
    )


def repair(v, f):
    """Only fill bounded defects. Never delete components or remesh visible surfaces."""
    from pymeshfix._meshfix import PyTMesh
    from scipy.spatial import cKDTree

    # Reconstruct connectivity across UV seams without joining nearby parts.
    tool = PyTMesh()
    tool.set_quiet(True)
    tool.load_array(v.astype(float), f.astype("i"))
    tool.fill_small_boundaries(nbe=256, refine=False)
    if tool.n_boundaries:
        raise ValueError("Unresolved boundary")
    vv, ff = tool.return_arrays()
    vv = vv.astype("f")
    ff = ff.astype("i")
    before, after = v[f], vv[ff]
    dist, ids = cKDTree(before.mean(1)).query(after.mean(1))
    eps = float(np.ptp(v, axis=0).max()) * 2e-6
    known = dist <= eps
    # Centroids alone are ambiguous. Confirm all three corners, in any order.
    offsets = after[known, :, None] - before[ids[known], None, :]
    known[known] = (
        np.max(np.min(np.linalg.norm(offsets, axis=3), axis=2), axis=1) <= eps
    )
    ids[~known] = -1
    if len(np.unique(ids[known])) != len(f):
        raise ValueError("Repair would discard original faces")
    total = areas(after)
    if total[~known].sum() > 0.015 * total.sum():
        raise ValueError("Large open surface")
    return vv, ff, ids


def source(d):
    path = d / "solid.npz"
    if path.is_file():
        with np.load(path) as saved:
            return build(saved["v"], saved["f"], saved["ids"])
    t = time.perf_counter()
    report = {"status": "render_only"}
    try:
        with np.load(d / "raw.npz") as raw:
            if not np.isfinite(raw["v"]).all():
                raise ValueError("Nonfinite vertex")
            v, idx = np.unique(raw["v"], axis=0, return_inverse=True)
            f = idx.ravel()[raw["f"]]
        ids = np.arange(len(f))
        try:
            result = build(v, f, ids)
            report["status"] = "split_ready"
        except (RuntimeError, ValueError, getattr(md, "ManifoldError", RuntimeError)):
            v, f, ids = repair(v, f)
            result = build(v, f, ids)
            report["status"] = "repaired"
        np.savez(path, v=v, f=f, ids=ids)
        report.update(measured=int((ids >= 0).sum()), inferred=int((ids < 0).sum()))
        return result
    except Exception as exc:
        report["reason"] = type(exc).__name__
        raise
    finally:
        report["seconds"] = round(time.perf_counter() - t, 3)
        (d / "topology.json").write_text(json.dumps(report), encoding="utf8")
