"""Contact seams on an irregular host, using the existing multi-view surface votes."""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_flow, breadth_first_order
from mesh_ops.geometry import data


def adjacency(f):
    edge = np.vstack((f[:, :2], f[:, 1:], f[:, [2, 0]]))
    pairs = np.sort(edge, axis=1)
    idx = np.lexsort((pairs[:, 1], pairs[:, 0])).reshape(-1, 2)
    if not np.array_equal(pairs[idx[:, 0]], pairs[idx[:, 1]]):
        raise ValueError("Open boundary")
    return idx % len(f), edge[idx[:, 0]]


def largest(mask, pairs, weight):
    take = mask[pairs].all(1)
    a, b = pairs[take].T
    g = coo_matrix((np.ones(len(a), "i"), (a, b)), shape=(len(mask),) * 2)
    _, groups = connected_components(g, directed=False)
    return mask & (groups == np.argmax(np.bincount(groups, weights=weight * mask)))


def cut_labels(s, key, surf):
    v, f, ids, pairs, edges = surf
    valid = ids >= 0
    fg = np.isin(s.primary[ids], s.items[key]["ids"]) & valid
    propagated = np.isin(s.labels[ids], s.items[key]["ids"]) & valid
    observed = fg | propagated
    if not observed.any():
        return
    lo, hi = np.quantile(s.pts[key], [0.01, 0.99], axis=0)
    span = hi - lo
    if span.max() > 0.85 * s.r or span.max() < 0.02 * s.r:
        return
    pad = np.maximum(span * 0.24, span.max() * 0.17)
    region = ((s.c[ids] >= lo - pad) & (s.c[ids] <= hi + pad)).all(1)
    if (region & observed).sum() < 50 or region.sum() > 180000:
        return
    # Optimize only the local band. The cost through a valley is lower than over
    # a smooth measured face. Background labels and adjacent loads oppose a cut.
    active = np.flatnonzero(region)
    n = len(active)
    index = np.full(len(f), n + 1, "i")
    index[active] = np.arange(n)
    pick = region[pairs].any(1)
    pa, pb = pairs[pick].T
    a, b = index[pa], index[pb]
    u, w = edges[pick].T
    normals = s.n[ids]
    cosine = (normals[pa] * normals[pb]).sum(1)
    concave = ((s.c[ids[pb]] - s.c[ids[pa]]) * normals[pa]).sum(1) > 0
    length = np.linalg.norm(v[u] - v[w], axis=1)
    seam = 1 + np.maximum(0.0, 1 - cosine) * np.where(concave, 50.0, 2.0)
    unit = np.median(length) + 1e-10
    weights = np.clip(95 * length / (unit * seam), 3, 400)
    q = ids[active]
    primary = s.primary[q]
    labels = s.labels[q]
    protected = np.isin(primary, s.flat) | np.isin(labels, s.flat)
    positive = fg[active] * 56.0 + propagated[active] * 25.0
    negative = np.where(
        observed[active],
        0.0,
        np.where(protected, 57.0, np.where(labels > 0, 16.0, 3.0)),
    )
    scale = np.clip(s.w[q] / (unit**2), 0.2, 3)
    rows = np.r_[a, b, np.full(n, n), np.arange(n)]
    cols = np.r_[b, a, np.arange(n), np.full(n, n + 1)]
    values = np.r_[weights, weights, positive * scale, negative * scale].astype("i")
    G = csr_matrix((values, (rows, cols)), shape=(n + 2,) * 2)
    flow = maximum_flow(G, n, n + 1)
    residual = G - flow.flow
    residual.eliminate_zeros()
    reachable = breadth_first_order(residual, n, return_predecessors=False)
    keep = np.zeros(len(f), bool)
    keep[active[reachable[reachable < n]]] = True
    keep = largest(keep, pairs, s.w[ids])
    keep = ~largest(~keep, pairs, s.w[ids])
    area = s.w[ids]
    if (
        area[keep & observed].sum() < 0.5 * area[region & observed].sum()
        or area[keep & observed].sum() < 0.48 * area[keep].sum()
    ):
        return
    return keep


def close_contact(v, f, mask, ids, rid):
    """Cap just the seam, reusing the identical, reversed patch on the host."""
    from scipy.spatial import cKDTree
    from pymeshfix._meshfix import PyTMesh
    from mesh_ops.topology import build, areas

    verts, inv = np.unique(f[mask], return_inverse=True)
    src = v[verts]
    original = inv.reshape(-1, 3)
    m = PyTMesh()
    m.set_quiet(True)
    m.load_array(src.astype(float), original.astype("i"))
    if m.n_boundaries > 16:
        raise ValueError("Fragmented contact")
    if m.n_boundaries:
        m.fill_small_boundaries(nbe=0, refine=True)
    vv, ff = m.return_arrays()
    if m.n_boundaries:
        raise ValueError("Unclosed contact")
    vv = vv.astype("f")
    ff = ff.astype("i")
    eps = np.ptp(src, axis=0).max() * 1e-6
    d, match = cKDTree(src).query(vv)
    known = d <= eps
    index = np.empty(len(vv), dtype=int)
    index[known] = verts[match[known]]
    index[~known] = len(v) + np.arange((~known).sum())
    expanded = np.vstack((v, vv[~known]))
    # Exact oriented source triangles have original IDs. Reject repairs that
    # discard or flip measured surfaces.
    tri = index[ff]

    def canonical(rows):
        start = rows.argmin(1)
        q = rows[np.arange(len(rows))[:, None], (start[:, None] + np.arange(3)) % 3]
        return np.ascontiguousarray(q, dtype="i").view("V12").ravel()

    measured = np.isin(canonical(tri), canonical(f[mask]))
    if measured.sum() != mask.sum():
        raise ValueError("Changed surface")
    patch = tri[~measured]
    if areas(expanded[patch]).sum() > 1.25 * areas(v[f[mask]]).sum():
        raise ValueError("Excessive inference")
    part = build(
        expanded,
        np.vstack((f[mask], patch)),
        np.r_[ids[mask], np.full(len(patch), -1)],
        rid,
    )[0]
    return part, expanded, patch


def freeform(s):
    from mesh_ops.topology import build
    import manifold3d as md
    from mesh_ops.geometry import safe

    v, f, ids = data(s.src, s.id)
    pairs, e = adjacency(f)
    used = np.zeros(len(f), bool)
    patches = []
    items = []
    for key in sorted(s.items, key=lambda k: -len(s.pts[k]))[:8]:
        if len(items) >= 6:
            break
        mask = cut_labels(s, key, (v, f, ids, pairs, e))
        if mask is None or (mask & used).any():
            continue
        try:
            part, expanded, patch = close_contact(v, f, mask, ids, s.id)
            if not safe(part, s.thresh) or part.volume() > 0.42 * s.src.volume():
                continue
            # Validate both sides before accepting a new candidate.
            keep = ~(used | mask)
            seams = np.vstack([*patches, patch[:, ::-1]])
            host = build(
                expanded,
                np.vstack([f[keep], seams]),
                np.r_[ids[keep], np.full(len(seams), -1)],
                s.id,
            )[0]
            if not safe(host, 0.25 * s.src.volume()):
                continue
        except (
            RuntimeError,
            ValueError,
            ArithmeticError,
            getattr(md, "ManifoldError", RuntimeError),
        ) as exc:
            s.decide("rejected_seam", reason=type(exc).__name__)
            continue
        items.append((part, key))
        v = expanded
        patches.append(patch[:, ::-1])
        used |= mask
        accepted = host
    if not items:
        return s.src
    for part, key in items:
        s.emit(part, idx=key, mask_groups=[key], zone="contact", review=True)
    s.decide("contact_seam", parts=len(items), patch_faces=sum(map(len, patches)))
    return accepted
