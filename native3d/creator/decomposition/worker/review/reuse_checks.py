"""Independent checks on the reloaded support and movable parts."""
import numpy as np


def disconnected_support(vertices, faces):
    """Return sizable islands with a positive gap to every other AABB."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(vertices)
    edges = faces[:, [0, 1, 2]].ravel(), faces[:, [1, 2, 0]].ravel()
    graph = coo_matrix((np.ones(len(edges[0]), dtype=np.uint8), edges), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    if count == 1:
        return []
    scale = max(float(np.ptp(vertices, axis=0).max()), 1e-12)
    lo = np.full((count, 3), np.inf)
    hi = -lo.copy()
    np.minimum.at(lo, labels, vertices)
    np.maximum.at(hi, labels, vertices)
    size = (hi - lo) / scale
    core = np.argmax(np.prod(size, axis=1))
    # Bound work even for noisy meshes with many tiny disconnected pieces.
    candidates = np.flatnonzero((size.max(axis=1) >= 0.035) & (size.min(axis=1) >= 0.004))
    result = []
    for i in sorted(candidates, key=lambda j: -size[j].max())[:64]:
        if i == core:
            continue
        gaps = np.maximum(0, np.maximum(lo[i] - hi, lo - hi[i]))
        gaps[i] = np.inf
        gap = float(np.min(np.linalg.norm(gaps, axis=1)) / scale)
        if gap > 0.002:
            result.append(dict(relative_gap=round(gap, 5), relative_size=round(float(size[i].max()), 5)))
    return result


def assess(stats, audit, islands):
    """Hold clearly destructive results. Expose ambiguous geometry to the host."""
    coverage = stats.get("coverage", {})
    n = coverage.get("proposed", 0)
    matched = coverage.get("matched", 0)
    flags = []
    if n >= 4 and matched * 2 < n:
        flags.append("low_coverage")
    if n > matched and "low_coverage" not in flags:
        flags.append("unmatched_candidates")
    if stats.get("unmatched_prominent"):
        flags.append("prominent_load_retained")
    if islands:
        flags.append("detached_support_geometry")
    if audit["large_fill"]:
        flags.append("large_inferred_surfaces")
    if any(abs(x.get("seating_gap_ratio", 0)) > 0.009
           for x in stats["parts"].values() if x.get("zone") == "intact"):
        flags.append("inspect_seating")
    if audit["review_views"]:
        flags.append("appearance_change")
    # Neither a large inferred underside nor one loose original solid alone
    # implies a broken asset. Require independent evidence before retaining it.
    damaged = (audit["appearance"]["iou"] < 0.94 or audit["appearance"]["changed"] > 0.15)
    severe = damaged and (bool(islands) or "low_coverage" in flags)
    severe |= n >= 4 and not matched and bool(stats.get("unmatched_prominent"))
    # A measured front can legitimately require entirely inferred sides.
    # Suppress automatic use only when the high-fill group also changes the visible result.
    severe |= damaged and any(float(stats["parts"][str(k)]["area_fill"]) >= 0.85
                              for k in audit["large_fill"])
    return flags, severe
