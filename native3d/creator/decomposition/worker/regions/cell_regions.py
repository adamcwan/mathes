"""Identify supporting decks and distinct storage cells."""

import numpy as np


def _box(plane):
    return np.asarray([plane["lo"][:2], plane["hi"][:2]], float)


def _overlap(a, b):
    common = np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])
    return np.prod(common.clip(0)) / max(np.prod(a[1] - a[0]), np.prod(b[1] - b[0]), 1e-12)


def repeated_decks(planes, span):
    """Recover thin paired faces on slender frames only with repeated footprint evidence."""
    xy = np.asarray(span[:2], float)
    r = max(span)
    if min(xy) <= 0 or r <= 0:
        return []
    # Candidate areas are already divided by the square of the longest axis.
    area = np.prod(xy / r)
    broad = [p for p in planes if p["axis"] == 2 and p["area"] >= 0.14 * area
             and np.all(np.diff(_box(p), axis=0)[0] >= 0.62 * xy)]
    pairs = []
    for upper in broad:
        if upper["sign"] != 1:
            continue
        below = [p for p in broad if p["sign"] == -1
                 and 0.003 * max(xy) < upper["center"] - p["center"] < 0.12 * min(xy)
                 and _overlap(_box(upper), _box(p)) >= 0.65]
        if not below:
            continue
        lower = max(below, key=lambda p: p["center"])
        pairs.append(dict(id=upper["id"], axis=2, start=lower["center"], end=upper["center"],
                          strength=upper["area"], lo=upper["lo"], hi=upper["hi"]))
    # A pair of faces on the same object is insufficient evidence of shelving.
    return [a for a in pairs if any(
        abs(a["end"] - b["end"]) > max(0.08 * max(xy), 2 * (a["end"] - a["start"]))
        and _overlap(_box(a), _box(b)) >= 0.65 for b in pairs
    )]


def primary_deck(layers, support, points, span):
    """Prefer a credible planned deck. Reject a sub-platform that strands most loads."""
    scale = max(span)
    footprint = np.prod(np.asarray(span[:2]) / scale)
    candidates = []
    for layer in layers:
        low, high = _box(layer)
        if layer["strength"] < 0.032 * footprint or np.any(high <= low):
            continue
        covers = sum(int(np.all(xy >= low - 0.01 * scale) and np.all(xy <= high + 0.01 * scale)
                         and top > layer["end"] + 0.005 * scale) for xy, top in points)
        if covers:
            score = covers * np.sqrt(layer["strength"])
            candidates.append((layer["id"] in support, score, layer))
    if not candidates:
        return None
    best = max(candidates, key=lambda c: c[1])
    planned = [c for c in candidates if c[0] and c[1] >= 0.45 * best[1]]
    return max(planned or [best], key=lambda c: c[1])[2]


def decks(s):
    """Pair broad opposite faces. A real shelf can end partway across a tier."""
    width, depth = (s.hi - s.lo)[:2]
    minimum = 0.08 * width * depth / s.r**2
    if min(width, depth) < 0.05 * s.r:
        return []
    planes = {-1: [], 1: []}
    for side in planes:
        for level, _ in s.peaks(2, side, minimum=minimum):
            face = (s.n[:, 2] * side > 0.94) & (abs(s.c[:, 2] - level) < 0.0025 * s.r)
            points = s.t[face].reshape(-1, 3)
            if not len(points) or np.any(np.ptp(points[:, :2], axis=0) < [0.27 * width, 0.76 * depth]):
                continue
            planes[side].append((level, points[:, 0].min(), points[:, 0].max()))
    layers = []
    for top, left, right in planes[1]:
        faces = [p for p in planes[-1] if 0.003 * s.r < top - p[0] < min(0.06 * s.r, 0.14 * depth)
                 and min(right, p[2]) - max(left, p[1]) > 0.2 * width]
        if not faces:
            continue
        bottom, a, b = max(faces)
        if layers and bottom <= layers[-1][1]:
            continue
        layers.append((bottom, top, min(left, a), max(right, b)))
    return layers


def sides(s, floor, roof):
    """Look for cavity-facing surfaces spanning a full local tier."""
    depth = s.hi[1] - s.lo[1]
    height = roof - floor
    band = (s.c[:, 2] > floor) & (s.c[:, 2] < roof)
    faces = []
    for side in (-1, 1):
        for x, _ in s.peaks(0, side, band, 0.09 * height * depth / s.r**2):
            aligned = band & (s.n[:, 0] * side > 0.94) & (abs(s.c[:, 0] - x) < s.r * 0.0025)
            pts = s.t[aligned].reshape(-1, 3)
            if (len(pts) and np.ptp(pts[:, 1]) > 0.75 * depth
                    and pts[:, 2].min() < floor + 0.08 * height
                    and pts[:, 2].max() > roof - 0.08 * height):
                faces.append((x, side))
    faces.sort()
    return [(x, y) for (x, a), (y, b) in zip(faces, faces[1:])
            if a == 1 and b == -1 and y - x > 0.035 * s.r]


def openings(s, layers):
    # Join vertically only where the intermediate deck ends outside the cavity.
    active = []
    result = []
    for low, high in zip(layers, layers[1:]):
        floor, roof = low[1], high[0]
        previous, active = active, []
        if roof - floor < 0.035 * s.r:
            continue
        for left, right in sides(s, floor, roof):
            middle = (left + right) * 0.5
            base = floor
            if not low[2] <= middle <= low[3]:
                same = [p for p in previous if max(abs(p[0]-left), abs(p[1]-right)) < 0.008 * s.r]
                if len(same) != 1:
                    continue
                a, b, base = same[0]
                left, right = max(left, a), min(right, b)
            if high[2] <= middle <= high[3]:
                result.append((left, right, base, roof))
            else:
                active.append((left, right, base))
    return result


def local_cells(s, host):
    """Try a local partition without committing partial cuts on failure."""
    start = len(s.children)
    try:
        support = _partition(s, host)
    except (RuntimeError, ValueError, ArithmeticError) as exc:
        s.decide("local_cells_fallback", reason=type(exc).__name__)
        support = None
    if support is None:
        del s.children[start:]
    return support


def _partition(s, host):
    import manifold3d as md
    from mesh_ops.geometry import safe, shells, union
    from regions.surface_loads import separate

    if not s.items:
        return None
    layers = decks(s)
    if not 3 <= len(layers) <= 24:
        return None
    regions = openings(s, layers)
    if not 2 <= len(regions) <= 64:
        return None
    centers = np.array([np.median(p, axis=0) for p in s.pts.values() if len(p)])
    if not len(centers):
        return None
    pad = s.r * 0.001
    depth = s.hi[1] - s.lo[1]
    dies = []
    for x0, x1, z0, z1 in regions:
        inside = (centers[:, 0] > x0) & (centers[:, 0] < x1) & (centers[:, 2] > z0) & (centers[:, 2] < z1)
        if not inside.any():
            continue
        # Leave fronts and back panels intact, even if an oblique view
        # suggests objects behind the panel.
        sel = ((s.c[:, 0] > x0) & (s.c[:, 0] < x1) & (s.c[:, 2] > z0) & (s.c[:, 2] < z1))
        if any(weight * s.r**2 > 0.64 * (z1 - z0) * (x1 - x0)
               for side in (-1, 1) for y, weight in s.peaks(1, side, sel, 0.001)
               if min(abs(y - s.lo[1]), abs(y - s.hi[1])) < 0.12 * depth):
            continue
        lo = np.array([x0 + pad, s.lo[1] - pad, z0 + pad])
        hi = np.array([x1 - pad, s.hi[1] + pad, z1 - pad])
        dies.append(md.Manifold.cube(hi - lo).translate(lo))
    if not dies:
        return None
    contents, frame = host.split(union(dies))
    if not safe(frame, s.thresh):
        return None
    start = len(s.children)
    keep = [frame]
    for block in shells(contents):
        if not separate(s, block, 'bay'):
            keep.append(block)
    if len(s.children) == start:
        return None
    support = union(keep)
    removed = sum(m.volume() for m, _, _ in s.children[start:])
    if not safe(support, s.thresh) or abs(support.volume() + removed - host.volume()) > 1e-5 * host.volume():
        return None
    s.decide('local_cells', levels=len(layers), openings=len(regions), occupied=len(dies),
             parts=len(s.children) - start)
    return support
