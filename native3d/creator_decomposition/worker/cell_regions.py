"""Measure openings locally when a single lattice does not fit the whole asset."""
import numpy as np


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
    from geometry import safe, shells, union
    from surface_loads import separate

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
