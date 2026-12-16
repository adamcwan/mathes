"""Independent platform and compartment passes. Semantic names do not determine cut coordinates."""

import manifold3d as md
import numpy as np
from mesh_ops.geometry import bounds, safe, shells, slab, union
from regions.layers import plane_neck
from regions.surfaces import paint


def supports(s, axis):
    found = []
    for a in sorted((a for a in s.levels if a["axis"] == axis), key=lambda a: a["end"]):
        if not found or a["start"] > found[-1]["end"]:
            found.append(a)
    return found


def valid_grid(s):
    xs = supports(s, 0)
    zs = supports(s, 2)
    return (
        len(xs) >= 3
        and len(zs) >= 2
        and all(a["strength"] > 0.045 for a in xs)
        and np.ptp([a["end"] for a in xs]) > 0.45 * s.r
    )


def footprint(s, m):
    g, protect, aux = s.evidence(m)
    a, b = bounds(m)
    scale = s.r
    rows = []
    for k, score in g.items():
        pts = s.pts[k]
        test = ((pts >= a - 0.002 * scale) & (pts <= b + 0.002 * scale)).all(1)
        if test.mean() < 0.31 or test.sum() < 30 or score < 0.009:
            continue
        lo, hi = np.quantile(pts[test], [0.012, 0.988], axis=0)
        if hi[0] - lo[0] < 0.006 * scale:
            continue
        rows.append((k, lo, hi, score))
    return rows


def split_payload(s, m, rows, depth=0):
    # Try a gap between distinct aligned footprints. Keep uncertain cases as one movable group.
    if len(rows) < 2 or depth >= 5:
        return [(m, rows)]
    lo, hi = bounds(m)
    w = hi - lo
    options = []
    for axis in [0, 2]:
        if w[axis] < 0.037 * s.r:
            continue
        other = 2 - axis
        ordered = sorted(rows, key=lambda r: r[1][axis] + r[2][axis])
        for j in range(1, len(ordered)):
            left, right = ordered[:j], ordered[j:]
            end = max(a[2][axis] for a in left)
            start = min(a[1][axis] for a in right)
            gap = start - end
            if gap < -0.011 * s.r or gap > w[axis] * 0.30:
                continue
            if min(end - lo[axis], hi[axis] - start) < 0.011 * s.r:
                continue
            p = max(left, key=lambda row: row[2][axis])
            q = min(right, key=lambda row: row[1][axis])
            frac = min(p[2][other], q[2][other]) - max(p[1][other], q[1][other])
            if frac < 0.012 * s.r:
                continue
            if min(p[2][axis] - p[1][axis], q[2][axis] - q[1][axis]) < 0.008 * s.r:
                continue
            if (
                axis == 2
                and abs((p[2][0] + p[1][0]) - (q[2][0] + q[1][0])) > w[0] * 0.72
            ):
                continue
            loc = (end + start) * 0.5
            strength = (
                frac / w[other]
                - 0.4 * abs(gap) / w[axis]
                - 0.5 * abs(loc - 0.5 * (hi[axis] + lo[axis])) / w[axis]
            )
            options.append((strength, axis, loc, left, right))
    for _, axis, loc, left, right in sorted(options, key=lambda r: -r[0]):
        n = np.eye(3)[axis]
        val = plane_neck(m, n, loc, min(s.r * 0.004, w[axis] * 0.045))
        upper, lower = m.split_by_plane(n, val)
        if any(
            not safe(u, s.thresh * 1.8) or u.volume() < 0.037 * m.volume()
            for u in [lower, upper]
        ):
            continue
        # A partition may not strand solid fragments next to the intended contents.
        if any(
            len([v for v in shells(u) if v.volume() > 0.006 * u.volume()]) > 1
            for u in [lower, upper]
        ):
            continue

        def confidence(p, grp):
            g = s.evidence(p)[0]
            return max((g.get(k[0], 0.0) for k in grp), default=0.0)

        if confidence(lower, left) < 0.018 or confidence(upper, right) < 0.018:
            continue
        return split_payload(s, lower, left, depth + 1) + split_payload(
            s, upper, right, depth + 1
        )
    return [(m, rows)]


def freestanding_front(s, m, rows):
    # A shallow loose object may touch a taller, planar stack behind it.
    if len(rows) < 2 or not any(s.items[k[0]]["shape"] == "round" for k in rows):
        return None
    lo, hi = bounds(m)
    ext = hi - lo
    sel = np.zeros(len(s.f), bool)
    sel[s.faceids(m)] = True
    candidates = s.peaks(1, 1, sel, 0.002)
    for y0, w in sorted(candidates, key=lambda p: -p[1]):
        if not 0.14 < (hi[1] - y0) / ext[1] < 0.47:
            continue
        if not any(
            q[2][1] > y0 + 0.09 * ext[1] and q[2][2] < lo[2] + 0.60 * ext[2]
            for q in rows
        ):
            continue
        front, back = m.split_by_plane([0, 1, 0], y0 + 0.001 * s.r)
        loads = [a for a in shells(front) if safe(a, s.thresh)]
        if not loads or any(
            bounds(a)[0, 2] > lo[2] + 0.005 * s.r
            or bounds(a)[1, 2] > lo[2] + ext[2] * 0.60
            for a in loads
        ):
            continue
        if sum(a.volume() for a in loads) > 0.28 * m.volume() or len(shells(back)) > 1:
            continue
        if not any(footprint(s, a) for a in loads):
            continue
        return [back, *loads]


def emit_load(s, m, zone, split=True, review=False):
    rows = footprint(s, m)
    if split and zone == "bay":
        pieces = freestanding_front(s, m, rows)
        if pieces:
            s.decide("front_projection", count=len(pieces) - 1)
            for p in pieces:
                emit_load(s, p, zone, False, True)
            return
    parts = split_payload(s, m, rows) if split else [(m, rows)]
    for obj, items in parts:
        components = shells(obj)
        if len(components) > 1 and components[0].volume() > obj.volume() * 0.997:
            obj = components[0]
            review = True
        k = items[0][0] if len(items) == 1 else None
        s.emit(
            obj,
            idx=k,
            tag=None if k else "payload_group",
            zone=zone,
            review=review or not k or bool(len(parts) > 1),
            mask_groups=[a[0] for a in items],
            aux_support=s.evidence(obj)[2],
        )


def payloads(s, m, zone, split=True):
    for block in shells(m):
        if not safe(block, s.thresh):
            continue
        lo, hi = bounds(block)
        w = hi - lo
        if min(w) < s.r * 0.006:
            continue
        emit_load(s, block, zone, split)


def grid(s):
    xs = supports(s, 0)
    zs = supports(s, 2)
    rest = s.src
    other = []
    margin = 0.00055 * s.r
    depth_low = np.median([a["lo"][1] for a in xs + zs])
    depth_high = np.median([a["hi"][1] for a in xs + zs])
    # Grid replacement is permitted only with continuous full-height dividers and full-width decks.
    if not valid_grid(s) or min(a["hi"][2] - a["lo"][2] for a in xs) < 0.77 * (
        zs[-1]["start"] - zs[0]["end"]
    ):
        return None
    if min(a["hi"][0] - a["lo"][0] for a in zs) < 0.77 * (
        xs[-1]["start"] - xs[0]["end"]
    ):
        return None
    if any(a["axis"] == 1 and a["strength"] > 0.11 for a in s.levels):
        return None
    count = 0
    for j, z in enumerate(zs):
        high = zs[j + 1]["start"] - margin if j + 1 < len(zs) else s.hi[2] + 0.05 * s.r
        deck, pieces = slab(rest, 2, z["end"] + margin, high)
        rest = union(pieces)
        if j == len(zs) - 1:
            payloads(s, deck, "exposed")
            continue
        for a, b in zip(xs, xs[1:]):
            cell, rem = slab(deck, 0, a["end"] + margin, b["start"] - margin)
            deck = union(rem)
            if cell.is_empty():
                continue
            before = len(s.children)
            payloads(s, cell, "bay")
            if len(s.children) > before:
                count += 1
        if not deck.is_empty():
            other.append(deck)
    if not s.children:
        return s.src
    host = union([rest, *other])
    residual = (
        1 - (host.volume() + sum(x.volume() for x, _, _ in s.children)) / s.src.volume()
    )
    if abs(residual) > 0.002:
        raise RuntimeError("Significant material unassigned")
    solids = []

    def add(x, y, z, u, v, w):
        low = np.array([x, y, z])
        solids.append(md.Manifold.cube(np.array([u, v, w]) - low).translate(low))

    for z in zs:
        add(
            xs[0]["start"],
            depth_low,
            z["start"],
            xs[-1]["end"],
            depth_high,
            z["end"] + margin,
        )
    for x in xs:
        add(x["start"], depth_low, zs[0]["start"], x["end"], depth_high, zs[-1]["end"])
    frame = union(solids)
    if len(frame.decompose()) != 1:
        raise ValueError("invalid grid")
    s.rebuild = frame
    clean = (s.n[:, 2] > 0.96) & (abs(s.c[:, 2] - zs[-1]["end"]) < s.r * 0.0014)
    s.repairs.append(
        dict(kind="grid", rgb=paint(s, clean), beams=len(zs), uprights=len(xs))
    )
    s.decide(
        "orthogonal_bays",
        levels=len(zs),
        uprights=len(xs),
        occupied=count,
        unassigned=residual,
    )
    return host
