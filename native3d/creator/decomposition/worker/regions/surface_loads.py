"""Separate evidenced loads above a platform or inside a bounded, backed bay."""

import numpy as np

from mesh_ops.geometry import bounds, safe, shells, union
from regions.zones import supports, footprint, split_payload


def separate(s, m, zone):
    """No splitting through a protected host or discarding unidentified fragments."""
    if not safe(m, s.thresh) or m.volume() > 0.55 * s.src.volume():
        return False
    size = np.ptp(bounds(m), axis=0)
    if size.min() < s.r * 0.003:
        return False
    g, guard, aux = s.evidence(m)
    rows = footprint(s, m)
    if not rows or max(g.values(), default=0) < max(0.012, guard * 0.85):
        # New objects can appear behind a voted front. Accept only substantial
        # independent islands inside a bounded, occupied cavity. Keep rails,
        # protected panels and thin fringes on the original support.
        if (
            zone != "bay"
            or guard > 0.08
            or size.min() < s.r * 0.009
            or size[1] < s.r * 0.031
            or m.volume() < 0.16 * np.prod(size)
            or m.volume() < s.thresh * 4
            or not len(s.faceids(m))
        ):
            return False
        return s.emit(
            m,
            tag="interior_group",
            zone=zone,
            review=True,
            mask_groups=[],
            auxiliary=True,
            aux_support=aux,
        )
    parts = split_payload(s, m, rows, depth=4 if zone == "exposed" else 1)
    if any(not safe(p, s.thresh) or not len(s.faceids(p)) for p, _ in parts):
        return False
    for p, evidence in parts:
        group = evidence[0][0] if len(evidence) == 1 else None
        s.emit(
            p,
            idx=group,
            tag=None if group else "payload_group",
            zone=zone,
            review=not group or len(parts) > 1,
            mask_groups=[r[0] for r in evidence],
            aux_support=aux,
        )
    return True


def intact_loads(s, host):
    """Assign complete loose solids before clipping a platform or an interior bay."""
    decks = supports(s, 2)
    if not s.items or not decks:
        return host
    islands = shells(host)
    if len(islands) <= 1 or len(islands) > 128:
        return host
    kept = [islands[0]]
    picked = []
    for obj in islands[1:]:
        lo, hi = bounds(obj)
        span = hi - lo
        if not safe(obj, s.thresh) or min(span) < 0.003 * s.r or max(span) > 0.65 * s.r:
            kept.append(obj)
            continue
        # A small inferred gap must not force the cutter through an intact load.
        # Keep its source transform. Mark uncertain seating for the host to inspect.
        xy = (lo[:2] + hi[:2]) * 0.5
        offsets = [lo[2] - a["end"] for a in decks
                   if np.all(xy >= np.asarray(a["lo"][:2]) - 0.01 * s.r)
                   and np.all(xy <= np.asarray(a["hi"][:2]) + 0.01 * s.r)]
        offsets.append(lo[2] - s.lo[2])
        gap = min(offsets, key=abs)
        groups, guard, _ = s.evidence(obj)
        strong = [k for k, score in groups.items() if score >= max(0.035, guard * 1.5)]
        if (abs(gap) > 0.035 * s.r or not strong or guard > 0.09
                or max(groups.values()) < 0.07 or obj.volume() > 0.30 * host.volume()):
            kept.append(obj)
            continue
        picked.append((obj, strong, gap))
    if not picked:
        return host
    # Disjoint input solids keep their original faces and materials.
    rest = union(kept)
    if not safe(rest, s.thresh) or abs(rest.volume() + sum(m.volume() for m, _, _ in picked)
                                      - host.volume()) > 1e-5 * host.volume():
        return host
    for obj, groups, gap in picked:
        s.emit(obj, idx=groups[0] if len(groups) == 1 else None,
               zone="intact", mask_groups=groups, seating_gap_ratio=float(gap / s.r),
               review=len(groups) > 1 or abs(gap) > 0.009 * s.r)
    s.decide("intact_loads", count=len(picked))
    return rest


def secondary_loads(s, start, deck):
    """Consider one nested platform within each already accepted movable group."""
    higher = [a for a in s.levels if a["axis"] == 2 and a["start"] > deck["end"]]
    if not higher:
        return
    for i in range(start, len(s.children)):
        part, name, info = s.children[i]
        if len(info.get("mask_groups", [])) < 2:
            continue
        lo, hi = bounds(part)
        for level in sorted(higher, key=lambda a: -a["strength"]):
            if (level["start"] <= lo[2] or level["end"] >= hi[2] - 0.01 * s.r
                    or np.any(np.array(level["lo"][:2]) < lo[:2] - 0.005 * s.r)
                    or np.any(np.array(level["hi"][:2]) > hi[:2] + 0.005 * s.r)):
                continue
            cut = level["end"] + min(0.00068 * s.r, (level["end"] - level["start"]) * 0.08)
            above, base = part.split_by_plane([0, 0, 1], cut)
            if not safe(base, s.thresh) or not safe(above, s.thresh):
                continue
            rest = [base]
            n = len(s.children)
            for item in shells(above):
                a, b = bounds(item)
                if (a[2] > cut + 0.009 * s.r or np.all(b[:2] - a[:2] >= 0.9 * (hi[:2] - lo[:2]))
                        or not separate(s, item, "exposed")):
                    rest.append(item)
            if len(s.children) == n:
                continue
            remainder = union(rest)
            if not safe(remainder, s.thresh) or not len(s.faceids(remainder)):
                del s.children[n:]
                continue
            taken = {k for _, _, row in s.children[n:] for k in row["mask_groups"]}
            keep = [k for k in info["mask_groups"] if k not in taken]
            key = keep[0] if len(keep) == 1 else None
            s.children[i] = (remainder, s.items[key]["name"] if key else name,
                             dict(info, group=key, mask_groups=keep, review=True))
            s.decide("nested_surface", level=level["id"], parts=len(s.children)-n)
            break


def exposed(s, host):
    layers = supports(s, 2)
    if not layers or not s.items:
        return host
    if s.routes == "surface_loads":
        from regions.cell_regions import primary_deck

        points = [(np.median(v[:, :2], axis=0), np.quantile(v[:, 2], 0.75)) for v in s.pts.values()]
        deck = primary_deck([a for a in s.levels if a["axis"] == 2],
                            s.plan["support"], points, s.hi - s.lo)
        if deck is None:
            return host
    else:
        # The layered pass has already handled all interior bays.
        deck = layers[-1]
    z = deck["end"]
    if not any(
        np.quantile(pts[:, 2], 0.75) > z + s.r * 0.005 for pts in s.pts.values()
    ):
        return host
    footprint = np.prod((s.hi[:2] - s.lo[:2]) / s.r)
    if z > s.hi[2] - s.r * 0.008 or deck["strength"] < 0.032 * footprint:
        return host
    pad = min((z - deck["start"]) * 0.08, s.r * 0.00068)
    if s.routes == "surface_loads":
        # Stay inside the measured surface band. A fixed offset can leave a thin
        # bridge of noisy platform triangles connecting otherwise distinct loads.
        pad = max(pad, min(deck["hi"][2] - z, 0.12 * (z - deck["start"]), 0.0032 * s.r))
    above, below = host.split_by_plane([0, 0, 1], z + pad)
    if not safe(below, s.thresh) or not safe(above, s.thresh):
        return host
    before = len(s.children)
    rest = [below]
    for part in shells(above):
        lo, hi = bounds(part)
        if (
            lo[2] > z + 0.009 * s.r
            or (hi - lo)[:2].max() > 0.96 * s.r
            or not separate(s, part, "exposed")
        ):
            rest.append(part)
    if len(s.children) == before:
        return host
    s.decide(
        "exposed_surface",
        level=deck["id"],
        height=float(z),
        parts=len(s.children) - before,
    )
    if s.routes == "surface_loads":
        secondary_loads(s, before, deck)
    return union(rest)


def interior_limits(s, lo, hi, pad):
    """Use the locally exposed back and floor when a bay is inset."""
    span = hi - lo
    inside = np.flatnonzero(((s.c >= lo) & (s.c <= hi)).all(1))
    if not len(inside):
        return
    points = s.c[inside]
    normals = s.n[inside]
    weights = s.w[inside]
    # A broad repeated plane can be in front of a deeper structural back.
    # Only keep it on the support if it covers this bay as well.
    for layer in s.levels:
        y = layer["end"]
        if (
            layer["axis"] != 1
            or layer["strength"] < 0.04
            or not lo[1] + 2 * pad < y < lo[1] + 0.47 * span[1]
        ):
            continue
        aligned = (normals[:, 1] > 0.88) & (abs(points[:, 1] - y) < 2 * pad)
        if weights[aligned].sum() > 0.52 * span[0] * span[2] and np.all(
            np.ptp(points[aligned], axis=0)[[0, 2]] > 0.62 * span[[0, 2]]
        ):
            lo[1] = y + 2 * pad
    aligned = (normals[:, 2] > 0.9) & (points[:, 2] < lo[2] + 2 * pad)
    if weights[aligned].sum() > 0.25 * span[0] * span[1]:
        plane = np.average(points[aligned, 2], weights=weights[aligned])
        lo[2] = min(plane + pad, lo[2] + span[2] * 0.045)


def backed_bays(s):
    """Partition only occupied zones. Keep the original back, edges, doors and decks."""
    back = [
        p
        for p in s.levels
        if p["axis"] == 1
        and p["strength"] > 0.11
        and p["end"] < s.lo[1] + 0.30 * (s.hi[1] - s.lo[1])
    ]
    xs = supports(s, 0)
    if not back or len(xs) < 2 or len(supports(s, 2)) < 2 or not s.items:
        return None
    back = max(back, key=lambda p: p["strength"])
    xs = [x for x in xs if x["hi"][2] - x["lo"][2] > 0.48 * (s.hi[2] - s.lo[2])]
    if len(xs) < 2:
        return None
    pad = 0.0023 * s.r
    posts = [(p["start"], p["end"]) for p in xs]
    # One-sided evidence at an outer edge can bound a bay without replacing the post.
    for p in s.planes:
        if p["axis"] != 0 or p["hi"][2] - p["lo"][2] < 0.48 * (s.hi[2] - s.lo[2]):
            continue
        c = p["center"]
        if p["sign"] == 1 and c < posts[0][0] - 0.06 * s.r and c - s.lo[0] < 0.05 * s.r:
            posts.insert(0, (s.lo[0], c))
        if (
            p["sign"] == -1
            and c > posts[-1][1] + 0.06 * s.r
            and s.hi[0] - c < 0.05 * s.r
        ):
            posts.append((c, s.hi[0]))
    shelves = []
    for p in s.planes:
        if p["axis"] != 2 or p["sign"] != 1 or p["hi"][0] - p["lo"][0] < 0.2 * s.r:
            continue
        neg = [
            q
            for q in s.planes
            if q["axis"] == 2
            and q["sign"] < 0
            and 0.003 * s.r < p["center"] - q["center"] < 0.05 * s.r
            and q["area"] > 0.025
        ]
        if not neg:
            continue
        bottom = max(q["center"] for q in neg)
        if shelves and bottom <= shelves[-1][1]:
            continue
        shelves.append((bottom, p["center"]))
    if len(shelves) < 2:
        return None
    centers = {k: np.median(p, axis=0) for k, p in s.pts.items()}
    targets = []
    for (_, x0), (x1, _) in zip(posts, posts[1:]):
        for (_, z0), (z1, _) in zip(shelves, shelves[1:]):
            if min(x1 - x0, z1 - z0) < s.r * 0.025:
                continue
            if not any(
                x0 < x < x1 and z0 < z < z1 and y > back["end"]
                for x, y, z in centers.values()
            ):
                continue
            # Clip into the bay only. No replacement of the entire structural envelope.
            lo = np.array([x0 + pad, back["end"] + 2 * pad, z0 + pad])
            hi = np.array([x1 - pad, s.hi[1] + pad, z1 - pad])
            interior_limits(s, lo, hi, pad)
            targets.append((lo, hi))
    if not targets or len(targets) > 64:
        return None
    import manifold3d as md

    dies = [md.Manifold.cube(hi - lo).translate(lo) for lo, hi in targets]
    content, frame = s.src.split(union(dies))
    if not safe(frame, s.thresh):
        return None
    rest = [frame]
    for block in shells(content):
        if not separate(s, block, "bay"):
            rest.append(block)
    if not s.children:
        return None
    s.decide(
        "backed_bays",
        regions=len(dies),
        parts=len(s.children),
        interiors=[[lo.tolist(), hi.tolist()] for lo, hi in targets],
    )
    return union(rest)


def link_fragments(s):
    """Keep a detached, unassigned shell with its only evidenced movable owner."""
    owners = {}
    for j, (_, _, info) in enumerate(s.children):
        if info.get("zone") in ("bay", "exposed") and info.get("group"):
            owners.setdefault(info["group"], []).append(j)
    if not owners:
        return
    merged = set()
    for i, (part, _, meta) in enumerate(s.children):
        if (
            meta.get("zone") not in ("bay", "exposed")
            or meta.get("mask_groups")
            or meta.get("group")
        ):
            continue
        votes, guard, _ = s.evidence(part)
        if len(votes) != 1 or guard > 0.025:
            continue
        k, score = next(iter(votes.items()))
        if len(owners.get(k, [])) != 1:
            continue
        j = owners[k][0]
        main, tag, info = s.children[j]
        if info.get("zone") != meta["zone"]:
            continue
        a, b = bounds(main), bounds(part)
        gap = np.maximum(0, np.maximum(a[0] - b[1], b[0] - a[1]))
        compound = (
            len(s.items[k]["ids"]) > 1
            and score > 0.25
            and np.linalg.norm(gap) < 0.12 * s.r
        )
        # Two aligned thin ends in a single bay may form one removable unit.
        aligned = (
            meta["zone"] == "bay"
            and score > 0.02
            and np.max(abs(a[:, [0, 2]] - b[:, [0, 2]])) < 0.002 * s.r
            and gap[1] > 0.04 * s.r
            and gap[1] < 0.35 * s.r
            and max(np.ptp(a[:, 1]), np.ptp(b[:, 1])) < 0.06 * s.r
        )
        if not (compound or aligned):
            continue
        combined = union([main, part])
        if (
            not safe(combined, s.thresh)
            or abs(combined.volume() - main.volume() - part.volume()) > s.thresh * 0.01
        ):
            continue
        s.children[j] = (
            combined,
            tag,
            dict(
                info, linked_fragments=info.get("linked_fragments", 0) + 1, review=True
            ),
        )
        merged.add(i)
    if merged:
        s.children = [row for i, row in enumerate(s.children) if i not in merged]
        s.decide("linked_fragments", count=len(merged))
