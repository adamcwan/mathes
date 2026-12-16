"""Search additional independent support zones after the primary attachment pass."""

import manifold3d as md
import numpy as np
from mesh_ops.geometry import bounds, clip, safe, shells, union
from regions.surfaces import paint
from regions.zones import emit_load, supports


def closest(peaks, c, r, dflt):
    candidates = [(w / (r + 0.7 * abs(x - c)), x) for x, w in peaks if abs(x - c) <= r]
    return float(max(candidates)[1]) if candidates else dflt


def bands(s, b, t):
    # Use the front surface of each measured mask. This also handles a proposal covering a visible side.
    rows = []
    for i in np.unique(s.seed)[1:]:
        if i in s.flat:
            continue
        pt = s.P[s.seed == i]
        if len(pt) < 120:
            continue
        y = float(np.quantile(pt[:, 1], 0.75))
        if y < s.lo[1] + 0.70 * (s.hi[1] - s.lo[1]):
            continue
        p = pt[
            (abs(pt[:, 1] - y) < 0.007 * s.r)
            & (pt[:, 2] >= b - 0.003 * s.r)
            & (pt[:, 2] <= t + 0.002 * s.r)
        ]
        if len(p) < 0.55 * len(pt):
            continue
        lo, hi = np.quantile(p, [0.009, 0.991], 0)
        w = hi - lo
        if (
            w[0] < s.r * 0.042
            or w[2] < s.r * 0.018
            or w[2] > 1.65 * w[0]
            or w[0] > 4 * w[2]
        ):
            continue
        rows.append(
            dict(
                low=lo,
                high=hi,
                center=0.5 * (lo + hi),
                width=w[0],
                height=w[2],
                y=y,
                idx=s.table.get(int(i)),
            )
        )
    clusters = []
    for row in sorted(rows, key=lambda x: x["center"][0]):
        for group in clusters:
            g = group[-1]
            if (
                abs(g["y"] - row["y"]) < s.r * 0.009
                and 0.68 < row["width"] / g["width"] < 1.48
                and 0.52 < row["height"] / g["height"] < 1.90
                and row["center"][0] - g["center"][0]
                < 2.16 * max(g["width"], row["width"])
            ):
                group.append(row)
                break
        else:
            clusters.append([row])
    for g in clusters:
        if len(g) < 2:
            continue
        pitch = np.median([a["width"] for a in g])
        cols = []
        for a in g:
            if not cols or a["center"][0] - cols[-1][-1]["center"][0] > 0.4 * pitch:
                cols.append([a])
            else:
                cols[-1].append(a)
        if len(cols) < 2:
            continue
        yield g, cols


def rows_on_level(s, body, z, nxt, rear):
    pad = 0.00055 * s.r
    b = z["end"] + pad
    # When the next platform has a face frame, use its lower lip, not the sheet underside.
    ceiling = [
        a["center"]
        for a in s.planes
        if a["axis"] == 2
        and a["sign"] == -1
        and nxt["end"] - 0.058 * s.r < a["center"] <= nxt["start"] + 0.001 * s.r
        and a["area"] > 0.023
        and a["hi"][0] - a["lo"][0] > 0.55 * s.r
    ]
    t = min(ceiling or [nxt["start"]]) - pad
    if t <= b + 0.025 * s.r:
        return body
    zone = (s.c[:, 2] > b) & (s.c[:, 2] < t)
    peaks = [s.peaks(0, sn, zone, 0.002) for sn in [-1, 1]]
    for group, cols in bands(s, b, t):
        x0 = min(a["low"][0] for a in group)
        x1 = max(a["high"][0] for a in group)
        front = np.median([a["y"] for a in group])
        width = np.median([a["width"] for a in group])
        height = np.median([a["height"] for a in group])
        spacing = np.diff([np.mean([r["center"][0] for r in col]) for col in cols])
        if np.max(spacing) > 1.7 * width or np.min(spacing) < 0.65 * width:
            continue
        side_lo = closest(peaks[0], x0, 0.17 * width, x0 - 0.025 * width)
        side_hi = closest(peaks[1], x1, 0.17 * width, x1 + 0.025 * width)
        # Thin flanking pairs can delimit a single shallow bin with repeated ribs.
        sides = [
            (x, y)
            for x, _ in peaks[0]
            for y, _ in peaks[1]
            if 0.002 * s.r < y - x < 0.019 * s.r
        ]
        left = [a for a, _ in sides if x0 - 2.65 * width < a < x0 + 0.08 * width]
        right = [a for _, a in sides if x1 - 0.08 * width < a < x1 + 2.65 * width]
        shallow = (
            height < 0.64 * (t - b)
            and len(left)
            and len(right)
            and max(map(len, cols)) == 1
        )
        back = rear
        top = t
        if shallow:
            side_lo = max(left) + 0.25 * pad
            side_hi = min(right) - 0.25 * pad
            yp = s.peaks(
                1, 1, zone & (s.c[:, 0] > side_lo) & (s.c[:, 0] < side_hi), 0.015
            )
            back = (
                max([u for u, _ in yp if rear < u < rear + 0.05 * s.r], default=rear)
                + pad
            )
            top = min(t, max(a["high"][2] for a in group) + 0.10 * height)
        else:
            side_lo += pad * 0.18
            side_hi = min(side_hi + pad, s.hi[0] - 0.003 * s.r)
            # No second row is inferred unless an independent set of aligned footprints supports it.
            if front - back < 0.3 * width or (t - b) > 2.95 * height:
                continue
        if side_hi - side_lo > s.r * 0.80 or side_hi <= side_lo:
            continue
        low = [side_lo, back, b]
        high = [side_hi, s.hi[1] + s.r * 0.05, top if not shallow else t]
        strip, rem = clip(body, low, high)
        if not safe(strip, s.thresh * 8):
            continue
        if shallow:
            # A low rim and disconnected contents constitute one load, not individual facade panels.
            items = strip
            if not s.emit(
                items,
                tag="shallow_load_group",
                review=True,
                zone="bay",
                rim=float(front),
                rim_height=height,
            ):
                continue
            body = rem
            n = 1
        else:
            limits = (
                [side_lo]
                + [
                    (max(a["high"][0] for a in L) + min(a["low"][0] for a in R)) * 0.5
                    for L, R in zip(cols, cols[1:])
                ]
                + [side_hi]
            )
            centers = sorted([a["center"][2] for a in group])
            gap = np.diff(centers)
            cuts = []
            for ii, value in enumerate(gap):
                if value > 0.56 * height:
                    L = [a for a in group if a["center"][2] <= centers[ii]]
                    R = [a for a in group if a["center"][2] >= centers[ii + 1]]
                    if min(len(L), len(R)) >= 2:
                        cuts.append(
                            0.5
                            * (
                                np.median([a["high"][2] for a in L])
                                + np.median([a["low"][2] for a in R])
                            )
                        )
            if len(cuts) > 3:
                continue
            blocks = []
            nextcol = strip
            for i, col in enumerate(cols):
                if i + 1 < len(cols):
                    nextcol, column = nextcol.split_by_plane([1, 0, 0], limits[i + 1])
                else:
                    column = nextcol
                for j in range(len(cuts) + 1):
                    if j < len(cuts):
                        column, part = column.split_by_plane([0, 0, 1], cuts[j])
                    else:
                        part = column
                    if not safe(part, s.thresh * 2):
                        continue
                    pts = [
                        a
                        for a in col
                        if (j == 0 or a["center"][2] >= cuts[j - 1])
                        and (j == len(cuts) or a["center"][2] < cuts[j])
                    ]
                    key = pts[0]["idx"] if len(pts) == 1 else None
                    blocks.append((part, key))
            if len(blocks) != len(cols) * (len(cuts) + 1):
                continue
            if min(g.volume() for g, _ in blocks) < 0.48 * np.median(
                [g.volume() for g, _ in blocks]
            ):
                continue
            n = len(blocks)
            for p, k in blocks:
                s.emit(
                    p,
                    idx=k,
                    tag="repeated_load" if k is None else None,
                    zone="bay",
                    front_finish=float(front),
                    review=True,
                )
            body = rem
        s.decide(
            "repeated_fronts", instances=n, low=low, high=high, shallow=bool(shallow)
        )
        s.paint.append(
            dict(region="inside", low=low, high=high, tint=s.structural_color)
        )
    return body


def independent_top(s, block):
    # A substantial rectangular subassembly may support further independent contents.
    lo, hi = bounds(block)
    face = s.faceids(block)
    region = np.zeros(len(s.f), bool)
    region[face] = True
    plane = s.peaks(2, 1, region, 0.007)
    plane = [(w, c) for c, w in plane if lo[2] + 0.05 * s.r < c < hi[2] - 0.023 * s.r]
    if not plane or hi[2] - lo[2] < 0.10 * s.r:
        emit_load(s, block, "exposed", False, True)
        return
    _, h = max(plane)
    area = region & (s.c[:, 2] < h - 0.002 * s.r)
    walls = []
    for axis in (0, 1):
        for sign in (-1, 1):
            peaks = s.peaks(axis, sign, area, 0.008)
            if not peaks:
                emit_load(s, block, "exposed", False, True)
                return
            walls.append(max(peaks, key=lambda p: p[1])[0])
    x0, x1, y0, y1 = walls
    if x1 - x0 < 0.055 * s.r or y1 - y0 < 0.035 * s.r:
        emit_load(s, block, "exposed", False, True)
        return
    pad = s.r * 0.0007
    child, outer = clip(
        block, [x0 - pad, y0 - pad, lo[2] - 0.01 * s.r], [x1 + pad, y1 + pad, h + pad]
    )
    if not safe(child, s.thresh) or not 0.42 < child.volume() / block.volume() < 0.995:
        emit_load(s, block, "exposed", False, True)
        return
    emit_load(s, child, "subassembly", False, True)
    s.decide("secondary_support", walls=walls, top=h)
    for p in shells(outer):
        if safe(p, s.thresh):
            emit_load(s, p, "surrounding", False, True)
        else:
            s.discards.append(p)


def secondary(s, host):
    zs = supports(s, 2)
    if len(zs) < 2 or s.rebuild is not None:
        return host
    data = [e for e in s.decisions if e["type"] == "surface_attachment"]
    if not data or data[-1]["free"]:
        return host
    rear = next(a for a in s.levels if a["id"] == data[-1]["support"])
    if rear["strength"] < 0.14:
        return host
    s.discards = []
    face = (
        (s.n[:, 1] > 0.95)
        & (s.c[:, 2] < zs[0]["end"] * 0.86)
        & (abs(s.c[:, 1] - s.hi[1]) < 0.023 * s.r)
    )
    if not face.any():
        face = (
            (s.n[:, 1] > 0.95)
            & (s.c[:, 2] < zs[-1]["start"])
            & (abs(s.c[:, 1] - s.hi[1]) < 0.023 * s.r)
        )
    s.structural_color = paint(s, face)
    body = host
    for a, b in zip(zs, zs[1:]):
        body = rows_on_level(s, body, a, b, rear["end"] + 0.002 * s.r)
    # Tops above a broad plane are independent even when a vertical support coexists.
    cut = zs[-1]["end"] + 0.00063 * s.r
    layer, base = body.split_by_plane([0, 0, 1], cut)
    other = [base]
    n = len(s.children)
    for m in shells(layer):
        lo, hi = bounds(m)
        if (
            not safe(m, 3 * s.thresh)
            or hi[0] - lo[0] > 0.70 * s.r
            or lo[2] > cut + 0.002 * s.r
            or hi[2] - lo[2] < 0.012 * s.r
            or hi[1] - lo[1] < 0.014 * s.r
        ):
            other.append(m)
            continue
        independent_top(s, m)
    if len(s.children) > n:
        zone = (s.n[:, 2] > 0.98) & (abs(s.c[:, 2] - zs[-1]["end"]) < 0.0011 * s.r)
        tint = paint(s, zone)
        s.paint.append(
            dict(
                axis=2,
                level=zs[-1]["end"],
                extent=0.0016 * s.r,
                low=s.lo,
                high=s.hi,
                tint=tint,
            )
        )
        s.decide("upper_surface", count=len(s.children) - n)
    host = union([*other, *s.discards])
    frame_fit(s, zs, rear, host)
    return host


def frame_fit(s, zs, rear, host):
    # Recover legs from an unobstructed section below the lowest paired surface.
    below = [
        p["center"]
        for p in s.planes
        if p["axis"] == 2
        and p["sign"] == -1
        and p["area"] > 0.02
        and p["center"] <= zs[0]["start"]
    ]
    if not below or min(below) - s.lo[2] < 0.018 * s.r:
        return
    feet = []
    for step in [0.28, 0.55, 0.79]:
        foot = []
        for b in s.src.slice(s.lo[2] + step * (min(below) - s.lo[2])).decompose():
            box = np.array(b.bounds()).reshape(2, 2)
            if b.area() < 0.0002 * s.r * s.r or np.ptp(box, axis=0).max() > 0.088 * s.r:
                continue
            foot.append(box)
        if len(foot) < 4:
            return
        feet.append(
            np.stack(
                sorted(
                    foot,
                    key=lambda q: (
                        q[0, 1] > s.lo[1] + (s.hi[1] - s.lo[1]) * 0.5,
                        q[0, 0],
                    ),
                )
            )
        )
    if len(set(len(f) for f in feet)) != 1:
        return
    feet = np.stack(feet)
    if np.ptp(feet, axis=0).max() > 0.009 * s.r:
        return
    legs = np.median(feet, axis=0)
    start = legs.min(axis=(0, 1))
    end = legs.max(axis=(0, 1))
    if np.min((end - start) / (s.hi - s.lo)[:2]) < 0.74:
        return
    zones = [p for p in s.decisions if p["type"] == "repeated_fronts"]
    if len(zones) < 2 or not any(p["type"] == "upper_surface" for p in s.decisions):
        return
    solids = []

    def beam(lo, hi):
        size = np.asarray(hi) - lo
        if size.min() > 0:
            solids.append(md.Manifold.cube(size).translate(lo))

    for a, b in legs:
        beam([*a, s.lo[2]], [*b, zs[-1]["end"] - 0.001 * s.r])
    pad = 0.00055 * s.r
    for j, z in enumerate(zs):
        face = [
            a["center"]
            for a in s.planes
            if a["axis"] == 2
            and a["sign"] == -1
            and z["end"] - 0.058 * s.r < a["center"] <= z["start"] + 0.001 * s.r
            and a["area"] > 0.023
            and a["hi"][0] - a["lo"][0] > 0.55 * s.r
        ]
        base = min(face or [z["start"]])
        top = z["end"] + (0.00063 * s.r if j == len(zs) - 1 else pad)
        # A thin shelf with deeper perimeter rails is distinct from a thick working surface.
        if z["start"] - base > 0.009 * s.r:
            beam([*start, z["start"]], [*end, top])
            for a, b in legs:
                beam([start[0], a[1], base], [end[0], b[1], z["start"] + 0.001 * s.r])
                beam([a[0], start[1], base], [b[0], end[1], z["start"] + 0.001 * s.r])
        else:
            beam([*start, base], [*end, top])
    # Retain the back sheet without the original footprints of bonded loads.
    plane = rear["end"] + s.thickness(rear) * 0.16
    beam([start[0], rear["start"], min(below)], [end[0], plane, rear["hi"][2]])
    new = union(solids)
    if len(shells(new)) != 1:
        return
    delta = abs(new.volume() - host.volume()) / s.src.volume()
    if delta > 0.10:
        return
    colors = [s.structural_color, s.paint[-1]["tint"], s.repairs[0]["rgb"]]
    s.rebuild = new
    # Remove structural material only inside a validated reconstructed frame.
    for idx, (m, name, data) in enumerate(s.children):
        if data.get("zone") != "bay":
            continue
        a, b = bounds(m)
        eps = s.r * 0.00016
        if "front_finish" in data:
            lo = a.copy() - 0.01 * s.r
            hi = b.copy() + 0.01 * s.r
            hi[1] = data["front_finish"] + 0.0015 * s.r
            for low, high in legs:
                if a[0] < high[0] < a[0] + 0.10 * (b[0] - a[0]):
                    lo[0] = max(lo[0], high[0] + eps)
                if b[0] - 0.10 * (b[0] - a[0]) < low[0] < b[0]:
                    hi[0] = min(hi[0], low[0] - eps)
            sample, _ = clip(m, lo, hi)
            if not safe(sample, 0.93 * m.volume()):
                continue
            revised = shells(sample)[0]
        elif "rim" in data:
            # Restore the bottom of an open tray bonded to its deck. Reject fragments that cross the upper rail.
            hh = data["rim_height"]
            lid = b[2] - 0.058 * (b[2] - a[2])
            trim, _ = m.split_by_plane([0, 0, -1], -lid)
            if trim.volume() < 0.965 * m.volume():
                trim = m
            trim = union([q for q in shells(trim) if safe(q, s.thresh * 0.3)])
            x0, y0, z0 = a
            x1, y1, z1 = b
            d = min((x1 - x0) * 0.012, hh * 0.12)
            base = md.Manifold.cube([x1 - x0, data["rim"] - y0, d]).translate(a)
            lip = md.Manifold.cube([x1 - x0, d, hh]).translate(a)
            revised = union([trim, base, lip])
        else:
            continue
        final = revised - new
        if not safe(final, 0.92 * m.volume()):
            continue
        clean = union([p for p in shells(final) if p.volume() > 0.002 * final.volume()])
        if not safe(clean, 0.92 * m.volume()):
            continue
        data["recovered_volume_change"] = clean.volume() / m.volume() - 1
        s.children[idx] = (clean, name, data)
    s.repairs.insert(
        0,
        dict(
            kind="post_frame",
            rgb=colors[0],
            colors=colors,
            legs=legs,
            top=zs[-1]["end"] + 0.00063 * s.r,
            veneer=s.thickness(zs[-1]) * 0.24,
        ),
    )
    s.decide(
        "frame_recovery",
        posts=len(legs),
        deck_count=len(zs),
        relative_volume_change=delta,
    )
