"""Repair occupied structural neighborhoods, retaining source face IDs through CSG."""

import time

import manifold3d as md
import numpy as np
from mesh_ops.geometry import bounds, safe, shells, slab, union
from mesh_ops.geometry import data


def trim_layers(s, host, guide, rec):
    # Independent loaded islands can be bonded to the deck or underside in the original mesh.
    posts = np.asarray(rec["posts"])
    levels = rec["levels"]
    rest = host
    keep = []
    removed = 0
    recovered = 0
    for j, (a, b) in enumerate(zip(levels, levels[1:])):
        z0, z1 = a[1], b[0] - 0.00068 * s.r
        lane, pieces = slab(rest, 2, z0, z1)
        rest = union(pieces)
        for m in shells(lane):
            lo, hi = bounds(m)
            size = hi - lo
            through = size[2] > 0.92 * (z1 - z0)
            aligned = (
                np.linalg.norm(posts - np.r_[lo[:2], hi[:2]], axis=1).min()
                < s.r * 0.024
            )
            if through or aligned:
                keep.append(m)
                continue
            supported = lo[2] < z0 + 0.001 * s.r
            if (
                supported
                and min(size[:2]) > 0.015 * s.r
                and size[2] > 0.023 * s.r
                and safe(m, 6 * s.thresh)
            ):
                g, protected, extra = s.evidence(m)
                # Do not convert narrow fittings or uncertain fragments into movable parts.
                if (
                    len(g)
                    or extra > 0.11
                    or (size[2] > 0.05 * s.r and min(size[:2]) > 0.03 * s.r)
                ) and not any(
                    (m ^ obj).volume() > m.volume() * 1e-6 for obj, _, _ in s.children
                ):
                    if s.emit(
                        m,
                        tag="supported_group",
                        layer=j,
                        review=True,
                        aux_support=extra,
                    ):
                        recovered += 1
                        continue
            removed += 1
    clean = union([rest, *keep])
    # Rejoin the measured slats below a footprint without filling the original gaps with a skin.
    # Keep the actual end pieces, uprights, front edge, base and unobstructed top trim.
    rails = np.array(rec["strips"])
    xs = posts[:, [0, 2]].mean(1)
    left = posts[xs < np.median([xs.min(), xs.max()]), 2].max() + 0.0004 * s.r
    right = posts[xs > np.median([xs.min(), xs.max()]), 0].min() - 0.0004 * s.r
    y0 = rails[:, 1].min() + 0.001 * s.r
    y1 = rails[:, 3].max() - 0.001 * s.r
    masks = []
    if right - left > 0.32 * s.r and y1 > y0:
        for i, (lo, hi) in enumerate(levels):
            # Cut from the occupied face to mid-depth, retaining the underside of the lowest deck.
            if i == len(levels) - 1:
                continue
            z = lo + (hi - lo) * 0.33 if i == 0 else lo - 0.001 * s.r
            a = [left, y0, z]
            b = [right, y1, hi + 0.0002 * s.r]
            masks.append(md.Manifold.cube(np.subtract(b, a)).translate(a))
    if masks:
        mask = union(masks)
        patch = guide ^ mask
        proposal = (clean - mask) + patch
        if safe(proposal, 0.89 * clean.volume()) and len(shells(proposal)) == 1:
            clean = proposal
            s.decide("restore_deck_gaps", occupied_intervals=len(masks))
    out = shells(clean)
    if len(out) > 1 and out[0].volume() < 0.996 * clean.volume():
        raise ValueError("separated structural rails")
    s.decide("localized_contacts", removed_islands=removed, recovered=recovered)
    return out[0]


def patch_decks(s, host, rec):
    m = shells(host)[0]
    # Clip only small protrusions beyond an established rim. Never plane down the full surface.
    planes = [p for p in s.paint if p.get("axis") == 1]
    if planes:
        q = planes[0]
        upper = q["low"][2]
        edge = q["level"] + q["extent"] * 0.57
        tool = md.Manifold.cube([s.r * 1.3, s.r, s.r]).translate(
            [s.lo[0] - 0.1 * s.r, edge, upper]
        )
        if (m ^ tool).volume() < 0.003 * m.volume():
            m = shells(m - tool)[0]
    # A component crossing the support edge at a load contact can be a dangling part of that load.
    posts = np.asarray(rec["legs"])
    edge = float(posts[:, :, 1].max() + 0.00042 * s.r)
    deck = rec["top"]
    spill, core = m.split_by_plane([0, 1, 0], edge)
    keep = []
    moved = 0
    for piece in shells(spill):
        lo, hi = bounds(piece)
        if (
            hi[2] > deck - 0.0001 * s.r
            and lo[2] < deck - 0.009 * s.r
            and hi[1] > edge + 0.002 * s.r
            and piece.volume() < 0.001 * m.volume()
        ):
            for j, (part, name, meta) in enumerate(s.children):
                if abs(bounds(part)[0, 2] - deck) > 0.0002 * s.r:
                    continue
                a, b = bounds(part)
                if b[1] < edge or a[0] > hi[0] or b[0] < lo[0]:
                    continue
                joined = part + piece
                if len(shells(joined)) == 1 and safe(joined, part.volume()):
                    s.children[j] = (joined, name, meta)
                    moved += 1
                    rec.setdefault("overhangs", []).append([lo, hi])
                    break
            else:
                keep.append(piece)
        else:
            keep.append(piece)
    if moved:
        m = union([core, *keep])
        s.decide("reunite_overhang", n=moved)
    # Close exposed rear scars only in occupied recesses that already meet a backing sheet.
    posts = np.array(rec["legs"])
    p = next(
        (
            a
            for a in s.levels
            if a["id"]
            in [e["support"] for e in s.decisions if e["type"] == "surface_attachment"]
        ),
        None,
    )
    if p:
        t = s.thickness(p)
        front = p["end"]
        rear = p["start"]
        patches = []
        for row in s.decisions:
            if row["type"] != "repeated_fronts":
                continue
            a, b = np.asarray(row["low"]), np.asarray(row["high"])
            if row["shallow"] or abs(a[1] - front) > 0.5 * t:
                continue
            gap = (b - a)[2]
            pts = [s.src.slice(a[2] + gap * u).bounds() for u in (0.25, 0.55, 0.75)]
            if not all(r[1] < front + 0.1 * t for r in pts):
                continue
            lo = [a[0] - 0.002 * s.r, rear + 0.25 * t, a[2] - 0.002 * s.r]
            hi = [
                b[0] + 0.002 * s.r,
                min(front + 0.045 * t, a[1] - 0.0001 * s.r),
                b[2] + 0.002 * s.r,
            ]
            patches.append(md.Manifold.cube(np.subtract(hi, lo)).translate(lo))
        if patches:
            fixed = m + union(patches)
            if len(fixed.decompose()) == 1 and fixed.volume() < m.volume() * 1.06:
                m = fixed
                s.decide("rear_local", n=len(patches))
    return m


def local(s, host):
    if s.rebuild is None or not s.repairs:
        return host
    t = time.perf_counter()
    rec = s.repairs[0]
    style = rec["kind"]
    before = list(s.children)
    try:
        if style == "strips":
            m = trim_layers(s, host, s.rebuild, rec)
        elif style == "profile":
            # The guide retains the measured feet and crown. Only the break is reconstructed.
            m = s.rebuild
        elif style == "grid":
            m = shells(host)[0]
        elif style == "post_frame":
            m = patch_decks(s, host, rec)
        elif style == "panel":
            axis = 1
            edge = bounds(s.rebuild)[1, axis]
            front, base = host.split_by_plane([0, 1, 0], edge + 0.000012 * s.r)
            panels = [p for p in shells(base) if safe(p, 0.002 * host.volume())]
            if len(panels) != rec["panels"]:
                raise ValueError("panel count")
            m = union(panels)
        else:
            return host
        if (
            not safe(m, 0.80 * s.rebuild.volume())
            or m.volume() > 1.20 * s.rebuild.volume()
        ):
            raise ValueError("mass change")
        v, f, ids = data(m, s.id)
        check = md.Manifold(md.Mesh(v, f.astype("I")))
        if (
            check.status() != md.Error.NoError
            or check.is_empty()
            or not (ids >= 0).any()
        ):
            raise ValueError("invalid export")
        s.use_local = True
        s.decide(
            "contact_repair",
            kind=style,
            kept=int((ids >= 0).sum()),
            inferred=int((ids < 0).sum()),
            components=len(shells(m)),
            seconds=time.perf_counter() - t,
        )
        return m
    except (ValueError, IndexError, RuntimeError) as e:
        s.children = before
        s.decide("reject_contact_repair", reason=str(e))
        return host
