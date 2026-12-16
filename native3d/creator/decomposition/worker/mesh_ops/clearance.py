"""Bounded in-plane depenetration for a load on a refitted structural surface.
Reject motions which break contact, enter a sibling or leave the surface.
"""

import numpy as np
from mesh_ops.geometry import bounds


def adjust(s):
    if s.rebuild is None or not s.repairs:
        return
    style = s.repairs[0]["kind"]
    if style not in ("strips", "panel"):
        return
    normal = 2 if style == "strips" else 1
    axes = [j for j in range(3) if j != normal]
    frame = s.rebuild
    placed = [p.translate(q.get("offset", [0, 0, 0])) for p, _, q in s.children]
    limit = 0.006 * s.r
    tol = 0.00006 * s.r

    def near(p, q, pad):
        a, b = bounds(p)
        c, d = bounds(q)
        return ((a <= d + pad) & (b >= c - pad)).all()

    for i, (obj, tag, info) in enumerate(s.children):
        p = placed[i]
        x = frame ^ p
        ratio = max(0.0, x.volume() / p.volume())
        if ratio < 0.00001:
            continue
        info["initial_overlap"] = ratio
        if ratio > 0.055:
            info["review"] = True
            continue
        center = bounds(p).mean(0)
        inter = bounds(x).mean(0)
        peers = [q for j, q in enumerate(placed) if j != i and near(p, q, limit)]
        # The shift is bounded in world scale and in relation to the moving part.
        span = min(limit, 0.14 * min(np.ptp(bounds(p), axis=0)[axes]))
        u = (center - inter)[axes]
        phase = float(np.arctan2(u[1], u[0]))
        options = []
        for theta in [j * np.pi / 4 for j in range(8)] + [phase]:
            vec = np.zeros(3)
            vec[axes] = [np.cos(theta), np.sin(theta)]

            def blocked(step):
                m = p.translate(vec * step)
                return (frame ^ m).volume() > p.volume() * 1.0e-8 or any(
                    near(m, n, tol)
                    and (m ^ n).volume() > min(m.volume(), n.volume()) * 1.0e-7
                    for n in peers
                )

            if blocked(span):
                continue
            lo, hi = 0.0, span
            for _ in range(9):
                dist = (lo + hi) / 2
                if blocked(dist):
                    lo = dist
                else:
                    hi = dist
            hi = min(span, hi + tol)
            if blocked(hi):
                continue
            shifted = p.translate(hi * vec)
            if shifted.min_gap(frame, 4 * tol) > tol:
                continue
            options.append((hi, hi * vec, shifted))
        if not options:
            info["review"] = True
            s.decide("retain_contact_for_review", index=i + 1, overlap=ratio)
            continue
        length, delta, shifted = min(options, key=lambda v: v[0])
        placed[i] = shifted
        info["offset"] = np.asarray(info.get("offset", np.zeros(3))) + delta
        s.decide(
            "in_plane_clearance",
            index=i + 1,
            initial_overlap=ratio,
            step=length,
            after=max(0.0, (frame ^ shifted).volume() / shifted.volume()),
        )
