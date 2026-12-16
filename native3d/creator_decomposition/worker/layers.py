import numpy as np
from geometry import bounds, clip, safe, shells, slab, union
from roundparts import detach_spurs, radial
from surfaces import fit_layers, paint


def plane_neck(m, n, c, span):
    u = np.array([0.0, 1.0, 0.0])
    t = np.cross(u, n)
    if np.linalg.norm(t) < 0.01:
        u = np.array([1.0, 0.0, 0.0])
        t = np.cross(u, n)
    t /= np.linalg.norm(t)
    R = np.stack([t, np.cross(n, t), n])
    local = m.transform(np.column_stack([R, np.zeros(3)]))
    w = np.linspace(-1.0, 1.0, 17)
    areas = np.array([local.slice(c + q * span).area() for q in w])
    return (
        c
        + span * w[np.argmin(areas + (np.median(areas) * 0.19 + span**2 * 0.22) * w**2)]
    )


def divide(s, m, keys):
    # Split between the best-separated pairs along a locally fitted object axis.
    def segment(m, keys):
        if len(keys) < 2 or m.volume() < s.thresh * 2:
            return [(m, keys)]
        cuts = []
        for dim in [0, 2]:
            ordered = sorted(keys, key=lambda k: ref[k][0][dim])
            for j in range(1, len(keys)):
                left = ordered[:j]
                right = ordered[j:]
                n = np.eye(3)[dim]
                if dim == 0:
                    n[2] = -0.5 * (ref[left[-1]][1] + ref[right[0]][1])
                    n = n / np.linalg.norm(n)
                a = max(np.quantile(s.pts[g] @ n, 0.98) for g in left)
                b = min(np.quantile(s.pts[g] @ n, 0.02) for g in right)
                cuts.append(
                    (
                        b - a - 0.0005 * s.r * abs(j - len(keys) * 0.5),
                        float((a + b) * 0.5),
                        n,
                        left,
                        right,
                    )
                )
        score, c, n, L, R = max(cuts, key=lambda row: row[0])
        if score < -0.033 * s.r:
            return [(m, keys)]
        mid = plane_neck(m, n, c, 0.007 * s.r)
        right, left = m.split_by_plane(n, mid)
        if not (safe(right, s.thresh) and safe(left, s.thresh)):
            return [(m, keys)]
        a, b = s.evidence(left)[0], s.evidence(right)[0]
        if not any(k in a for k in L) or not any(k in b for k in R):
            return [(m, keys)]
        return segment(left, L) + segment(right, R)

    ref = {}
    for k in keys:
        pts = s.pts[k]
        slope = 0.0
        u = pts[:, 0]
        z = pts[:, 2]
        if np.ptp(z) > np.ptp(u) * 1.1 and s.items[k]["shape"] != "round":
            slope = float(np.clip(np.polyfit(z, u, 1)[0], -0.95, 0.95))
        ref[k] = [np.median(pts, 0), slope]
    return segment(m, keys)


def horizontal(s, host):
    levels = sorted([e for e in s.levels if e["axis"] == 2], key=lambda a: a["end"])
    levels = [
        e for j, e in enumerate(levels) if not j or levels[j - 1]["end"] < e["start"]
    ]
    if not levels:
        return host
    open_style = s.routes == "layered"
    pad = s.r * (0.00068 if open_style else 0.00057)
    posts = []
    candidates = []
    rest = host
    others = []
    # Preserve dividers, structural columns and any islands crossing the upper support face.
    for j, l in enumerate(levels):
        if open_style and j == len(levels) - 1:
            break
        bottom = l["end"] + pad
        top = (
            levels[j + 1]["start"] - pad
            if j + 1 < len(levels)
            else s.hi[2] + s.r * 0.02
        )
        if top - bottom < 0.02 * s.r:
            continue
        block, remain = slab(rest, 2, bottom, top)
        rest = union(remain)
        for p in shells(block):
            if not safe(p, s.thresh):
                others.append(p)
                continue
            lo, hi = bounds(p)
            width = hi - lo
            on_floor = lo[2] < bottom + 0.005 * s.r
            full = hi[2] >= top - 0.002 * s.r
            if full and on_floor and max(width[:2]) < 0.095 * s.r:
                posts.append(np.r_[lo[:2], hi[:2]])
            g, guard, aux = s.evidence(p)
            if full and not (open_style and g and max(g.values()) > max(guard, 0.04)):
                others.append(p)
                continue
            if guard > max(0.08, max(g.values(), default=0) * 1.6) and not open_style:
                others.append(p)
                continue
            candidates.append((p, j, full, g, guard, aux, on_floor))
    # Match each VLM proposal to its strongest coherent island before cutting.
    assignments = [[] for c in candidates]
    for k in s.items:
        choices = []
        for i, (m, j, full, g, guard, aux, on_floor) in enumerate(candidates):
            if k not in g:
                continue
            lo, hi = bounds(m)
            pts = s.pts[k]
            within = (
                ((pts >= lo - 0.003 * s.r) & (pts <= hi + 0.003 * s.r)).all(1).mean()
            )
            if within < 0.15:
                continue
            choices.append((within * np.sqrt(g[k]), i))
        if choices:
            assignments[max(choices)[1]].append(k)
    for i, (m, j, full, g, guard, aux, on_floor) in enumerate(candidates):
        keys = assignments[i]
        lo, hi = bounds(m)
        if not open_style:
            # A cell load must have a free upper boundary and strong foreground overlap.
            if (
                not keys
                or len(keys) > 1
                or full
                or not on_floor
                or guard > 0.07
                or max(hi[0] - lo[0], hi[2] - lo[2]) > 0.46 * s.r
            ):
                others.append(m)
                continue
            k = keys[0]
            pts = s.pts[k]
            w = np.ptp(np.quantile(pts, [0.01, 0.99], 0), 0)
            if (
                hi[0] - lo[0] > w[0] * 1.44 + 0.009 * s.r
                or hi[2] - lo[2] > w[2] * 1.43 + 0.008 * s.r
                or g[k] < 0.04
            ):
                others.append(m)
                continue
            if s.emit(m, idx=k, layer=j, aux_support=aux):
                s.paint.append(dict(low=lo, high=hi, axis=2, level=levels[j]["end"]))
            else:
                others.append(m)
            continue
        if full and keys:
            a = np.concatenate([s.pts[t] for t in keys])
            # Remove incidental connection to a narrow upright.
            x0, x1 = np.quantile(a[:, 0], [0.004, 0.996])
            if hi[0] - lo[0] > 1.28 * (x1 - x0) and hi[2] - lo[2] > 1.1 * np.ptp(
                a[:, 2]
            ):
                ceiling = min(
                    hi[2] + 0.01 * s.r,
                    np.quantile(a[:, 2], 0.998) + 0.055 * np.ptp(a[:, 2]),
                )
                v, rem = clip(
                    m,
                    [x0 - 0.001 * s.r, s.lo[1] - 0.1 * s.r, lo[2] - 0.01 * s.r],
                    [x1 + 0.001 * s.r, s.hi[1] + 0.1 * s.r, ceiling],
                )
                if safe(v, s.thresh):
                    m = v
                    others.append(rem)
        if not keys:
            if (
                m.volume() > 0.000009 * s.r**3
                and max(hi[:2] - lo[:2]) < 0.5 * s.r
                and (on_floor or aux > 0.12)
                and not full
            ):
                s.emit(m, tag="unresolved_group", layer=j, aux_support=aux)
            else:
                others.append(m)
            continue
        circular_group = radial(s, m, keys)
        for part, ks in circular_group or divide(s, m, keys):
            if ks and s.items[ks[0]]["shape"] == "round" and (full or circular_group):
                for _ in range(3):
                    part, sliver = detach_spurs(s, part, full)
                    if sliver is None:
                        break
                    others.append(sliver)
            for xi, c in enumerate(shells(part)):
                if c.volume() < s.thresh:
                    others.append(c)
                    continue
                valid = ks[0] if len(ks) == 1 and xi == 0 else None
                s.emit(
                    c,
                    idx=valid,
                    tag=None if valid else "attached_group",
                    layer=j,
                    aux_support=aux,
                )
    host = union([rest, *others])
    if open_style:
        fit_layers(s, levels, posts, pad)
    else:
        if s.paint:
            sel = (s.n[:, 2] > 0.97) & (
                abs(s.c[:, 2] - levels[-1]["end"]) < s.r * 0.0014
            )
            if sel.sum() > 8:
                s.repairs.append(dict(kind="paint", rgb=paint(s, sel)))
    s.decide(
        "horizontal",
        levels=len(levels),
        candidate_islands=len(candidates),
        protected_posts=len(posts),
    )
    return host
