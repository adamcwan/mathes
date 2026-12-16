"""Detect round neighbors with stable circular sections at two different heights."""

import cv2
import numpy as np
from geometry import bounds, safe, shells, union


def circular(m, base, r):
    discs = []
    for p in m.slice(base).to_polygons():
        a = p.astype("f")
        (cx, cy), rad = cv2.minEnclosingCircle(a / r)
        if rad < 0.007 or cv2.contourArea(a / r, oriented=True) < 0.86 * np.pi * rad**2:
            continue
        discs.append((np.array([cx, cy]) * r, rad * r))
    return sorted(discs, key=lambda e: e[1])


def radial(s, m, keys):
    if not keys or not any(s.items[k]["shape"] == "round" for k in keys):
        return None
    lo, hi = bounds(m)
    A = circular(m, lo[2] + s.r * 0.006, s.r)
    B = circular(m, lo[2] + s.r * 0.013, s.r)
    A = [
        (c, r)
        for c, r in A
        if any(
            np.linalg.norm(c - d) < r * 0.18 and 0.8 * r < u < 1.38 * r for d, u in B
        )
    ]
    if len(A) < 2:
        return None
    out = []
    obj = m
    for j, (p, r) in enumerate(A[:-1]):
        x, y = min(A[j + 1 :], key=lambda e: np.linalg.norm(e[0] - p) - e[1])
        L = np.linalg.norm(p - x)
        if L < 0.95 * (r + y) or L > 1.65 * (r + y):
            return None
        n = (p - x) / L
        if any((p - ctr) @ n < r + 0.78 * rad for ctr, rad in A[j + 1 :]):
            return None
        delta = min(0.97 * r, max(0.78 * r, L - 1.32 * y))
        # Prefer a tangent to the smaller of two touching convex solids.
        split = np.r_[n, 0.0]
        for fraction in [1.0, 0.92, 0.84, 0.76, 0.68]:
            item, remain = obj.split_by_plane(split, p @ n - delta * fraction)
            if len(shells(item)) == 1:
                break
        if not safe(item, s.thresh) or not safe(remain, s.thresh):
            return None
        if (
            len(shells(item)) != 1
            or item.volume() > np.pi * r * r * (hi[2] - lo[2]) * 1.30
        ):
            return None
        out.append(item)
        obj = remain
    out.append(obj)
    avail = set(keys)
    res = []
    for item in sorted(out, key=lambda x: -x.volume()):
        w = s.evidence(item)[0]
        k = max(avail, key=lambda q: w.get(q, 0.0), default=None)
        if k and w.get(k, 0.0) > 0.05:
            avail.remove(k)
            res.append((item, [k]))
        else:
            res.append((item, []))
    if avail:
        return None
    s.decide("radial_neighbors", count=len(res))
    return res


def detach_spurs(s, m, top):
    # Unwanted slivers must be thin, disconnected on one side of the cut
    # and supported by neither the main profile nor a full handle loop.
    lo, hi = bounds(m)
    span = hi[2] - lo[2]

    def candidate(t):
        z = lo[2] + span * (1 - t if top else t)
        sizes = sorted([u.area() for u in m.slice(z).decompose()], reverse=True)
        if len(sizes) < 2 or sizes[1] > 0.085 * sizes[0]:
            return
        end, keep = m.split_by_plane([0, 0, 1 if top else -1], z if top else -z)
        parts = shells(end)
        if len(parts) < 2 or min(parts[0].volume(), keep.volume()) < s.thresh:
            return
        rest = union(parts[1:])
        if rest.volume() > 0.012 * m.volume():
            return
        cleaned = union([parts[0], keep])
        if len(shells(cleaned)) == 1 and safe(cleaned, s.thresh):
            return cleaned, rest

    for t in np.arange(0.51, 0.035, -0.033):
        result = candidate(t)
        if result:
            s.decide(
                "trim_tangent", fraction=result[1].volume() / m.volume(), upper=top
            )
            return result
    return m, None
