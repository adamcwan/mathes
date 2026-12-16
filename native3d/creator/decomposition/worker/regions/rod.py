import manifold3d as md
import numpy as np
from mesh_ops.geometry import safe, shells, slab, union
from PIL import Image
from scipy.ndimage import label, maximum_filter


def tube(pts, r):
    balls = [md.Manifold.sphere(r, 16).translate(pt) for pt in pts]
    return union([md.Manifold.batch_hull([a, b]) for a, b in zip(balls, balls[1:])])


def suspended(s):
    shaft = s.graph.get("shaft")
    if not shaft:
        return s.src
    xy = np.array(shaft["xy"])
    rad = shaft["r"]
    v = np.load(s.d / "raw.npz")
    uv = v["uv"].mean(1)
    tex = np.array(Image.open(s.d / "tex0.png").convert("RGB"))[::-1]
    x, y = np.clip(
        (uv * tex.shape[1::-1]).astype(int), 0, np.array(tex.shape[1::-1]) - 1
    ).T
    color = tex[y, x].astype("f")
    V = s.c[:, :2] - xy
    R = np.linalg.norm(V, axis=1)
    Z = s.c[:, 2]
    zlo, _zhi = s.lo[2], s.hi[2]
    region = (abs(R - rad) < rad * 0.10) & (np.abs(s.n[:, 2]) < 0.18)
    if region.sum() < 20:
        return s.src
    shade = np.median(color[region], axis=0)
    dist = np.linalg.norm(color - shade, axis=1)
    finish = dist < np.clip(np.percentile(dist[region], 75) * 2.3, 11, 35)
    # Find connected off-axis surface modes of the same finish.
    spacing = max(rad * 0.38, s.r / 300)
    q = np.floor((s.c - s.lo) / spacing).astype(int)
    ext = q.max(0) + 2
    vol = np.zeros(ext, bool)
    ok = finish & (R > 4.0 * rad)
    vol[tuple(q[ok].T)] = True
    V3, n = label(maximum_filter(vol, 3), structure=np.ones((3, 3, 3)))
    ids = V3[tuple(q.T)]
    modes = []
    foot = []
    heights = [np.quantile(p[:, 2], 0.985) for p in s.pts.values() if len(p)]
    if not heights:
        return s.src
    target = float(np.median(heights))
    for j in range(1, n + 1):
        I = ok & (ids == j)
        if I.sum() < 40:
            continue
        if np.median(Z[I]) < zlo + 0.18 * s.r:
            foot.append(np.percentile(Z[I], 98))
            continue
        if np.quantile(R[I], 0.97) < 6.8 * rad or np.median(Z[I]) > target + rad * 3.7:
            continue
        reach = np.quantile(R[I], 0.95) - rad * 0.44
        start = np.quantile(Z[I], 0.17)
        end = np.quantile(Z[I], 0.96) - rad * 0.55
        vec = np.median(V[I] / R[I, None], 0)
        vec /= np.linalg.norm(vec)
        if (
            end - start < rad
            or np.median(np.abs(V[I] @ np.array([-vec[1], vec[0]]))) > rad * 1.7
        ):
            continue
        modes.append(dict(vector=vec, reach=reach, start=start, end=end))
    if not modes or not foot:
        return s.src
    base = float(max(foot) + rad * 0.42)
    ztop = float(max(a["start"] for a in modes) - rad * 0.84)
    ztip = float(max(a["end"] for a in modes) + rad * 0.8)
    s.decide("profile", axis=xy, radius=rad, arms=modes, band=[base, ztop], upper=ztip)
    section, orig = slab(s.src, 2, base, ztop)
    _, feet = s.src.split_by_plane([0, 0, 1], base + rad * 0.06)
    crown, _ = s.src.split_by_plane([0, 0, 1], ztip)
    crown = shells(crown)[0]
    shaftbody = md.Manifold.cylinder(
        ztip - base + rad * 0.35, rad, quality=40
    ).translate([*xy, base - rad * 0.15])
    clear = md.Manifold.cylinder(ztop - base + rad, rad * 1.065, quality=40).translate(
        [*xy, base - rad * 0.5]
    )
    body = [feet, shaftbody, crown]
    stencils = []
    for a in modes:
        h = a["end"] - a["start"]
        pts = [
            [*list(xy + a["vector"] * a["reach"] * t), a["start"] + u * h]
            for t, u in [
                (0.001, 0),
                (0.6, 0),
                (0.76, 0.055),
                (0.88, 0.23),
                (0.965, 0.56),
                (1.0, 1.0),
            ]
        ]
        body.append(tube(pts, rad * 0.71))
        stencils.append(tube(pts, rad * 0.78))
    frame = union(body)
    stencil = union(stencils)
    if len(frame.decompose()) != 1:
        s.decide("refused_disconnected_profile")
        return s.src
    for part in shells(section - clear):
        if not safe(part, s.thresh * 3):
            continue
        face = s.faceids(part)
        fg = face[~finish[face]]
        if len(fg) < len(face) * 0.3:
            continue
        # Locate transitions from payload to continuous branch material.
        for a in modes:
            if a["start"] >= ztop:
                continue
            vec = a["vector"]
            slope = np.r_[vec, 0.0]
            high = fg[Z[fg] > a["start"] - rad * 1.55]
            if len(high) < 50:
                continue
            near = face[finish[face] & (Z[face] > a["start"] - rad * 1.55)]
            if len(near) < 20:
                continue
            limit = np.percentile(s.c[high] @ slope, 96)
            if np.quantile(s.c[near] @ slope, 0.95) > limit + rad:
                cutter = md.Manifold.cube([s.r * 2, s.r * 2, s.r * 2]).translate(
                    [*(s.lo[:2] - s.r * 0.2), a["start"] - rad * 1.5]
                )
                tool, _ = cutter.split_by_plane(slope, limit + rad * 0.04)
                part = shells(part - tool)[0]
        part = shells(part - stencil)[0]
        g, guard, aux = s.evidence(part)
        if not g:
            continue
        idx = max(g, key=g.get)
        # Slide the suspension contact to its nearest supported position.
        lo, hi = 0.0, rad * 0.95
        offset = np.zeros(3)
        if part.translate([0, 0, hi]).min_gap(frame, rad) < rad * 0.001:
            for j in range(12):
                mid = (hi + lo) / 2
                if part.translate([0, 0, mid]).min_gap(frame, rad) > rad * 0.001:
                    lo = mid
                else:
                    hi = mid
            offset[2] = lo
        s.emit(part, idx=idx, offset=offset, aux_support=aux, review=True)
    if not s.children:
        return s.src
    s.rebuild = frame
    s.repairs.append(dict(kind="profile", rgb=((shade / 255 + 0.055) / 1.055) ** 2.4))
    return union(orig)
