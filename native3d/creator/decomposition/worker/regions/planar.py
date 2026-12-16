import cv2
import manifold3d as md
import numpy as np
from mesh_ops.geometry import bounds, safe, shells, union
from scipy.signal import find_peaks
from regions.surfaces import paint, sample


def panel_layout(s, a):
    arr, org, step = sample(s, 1, a["start"], res=1280)
    hit = np.uint8(arr[:, :, 3] > 127)
    n, l, stats, ctr = cv2.connectedComponentsWithStats(hit)
    boxes = []
    for x, z, w, h, area in stats[1:]:
        if (
            area < hit.size * 0.02
            or area < w * h * 0.80
            or min(w, h) * step.min() < s.r * 0.08
        ):
            continue
        boxes.append([*(org + [x, z] * step), *(org + [x + w, z + h] * step)])
    return np.asarray(boxes)


def pattern(s, a):
    arr, org, step = sample(s, 1, a["end"], sign=1, res=1600)
    mask = np.uint8(arr[:, :, 3] > 125)
    grey = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype("f")
    detail = np.clip(cv2.GaussianBlur(grey, (0, 0), 5) - grey, 0, 95) * cv2.erode(
        mask, np.ones((9, 9), "uint8")
    )
    spacing = []
    for k in range(2):
        fft = np.fft.rfft(detail, axis=k)
        corr = np.fft.irfft(abs(fft) ** 2, axis=k).mean(axis=1 - k)
        corr /= max(float(corr[0]), 1e-7)
        loc = find_peaks(corr[:115], prominence=0.013, height=0.065)[0]
        loc = loc[loc > 12]
        if len(loc):
            spacing.append(loc[corr[loc].argmax()] * step[1 - k])
    if len(spacing) < 2 or max(spacing) / min(spacing) > 1.35:
        return None
    return float(np.mean(spacing))


def make_panel(s, a, plane, boxes, rgb):
    periodic = s.plan["repair"] == "periodic"
    pitch = pattern(s, a) if periodic else None
    boards = []
    for x, z, x1, z1 in boxes:
        w, h = x1 - x, z1 - z
        r = min(0.02 * min(w, h), a["end"] - a["start"])
        surface = md.CrossSection.square([w - 2 * r, h - 2 * r], True).offset(
            r, quality=16
        )
        if pitch and w * h / pitch**2 < 2200:
            # The measured pitch sets the inferred staggered profile.
            punch = md.CrossSection.square([0.01 * pitch, 0.21 * pitch], True).offset(
                0.083 * pitch, quality=10
            )
            holes = []
            for j, tx in enumerate(
                np.arange(-w * 0.5 + 0.6 * pitch, w * 0.5 - 0.4 * pitch, pitch)
            ):
                for tz in np.arange(
                    -h * 0.5 + (0.5 + 0.5 * (j % 2)) * pitch,
                    h * 0.5 - 0.4 * pitch,
                    pitch,
                ):
                    holes.append(punch.translate([tx, tz]))
            if holes:
                surface = surface - md.CrossSection.batch_boolean(holes, md.OpType.Add)
        board = (
            surface.extrude(float(plane - a["start"]))
            .rotate([90, 0, 0])
            .translate([0.5 * (x1 + x), plane, 0.5 * (z1 + z)])
        )
        boards.append(board)
    s.rebuild = union(boards)
    s.repairs.append(
        dict(
            kind="panel",
            rgb=rgb,
            panels=len(boards),
            pitch=pitch,
            pattern_assumption="staggered rounded slots" if pitch else "unperforated",
        )
    )


def overlap(boxes, m):
    if len(boxes) == 0:
        return 0.0
    x, z, w, h = bounds(m)[:, [0, 2]].ravel()
    i = np.maximum(
        np.minimum(boxes[:, 2:], [w, h]) - np.maximum(boxes[:, :2], [x, z]), 0.0
    )
    return (i[:, 0] * i[:, 1]).sum() / max(1e-10, (w - x) * (h - z))


def split_neck(m):
    # A narrow geometric neck between two similarly proportioned masses.
    lo, hi = bounds(m)
    w = hi - lo
    if w[0] < 1.34 * w[2] or w[0] > 2.7 * w[2] or w[1] < 0.44 * w[2]:
        return [m]
    rotated = m.rotate([0, -90, 0])
    u = np.linspace(0.12, 0.88, 27)
    h = np.array([rotated.slice(lo[0] + t * w[0]).area() for t in u])
    band = np.flatnonzero((u > 0.38) & (u < 0.62))
    j = band[h[band].argmin()]
    left = np.median(h[u < 0.35])
    right = np.median(h[u > 0.65])
    if (
        min(left, right) <= 0
        or h[j] > 0.24 * min(left, right)
        or min(left, right) < 0.42 * max(left, right)
    ):
        return [m]
    i1 = i2 = j
    while i1 > 0 and h[i1 - 1] < 0.38 * left:
        i1 -= 1
    while i2 < len(u) - 1 and h[i2 + 1] < 0.38 * right:
        i2 += 1
    r, l = m.split_by_plane([1, 0, 0], lo[0] + 0.5 * (u[i1] + u[i2]) * w[0])
    if (
        min(r.volume(), l.volume()) < 0.3 * m.volume()
        or max(len(l.decompose()), len(r.decompose())) > 1
    ):
        return [m]
    return [l, r]


def mounted(s):
    opts = [a for a in s.levels if a["axis"] == 1]
    if not opts:
        return s.src
    a = max(
        opts,
        key=lambda v: v["strength"] * (1 if v["id"] in s.plan["support"] else 0.55),
    )
    if a["strength"] < 0.08:
        return s.src
    boxes = panel_layout(s, a)
    platforms = [e for e in s.levels if e["axis"] == 2 and e["strength"] > 0.035]
    standalone = len(boxes) > 0 and not platforms
    plane = a["end"] + s.thickness(a) * (0.082 if standalone else 0.16)
    select = (s.n[:, 1] > 0.96) & (abs(s.c[:, 1] - a["end"]) < 0.001 * s.r)
    rgb = paint(s, select)
    objs = shells(s.src)
    other = []
    inspect = []
    loose = []
    for m in objs:
        if standalone and overlap(boxes, m) < 0.13:
            loose.append(m)
        else:
            inspect.append(m)
    if not inspect:
        return s.src
    if loose:
        separate = union(loose)
        s.emit(separate, tag="independent_group", review=True)
    front, plate = union(inspect).split_by_plane([0, 1, 0], plane)
    lower = max([e["end"] for e in platforms], default=s.lo[2])
    for m in shells(front):
        lo, hi = bounds(m)
        w = hi - lo
        if (
            not safe(m, s.r**3 * 0.000006)
            or w[1] < s.r * 0.006
            or (
                not standalone and (w.max() > 0.45 * s.r or lo[2] < lower - 0.004 * s.r)
            )
        ):
            other.append(m)
            continue
        g, guard, aux = s.evidence(m)
        if not standalone and guard > max(0.21, max(g.values(), default=0) * 2):
            other.append(m)
            continue
        parts = split_neck(m)
        if len(parts) > 1:
            s.decide("narrow_section", bounds=bounds(m))
        for p in parts:
            group, protected, add = s.evidence(p)
            k = max(group, key=group.get) if group else None
            if len(group) > 1 and sorted(group.values())[-2] > 0.32 * max(
                group.values()
            ):
                k = None
            s.emit(p, idx=k, tag=None if k else "mounted_group", aux_support=add)
    if standalone:
        make_panel(s, a, plane, boxes, rgb)
    else:
        s.paint.append(
            dict(
                low=[s.lo[0], plane, lower + 0.012 * s.r],
                high=s.hi,
                axis=1,
                level=a["end"],
                extent=plane - a["end"] + 0.002 * s.r,
            )
        )
        s.repairs.append(dict(kind="paint", rgb=rgb))
    s.decide(
        "surface_attachment",
        support=a["id"],
        free=standalone,
        offset=(plane - a["end"]) / s.r,
    )
    return union([plate, *other])
