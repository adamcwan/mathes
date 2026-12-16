"""Synthesize finishes in tangent planes, baking only repairs to a separate atlas."""

import time
from pathlib import Path as P

import cv2
import numpy as np
from mesh_ops.geometry import Source
from PIL import Image
from regions.surfaces import sample


def swatch(rgb):
    a = np.clip(rgb, 0, 1)
    return np.uint8(
        np.rint(
            255 * np.where(a < 0.0031308, 12.92 * a, 1.055 * a ** (1 / 2.4) - 0.055)
        )
    )


def tile_clean(col, valid, base, step, grain=False, pitch=None):
    # Use a contiguous unoccupied patch from the same surface, preserving observed frequency.
    h, w = valid.shape
    v = np.float32(valid)
    grey = cv2.cvtColor(col, cv2.COLOR_RGB2GRAY).astype("f")
    hf = cv2.GaussianBlur(grey, (0, 0), 2.3) - grey
    err = np.max(abs(col.astype("f") - base.astype("f")), 2)
    # Small isolated indentations are texture. Large or chromatic deposits are contamination.
    stone = cv2.morphologyEx(
        np.uint8(err > (41 if grain else 35)), cv2.MORPH_OPEN, np.ones((5, 5), "uint8")
    )
    damage = (stone != 0) | (~valid)
    score = np.float32(damage) * 30 + (1.0 - v) * 90 + np.minimum(35, err) * 0.18
    score -= np.float32(np.minimum(np.maximum(hf, 0), 55)) * (0.07 if grain else 0.5)
    if pitch and pitch > 5:
        bx = by = int(round(pitch * 4))
    else:
        bx = int(w * (0.34 if grain else 0.16))
        by = int(h * (0.36 if grain else 0.26))
    bx = max(8, min(w // 2 * 2 - 2, bx // 2 * 2))
    by = max(8, min(h // 2 * 2 - 2, by // 2 * 2))
    cost = cv2.blur(score, (bx, by))
    cost[: by // 2] = cost[-by // 2 :] = 1.0e6
    cost[:, : bx // 2] = cost[:, -bx // 2 :] = 1.0e6
    y, x = np.unravel_index(cost.argmin(), cost.shape)
    x -= bx // 2
    y -= by // 2
    tile = col[y : y + by, x : x + bx].copy()
    it = damage[y : y + by, x : x + bx]
    tile[it] = base
    if grain:
        tile = np.concatenate([tile, tile[:, ::-1]], 1)
    iy = (np.arange(h) - y) % tile.shape[0]
    ix = (np.arange(w) - x) % tile.shape[1]
    patch = tile[iy[:, None], ix[None, :]].astype("f")
    baseline = cv2.GaussianBlur(patch, (0, 0), 8.0)
    if grain:
        # Restore the dominant grain from nearby unobstructed rows. Suppress repeated low-frequency blemishes.
        band = cv2.GaussianBlur(patch, (0, 0), 7.0, sigmaY=1.4)
        patch = (
            base
            + np.clip(patch - band, -7, 7) * 0.69
            + np.clip(band - baseline, -9, 9) * 0.95
        )
    else:
        patch = base + np.clip(patch - baseline, -132, 14) * 0.91
    return (
        np.uint8(np.clip(patch, 0, 255)),
        damage,
        dict(
            donor=[int(i) for i in (x, y, bx, by)], valid_fraction=float(1 - it.mean())
        ),
    )


def repair_planar(s, tr, sel, cap, axis, level, base, grain, notes, pitch=None):
    raw, org, step = sample(s, axis, level, sign=1, res=1780)
    axes = [i for i in range(3) if i != axis]
    uv = (tr[sel][:, :, axes] - org) / step
    color = raw[:, :, :3].copy()
    h, w = color.shape[:2]
    origin = np.maximum(np.floor(uv.min((0, 1))).astype(int), 0)
    limit = np.minimum(np.ceil(uv.max((0, 1))).astype(int) + 1, [w, h])
    x0, y0 = origin
    x1, y1 = limit
    tile = color[y0:y1, x0:x1].copy()
    if min(tile.shape[:2]) < 12:
        raise ValueError("empty support chart")
    keep = raw[y0:y1, x0:x1, 3] > 125
    uv -= origin
    contacts = np.zeros(keep.shape, "uint8")
    for p in np.rint(uv[cap[sel]]).astype("i"):
        cv2.fillConvexPoly(contacts, p, 1)
    donor, bad, info = tile_clean(
        tile,
        keep & (contacts == 0),
        base,
        step,
        grain,
        pitch / step[0] if pitch else None,
    )
    radius = max(5, int(0.005 * s.r / step.mean()))
    err = np.max(np.abs(tile.astype("f") - base), 2)
    chroma = np.ptp(tile.astype("f") - base, axis=2)
    # Replace only cut footprints and connected contamination in their vicinity.
    radius2 = max(3, radius * 2 + 1)
    mark = cv2.dilate(contacts, np.ones((radius2, radius2), np.uint8))
    wdiff = cv2.blur((np.minimum(err, 80)).astype("f"), (radius2, radius2))
    dirt = (chroma > 19) | (wdiff > (23 if grain else 24)) | bad
    damaged = cv2.morphologyEx(
        np.uint8(dirt | (mark > 0)),
        cv2.MORPH_CLOSE,
        np.ones((radius, radius), np.uint8),
    )
    dist = cv2.distanceTransform(1 - mark, cv2.DIST_L2, 5)
    changed = (damaged > 0) & (
        (dist < 0.052 * s.r / step.mean()) | (wdiff > 42) | (chroma > 30)
    )
    changed |= ~keep
    smooth = cv2.dilate(np.uint8(changed), np.ones((5, 5), np.uint8))
    wgt = cv2.GaussianBlur(smooth.astype("f"), (0, 0), 1.8)
    if not grain:
        # Remove only the low frequency color bleed and outlying deposits on a periodic contact surface.
        gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY).astype("f")
        relax = cv2.GaussianBlur(gray, (0, 0), 4)
        dev = np.abs(relax - base.mean())
        blemish = (dev > 12) | (chroma > 15) | (wdiff > 15)
        wgt = np.maximum(wgt, cv2.GaussianBlur(blemish.astype("f"), (0, 0), 4.0))
        wgt = np.maximum(wgt, np.clip((dev - 1) / 10, 0, 1))
        tile = np.uint8(
            np.clip(base + np.clip((gray - relax)[..., None], -140, 15), 0, 255)
        )
    else:
        blur = cv2.GaussianBlur(tile.astype("f"), (0, 0), 10)
        dev = np.max(abs(blur - base), axis=2)
        wgt = np.maximum(wgt, np.clip((dev - 11) / 14, 0, 1))
        tile = np.uint8(
            np.clip(
                base + (tile - blur) * 0.92 + np.clip((blur - base) * 0.34, -8, 8),
                0,
                255,
            )
        )
    wgt = np.maximum(wgt, contacts)[..., None]
    result = np.uint8(np.clip(tile * (1 - wgt) + donor * wgt, 0, 255))
    info.update(axis=axis, plane=level, patch_fraction=float(wgt.mean()), grain=grain)
    notes.append(info)
    # Original material is sampled directly on unaffected triangles.
    ix, iy = np.maximum(
        0,
        np.minimum(np.int32(uv), np.array([result.shape[1] - 1, result.shape[0] - 1])),
    ).transpose(2, 0, 1)
    hit = (wgt[iy, ix, 0] > 0.025).any(1) | cap[sel]
    med = np.rint(uv.mean(1)).astype(int)
    ix, iy = np.clip(med, 0, [result.shape[1] - 1, result.shape[0] - 1]).T
    hit |= wgt[iy, ix, 0] > 0.025
    if not grain:
        hit[:] = True
    return result, np.flatnonzero(sel)[hit], uv[hit]


def patch_host(d, folder, spec, o):
    t = time.perf_counter()
    s = Source(d, solid=False)
    r = s.r
    notes = []
    rec = spec["repairs"][0]
    kind = rec["kind"]
    tr = o["v"][o["f"]]
    C = tr.mean(1)
    cap = o["cap"] > 0
    normal = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-15)
    atlas = np.zeros((2048, 2048, 3), np.uint8)
    uv = np.zeros_like(o["uv"])
    state = np.zeros(len(tr), bool)
    cursor = 0

    def apply(tex, idx, xy):
        nonlocal cursor
        h, w = tex.shape[:2]
        sz = atlas.shape[0]
        y = cursor + 6
        if y + h > sz - 6 or w > sz - 12:
            raise ValueError("support atlas full")
        atlas[cursor : y + h + 6, : w + 12] = np.pad(
            tex, ((6, 6), (6, 6), (0, 0)), "edge"
        )
        uv[idx] = (np.clip(xy, [0, 0], [w - 1, h - 1]) + [6.5, y + 0.5]) / sz
        state[idx] = True
        cursor += h + 12

    def solid(color, sel):
        apply(np.broadcast_to(swatch(color), (20, 20, 3)), sel, np.array([10, 10]))

    if kind == "profile":
        solid(rec["rgb"], cap)
    if kind == "grid":
        # Keep rims and exteriors intact. Restrict decontamination to the interior load planes.
        exposed = cap.copy()
        for j in range(2):
            seen = np.zeros(len(o["v"]), bool)
            seen[o["f"][exposed]] = True
            exposed |= seen[o["f"]].any(1)
        sides = np.abs(normal[:, 1]) < 0.52
        rim = C[:, 1]
        interior = (rim > rim.min() + 0.0018 * r) & (rim < rim.max() - 0.0018 * r)
        used = np.zeros(len(tr), bool)
        for a in spec["levels"]:
            j = a["axis"]
            if j not in (0, 2):
                continue
            for sign, pt in [(1, a["end"]), (-1, a["start"])]:
                if (
                    j == 0
                    and abs(pt - (C[:, 0].min() if sign < 0 else C[:, 0].max()))
                    < 0.005 * r
                ):
                    continue
                if j == 2 and sign < 0 and pt < C[:, 2].min() + 0.005 * r:
                    continue
                near = (abs(C[:, j] - pt) < 0.0038 * r) & (normal[:, j] * sign > 0.40)
                if (cap & near).any() or (j == 0 and interior.any()):
                    used |= near
        affected = cap | ((used | exposed) & sides & interior)
        # A light, neutral interior finish sampled from intact areas keeps its local tonal range.
        solid(rec["rgb"], affected)
        uv0 = o["uv"].mean(1)
        im = np.asarray(Image.open(P(d) / "tex0.png").convert("RGB"))[::-1]
        x, y = np.clip(
            (uv0 * im.shape[1::-1]).astype(int), 0, np.array(im.shape[1::-1]) - 1
        ).T
        val = im[y, x].astype("f")
        for k in (0, 2):
            for e in spec["levels"]:
                if e["axis"] != k:
                    continue
                for sign, pos in [(1, e["end"]), (-1, e["start"])]:
                    if k == 2 and sign > 0 and pos > C[:, 2].max() - 0.01 * r:
                        continue
                    sel = (
                        affected
                        & (abs(C[:, k] - pos) < 0.003 * r)
                        & (normal[:, k] * sign > 0.5)
                    )
                    clean = sel & (~cap) & (np.ptp(val, axis=1) < 19)
                    if clean.sum() < 8:
                        continue
                    tone = np.percentile(val[clean].mean(1), 67)
                    ref = swatch(rec["rgb"]).mean()
                    gain = float(np.clip(tone / ref, 0.78, 1.0))
                    solid((gain**2.2) * np.array(rec["rgb"]), sel)
    if kind == "strips":
        rails = np.array(rec["strips"])
        y = rails[:, [1, 3]].mean(1)
        damaged = cap.copy()
        low, hi = np.array(rec["levels"]).T
        for i in range(len(hi)):
            if i + 1 < len(hi):
                damaged |= (np.abs(C[:, 2] - hi[i]) < 0.0027 * r) & (
                    normal[:, 2] > 0.45
                )
            if i:
                damaged |= (np.abs(C[:, 2] - low[i]) < 0.0027 * r) & (
                    normal[:, 2] < -0.45
                )
        j = np.abs(C[:, 1, None] - y).argmin(1)
        for ix, (a, b, u, v) in enumerate(rails):
            sel = (j == ix) & damaged
            tex = np.asarray(Image.open(folder / f"strip{ix}.png").convert("RGB"))[::-1]
            if tex.shape[1] > 1800:
                tex = cv2.resize(tex, (1800, tex.shape[0]))
            xy = (tr[sel, :, :2] - [a, b]) / [u - a, v - b] * np.array(tex.shape[1::-1])
            apply(tex, sel, xy)
    if kind in ("panel", "post_frame"):
        board = next(p for p in spec["decisions"] if p["type"] == "surface_attachment")
        a = next(e for e in spec["levels"] if e["id"] == board["support"])
        is_frame = kind == "post_frame"
        base = spec["repairs"][-1]["rgb"] if is_frame else rec["rgb"]
        end = a["end"]
        # Preserve actual back, edge and fastener geometry. New backing inside the openings uses the frame finish.
        solid(rec["rgb"], cap)
        if is_frame:
            limit = rec["top"]
            for lo, hi in rec.get("overhangs", []):
                fg = (
                    cap
                    & (np.abs(C[:, 1] - lo[1]) < 0.0003 * r)
                    & (C[:, 2] > rec["top"] - rec["veneer"] * 1.1)
                )
                solid(rec["colors"][1], fg)
            for zone in spec["paint"]:
                if zone.get("region") != "inside":
                    continue
                lo, hi = np.array(zone["low"]), np.array(zone["high"])
                inner = ((C > lo - 0.003 * r) & (C < hi + 0.002 * r)).all(1) & (
                    C[:, 1] < np.max(C[:, 1]) - 0.013 * r
                )
                solid(
                    rec["rgb"],
                    inner
                    & ((np.abs(normal[:, 1]) < 0.8) | (C[:, 1] < lo[1] + 0.005 * r)),
                )
            deck = next(x for x in spec["paint"] if x.get("axis") == 2)
            choose = (
                (normal[:, 2] > 0.55)
                & (np.abs(C[:, 2] - deck["level"]) < 0.002 * r)
                & (C[:, 1] > end + 0.001 * r)
            )
            apply(
                *repair_planar(
                    s,
                    tr,
                    choose,
                    cap,
                    2,
                    deck["level"],
                    swatch(deck["tint"]),
                    True,
                    notes,
                )
            )
        else:
            limit = s.lo[2] - 0.01 * r
        sel = (
            (normal[:, 1] > 0.18)
            & (np.abs(C[:, 1] - end) < 0.004 * r)
            & (C[:, 2] > limit)
        )
        apply(
            *repair_planar(
                s, tr, sel, cap, 1, end, swatch(base), False, notes, rec.get("pitch")
            )
        )
    assert np.all(state[cap])

    # Blend a raised cut edge into the measured support band without moving its contact plane.
    # Use a monotone compression so the two sides cannot reverse.
    def level_region(axis, plane, target, active, orientation=1):
        if not active.any():
            return
        z = o["v"][:, axis]
        u = (z - plane) * orientation
        ext = (target - plane) * orientation
        if ext <= 0 or ext > 0.0035 * r:
            return
        vi = np.zeros(len(z), bool)
        vi[o["f"][active]] = True
        use = vi & (u > -0.003 * r) & (u <= ext + 0.000003 * r)
        w = np.clip((u[use] + 0.003 * r) / (0.00245 * r), 0, 1)
        z[use] += (ext - u[use]) * w * 0.92 * orientation
        choose = active & (normal[:, axis] * orientation > 0.60)
        o["n"][choose] = np.eye(3)[axis] * orientation

    if kind in ("panel", "post_frame"):
        level_region(1, end, end + board["offset"] * r, sel)
        if is_frame:
            level_region(2, deck["level"], rec["top"], choose)
    if kind == "grid":
        for a in spec["levels"]:
            k = a["axis"]
            if k not in (0, 2):
                continue
            for sign, pt in [(1, a["end"]), (-1, a["start"])]:
                near = (
                    state
                    & (abs(C[:, k] - pt) < 0.002 * r)
                    & (normal[:, k] * sign > 0.4)
                )
                if (near & cap).any():
                    level_region(k, pt, pt + sign * 0.00055 * r, near, sign)

    Image.fromarray(atlas[::-1]).save(folder / "repair.png", compress_level=1)
    np.savez(folder / "patch.npz", uv=uv, mask=state)
    area = np.linalg.norm(np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]), axis=1)
    spec["local_finish"] = dict(
        charts=notes,
        seconds=time.perf_counter() - t,
        source_area_kept=float(area[~state].sum() / area[~cap].sum()),
        retained_faces=int((~state).sum()),
        new_faces=int(cap.sum()),
        treated_faces=int((state & (~cap)).sum()),
    )
