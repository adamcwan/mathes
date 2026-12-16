import json

import numpy as np
from PIL import Image
from review.project import Raster, flat, read_part, srgb, surf, trimmed


def local_tri(folder, k=0):
    q = read_part(folder, k)
    a = np.load(folder / "patch.npz")
    sel = a["mask"]
    q[sel, :, 6:8] = a["uv"][sel]
    q[sel, :, 11] = 2
    return q


def guide_tri(folder, info):
    q = np.load(folder / "frame.npz")
    tr = q["v"][q["f"]]
    c = tr.mean(1)
    rec = info["repairs"][0]
    rgb = np.tile(srgb(rec.get("rgb", [0.075, 0.034, 0.015])), (len(tr), 1))
    n = flat(tr)
    uv = np.zeros((*tr.shape[:2], 2), "f")
    if rec["kind"] == "post_frame":
        rgb[c[:, 2] > rec["top"] - rec["veneer"]] = srgb(rec["colors"][1])
        rgb[c[:, 2] > rec["top"] + 0.0001] = srgb(rec["colors"][2])
    if rec["kind"] == "strips":
        rails = np.array(rec["strips"])
        j = np.abs(c[:, 1, None] - rails[:, [1, 3]].mean(1)).argmin(1)
        for ix, (a, b, u, v) in enumerate(rails):
            tex = np.asarray(Image.open(folder / f"strip{ix}.png").convert("RGB"))[::-1]
            sel = j == ix
            xy = (c[sel, :2] - [a, b]) / [u - a, v - b] * np.array(tex.shape[1::-1])
            x, y = np.clip(np.int32(xy), [0, 0], np.array(tex.shape[1::-1]) - 1).T
            rgb[sel] = tex[y, x] / 255.0
    return surf(tr, np.repeat(n[:, None, :], 3, axis=1), uv, 3, rgb)


def previews(d, folder, sz=860, poses=(12, 14)):
    info = json.loads((folder / "checked.json").read_text())
    r = Raster(d, sz)
    r.bind(1, folder / "cap_color.png")
    r.bind(2, folder / "repair.png")
    local = local_tri(folder)
    kids = np.concatenate(
        [
            read_part(folder, k, meta.get("offset"))
            for k, meta in info["parts"].items()
            if k != "0"
        ]
    )
    guide = guide_tri(folder, info)
    rows = []
    for tag, tri in [
        ("original", r.source()),
        ("local", local),
        ("reference_fit", guide),
        ("composed", np.concatenate((local, kids))),
        ("guide_composed", np.concatenate((guide, kids))),
    ]:
        obj = r.draw(tri)
        row = []
        for k in poses:
            shot = r.raster(obj, k, False)
            row.append(trimmed(shot))
        rows.append(row)
    r.close()
    return rows
