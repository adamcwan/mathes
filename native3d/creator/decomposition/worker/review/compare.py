"""Measure consistency of the actual published meshes, using aligned cameras and unlit textures."""

import json
import time
from pathlib import Path as P

import cv2
import numpy as np
from review.project import Raster, saveim, shaded

cv2.setNumThreads(1)


def edges(im, mask):
    g = cv2.cvtColor(im[:, :, :3], cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0.65), 38, 95)
    return cv2.bitwise_and(
        edge, cv2.erode(mask.astype("uint8") * 255, np.ones((3, 3), "uint8"))
    )


def scores(src, est):
    c, n, d = src
    C, N, D = est
    u = c[:, :, 3] > 0
    v = C[:, :, 3] > 0
    both = u & v
    den = max(1, int(both.sum()))
    union = max(1, int((u | v).sum()))
    dif = cv2.absdiff(c, C)
    flags = (np.max(dif[:, :, :3], axis=2) > 32) & both
    a = edges(c, u)
    b = edges(C, v)
    t = np.ones((5, 5), np.uint8)
    recall = cv2.countNonZero(a & cv2.dilate(b, t)) / max(1, cv2.countNonZero(a))
    prec = cv2.countNonZero(b & cv2.dilate(a, t)) / max(1, cv2.countNonZero(b))
    large = (cv2.absdiff(d, D) > 0.003) & both
    heat = cv2.blur((flags | (u ^ v)).astype("f"), (48, 48))
    i, j = np.unravel_index(heat.argmax(), heat.shape)
    mask = both.astype("uint8")
    return dict(
        iou=den / union,
        mae=float(np.mean(cv2.mean(dif, mask)[:3])),
        changed=int(flags.sum()) / den,
        depth=int(large.sum()) / den,
        edge=2 * prec * recall / max(prec + recall, 1e-9),
        worst=float(heat[i, j]),
        at=[int(j), int(i)],
    )


def compare(folder, sz=704, keys=(0, 2, 4, 6, 8, 10, 12, 13, 14, 15), proof=False):
    start = time.perf_counter()
    folder = P(folder)
    r = Raster(folder.parent, sz)
    a = r.draw(r.source())
    config = json.loads((folder / "shader.json").read_text())
    for j, name in enumerate(config["textures"][1:], 1):
        if (folder / name).exists():
            r.bind(j, folder / name)
    assert len(config["textures"]) <= 8
    reopened = np.load(folder / "reopened.npy")
    b = r.draw(reopened)
    rows = []
    for k in keys:
        s = r.raster(a, k)
        q = r.raster(b, k)
        row = scores(s, q)
        row.update(view=k)
        rows.append(row)
        if proof and k == 12:
            x, y = shaded(s), shaded(q)
            heat = np.amax(cv2.absdiff(s[0], q[0]), axis=2)
            z = cv2.applyColorMap(
                np.clip(heat.astype("i") * 3, 0, 255).astype("uint8"),
                cv2.COLORMAP_INFERNO,
            )[:, :, ::-1]
            saveim(folder / "delta.jpg", np.concatenate([x, y, z], axis=1))
    if proof:
        # The reopened stream is ordered by part ID. Render only real published
        # triangles, with the same cameras, textures and framing as the QA pass.
        split = config["parts"]["0"]["faces"]
        if 0 < split < len(reopened):
            host, loads = r.draw(reopened[:split]), r.draw(reopened[split:])
            panels = []
            for k in (12, 14):
                strip = [cv2.resize(shaded(r.raster(vao, k)), (384, 384), interpolation=cv2.INTER_AREA)
                         for vao in (a, b, host, loads)]
                panels.append(np.concatenate(strip, axis=1))
            header = np.full((28, 4 * 384, 3), 37, np.uint8)
            for i, title in enumerate(("Source", "Reassembled", "Support", "Movable groups")):
                cv2.putText(header, title, (i * 384 + 10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (250, 250, 250), 1, cv2.LINE_AA)
            saveim(folder / "isolation.jpg", np.vstack([header, *panels]))
    r.close()
    avg = {
        k: round(float(np.mean([a[k] for a in rows])), 6)
        for k in ("iou", "mae", "changed", "depth", "edge")
    }
    # Record significant local changes even where a high aggregate silhouette score hides them.
    flags = [
        dict(view=a["view"], at=a["at"], worst=a["worst"])
        for a in rows
        if a["worst"] > 0.22 or a["changed"] > 0.055 or a["iou"] < 0.95
    ]
    data = dict(
        average=avg,
        local_review=flags,
        resolution=sz,
        window=48,
        rows=rows,
        seconds=time.perf_counter() - start,
    )
    (folder / "comparison.json").write_text(json.dumps(data, indent=1))
    return data
