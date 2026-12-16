"""Conservative source-face provenance. An unseen triangle is not necessarily hidden."""

import time
from pathlib import Path as P

import numpy as np


def coverage(d, n, dest):
    start = time.perf_counter()
    v = P(d) / "views"
    cameras = np.load(v / "camera.npz")["mat"]
    hits = np.zeros(n, "u4")
    pixels = np.zeros(n, "i4")
    if len(cameras) > 32:
        raise ValueError("view mask width")
    for i in range(len(cameras)):
        frame = np.load(v / f"f{i}.npy", mmap_mode="r").reshape(-1)
        counts = np.bincount(frame + 1, minlength=n + 1)[1:]
        hits[counts > 0] |= np.uint32(1 << i)
        pixels += counts.astype("i4")
    np.savez(dest / "visibility.npz", views=hits, pixels=pixels)
    return hits, dict(
        views=len(cameras),
        faces=n,
        visible=int((hits != 0).sum()),
        seconds=time.perf_counter() - start,
    )


def protect(d, folder, spec, outputs, n):
    hits, record = coverage(d, n, folder)
    for k, obj in outputs.items():
        faces = np.load(folder / f"{k}.npz")["ids"]
        original = faces >= 0
        if not np.array_equal(original, obj["cap"] == 0):
            raise ValueError("cap/source mismatch")
        mask = np.zeros(len(faces), "u4")
        mask[original] = hits[faces[original]]
        obj["visible"] = mask
        spec["parts"][str(k)]["preserved_triangles"] = int(original.sum())
        spec["parts"][str(k)]["seen_triangles"] = int((mask != 0).sum())
    spec["visibility"] = record
