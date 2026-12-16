"""Protect visible surfaces during material and geometry transfer."""

import time
import json
from pathlib import Path as P

import numpy as np
import cv2
import trimesh
from PIL import Image
from scipy.spatial import cKDTree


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


def safeunit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-16)


def interp(tris, X):
    T = tris.astype("d")
    d = X.astype("d") - T[:, 0:1]
    e = T[:, 1] - T[:, 0]
    f = T[:, 2] - T[:, 0]
    cs = np.cross(e, f)
    W = cs / np.maximum(np.sum(cs**2, 1, keepdims=True), 1e-26)
    a = np.einsum("mj,mij->mi", np.cross(f, W), d)
    b = np.einsum("mj,mij->mi", np.cross(W, e), d)
    return np.stack([1 - a - b, a, b], axis=-1)


def transfer(d, prefix="parts"):
    t = time.perf_counter()
    d = P(d)
    folder = d / prefix
    raw = np.load(d / "raw.npz")
    V, F, UV, N = [raw[k] for k in ("v", "f", "uv", "n")]
    T = V[F]
    spec = json.loads((folder / "stats.json").read_text())
    color = np.array(Image.open(d / "tex0.png").convert("RGB"))[::-1]
    materials = (
        np.array(Image.open(d / "tex1.png").convert("RGB"))[::-1]
        if (d / "tex1.png").is_file()
        else np.full_like(color, 127)
    )
    sz = 2048
    patches = []
    outputs = {}
    nfail = 0
    events = []
    for key in sorted(map(int, spec["parts"].keys())):
        a = np.load(folder / f"{key}.npz")
        v = a["v"]
        f = a["f"]
        I = a["ids"]
        tris = v[f]
        ok = I >= 0
        uv = np.zeros((len(f), 3, 2), "f")
        normals = np.zeros_like(tris)
        w = interp(T[I[ok]], tris[ok])
        err = np.linalg.norm(w @ T[I[ok]] - tris[ok], axis=2)
        nfail += int((err > 0.0001).any(1).sum())
        w = np.clip(w, 0, 1)
        w /= w.sum(-1, keepdims=True)
        uv[ok] = w @ UV[I[ok]]
        normals[ok] = safeunit(w @ N[I[ok]])
        TM = trimesh.Trimesh(v, f, process=False)
        normals[~ok] = TM.face_normals[~ok, None, :]
        info = spec["parts"][str(key)]
        info.update(
            closed=bool(TM.is_watertight),
            winding=bool(TM.is_winding_consistent),
            area_fill=float(TM.area_faces[~ok].sum() / TM.area),
            positive=bool(TM.volume > 0),
        )
        if key and (
            "front_finish" in info
            or (info.get("zone") == "bay" and info["area_fill"] > 0.33)
        ):
            centers = tris.mean(1)
            front = info.get("front_finish", v[:, 1].max())
            mask = (
                ok
                & (TM.face_normals[:, 1] > 0.83)
                & (abs(centers[:, 1] - front) < 0.011 * np.ptp(V, axis=0).max())
            )
            if mask.sum() >= 3:
                Puv = uv[mask].mean(1)
                tx, ty = np.clip(
                    (Puv * color.shape[1::-1]).astype(int),
                    0,
                    np.array(color.shape[1::-1]) - 1,
                ).T
                rgb = color[ty, tx]
                weights = TM.area_faces[mask]
                c = np.array(
                    [
                        ch[
                            order[
                                np.searchsorted(
                                    weights[order].cumsum(), 0.55 * weights.sum()
                                )
                            ]
                        ]
                        for ch in rgb.T
                        for order in [ch.argsort()]
                    ]
                )
                info["front_color"] = c.tolist()
        keybad = not (info["closed"] and info["winding"] and info["positive"])
        if keybad:
            events.append(key)
        outputs[key] = dict(v=v, f=f, uv=uv, n=normals, cap=np.uint8(~ok))
        if not spec.get("use_local"):
            from completion.contact_finish import tint

            tint(key, spec, info, outputs[key], TM, ok, color)
        if key == 0 and spec.get("use_local"):
            from completion.patchmap import patch_host

            patch_host(d, folder, spec, outputs[key])
            continue
        if not np.any(~ok) or not ok.any():
            continue
        # boundary-aware material transfer in the local tangent frame of each cut
        face = TM.face_normals[~ok]
        groups, inv = np.unique(np.round(face, 2), return_inverse=True, axis=0)
        inv = inv.ravel()
        if len(groups) > 64:
            # A curved patch may contain thousands of distinct normals.
            axes = np.argmax(abs(face), axis=1)
            inv = axes * 2 + (face[np.arange(len(face)), axes] < 0)
            groups = np.repeat(np.eye(3), 2, axis=0) * np.tile([1, -1], 3)[:, None]
        for j, ax in enumerate(groups):
            ids = np.flatnonzero(~ok)[inv == j]
            if not len(ids) or np.linalg.norm(ax) < 0.98:
                continue
            ax = safeunit(ax)
            direction = np.eye(3)[np.argmin(abs(ax))]
            U = safeunit(np.cross(ax, direction))
            W = np.cross(ax, U)
            B = np.column_stack([U, W])
            # Parallel cuts on different decks must not share UVs or material donors.
            charts = [ids]
            if key == 0 and spec["route"] == "layered" and abs(ax[2]) > 0.999:
                depth = tris[ids].mean(1) @ ax
                order = depth.argsort()
                breaks = np.flatnonzero(np.diff(depth[order]) > 0.003 * np.ptp(V, axis=0).max())
                if 0 < len(breaks) <= 32:
                    charts = np.split(ids[order], breaks + 1)
            for chart in charts:
                x = tris[chart] @ B
                xmin = x.min((0, 1))
                span = x.max((0, 1)) - xmin
                patches.append((key, chart, x - xmin, span, B, ax, np.median(tris[chart] @ ax)))

    contact = any(row["type"] == "contact_seam" for row in spec["decisions"])

    def pack(scale):
        X = Y = H = 0
        atlas = []
        for item in sorted(patches, key=lambda it: -it[3][1]):
            width, height = np.ceil(item[3] * scale).astype(int) + 11
            if X + width > sz:
                X = 0
                Y += H
                H = 0
            if Y + height > sz - (320 if contact else 0) or width > sz:
                return None
            atlas.append((X, Y, width, height, item))
            X += width
            H = max(H, height)
        return atlas

    scale = 740.0
    while (atlas := pack(scale)) is None:
        if scale < 1:
            raise ValueError("Unable to pack the repair atlas")
        scale *= 0.84
    print(
        "atlas",
        len(atlas),
        scale,
        "meshcheck",
        events,
        "transfer error",
        nfail,
        flush=True,
    )
    bitmap = np.zeros((sz, sz, 6), np.uint8)
    cache = {}
    for x0, y0, width, height, (key, ids, x, span, B, ax, pt) in atlas:
        o = outputs[key]
        tri = o["v"][o["f"][ids]]
        uv = x * scale + np.array([x0 + 5, y0 + 5])
        o["uv"][ids] = (uv + 0.5) / sz
        origin = tri[0, 0] - B @ x[0, 0]
        if key not in cache:
            surf = o["cap"] == 0
            a = o["v"][o["f"][surf]].mean(1)
            u = o["uv"][surf].mean(1)
            dims = np.array(color.shape[1::-1])
            tx, ty = np.clip((u * dims).astype("i"), 0, dims - 1).T
            colors = np.concatenate([color[ty, tx], materials[ty, tx]], 1).astype("f")
            cache[key] = cKDTree(a), colors, safeunit(o["n"][surf].mean(1))
        tree, col, nrm = cache[key]
        ns = min(8, tree.n)
        aligned = ((nrm @ ax) > 0.94) & (np.abs(tree.data @ ax - pt) < 0.003)
        if key == 0 and aligned.sum() > 32:
            tree, col = cKDTree(tree.data[aligned]), col[aligned]
        # Query the original visible surface of this same part only. Bake a new atlas.
        yy, xx = np.mgrid[:height, :width]
        xyz = origin + np.stack([xx - 5, yy - 5], 2).reshape(-1, 2) @ B.T / scale
        dist, nei = tree.query(xyz, k=ns, workers=1)
        weights = 1 / (dist.reshape(-1, ns) ** 2 + 0.000027)
        sample = np.einsum(
            "ij,ijk->ik",
            weights / weights.sum(1, keepdims=True),
            col[nei.reshape(-1, ns)],
        )
        sample = sample.reshape(height, width, 6)
        radius = np.minimum(width, height) * 0.075
        filtered = cv2.GaussianBlur(
            sample.astype("f"), (0, 0), float(max(1.4, min(radius, 13)))
        )
        if key:
            # Smoothly attenuate nearest-surface discontinuities far from a real edge
            far = np.clip(
                (dist.reshape(-1, ns)[:, 0].reshape(height, width) - 0.001) / 0.017,
                0,
                1,
            )[:, :, None]
            mean = np.median(sample.reshape(-1, 6)[::3], axis=0)
            filtered = filtered * (1 - 0.91 * far) + mean * (0.91 * far)
            rec = spec["parts"][str(key)]
            if "front_color" in rec:
                c = np.array(rec["front_color"])
                filtered[:, :, :3] = c + 0.13 * np.clip(filtered[:, :, :3] - c, -48, 48)
        tint_color = spec["parts"][str(key)].get("contact_color")
        if key == 0 and spec["route"] == "layered" and abs(ax[2]) > 0.999:
            # A single top-surface swatch may belong to another shelf.
            tint_color = np.median(col[:, :3], axis=0) if aligned.sum() > 32 else None
        if tint_color is not None:
            c = np.asarray(tint_color)
            filtered[:, :, :3] = c + 0.2 * np.clip(filtered[:, :, :3] - c, -48, 48)
        bitmap[y0 : y0 + height, x0 : x0 + width] = np.uint8(np.clip(filtered, 0, 255))

    protect(d, folder, spec, outputs, len(F))
    if contact:
        from completion.contact_finish import unseen_contact

        for k, x in outputs.items():
            unseen_contact(
                d, folder, spec["parts"][str(k)], x, k, bitmap, color, materials, T, UV
            )
    Image.fromarray(bitmap[::-1, :, :3]).save(
        folder / "cap_color.png", compress_level=1
    )
    Image.fromarray(bitmap[::-1, :, 3:]).save(folder / "cap_mr.png", compress_level=1)
    for k, x in outputs.items():
        np.savez(folder / f"final{k}.npz", **x)
    spec.update(transfer_s=time.perf_counter() - t, failures=events, nfail=nfail)
    (folder / "checked.json").write_text(json.dumps(spec, indent=1))
    print("transfer", round(time.perf_counter() - t, 2), flush=True)
