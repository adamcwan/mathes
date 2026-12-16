"""Conservative contact tint transfer for a separated load and its support."""

import numpy as np
from scipy.spatial import cKDTree


def tint(key, spec, info, obj, tm, original, color):
    kind = next(
        (
            r
            for r in spec["decisions"]
            if r["type"] in ("backed_bays", "exposed_surface", "contact_seam")
        ),
        None,
    )
    if not kind or not original.any() or original.all():
        return
    soft = kind["type"] == "contact_seam"
    if key and (not soft or info.get("zone") != "contact"):
        return
    centers = tm.triangles_center
    normals = tm.face_normals
    radius = np.ptp(obj["v"], axis=0).max()
    uv = obj["uv"].mean(1)
    wh = np.asarray(color.shape[1::-1])
    u, v = np.clip((uv * wh).astype(int), 0, wh - 1).T
    rgb = color[v, u, :3].astype(float)
    candidate = original.copy()
    if key:
        # Sample the outward measured surface, excluding the contact side.
        candidate &= normals[:, 1] > 0.32
    elif soft:
        candidate &= (normals[:, 1] > 0.35) | (normals[:, 2] > 0.4)
    elif "height" in kind:
        candidate &= (normals[:, 2] > 0.85) & (
            abs(centers[:, 2] - kind["height"]) < 0.004 * radius
        )
    else:
        interior = np.zeros(len(centers), bool)
        for lo, hi in kind["interiors"]:
            interior |= (
                (centers >= np.array(lo) - 0.005 * radius)
                & (centers <= np.array(hi) + 0.005 * radius)
            ).all(1)
        candidate &= interior & (normals[:, 1] < 0.90) & (np.abs(normals).max(1) > 0.96)
    if candidate.sum() < 32:
        return
    # A weighted quantile avoids giving densely tessellated dark seams extra votes.
    samples = rgb[candidate]
    w = tm.area_faces[candidate]
    order = np.argsort(samples.sum(1))
    cdf = w[order].cumsum() / max(w.sum(), 1e-16)
    mid = samples[order[(cdf > 0.54) & (cdf < 0.88)]]
    if len(mid) < 6:
        return
    base = np.median(mid, axis=0)
    if not key and (
        np.mean(np.std(mid, axis=0)) > 32
        or np.mean(abs(samples - base).max(1) < 42) < 0.14
    ):
        return
    info["contact_color"] = base.astype(int).tolist()
    if key:
        return
    # Transfer measured UVs only on discoloured contact fringes. Preserve the
    # original geometry, face ancestry, material slots and exposed ornament.
    suspect = candidate & (rgb.mean(1) < 0.76 * base.mean()) & (rgb.mean(1) > 4)
    donors = candidate & (np.max(abs(rgb - base), 1) < 14)
    ids = np.flatnonzero(suspect)
    if not len(ids) or donors.sum() < 8:
        return
    seams = tm.triangles[~original].reshape(-1, 3)
    dist = cKDTree(seams).query(centers[ids])[0]
    ids = ids[dist < radius * (0.037 if soft else 0.014)]
    if not len(ids) or tm.area_faces[ids].sum() > 0.08 * tm.area:
        return
    donor_ids = np.flatnonzero(donors)
    closest = cKDTree(centers[donor_ids]).query(centers[ids])[1]
    obj["uv"][ids] = uv[donor_ids[closest], None, :]
    info["contact_tint_faces"] = len(ids)


def unseen_contact(d, folder, info, obj, key, atlas, color, mr, src, src_uv):
    """Finish hidden contact surfaces using local material from the same part."""
    import cv2
    from completion.transfer import interp

    if "contact_color" not in info or (key and info.get("zone") != "contact"):
        return
    measured = obj["cap"] == 0
    hidden = measured & (obj["visible"] == 0)
    if not hidden.any() or measured.all():
        return
    tri = obj["v"][obj["f"]]
    xyz = tri.mean(1)
    normals = obj["n"].mean(1)
    contact = tri[~measured].reshape(-1, 3)
    radius = np.ptp(obj["v"], axis=0).max()
    # Preserve every measured face seen from any source camera during this pass.
    if not key:
        ids = np.flatnonzero(hidden & ((normals[:, 1] > 0.1) | (normals[:, 2] > 0.1)))
        ids = ids[cKDTree(contact).query(xyz[ids])[0] < 0.105 * radius]
        # Share the local repair finish only inside the occluded contact zone.
        anchors = np.flatnonzero(~measured)
        _, near = cKDTree(xyz[anchors]).query(xyz[ids])
        obj["uv"][ids] = obj["uv"][anchors[near]].mean(1)[:, None, :]
    else:
        # Project the actual outward fabric/finish onto a small, reserved atlas
        # tile. Map the hidden rear and the inferred seam continuously together.
        ids = np.flatnonzero(hidden & (normals[:, 1] < 0.25))
        ids = ids[cKDTree(contact).query(xyz[ids])[0] < 0.4 * radius]
        if not len(ids) or key > 6:
            return
        face = np.load(d / "views" / "f0.npy", mmap_mode="r")
        measured_ids = np.load(folder / f"{key}.npz")["ids"][measured]
        use = np.isin(face, measured_ids) & (face >= 0)
        if use.sum() < 256:
            return
        camera = np.load(d / "views" / "camera.npz")
        points = (
            np.load(d / "views" / "p0.npy", mmap_mode="r")[use].astype("f")
            * camera["factor"]
            + camera["center"]
        )
        ii = face[use]
        bary = interp(src[ii], points[:, None, :])[:, 0].clip(0, 1)
        bary /= np.maximum(bary.sum(1, keepdims=True), 1e-8)
        tc = np.einsum("ij,ijk->ik", bary, src_uv[ii])
        wh = np.array(color.shape[1::-1])
        u, v = np.clip((tc * wh).astype(int), 0, wh - 1).T
        samples = np.concatenate([color[v, u, :3], mr[v, u, :3]], axis=1)
        side = 320
        origin = np.array([(key - 1) * side, len(atlas) - side])
        plane = points[:, [0, 2]]
        lo = obj["v"].min(0)[[0, 2]]
        span = np.maximum(np.ptp(obj["v"], axis=0)[[0, 2]], radius * 0.01)
        yy, xx = np.mgrid[:side, :side]
        coords = (np.stack([xx, yy], 2).reshape(-1, 2) - 3) / (side - 7) * span + lo
        dist, match = cKDTree(plane).query(coords)
        baked = samples[match].astype("f")
        fade = (dist / (radius * 0.075)).clip(0, 1)[:, None]
        baked[:, :3] = (
            baked[:, :3] * (1 - fade) + np.asarray(info["contact_color"]) * fade
        )
        x, y = origin
        atlas[y : y + side, x : x + side] = cv2.GaussianBlur(
            baked.reshape(side, side, 6), (3, 3), 0.65
        )
        included = np.r_[ids, np.flatnonzero(~measured)]
        obj["uv"][included] = (
            (tri[included][:, :, [0, 2]] - lo) / span * (side - 7) + origin + 3.5
        ) / len(atlas)
    obj["cap"][ids] = 1
    info["occluded_tint_faces"] = len(ids)
