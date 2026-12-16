from pathlib import Path as P

import cv2
import numpy as np
from mesh_ops.geometry import Source, bounds, load, save

cv2.setNumThreads(1)


def shaft(s):
    # A persistent nearly circular section is a shaft hypothesis. Reject intermittent contents.
    if s.hi[2] - s.lo[2] < 0.7 * s.r:
        return None
    cv = []
    for j, z in enumerate(np.linspace(s.lo[2], s.hi[2], 24)[1:-1]):
        for poly in s.src.slice(float(z)).to_polygons():
            p = poly.astype("f")
            a = cv2.contourArea(p, oriented=True)
            if a <= 0:
                continue
            h = cv2.arcLength(p, True)
            ctr, r = cv2.minEnclosingCircle(p)
            if 0.003 * s.r < r < 0.07 * s.r and 4 * np.pi * a / h**2 > 0.80:
                cv.append([*ctr, np.sqrt(a / np.pi), z, j])
    if not cv:
        return None
    cv = np.array(cv)
    dm = np.linalg.norm(cv[:, None, :3] - cv[None, :, :3], axis=2)
    mask = dm < 0.003 * s.r
    c = cv[mask[mask.sum(1).argmax()]]
    if len(np.unique(c[:, 4])) < 6 or np.ptp(c[:, 3]) < 0.53 * s.r:
        return None
    return dict(
        axis=2,
        xy=np.median(c[:, :2], 0),
        r=np.median(c[:, 2]),
        coverage=np.ptp(c[:, 3]) / s.r,
        slices=len(c),
    )


def planning_regions(d, regions, s):
    """Bound visual cross-view matching. Keep every mask for downstream fusion."""
    primary = [int(k) for k, v in regions.items() if v["angle"] == 0]
    if len(regions) <= 64 or not primary:
        return sorted(map(int, regions))
    from scipy.spatial import cKDTree

    with np.load(d / "regionfaces.npz") as faces:
        front = np.unique(np.concatenate([faces[str(i)] for i in primary]))
        front = front[front >= 0]
        if not len(front):
            return sorted(map(int, regions))
        tree = cKDTree(s.c[front])
        extras = []
        for key, row in regions.items():
            if row["angle"] == 0:
                continue
            idx = faces[key]
            idx = idx[idx >= 0]
            if not len(idx):
                continue
            dist = tree.query(s.c[idx], distance_upper_bound=0.015 * s.r)[0]
            novel = np.isinf(dist).mean()
            if novel < 0.25:
                continue
            weight = novel * min(1.0, np.sqrt(row["size"] / 900))
            extras.append((weight, int(key), idx))
        used = np.zeros(len(s.c), bool)
        result = list(primary)
        for _, i, idx in sorted(extras, key=lambda r: (-r[0], r[1])):
            if used[idx].mean() > 0.32:
                continue
            result.append(i)
            used[idx] = True
            if len(result) - len(primary) >= 8:
                break
        return sorted(result)


def frame(d):
    d = P(d)
    s = Source(d)
    obj = load(d, "candidates.json")
    st = obj["planes"]
    regions = obj["regions"]
    levels = []
    for face in st:
        if face["sign"] != 1:
            continue
        k = face["axis"]
        opp = [
            e
            for e in st
            if e["sign"] == -1
            and e["axis"] == k
            and 0.003 * s.r < face["center"] - e["center"] < 0.075 * s.r
            and e["area"] > 0.025
        ]
        if not opp:
            continue
        other = max(
            opp, key=lambda e: e["area"] / (0.1 + (face["center"] - e["center"]) / s.r)
        )
        if face["area"] < 0.03:
            continue
        b = np.array([face["lo"], face["hi"]])
        if np.ptp(b, axis=0).max() < s.r * 0.4:
            continue
        levels.append(
            dict(
                id=face["id"],
                axis=k,
                start=other["center"],
                end=face["center"],
                strength=face["area"],
                lo=b[0],
                hi=b[1],
            )
        )
    if sum(p["axis"] == 2 for p in levels) < 2:
        from regions.cell_regions import repeated_decks

        existing = {p["id"] for p in levels}
        levels.extend(p for p in repeated_decks(st, s.hi - s.lo) if p["id"] not in existing)
    rod = shaft(s) if not levels else None
    for a in regions.values():
        refs = []
        for b in levels:
            k = b["axis"]
            pt = a["lo"][k]
            off = (pt - b["end"]) / s.r
            if -0.025 < off < 0.1:
                refs.append(b["id"])
        a["near"] = refs
    objects = sorted(s.src.decompose(), key=lambda m: -m.volume())
    solids = [
        dict(bbox=bounds(m), volume_frac=m.volume() / s.src.volume())
        for m in objects
        if m.volume() > s.src.volume() * 1e-4
    ]
    selected = planning_regions(d, regions, s)
    save(
        d,
        "structure.json",
        dict(
            levels=levels,
            shaft=rod,
            objects=solids,
            regions=regions,
            planning_ids=selected,
        ),
    )
    # Contrastive region numbering for the decision input.
    col = []
    for j, k in enumerate(obj["angles"]):
        b = cv2.imread(str(d / "views" / f"c{k}.png"))
        lab = np.load(d / f"labels{k}.npy")
        for q in np.unique(lab)[1:]:
            if int(q) not in selected:
                continue
            I = np.uint8(lab == q)
            cnts = cv2.findContours(I, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(b, cnts, -1, (164, 90, 30), 1)
            _, _, _, (x, y) = cv2.minMaxLoc(cv2.distanceTransform(I, 1, 3))
            text = str(int(q))
            w = len(text) * 6 + 2
            cv2.rectangle(b, (x - w, y - 10), (x + w, y + 10), (28, 19, 9), -1)
            cv2.putText(
                b, text, (x - w + 2, y + 6), 0, 0.51, (245, 254, 255), 1, cv2.LINE_AA
            )
        if j == 0 or np.isin(np.unique(lab), selected).any():
            col.append(b)
    cv2.imwrite(str(d / "objects.jpg"), col[0], [cv2.IMWRITE_JPEG_QUALITY, 95])
    if len(col) > 1:
        cv2.imwrite(
            str(d / "other.jpg"),
            cv2.resize(
                np.hstack(col[1:]),
                (635 * (len(col) - 1), 635),
                interpolation=cv2.INTER_AREA,
            ),
        )
    pic = np.hstack([cv2.imread(str(d / "views" / f"c{k}.png")) for k in [0, 1, 11]])
    cv2.imwrite(
        str(d / "overview.jpg"),
        cv2.resize(pic, (1575, 525), interpolation=cv2.INTER_AREA),
    )
    print(
        d,
        "levels",
        [(e["id"], e["axis"], round(e["end"], 3)) for e in levels],
        "shaft",
        rod,
        flush=True,
    )


def fusion(d):
    d = P(d)
    s = Source(d, False)
    n = len(s.f)
    obj = load(d, "candidates.json")
    k = int(np.load(d / "seed.npy").max())
    lab = np.load(d / "geo_seed.npy") if k > 0 else np.zeros((12, 1024, 1024), "uint8")
    votes = np.zeros((n, k + 1), np.float32)
    seen = np.zeros(n, "uint16")
    for j in range(12):
        F = np.load(d / "views" / f"f{j}.npy")
        I = F >= 0
        ix = F[I].astype("int64")
        L = lab[j] if j else np.load(d / "seed.npy")
        ids = ix * (k + 1) + L[I]
        nz, counts = np.unique(ids, return_counts=True)
        face = nz // (k + 1)
        cls = nz % (k + 1)
        weight = np.minimum(3.0, np.sqrt(counts))
        votes[face, cls] += weight * (2 if j == 0 else 1)
        seen[face] |= 1 << j
    labels = votes.argmax(1).astype("i")
    mx = votes.max(1)
    purity = mx / np.maximum(votes.sum(1), 1)
    z = np.load(d / "regionfaces.npz")
    links = {}
    augmented = labels.copy()
    for key, row in obj["regions"].items():
        if int(key) <= k:
            continue
        ii = z[key]
        c = np.bincount(labels[ii], minlength=k + 1)
        if not k:
            continue
        q = 1 + np.argmax(c[1:])
        v = c[q] / len(ii)
        if v > 0.53:
            links[key] = int(q)
            use = ii[(labels[ii] == 0) & (purity[ii] < 0.75)]
            augmented[use] = q
        else:
            use = ii[
                (augmented[ii] == 0) | ((purity[ii] < 0.48) & (augmented[ii] <= k))
            ]
            if len(use) > 0.38 * len(ii):
                augmented[use] = int(key)
                links[key] = int(key)
    np.savez(d / "fusion.npz", label=augmented, confidence=purity, seen=seen)
    np.save(d / "geo_seed_face.npy", augmented)
    save(d, "links.json", links)
    print(
        d,
        "auxiliary face labels",
        int((augmented > k).sum()),
        "visible",
        int((seen > 0).sum()),
        flush=True,
    )
