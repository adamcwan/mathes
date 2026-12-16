from pathlib import Path as P

import cv2
import numpy as np
from mesh_ops.geometry import Source, load, save, view

cv2.setNumThreads(2)


def chosen(d, k, limit=52):
    z = np.load(d / f"auto{k}.npz")
    if len(z["data"]) == 0:
        return []
    p, f = view(d, k)
    m = np.unpackbits(z["masks"], axis=1).reshape(-1, *f.shape).view(bool)
    c = []
    for mid, row in enumerate(z["data"]):
        x, y, w, h, area, iou, stability = row
        if (
            area < 480
            or area > f.size * 0.165
            or iou < 0.72
            or min(w, h) < 9
            or min(w, h) < 0.05 * max(w, h)
        ):
            continue
        n, a, stats, centers = cv2.connectedComponentsWithStats(
            (m[mid] & (f >= 0)).astype("uint8")
        )
        if n < 2:
            continue
        top = stats[1:, 4].argmax() + 1
        if stats[top, 4] < 0.65 * area:
            continue
        ind = np.flatnonzero(a == top)
        if len(ind) < 400:
            continue
        score = iou + 0.44 * stability + 0.035 * np.log(area) + 0.025 * area / (w * h)
        c.append((float(score), mid, ind))
    c.sort(key=lambda x: -x[0])
    # Resolve nested, object-sized proposals before indexing primary seeds.
    taken = np.zeros(f.size, "i")
    sizes = [1]
    good = []
    for score, mid, ix in c:
        if len(good) >= limit:
            break
        kids = [
            a
            for sc, j, a in c
            if j != mid
            and len(a) < len(ix) * 0.8
            and len(a) > len(ix) * 0.12
            and sc > score - 0.12
            and m[mid].ravel()[a].mean() > 0.86
        ]
        if len(kids) >= 2 and len(np.unique(np.concatenate(kids))) > len(ix) * 0.78:
            continue
        labels = taken[ix]
        over = np.bincount(labels, minlength=len(sizes))[1:]
        if (labels > 0).mean() > 0.27 or (over > 0.33 * np.asarray(sizes[1:])).any():
            continue
        idx = ix[labels == 0]
        taken[idx] = len(sizes)
        sizes.append(len(idx))
        good.append((idx, mid))
    return good


def label_image(d, k, out, tag):
    im = cv2.imread(str(d / "views" / f"c{k}.png"))
    im = np.uint8(0.86 * im + 255 * 0.14)
    for key in np.unique(out)[1:]:
        a = (out == key).astype("uint8")
        _, _, _, (x, y) = cv2.minMaxLoc(cv2.distanceTransform(a, 1, 3))
        col = (int((key * 47.0) % 175) + 40, 105, int((key * 81.0) % 212) + 40)
        cv2.drawContours(
            im,
            cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
            -1,
            col,
            2,
        )
        cv2.putText(im, str(key), (x - 8, y + 6), 0, 0.52, (13, 19, 36), 4, cv2.LINE_AA)
        cv2.putText(
            im, str(key), (x - 8, y + 6), 0, 0.52, (250, 250, 246), 1, cv2.LINE_AA
        )
    cv2.imwrite(str(d / (tag + ".jpg")), im)


def structural(s):
    out = []
    for ax in (2, 1, 0):
        for sg in (1, -1):
            for p, area in s.peaks(ax, sg, minimum=0.019):
                sel = (abs(s.c[:, ax] - p) < s.r * 0.0024) & (s.n[:, ax] * sg > 0.91)
                pts = s.t[sel].reshape(-1, 3)
                lo, hi = np.quantile(pts, [0.002, 0.998], 0)
                out.append(
                    dict(
                        id="S" + str(len(out) + 1),
                        axis=ax,
                        sign=sg,
                        center=p,
                        area=area,
                        lo=lo,
                        hi=hi,
                    )
                )
    return out


def propose(d):
    d = P(d)
    s = Source(d, False)
    ks = load(d, "angles.json")
    st = structural(s)
    regions = {}
    flist = []
    srcviews = []
    for j, k in enumerate(ks):
        p, f = view(d, k)
        P0 = p.reshape(-1, 3)
        f0 = f.ravel()
        labels = np.zeros_like(f, "uint8")
        for ix, mid in chosen(d, k, 48 if not j else 30):
            a = P0[ix]
            faces = np.unique(f0[ix])
            lo, hi = np.quantile(a, [0.008, 0.992], axis=0)
            if len(faces) < 9:
                continue
            q = len(regions) + 1
            regions[q] = dict(
                id=int(q),
                angle=int(k),
                mask_index=int(mid),
                lo=lo,
                hi=hi,
                c=np.median(a, axis=0),
                size=len(ix),
            )
            flist.append(faces)
            srcviews.append(k)
            labels.ravel()[ix] = q
        np.save(d / f"labels{k}.npy", labels)
        if j == 0:
            np.save(d / "seed.npy", labels)
        label_image(d, k, labels, "regions" + str(j))
    save(d, "candidates.json", dict(planes=st, angles=ks, regions=regions))
    np.savez(d / "regionfaces.npz", **{str(j + 1): r for j, r in enumerate(flist)})
    print(
        d,
        "planes",
        len(st),
        "masks",
        len(regions),
        "seeds",
        np.load(d / "seed.npy").max(),
        flush=True,
    )
    (d / "ready.ok").touch()
