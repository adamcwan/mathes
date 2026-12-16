import time, os, sys
from pathlib import Path

source = Path(os.environ["DECOMP_SAM_SOURCE"])
if (source / "sam2" / "build_sam.py").is_file():
    sys.path.insert(0, str(source))

start = time.perf_counter()

import cv2
import numpy as np
import torch
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2
from segmentation.settings import SAM2_MODEL

torch.set_num_threads(3)
torch.manual_seed(2)
cv2.setNumThreads(2)


def stamp(*a):
    print(round(time.perf_counter() - start, 2), *a, flush=True)


def setup():
    model = build_sam2(
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        str(SAM2_MODEL),
        device="cuda",
        apply_postprocessing=False,
    )
    return SAM2AutomaticMaskGenerator(
        model,
        points_per_side=40,
        points_per_batch=64,
        pred_iou_thresh=0.70,
        stability_score_thresh=0.82,
        stability_score_offset=0.75,
        box_nms_thresh=0.72,
        crop_n_layers=0,
        min_mask_region_area=0,
    )


def read(d, k):
    a = d / "views"
    return cv2.imread(str(a / f"c{k}.png"))[:, :, ::-1].copy(), np.load(a / f"f{k}.npy")


def save(d, k, items, im):
    data = np.asarray(
        [
            [*a["bbox"], a["area"], a["predicted_iou"], a["stability_score"]]
            for a in items
        ]
    )
    A = np.array([np.packbits(a["segmentation"]) for a in items])
    np.savez(d / f"auto{k}.npz", data=data, masks=A)
    out = im[:, :, ::-1].copy()
    out = np.uint8(out.astype("f") * 0.71 + 255 * 0.29)
    for j, a in enumerate(items):
        x, y, w, h = a["bbox"]
        if a["area"] < 325 or a["area"] > 85000:
            continue
        mask = a["segmentation"]
        r = cv2.distanceTransform(mask.astype("uint8"), 1, 3)
        _, _, _, p = cv2.minMaxLoc(r)
        col = tuple(int(i) for i in np.random.default_rng(j).integers(24, 200, 3))
        cv2.drawContours(
            out,
            cv2.findContours(
                mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0],
            -1,
            col,
            2,
        )
        cv2.putText(
            out, str(j), (p[0] - 6, p[1] + 4), 0, 0.47, (0, 0, 0), 3, cv2.LINE_AA
        )
        cv2.putText(
            out, str(j), (p[0] - 6, p[1] + 4), 0, 0.47, (255, 255, 255), 1, cv2.LINE_AA
        )
    cv2.imwrite(str(d / f"auto{k}.jpg"), np.uint8(out))


def one(m, d, k, grid):
    im, F = read(d, k)
    gy, gx = np.mgrid[0.5:grid, 0.5:grid] / grid
    g = np.stack([gx.ravel(), gy.ravel()], 1)
    xx, yy = (1024 * g).astype(int).T
    g = g[F[yy, xx] >= 0]
    m.point_grids = [g]
    items = m.generate(im)
    items.sort(key=lambda a: -a["area"])
    stamp(d, k, len(g), len(items))
    save(d, k, items, im)
