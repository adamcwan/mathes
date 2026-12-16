import sys
import time

t0 = time.perf_counter()
from segmentation.settings import GEO_CODE, GEO_MODEL

sys.path.insert(0, GEO_CODE)
from pathlib import Path as P

import cv2
import numpy as np
import sam2.sam2_video_predictor_geosam2 as geo
import torch
from sam2.build_sam import build_sam2_video_predictor_geosam2

torch.set_num_threads(3)
torch.manual_seed(3)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
cv2.setNumThreads(2)


def stamp(*a):
    print(round(time.perf_counter() - t0, 2), *a, flush=True)


def load(video_path, image_size, compute_device, video_id_list, **kw):
    d = P(video_path) / "views"
    pos = np.stack([np.load(d / f"p{k}.npy") for k in video_id_list])
    nn = np.stack([cv2.imread(str(d / f"n{k}.png"))[:, :, ::-1] for k in video_id_list])
    n = torch.from_numpy(nn).to(device=compute_device, dtype=torch.float32) / 255.0
    n = (
        (
            (n - n.new_tensor([0.485, 0.456, 0.406]))
            / n.new_tensor([0.229, 0.224, 0.225])
        )
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    p = torch.from_numpy(pos).permute(0, 3, 1, 2).contiguous().float()
    return n, p, n, 1024, 1024


geo.load_video_frame_geosam2 = load


def setup():
    return build_sam2_video_predictor_geosam2(
        "configs/geosam2.yaml", GEO_MODEL, device="cuda", apply_postprocessing=False
    )


def run(model, d, tag="seed", limit=0):
    t = time.perf_counter()
    seed = np.load(d / (tag + ".npy"))
    if limit:
        seed[seed > limit] = 0
    state = model.init_state(video_path=str(d), video_id_list=list(range(12)))
    stamp(d, "state", int(seed.max()))
    for key in range(1, int(seed.max()) + 1):
        model.add_new_mask(
            inference_state=state, frame_idx=0, obj_id=key, mask=(seed == key)
        )
    stamp("added", int(seed.max()))
    pred = {}
    for k, ids, logits in model.propagate_in_video_v2(state, start_frame_idx=0):
        aa, bb = logits[:, 0].max(0)
        labs = torch.where(aa > 0, bb + 1, 0)
        pred[k] = labs.byte().cpu().numpy()
    np.save(d / f"geo_{tag}.npy", np.stack([pred[k] for k in range(12)]))
    torch.cuda.synchronize()
    stamp(
        d,
        "end",
        time.perf_counter() - t,
        "gpuGB",
        torch.cuda.max_memory_allocated() / 1e9,
    )
