import json
import os
import sys
import time
import traceback
from pathlib import Path as P

import numpy as np


def views(d):
    N = len(np.load(d / "raw.npz")["f"])
    hits = np.stack(
        [
            np.bincount(
                np.load(d / "views" / f"f{k}.npy").ravel() + 1, minlength=N + 1
            )[1:]
            for k in range(12)
        ]
    )
    w = hits.clip(0, 8) ** 0.5
    w = w / (1 + w)
    used = [0]
    for _ in range(2):
        novel = np.maximum(w - w[used].max(0), 0).sum(1)
        idx = int(novel.argmax())
        if novel[idx] < 0.10 * w[0].sum():
            break
        used.append(idx)
    return used


if __name__ == "__main__":
    mode = sys.argv[1]
    dirs = list(map(P, sys.argv[2:]))
    start = time.perf_counter()
    if mode == "sam":
        import segmentation.samrun as g
    else:
        import segmentation.georun as g
    with g.torch.inference_mode(), g.torch.autocast("cuda", dtype=g.torch.bfloat16):
        model = g.setup()
        pending = dirs.copy()
        while pending:
            for d in pending.copy():
                if (d / "stop").exists():
                    pending.remove(d)
                    continue
                if not (d / ("render.ok" if mode == "sam" else "ready.ok")).exists():
                    continue
                t = time.perf_counter()
                try:
                    if mode == "sam":
                        ks = views(d)
                        for j, k in enumerate(ks):
                            g.one(model, d, k, 52 if j == 0 else 29)
                        (d / "angles.json").write_text(json.dumps(ks))
                    elif np.load(d / "seed.npy").max():
                        g.run(model, d)
                    (d / (mode + ".ok")).write_text(str(time.perf_counter() - t))
                    print(mode, d, round(time.perf_counter() - t, 2), flush=True)
                except Exception:
                    traceback.print_exc()
                    (d / (mode + ".failed")).touch()
                pending.remove(d)
            if time.perf_counter() - start > float(os.environ["DECOMP_TIMEOUT"]):
                raise TimeoutError(str(pending))
            time.sleep(0.08)
