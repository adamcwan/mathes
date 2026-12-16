"""Thin wrappers around the four perception models (load -> infer -> unload)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from pipeline import paths
from pipeline.gpu_util import unload


def _ensure_sys_path(repo: Path) -> None:
    s = str(repo)
    if s not in sys.path:
        sys.path.insert(0, s)


def run_grounding_dino(
    image_path: Path,
    text_prompt: str,
    *,
    box_threshold: float = 0.30,
    text_threshold: float = 0.25,
    device: str = "cuda",
    prefer_hf: bool | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Return detections: [{label, score, bbox_xyxy}] in pixel coords.

    On Windows, prefer HuggingFace transformers GroundingDINO (local repo often
    lacks CUDA `_C` and breaks on newer transformers BertModel APIs).
    """
    if prefer_hf is None:
        prefer_hf = sys.platform.startswith("win")
    if prefer_hf:
        from pipeline.runners_hf_grounding import run_grounding_dino_hf

        return run_grounding_dino_hf(
            image_path,
            text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=device,
        )

    try:
        _ensure_sys_path(paths.THIRD_PARTY / "GroundingDINO")
        import torch
        from groundingdino.util.inference import load_model, load_image, predict

        t0 = time.perf_counter()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model = load_model(
            str(paths.GROUNDING_CFG), str(paths.GROUNDING_CKPT), device=device
        )
        image_source, image = load_image(str(image_path))
        prompt = text_prompt.strip()
        if "." not in prompt and "," in prompt:
            prompt = " . ".join(p.strip() for p in prompt.split(",") if p.strip())
        boxes, logits, phrases = predict(
            model=model,
            image=image,
            caption=prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=device,
        )
        h, w = image_source.shape[:2]
        dets: list[dict[str, Any]] = []
        for i, (box, score, phrase) in enumerate(zip(boxes, logits, phrases)):
            cx, cy, bw, bh = [float(x) for x in box.tolist()]
            x0 = (cx - bw / 2) * w
            y0 = (cy - bh / 2) * h
            x1 = (cx + bw / 2) * w
            y1 = (cy + bh / 2) * h
            label = str(phrase).strip() or f"obj_{i}"
            dets.append(
                {
                    "instance_id": f"{label.replace(' ', '_')}_{i}",
                    "label": label,
                    "score": float(score),
                    "bbox_xyxy": [x0, y0, x1, y1],
                }
            )
        peak = (
            float(torch.cuda.max_memory_allocated() / (1024 * 1024))
            if device.startswith("cuda") and torch.cuda.is_available()
            else 0.0
        )
        unload(model)
        stats = {
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "peak_vram_mib": peak,
        }
        return dets, stats
    except Exception as e:  # noqa: BLE001
        print(f"[grounding] local repo failed ({e}); falling back to HF transformers")
        from pipeline.runners_hf_grounding import run_grounding_dino_hf

        return run_grounding_dino_hf(
            image_path,
            text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=device,
        )


def run_sam2_boxes(
    image_path: Path,
    detections: list[dict[str, Any]],
    *,
    device: str = "cuda",
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Attach binary masks to detections using SAM2 box prompts."""
    _ensure_sys_path(paths.THIRD_PARTY / "sam2")
    import cv2
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    t0 = time.perf_counter()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    # SAM2 configs are resolved relative to the sam2 package
    model = build_sam2(paths.SAM2_CFG, str(paths.SAM2_CKPT), device=device)
    predictor = SAM2ImagePredictor(model)
    image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    predictor.set_image(image)
    out: list[dict[str, Any]] = []
    for det in detections:
        box = np.array(det["bbox_xyxy"], dtype=np.float32)
        masks, scores, _ = predictor.predict(box=box, multimask_output=False)
        mask = masks[0].astype(bool)
        d = dict(det)
        d["mask"] = mask
        d["mask_score"] = float(scores[0])
        out.append(d)
    peak = (
        float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        if device.startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )
    unload(predictor, model)
    stats = {"elapsed_ms": (time.perf_counter() - t0) * 1000.0, "peak_vram_mib": peak}
    return out, stats


def run_depth_anything_v2(
    image_path: Path,
    *,
    input_size: int = 518,
    device: str = "cuda",
) -> tuple[np.ndarray, dict[str, float]]:
    """Return relative depth map (H,W) float32 — NOT metric meters."""
    _ensure_sys_path(paths.THIRD_PARTY / "Depth-Anything-V2")
    import cv2
    import torch
    from depth_anything_v2.dpt import DepthAnythingV2

    t0 = time.perf_counter()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    }
    model = DepthAnythingV2(**model_configs["vits"])
    model.load_state_dict(torch.load(str(paths.DAV2_CKPT), map_location="cpu"))
    model = model.to(device).eval()
    raw = cv2.imread(str(image_path))
    depth = model.infer_image(raw, input_size)  # HxW
    peak = (
        float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        if device.startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )
    unload(model)
    stats = {"elapsed_ms": (time.perf_counter() - t0) * 1000.0, "peak_vram_mib": peak}
    return np.asarray(depth, dtype=np.float32), stats


def run_moge2(
    image_path: Path,
    *,
    num_tokens: int = 1800,
    fp16: bool = True,
    device: str = "cuda",
) -> tuple[dict[str, Any], dict[str, float]]:
    """Return dict with points (H,W,3), depth, normal?, intrinsics, mask."""
    _ensure_sys_path(paths.THIRD_PARTY / "MoGe")
    import torch
    from moge.model.v2 import MoGeModel
    from PIL import Image

    t0 = time.perf_counter()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    # Fail locally: a broken checkpoint must not trigger a hidden network retry.
    if not paths.MOGE_CKPT.is_file():
        raise FileNotFoundError(paths.MOGE_CKPT)
    model = MoGeModel.from_pretrained(str(paths.MOGE_CKPT)).to(device).eval()
    img = Image.open(image_path).convert("RGB")
    arr = torch.tensor(
        np.asarray(img) / 255.0, dtype=torch.float32, device=device
    ).permute(2, 0, 1)
    use_fp16 = fp16 and device.startswith("cuda")
    with torch.autocast("cuda", enabled=use_fp16):
        out = model.infer(arr, num_tokens=num_tokens)
    result: dict[str, Any] = {}
    for k, v in out.items():
        if hasattr(v, "detach"):
            result[k] = v.detach().float().cpu().numpy()
        else:
            result[k] = v
    peak = (
        float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        if device.startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )
    unload(model)
    stats = {"elapsed_ms": (time.perf_counter() - t0) * 1000.0, "peak_vram_mib": peak}
    return result, stats
