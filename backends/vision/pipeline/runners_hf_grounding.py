"""Fallback GroundingDINO via HuggingFace transformers (no CUDA _C extension)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.gpu_util import unload


def _resolve_hf_model_source() -> tuple[str, bool]:
    """Return (model_id_or_path, local_files_only)."""
    override = os.environ.get("GROUNDING_DINO_HF_PATH", "").strip()
    if override and Path(override).is_dir():
        return override, True

    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    snap_root = cache_root / "models--IDEA-Research--grounding-dino-tiny" / "snapshots"
    if snap_root.is_dir():
        snaps = sorted(
            (p for p in snap_root.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for snap in snaps:
            if (snap / "model.safetensors").is_file() or (snap / "pytorch_model.bin").is_file():
                return str(snap), True

    raise FileNotFoundError("Install dino or set GROUNDING_DINO_HF_PATH")


def run_grounding_dino_hf(
    image_path: Path,
    text_prompt: str,
    *,
    box_threshold: float = 0.30,
    text_threshold: float = 0.25,
    device: str = "cuda",
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Detect with IDEA-Research/grounding-dino-tiny (or base) via transformers."""
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    t0 = time.perf_counter()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model_id, local_only = _resolve_hf_model_source()
    # Acquisition is explicit; inference must never wait on a network fallback.
    load_kwargs: dict[str, Any] = {"local_files_only": True}
    processor = AutoProcessor.from_pretrained(model_id, **load_kwargs)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, **load_kwargs).to(device)

    image = Image.open(image_path).convert("RGB")
    # transformers grounding dino expects lowercase + trailing period phrases
    prompt = text_prompt.strip().lower()
    if not prompt.endswith("."):
        prompt = prompt + "."
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[image.size[::-1]],
    )[0]

    dets: list[dict[str, Any]] = []
    boxes = results["boxes"].detach().cpu().numpy()
    scores = results["scores"].detach().cpu().numpy()
    labels = results.get("labels") or results.get("text_labels") or []
    for i, (box, score) in enumerate(zip(boxes, scores)):
        label = str(labels[i]) if i < len(labels) else f"obj_{i}"
        dets.append(
            {
                "instance_id": f"{label.replace(' ', '_')}_{i}",
                "label": label,
                "score": float(score),
                "bbox_xyxy": [float(x) for x in box.tolist()],
            }
        )
    peak = (
        float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        if device.startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )
    unload(model, processor)
    stats = {"elapsed_ms": (time.perf_counter() - t0) * 1000.0, "peak_vram_mib": peak}
    return dets, stats
