"""VGGT-owned GroundingDINO + SAM2 worker.

Runs in the ca3d-vision env. Does not modify layout_stack. Writes boxes and
mask files, then exits so the parent can lift with cached VGGT cameras.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

_FILE = Path(__file__).resolve()
_LAYOUT_STACK = _FILE.parents[2] / "backends/vision"
DEFAULT_VISION_PYTHON = Path(sys.executable)



def resolve_vision_python() -> Path:
    raw = os.environ.get("CA3D_VISION_PYTHON") or os.environ.get("MATHES_REFERENCE_PYTHON","")
    return Path(raw).expanduser() if raw else DEFAULT_VISION_PYTHON


def run_detector_worker(
    *,
    image: Path | str,
    prompt: str,
    out_dir: Path | str,
    box_threshold: float = 0.30,
    text_threshold: float = 0.25,
    device: str = "cuda",
    timeout_s: float = 420.0,
    with_sam2: bool = True,
) -> dict[str, Any]:
    """Spawn ca3d-vision python to detect; return {detections, timings, error?}."""
    image = Path(image)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = out_dir / "dino_prompt.txt"
    prompt_path.write_text(prompt or "", encoding="utf-8")
    py = resolve_vision_python()
    if not py.is_file():
        raise RuntimeError(f"ca3d-vision python missing: {py}")
    if not (_LAYOUT_STACK / "pipeline" / "runners.py").is_file():
        raise RuntimeError(f"layout_stack runners missing under {_LAYOUT_STACK}")
    cmd = [
        str(py),
        str(_FILE),
        "--image",
        str(image),
        "--prompt-file",
        str(prompt_path),
        "--out",
        str(out_dir),
        "--box-threshold",
        str(box_threshold),
        "--text-threshold",
        str(text_threshold),
        "--device",
        device,
    ]
    if not with_sam2:
        cmd.append("--no-sam2")
    proc = subprocess.run(
        cmd,
        cwd=str(_LAYOUT_STACK),
        timeout=timeout_s,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    log_path = out_dir / "detector_worker.log"
    log_path.write_text(
        f"{proc.stdout or ''}\n{proc.stderr or ''}\ncode={proc.returncode}\n",
        encoding="utf-8",
        errors="replace",
    )
    raw_path = out_dir / "detections_raw.json"
    if proc.returncode != 0 or not raw_path.is_file():
        tail = (proc.stderr or proc.stdout or "")[-800:]
        raise RuntimeError(f"vggt grounding worker failed code={proc.returncode}: {tail}")
    detections = json.loads(raw_path.read_text(encoding="utf-8"))
    timings: dict[str, Any] = {}
    tpath = out_dir / "timings.json"
    if tpath.is_file():
        timings = json.loads(tpath.read_text(encoding="utf-8"))
    return {"detections": detections, "timings": timings, "out_dir": str(out_dir)}


def _detect_main(args: argparse.Namespace) -> int:
    if str(_LAYOUT_STACK) not in sys.path:
        sys.path.insert(0, str(_LAYOUT_STACK))
    from pipeline.runners import run_grounding_dino, run_sam2_boxes

    prompt = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else (args.prompt or "")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dets, stats = run_grounding_dino(
        Path(args.image),
        prompt,
        box_threshold=float(args.box_threshold),
        text_threshold=float(args.text_threshold),
        device=str(args.device),
    )
    sam_stats: dict[str, Any] = {}
    if args.sam2 and dets:
        try:
            dets, sam_stats = run_sam2_boxes(Path(args.image), dets, device=str(args.device))
        except Exception as exc:  # noqa: BLE001
            sam_stats = {"error": str(exc)}
    mask_dir = out_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    slim: list[dict[str, Any]] = []
    for i, det in enumerate(dets):
        row = {k: v for k, v in det.items() if k != "mask"}
        mask = det.get("mask")
        if mask is not None:
            try:
                import numpy as np
                from PIL import Image

                arr = (np.asarray(mask).astype("uint8") * 255)
                path = mask_dir / f"det_{i:03d}.png"
                Image.fromarray(arr).save(path)
                row["mask_file"] = str(path)
            except Exception:  # noqa: BLE001
                pass
        slim.append(row)
    (out_dir / "detections_raw.json").write_text(
        json.dumps(slim, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "timings.json").write_text(
        json.dumps(
            {
                "dino_elapsed_ms": stats.get("elapsed_ms"),
                "dino_peak_vram_mib": stats.get("peak_vram_mib"),
                "sam2_elapsed_ms": sam_stats.get("elapsed_ms"),
                "sam2_peak_vram_mib": sam_stats.get("peak_vram_mib"),
                "sam2_error": sam_stats.get("error"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="VGGT GroundingDINO+SAM2 worker")
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--prompt-file", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-sam2", action="store_true")
    args = parser.parse_args()
    args.sam2 = not args.no_sam2
    return _detect_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
