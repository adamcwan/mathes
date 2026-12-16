"""GPU helpers: peak VRAM tracking and aggressive unload."""

from __future__ import annotations

import gc
from contextlib import contextmanager
from typing import Iterator


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def peak_vram_mib() -> float:
    if not cuda_available():
        return 0.0
    import torch

    return float(torch.cuda.max_memory_allocated() / (1024 * 1024))


def reset_peak() -> None:
    if not cuda_available():
        return
    import torch

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()


def unload(*objs: object) -> None:
    for o in objs:
        del o
    gc.collect()
    if cuda_available():
        import torch

        torch.cuda.empty_cache()


@contextmanager
def stage(name: str) -> Iterator[dict[str, float]]:
    """Context manager that records elapsed ms and peak VRAM for a stage."""
    import time

    reset_peak()
    t0 = time.perf_counter()
    stats: dict[str, float] = {"name_unused": 0.0}
    try:
        yield stats
    finally:
        stats["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        stats["peak_vram_mib"] = peak_vram_mib()
        stats["stage"] = 0.0  # placeholder; caller tags by name
        _ = name
