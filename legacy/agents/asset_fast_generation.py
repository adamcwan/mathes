"""One image attempt; one optional text fallback after generation/quality fail."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FastGenCounts:
    image_failures: int = 0
    text_attempts: int = 0
    successes: int = 0
    image_verification_failed: bool = False


def fast_generation_should_stop(counts: FastGenCounts) -> bool:
    if counts.successes >= 1 and not counts.image_verification_failed:
        return True
    return counts.text_attempts >= 1


def fast_generation_block_reason(tool: str, counts: FastGenCounts) -> str | None:
    """Return a tool error when this call is outside the single generation."""
    if tool not in {"reference_to_mesh", "text2mesh"}:
        return None
    if fast_generation_should_stop(counts):
        return "Fast creator is finished. No further generation is allowed."
    if tool == "text2mesh":
        if counts.image_failures < 1 and not counts.image_verification_failed:
            return (
                "Call reference_to_mesh first. "
                "text2mesh is only available after image generation or its final verification fails."
            )
        if counts.text_attempts >= 1:
            return "text2mesh was already called for this generation."
        return None
    if counts.image_failures >= 1 or counts.successes >= 1:
        return (
            "reference_to_mesh already failed. "
            "Call text2mesh once; that call is the same generation."
        )
    return None


def record_fast_generation(counts: FastGenCounts, tool: str, *, ok: bool,
                           fallback_allowed: bool = False) -> None:
    if tool == "reference_to_mesh":
        counts.image_verification_failed = fallback_allowed
        if ok:
            counts.successes += 1
        else:
            counts.image_failures += 1
        return
    if tool == "text2mesh":
        counts.text_attempts += 1
        if ok:
            counts.successes += 1
