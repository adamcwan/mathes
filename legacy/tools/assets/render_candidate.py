"""Render the candidate in a separate studio scene."""

from __future__ import annotations

from pathlib import Path

from state.tool_result import ImageRef
from tools.scene.asset_studio_render import render_asset_studio


def render_asset_candidate(
    blender_command: Path,
    source_blend: Path,
    working_copy: Path,
    out_dir: Path,
    *,
    resolution: list[int] | None = None,
    timeout_seconds: int = 240,
) -> list[ImageRef]:
    """Legacy API: four default turntable views (front/front_left/side/back)."""
    return render_asset_studio(
        blender_command,
        source_blend,
        working_copy,
        out_dir,
        resolution=resolution,
        views=None,
        timeout_seconds=timeout_seconds,
    )
