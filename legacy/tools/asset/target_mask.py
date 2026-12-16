"""Target mask service for 3d_gen Asset Subagent workflow."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Literal

from assets.contracts import TargetMaskRecord, utc_now
from providers.contracts import LayoutTargetSpec, PerceptionRequest
from state.atomic_io import atomic_write_json
from tools.verification.evidence_resolver import resolve_existing_evidence

QualityLabel = Literal["usable", "retry"]


def _parent_run_dir(jobs_root: Path) -> Path | None:
    """Infer parent run directory from asset_jobs root (runs/<id>/asset_jobs)."""
    root = Path(jobs_root).resolve()
    if root.name == "asset_jobs" and root.parent.is_dir():
        return root.parent
    return None


def _find_reused_mask_uri(
    parent_run_dir: Path | None,
    instance_id: str,
) -> tuple[str | None, str | None]:
    if parent_run_dir is None:
        return None, None
    data, _reason = resolve_existing_evidence(
        run_dir=parent_run_dir,
        target_ids=[instance_id],
    )
    if not data:
        return None, None
    for ent in data.get("entities") or []:
        if not isinstance(ent, dict):
            continue
        eid = str(ent.get("entity_id") or ent.get("instance_id") or "")
        if eid == instance_id:
            mask_uri = ent.get("mask_uri")
            if mask_uri and Path(str(mask_uri)).is_file():
                return str(mask_uri), "perception_reuse"
    return None, None


def _segment_via_layout_http(
    *,
    image_uri: str,
    instance_id: str,
    target_description: str,
    refinement: str | None,
    perception_provider: Any,
) -> str | None:
    query = target_description.strip()
    if refinement:
        query = f"{query}. Refinement: {refinement.strip()}"
    bundle = perception_provider.analyze(
        PerceptionRequest(
            tasks=["layout"],
            image_uri=image_uri,
            targets=[
                LayoutTargetSpec(
                    instance_id=instance_id,
                    query=query,
                    asset_id=instance_id,
                )
            ],
            anchor_instance_id=instance_id,
        )
    )
    for ent in bundle.entities:
        if ent.entity_id == instance_id and ent.mask_uri and Path(ent.mask_uri).is_file():
            return ent.mask_uri
    for ent in bundle.entities:
        if ent.mask_uri and Path(ent.mask_uri).is_file():
            return ent.mask_uri
    return None


def _load_mask_array(mask_path: Path, ref_size: tuple[int, int]):
    from PIL import Image
    import numpy as np

    m = Image.open(mask_path).convert("L")
    if m.size != ref_size:
        m = m.resize(ref_size, Image.Resampling.NEAREST)
    arr = np.array(m)
    return (arr > 127).astype("uint8")


def _bbox_from_mask(mask: Any) -> list[int] | None:
    import numpy as np

    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _assess_quality(mask: Any, img_w: int, img_h: int) -> tuple[QualityLabel, float, list[int] | None]:
    import numpy as np

    area = float(mask.sum())
    total = float(img_w * img_h)
    if total <= 0:
        return "retry", 0.0, None
    area_ratio = area / total
    bbox = _bbox_from_mask(mask)
    if bbox is None:
        return "retry", area_ratio, None
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    if bw < 4 or bh < 4:
        return "retry", area_ratio, bbox
    if area_ratio < 0.0005 or area_ratio > 0.98:
        return "retry", area_ratio, bbox
    return "usable", area_ratio, bbox


def _write_mask_artifacts(
    *,
    ref_path: Path,
    mask: Any,
    bbox: list[int],
    out_dir: Path,
    pad_ratio: float = 0.06,
) -> dict[str, str]:
    from PIL import Image
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    ref = Image.open(ref_path).convert("RGBA")
    w, h = ref.size
    mask_img = Image.fromarray((mask * 255).astype("uint8"), mode="L")
    mask_path = out_dir / "mask.png"
    mask_img.save(mask_path)

    rgba = np.array(ref)
    rgba[:, :, 3] = (mask * 255).astype("uint8")
    masked_rgba_path = out_dir / "masked_rgba.png"
    Image.fromarray(rgba, mode="RGBA").save(masked_rgba_path)

    x0, y0, x1, y1 = bbox
    pad_x = max(2, int((x1 - x0) * pad_ratio))
    pad_y = max(2, int((y1 - y0) * pad_ratio))
    cx0 = max(0, x0 - pad_x)
    cy0 = max(0, y0 - pad_y)
    cx1 = min(w, x1 + pad_x)
    cy1 = min(h, y1 + pad_y)
    ref_rgb = np.array(ref.convert("RGB"))
    mask_crop = mask[cy0:cy1, cx0:cx1]
    rgb_crop = ref_rgb[cy0:cy1, cx0:cx1]
    composed = np.where(mask_crop[:, :, None] > 0, rgb_crop, 0)
    crop_path = out_dir / "crop.png"
    Image.fromarray(composed.astype("uint8"), mode="RGB").save(crop_path)

    overlay = ref.convert("RGB")
    overlay_arr = np.array(overlay)
    tint = np.zeros_like(overlay_arr)
    tint[:, :, 1] = 180
    alpha = (mask * 0.45).astype("float32")[:, :, None]
    blended = (overlay_arr * (1 - alpha) + tint * alpha).astype("uint8")
    overlay_path = out_dir / "overlay.png"
    Image.fromarray(blended, mode="RGB").save(overlay_path)

    return {
        "mask_path": str(mask_path),
        "masked_rgba_path": str(masked_rgba_path),
        "crop_path": str(crop_path),
        "overlay_path": str(overlay_path),
    }


def run_target_mask(
    *,
    job_asset_id: str,
    parent_run_id: str,
    jobs_root: Path,
    masks_dir: Path,
    target_description: str,
    reference_image_uri: str | None = None,
    refinement: str | None = None,
    perception_provider: Any | None = None,
) -> TargetMaskRecord:
    """Create or reuse a target mask for image2mesh."""
    if not target_description.strip():
        raise ValueError("target_description required")

    ref_uri = (reference_image_uri or "").strip()
    if not ref_uri:
        raise ValueError("reference_image_uri required")
    ref_path = Path(ref_uri)
    if not ref_path.is_file():
        raise FileNotFoundError(f"reference image not found: {ref_path}")

    mask_id = f"mask_{uuid.uuid4().hex[:10]}"
    out_dir = masks_dir / mask_id
    out_dir.mkdir(parents=True, exist_ok=True)

    parent_run = _parent_run_dir(jobs_root)
    mask_uri, source = _find_reused_mask_uri(parent_run, job_asset_id)
    if mask_uri is None and perception_provider is not None:
        mask_uri = _segment_via_layout_http(
            image_uri=ref_uri,
            instance_id=job_asset_id,
            target_description=target_description,
            refinement=refinement,
            perception_provider=perception_provider,
        )
        source = "layout_http" if mask_uri else None

    if not mask_uri:
        rec = TargetMaskRecord(
            mask_id=mask_id,
            target_description=target_description,
            reference_image_uri=ref_uri,
            quality="retry",
            source="none",
            mask_path=str(out_dir / "mask.png"),
            refinement=refinement,
        )
        atomic_write_json(out_dir / "record.json", rec.model_dump())
        return rec

    from PIL import Image

    ref = Image.open(ref_path)
    ref_size = ref.size
    mask = _load_mask_array(Path(mask_uri), ref_size)
    quality, area_ratio, bbox = _assess_quality(mask, ref_size[0], ref_size[1])
    artifacts: dict[str, str] = {}
    if bbox is not None:
        artifacts = _write_mask_artifacts(
            ref_path=ref_path,
            mask=mask,
            bbox=bbox,
            out_dir=out_dir,
        )

    rec = TargetMaskRecord(
        mask_id=mask_id,
        target_description=target_description,
        reference_image_uri=ref_uri,
        quality=quality,
        bbox_xyxy=bbox,
        area_ratio=area_ratio,
        source=source or "unknown",
        refinement=refinement,
        **artifacts,
    )
    atomic_write_json(out_dir / "record.json", rec.model_dump())
    return rec


def load_mask_record(masks_dir: Path, mask_id: str) -> TargetMaskRecord | None:
    path = masks_dir / mask_id / "record.json"
    if not path.is_file():
        return None
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    return TargetMaskRecord.model_validate(data)


def get_active_mask(
    masks_dir: Path,
    active_mask_id: str | None,
) -> TargetMaskRecord | None:
    if not active_mask_id:
        return None
    return load_mask_record(masks_dir, active_mask_id)
