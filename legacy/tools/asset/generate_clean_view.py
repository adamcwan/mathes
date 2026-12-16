"""Generate an unoccluded single-object reference image for image2mesh."""

from __future__ import annotations

import hashlib
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from assets.contracts import TargetMaskRecord
from providers.openrouter_image import ImageGenerationClient
from state.atomic_io import atomic_write_json
from tools.asset.target_mask import load_mask_record

# Always appended to the image-model prompt (even when Subagent supplies prompt).
WHITE_BG_INJECTION = (
    "Solid seamless pure white background, no room walls, no floor plane, "
    "no baseboards, no room shadows — subject on a white backdrop only."
)

# Frontal-only crops hide thickness/sides/back and make image2mesh invent volume.
THREE_QUARTER_VIEW_INJECTION = (
    "Camera: three-quarter view, subject angled slightly toward the camera, "
    "camera slightly above looking down so three faces are visible (front, one "
    "side, and top or lid/back as applicable). Faithfully reconstruct the same "
    "object from the reference — do not redesign it. Do not use a straight-on "
    "frontal view that hides thickness, sides, or the back."
)

VISIBLE_STRUCTURE_INJECTION = (
    "Do not add cords, hanging wires, hooks, metal corners, brackets, frames, "
    "mounts, or supports unless they are clearly visible on the subject in the reference."
)

ViewStrategy = Literal["front_only", "single_3q", "front_lr", "front_lr_top"]

VIEW_INJECTIONS = {
    "front": (
        "Camera: strict canonical front view, centered on the subject's semantic "
        "front, nearly orthographic, with only a mild downward elevation when needed "
        "to separate visible top decorations."
    ),
    "left_front": (
        "Camera: canonical left-front 45-degree view of the exact same subject. "
        "Change only the camera; do not mirror, add, remove, or rearrange parts."
    ),
    "right_front": (
        "Camera: canonical right-front 45-degree view of the exact same subject. "
        "Change only the camera; do not mirror, add, remove, or rearrange parts."
    ),
    "top": (
        "Camera: strict canonical top view, directly overhead and nearly orthographic. "
        "Preserve every part and its position; natural occlusion is allowed."
    ),
}

VIEW_CONSISTENCY_INJECTION = (
    "This image belongs to one multi-view set. Preserve the exact subject identity, "
    "shape, materials, part count, object pose, and decoration arrangement from the "
    "references. Change only the camera viewpoint."
)

MULTIVIEW_ANCHOR_INJECTION = """MULTI-VIEW CONSISTENCY ANCHOR.
Reference Image 1 is the approved {anchor_view} clean view of this exact asset. Treat it as authoritative for identity, topology, silhouette, major-part count, materials, and decoration grouping.
Reference Image 2 is the original ground-truth scene. Use it only to recover visible target details that are occluded or unclear in the approved anchor.

Generate the exact same asset from the requested {requested_view} camera.
Change only the camera viewpoint. Do not redesign, mirror, duplicate, remove, or relocate parts or decorations.
Do not import neighboring furniture, walls, floor, or unrelated scene objects.
If the references appear ambiguous, preserve the approved anchor's geometry and asset boundary; use the ground truth only for evidence-backed visible appearance and details."""

ANCHOR_RETRY_INJECTION = """FINAL ANCHOR CORRECTION ATTEMPT.
The previous anchor was rejected for these evidence-backed discrepancies:
{correction_prompt}

Regenerate the same {anchor_view} asset from the original ground-truth reference.
Fix only the listed discrepancies. Preserve all already-correct identity, topology, proportions, materials, major parts, and decoration groupings.
Do not copy neighboring furniture or room structure. Do not add hidden or unsupported parts.
This is a new isolated clean view of the same target asset, not a redesign."""

ANCHOR_UNAVAILABLE_RETRY_INJECTION = """FINAL CLEAN-VIEW REGENERATION ATTEMPT.
The previous image could not be reviewed because the reviewer was unavailable. This is not a quality verdict.
Regenerate the requested target from the original reference, preserving its identity and intended number of main bodies.
Exclude neighbouring instances and unrelated objects; preserve explicitly requested attached contents and their relationships.
This new image must still pass an independent review before multi-view generation or mesh submission."""

AnchorGate = Callable[..., dict[str, Any]]


class CleanViewRejectedError(RuntimeError):
    def __init__(self, message: str, *, manifest_path: str):
        super().__init__(message)
        self.manifest_path = manifest_path


class CleanViewReviewUnavailable(CleanViewRejectedError):
    """Technical review failure; never a quality failure or text-to-mesh trigger."""


@dataclass(frozen=True)
class GeneratedCleanViewSet:
    primary_record: TargetMaskRecord
    strategy: ViewStrategy
    view_paths: dict[str, str]
    prompts: dict[str, str]
    manifest_path: str
    gate_status: str = "disabled"


def _default_prompt(target_description: str) -> str:
    return (
        f"Faithful clean view of {target_description.strip()} matching the provided "
        "reference image: preserve the subject's shape, materials, on-top decorations "
        "and their arrangement, and the subject's object pose (open/closed, facing). "
        "Remove neighboring furniture and scene clutter, full subject visible, soft "
        "even lighting, photorealistic."
    )


def _append_injection(prompt: str, clause: str) -> str:
    base = prompt.strip()
    if not base:
        return clause
    if clause in base:
        return base
    return f"{base} {clause}"


def _with_injections(prompt: str) -> str:
    return _append_injection(
        _append_injection(
            _append_injection(prompt, THREE_QUARTER_VIEW_INJECTION),
            WHITE_BG_INJECTION,
        ),
        VISIBLE_STRUCTURE_INJECTION,
    )


def _with_view_injections(prompt: str, view_type: str) -> str:
    if view_type not in VIEW_INJECTIONS:
        raise ValueError(f"unsupported clean-view type: {view_type}")
    value = _append_injection(prompt, VIEW_INJECTIONS[view_type])
    value = _append_injection(value, VIEW_CONSISTENCY_INJECTION)
    value = _append_injection(value, WHITE_BG_INJECTION)
    return _append_injection(value, VISIBLE_STRUCTURE_INJECTION)


def view_types_for_strategy(strategy: ViewStrategy) -> list[str]:
    if strategy in ("front_only", "single_3q"):
        return ["front"]
    if strategy == "front_lr":
        return ["front", "left_front", "right_front"]
    if strategy == "front_lr_top":
        return ["front", "left_front", "right_front", "top"]
    raise ValueError(f"unsupported view_strategy={strategy}")


def _reference_uris(
    *,
    masks_dir: Path,
    reference_image_uri: str | None,
    mask_id: str | None,
) -> list[str]:
    refs: list[str] = []
    if mask_id:
        rec = load_mask_record(masks_dir, mask_id)
        if rec is not None:
            if rec.crop_path and Path(rec.crop_path).is_file():
                refs.append(rec.crop_path)
            elif rec.masked_rgba_path and Path(rec.masked_rgba_path).is_file():
                refs.append(rec.masked_rgba_path)
    ref_uri = (reference_image_uri or "").strip()
    if ref_uri and ref_uri not in refs:
        try:
            ref_path = Path(ref_uri).expanduser()
            if ref_path.is_file():
                refs.append(str(ref_path.resolve()))
            elif ref_uri.lower().startswith(("http://", "https://", "data:")):
                refs.append(ref_uri)
        except OSError:
            pass
    return refs


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_generate_clean_view_set(
    *,
    masks_dir: Path,
    target_description: str,
    prompt: str | None,
    image_client: ImageGenerationClient,
    view_strategy: ViewStrategy,
    reference_image_uri: str | None = None,
    mask_id: str | None = None,
    aspect_ratio: str = "1:1",
    resolution: str = "1K",
    max_workers: int = 3,
    anchor_gate: AnchorGate | None = None,
    max_anchor_attempts: int = 2,
    output_id: str | None = None,
    conditioning_mask_sha256: str | None = None,
) -> GeneratedCleanViewSet:
    """Generate strategy-selected views, optionally gating an anchor before fan-out."""
    desc = target_description.strip()
    if not desc:
        raise ValueError("target_description required")
    requested_view_strategy = view_strategy
    view_types = view_types_for_strategy(view_strategy)
    refs = _reference_uris(
        masks_dir=masks_dir,
        reference_image_uri=reference_image_uri,
        mask_id=mask_id,
    )
    if conditioning_mask_sha256:
        # Only an explicitly masked job supplies this pair. The provider accepts
        # image references, so the aligned matte is a second reference image.
        if len(refs)!=1:
            raise ValueError('Expected one conditioning crop')
        matte = Path(refs[0]).with_name('conditioning_mask.png')
        if _sha256(matte)!=conditioning_mask_sha256:
            raise ValueError('Conditioning matte changed before refinement')
        refs.append(str(matte))
    mask_id_out = output_id or f"mask_{uuid.uuid4().hex[:10]}"
    if not mask_id_out.startswith('mask_') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in mask_id_out):
        raise ValueError('Invalid clean-view output ID')
    out_dir = masks_dir / mask_id_out
    out_dir.mkdir(parents=True, exist_ok=True)
    base_prompt = (prompt or "").strip() or _default_prompt(desc)
    view_paths = {
        view_type: str((out_dir / f"{view_type}.png").resolve())
        for view_type in view_types
    }
    prompts: dict[str, str] = {}
    gate_status = "disabled"
    anchor_gate_manifest: dict[str, Any] = {
        "status": gate_status,
        "anchor_view": None,
        "selected_attempt": None,
        "attempts": [],
    }

    if anchor_gate is None:
        # Compatibility path for fixtures or explicitly disabled gates.
        prompts = {
            view_type: (_with_injections(base_prompt) if view_strategy=='single_3q' else _with_view_injections(base_prompt, view_type))
            for view_type in view_types
        }
        front_path = Path(view_paths["front"])
        image_client.generate(
            prompt=prompts["front"],
            output_path=front_path,
            reference_image_uris=refs or None,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
        )
        supplemental = [value for value in view_types if value != "front"]
        if supplemental:
            supplemental_refs = [str(front_path), *refs]
            with (image_client.generation_group(out_dir) if hasattr(image_client,'generation_group') else nullcontext()), ThreadPoolExecutor(
                max_workers=max(1, min(int(max_workers), len(supplemental)))
            ) as pool:
                futures = {
                    pool.submit(
                        copy_context().run, image_client.generate,
                        prompt=prompts[view_type],
                        output_path=Path(view_paths[view_type]),
                        reference_image_uris=supplemental_refs,
                        aspect_ratio=aspect_ratio,
                        resolution=resolution,
                    ): view_type
                    for view_type in supplemental
                }
                for future in as_completed(futures):
                    future.result()
    else:
        anchor_view = "front" if view_strategy in ("front_only", "single_3q") else "left_front"
        attempts = max(1, min(2, int(max_anchor_attempts)))
        correction_prompt = ""
        selected_attempt: dict[str, Any] | None = None
        attempt_records: list[dict[str, Any]] = []
        fanout_enabled = False

        for attempt_index in range(1, attempts + 1):
            anchor_prompt = (_with_injections(base_prompt) if view_strategy=='single_3q' else _with_view_injections(base_prompt, anchor_view))
            if attempt_index > 1:
                retry_clause = ANCHOR_UNAVAILABLE_RETRY_INJECTION if attempt_records[-1]['classification'] == 'unavailable' else ANCHOR_RETRY_INJECTION.format(
                    correction_prompt=correction_prompt
                    or "Improve identity, topology, major parts, and asset boundary to match the ground-truth target.",
                    anchor_view=anchor_view,
                )
                anchor_prompt = _append_injection(anchor_prompt, retry_clause)
            attempt_path = out_dir / f"anchor_attempt_{attempt_index:02d}.png"
            request_path = out_dir / f"anchor_request_attempt_{attempt_index:02d}.json"
            import json
            image_request = {}
            if request_path.is_file():
                image_request = json.loads(request_path.read_text(encoding='utf-8'))
                anchor_prompt = image_request['prompt']
            else:
                atomic_write_json(request_path,{'prompt':anchor_prompt,'references':refs})
            # A resumed technical failure reuses retained images instead of spending
            # another image generation. Unavailable reviews themselves are not cached.
            if not attempt_path.is_file() or not image_request.get('completed'):
                image_client.generate(
                    prompt=anchor_prompt,
                    output_path=attempt_path,
                    reference_image_uris=refs or None,
                    aspect_ratio=aspect_ratio,
                    resolution=resolution,
                )
                atomic_write_json(request_path,{'prompt':anchor_prompt,'references':refs,'completed':True})
            report_path = out_dir / f"anchor_verdict_attempt_{attempt_index:02d}.json"
            # Review reuse belongs to the policy/model/image-keyed review cache,
            # never to a bare old verdict file in this image workspace.
            gate_result = dict(
                anchor_gate(
                    candidate_path=str(attempt_path),
                    anchor_view=anchor_view,
                    attempt_index=attempt_index,
                    prompt=anchor_prompt,
                )
                or {}
            )
            classification = str(
                gate_result.get("classification") or "hard_fail"
            ).strip()
            if classification not in {"pass", "borderline", "hard_fail", "unavailable"}:
                classification = "hard_fail"
            atomic_write_json(report_path, gate_result)
            attempt_record = {
                "attempt_index": attempt_index,
                "path": str(attempt_path.resolve()),
                "sha256": _sha256(attempt_path),
                "prompt": anchor_prompt,
                "classification": classification,
                "score_total": float(gate_result.get("score_total") or 0.0),
                "report_path": str(report_path.resolve()),
                "report": gate_result,
            }
            attempt_records.append(attempt_record)

            if classification == "pass":
                selected_attempt = attempt_record
                gate_status = "pass"
                fanout_enabled = True
                break
            if attempt_index < attempts:
                correction_prompt = " ".join(
                    str(gate_result.get("correction_prompt") or "").split()
                )[:600]

        # Preserve the existing two-reviewed-failures best-score/single-view policy.
        # An unknown review must never participate in that quality-based selection.
        review_unavailable = any(a['classification'] == 'unavailable' for a in attempt_records)
        if selected_attempt is None and attempt_records and not review_unavailable:
            selected_attempt = max(
                attempt_records,
                key=lambda item: (
                    float(item["score_total"]),
                    int(item["attempt_index"]),
                ),
            )
            gate_status = "best_effort_single"

        manifest_path = out_dir / "multiview_manifest.json"
        if selected_attempt is None:
            gate_status = "unavailable" if review_unavailable else "rejected"
            anchor_gate_manifest = {
                "status": gate_status,
                "anchor_view": anchor_view,
                "selected_attempt": None,
                "attempts": attempt_records,
            }
            atomic_write_json(
                manifest_path,
                {
                    "mask_id": mask_id_out,
                    "view_strategy": view_strategy,
                    "primary_view": "front",
                    "view_paths": {},
                    "view_sha256": {},
                    "prompts": {},
                    "source_references": refs,
                    "anchor_gate": anchor_gate_manifest,
                },
            )
            error_type = CleanViewReviewUnavailable if review_unavailable else CleanViewRejectedError
            raise error_type(
                "Clean-view review unavailable after bounded regeneration; retain images and resume review, no mesh submission" if review_unavailable else "clean-view anchor remained a hard failure after the final attempt",
                manifest_path=str(manifest_path.resolve()),
            )

        anchor_gate_manifest = {
            "status": gate_status,
            "anchor_view": anchor_view,
            "selected_attempt": int(selected_attempt["attempt_index"]),
            "attempts": attempt_records,
            "requested_view_strategy": requested_view_strategy,
            "fanout_generated": fanout_enabled,
        }

        if fanout_enabled:
            approved_anchor = Path(view_paths[anchor_view])
            shutil.copy2(str(selected_attempt["path"]), approved_anchor)
            prompts[anchor_view] = str(selected_attempt["prompt"])
            remaining = [value for value in view_types if value != anchor_view]
            if remaining:
                supplemental_refs = [str(approved_anchor), *refs]
                for view_type in remaining:
                    prompts[view_type] = _append_injection(
                        _with_view_injections(base_prompt, view_type),
                        MULTIVIEW_ANCHOR_INJECTION.format(
                            anchor_view=anchor_view,
                            requested_view=view_type,
                        ),
                    )
                with (image_client.generation_group(out_dir) if hasattr(image_client,'generation_group') else nullcontext()), ThreadPoolExecutor(
                    max_workers=max(1, min(int(max_workers), len(remaining)))
                ) as pool:
                    futures = {
                        pool.submit(
                            copy_context().run, image_client.generate,
                            prompt=prompts[view_type],
                            output_path=Path(view_paths[view_type]),
                            reference_image_uris=supplemental_refs,
                            aspect_ratio=aspect_ratio,
                            resolution=resolution,
                        ): view_type
                        for view_type in remaining
                    }
                    for future in as_completed(futures):
                        future.result()
        else:
            view_strategy = "front_only"
            view_types = view_types_for_strategy(view_strategy)
            view_paths = {"front": str((out_dir / "front.png").resolve())}
            prompts = {"front": str(selected_attempt["prompt"])}
            shutil.copy2(str(selected_attempt["path"]), view_paths["front"])
        anchor_gate_manifest["effective_view_strategy"] = view_strategy

    from PIL import Image
    import numpy as np

    front_path = Path(view_paths["front"])
    img = Image.open(front_path).convert("RGB")
    w, h = img.size
    crop_path = out_dir / "crop.png"
    img.save(crop_path)
    mask_arr = np.ones((h, w), dtype="uint8") * 255
    mask_path = out_dir / "mask.png"
    Image.fromarray(mask_arr, mode="L").save(mask_path)
    rgba = np.array(img.convert("RGBA"))
    rgba[:, :, 3] = 255
    masked_rgba_path = out_dir / "masked_rgba.png"
    Image.fromarray(rgba, mode="RGBA").save(masked_rgba_path)
    overlay_path = out_dir / "overlay.png"
    img.save(overlay_path)

    ref_uri = (reference_image_uri or "").strip()
    rec = TargetMaskRecord(
        mask_id=mask_id_out,
        target_description=desc,
        reference_image_uri=ref_uri or (refs[0] if refs else str(crop_path)),
        quality="usable",
        bbox_xyxy=[0, 0, w, h],
        area_ratio=1.0,
        mask_path=str(mask_path),
        masked_rgba_path=str(masked_rgba_path),
        crop_path=str(crop_path),
        overlay_path=str(overlay_path),
        source="generated_image_multiview",
        refinement=prompts["front"][:800],
    )
    atomic_write_json(out_dir / "record.json", {**rec.model_dump(), 'image_provider':getattr(image_client,'provider','openrouter')})
    manifest_path = out_dir / "multiview_manifest.json"
    atomic_write_json(
        manifest_path,
        {
            "mask_id": mask_id_out,
            "view_strategy": view_strategy,
            "requested_view_strategy": requested_view_strategy,
            "primary_view": "front",
            "view_paths": view_paths,
            "view_sha256": {
                view_type: _sha256(Path(path))
                for view_type, path in view_paths.items()
            },
            "prompts": prompts,
            "source_references": refs,
            "anchor_gate": anchor_gate_manifest,
        },
    )
    return GeneratedCleanViewSet(
        primary_record=rec,
        strategy=view_strategy,
        view_paths=view_paths,
        prompts=prompts,
        manifest_path=str(manifest_path),
        gate_status=gate_status,
    )


def run_generate_clean_view(
    *,
    masks_dir: Path,
    target_description: str,
    prompt: str | None,
    image_client: ImageGenerationClient,
    reference_image_uri: str | None = None,
    mask_id: str | None = None,
    aspect_ratio: str = "1:1",
    resolution: str = "1K",
) -> TargetMaskRecord:
    """Call image generation and package result as a usable TargetMaskRecord."""
    desc = target_description.strip()
    if not desc:
        raise ValueError("target_description required")

    mask_id_out = f"mask_{uuid.uuid4().hex[:10]}"
    out_dir = masks_dir / mask_id_out
    out_dir.mkdir(parents=True, exist_ok=True)

    refs: list[str] = []
    ref_uri = (reference_image_uri or "").strip()
    if mask_id:
        rec = load_mask_record(masks_dir, mask_id)
        if rec is not None:
            if rec.crop_path and Path(rec.crop_path).is_file():
                refs.append(rec.crop_path)
            elif rec.masked_rgba_path and Path(rec.masked_rgba_path).is_file():
                refs.append(rec.masked_rgba_path)
    if ref_uri and Path(ref_uri).is_file():
        if ref_uri not in refs:
            refs.append(ref_uri)

    gen_prompt = _with_injections((prompt or "").strip() or _default_prompt(desc))
    generated = out_dir / "generated.png"
    image_client.generate(
        prompt=gen_prompt,
        output_path=generated,
        reference_image_uris=refs or None,
        aspect_ratio=aspect_ratio,
        resolution=resolution,
    )

    from PIL import Image
    import numpy as np

    img = Image.open(generated).convert("RGB")
    w, h = img.size
    crop_path = out_dir / "crop.png"
    img.save(crop_path)

    # Full-image mask for artifact parity with target_mask records.
    mask_arr = np.ones((h, w), dtype="uint8") * 255
    mask_path = out_dir / "mask.png"
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    rgba = np.array(img.convert("RGBA"))
    rgba[:, :, 3] = 255
    masked_rgba_path = out_dir / "masked_rgba.png"
    Image.fromarray(rgba, mode="RGBA").save(masked_rgba_path)

    overlay_path = out_dir / "overlay.png"
    img.save(overlay_path)

    rec = TargetMaskRecord(
        mask_id=mask_id_out,
        target_description=desc,
        reference_image_uri=ref_uri or (refs[0] if refs else str(crop_path)),
        quality="usable",
        bbox_xyxy=[0, 0, w, h],
        area_ratio=1.0,
        mask_path=str(mask_path),
        masked_rgba_path=str(masked_rgba_path),
        crop_path=str(crop_path),
        overlay_path=str(overlay_path),
        source="generated_image",
        refinement=gen_prompt[:800],
    )
    atomic_write_json(out_dir / "record.json", {**rec.model_dump(), 'image_provider':getattr(image_client,'provider','openrouter')})
    return rec
