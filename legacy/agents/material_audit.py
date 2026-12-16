"""Report material warnings without editing the candidate."""

from __future__ import annotations

from typing import Any

from state.scene_manifest import SceneManifest

# Default Principled grey often left when locale-unsafe BSDF lookup fails
_DEFAULT_GREY = (0.8, 0.8, 0.8)
_EPS = 0.05


def _near_grey(rgb: list[float] | tuple[float, ...] | None) -> bool:
    if not rgb or len(rgb) < 3:
        return False
    return all(abs(float(rgb[i]) - _DEFAULT_GREY[i]) <= _EPS for i in range(3))


def _wants_color_check(intent: str, verifier_feedback: str) -> bool:
    text = f"{intent}\n{verifier_feedback}".lower()
    keys = (
        "color",
        "colour",
        "material",
        "材质",
        "颜色",
        "orange",
        "brown",
        "fabric",
        "mat_",
        "base color",
        "base_color",
    )
    return any(k in text for k in keys)


def audit_material_colors(
    manifest: SceneManifest,
    *,
    intent: str = "",
    verifier_feedback: str = "",
    force: bool = False,
) -> list[str]:
    if not force and not _wants_color_check(intent, verifier_feedback):
        return []
    warnings: list[str] = []
    grey_mats: list[str] = []
    missing: list[str] = []
    for mat in manifest.materials or []:
        if mat.base_color is None:
            missing.append(mat.name)
            continue
        if _near_grey(mat.base_color):
            grey_mats.append(
                f"{mat.name}={tuple(round(float(x), 3) for x in mat.base_color[:3])}"
            )
    if grey_mats:
        warnings.append(
            "Material audit: Base Color still near default grey "
            f"({', '.join(grey_mats)}). Locale-unsafe nodes.get('Principled BSDF') "
            "often fails on Chinese Blender — use node type BSDF_PRINCIPLED "
            "(see skill blender_materials). Re-set color even if the material already exists."
        )
    if missing and _wants_color_check(intent, verifier_feedback):
        warnings.append(
            "Material audit: no readable Base Color on "
            f"{', '.join(missing[:8])} — check Principled BSDF lookup."
        )
    return warnings


def audit_from_manifest_dict(
    data: dict[str, Any],
    *,
    intent: str = "",
    verifier_feedback: str = "",
) -> list[str]:
    try:
        man = SceneManifest.model_validate(data)
    except Exception:
        return []
    return audit_material_colors(man, intent=intent, verifier_feedback=verifier_feedback)
