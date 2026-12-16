"""Apply a reviewed lighting candidate to its saved Blender source in memory."""
import math
from pathlib import Path

from native3d.modeling.fitting.fitting_world import lighting_controls
from native3d.runtime.storage import digest, read


def _values(value, count):
    row = tuple(float(x) for x in value)
    if len(row) != count or any(not math.isfinite(x) or x < 0 for x in row):
        raise ValueError("Invalid lighting value")
    return row


def _apply(scene, patch):
    lights, background, mode = lighting_controls(scene)
    by_name = {o.name: o.data for o in lights}
    targets = patch["lights"]
    if (mode != patch["world_mode"] or len(targets) != len(by_name)
            or set(by_name) != {row["name"] for row in targets}):
        raise ValueError("Lighting controls changed since fitting")
    changes = []

    def stage(obj, attr, old, new, count=1):
        current = getattr(obj, attr)
        inputs = (current, old, new) if count > 1 else ([current], [old], [new])
        actual, expected, value = (_values(x, count) for x in inputs)
        if any(not math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6) for a, b in zip(actual, expected)):
            raise ValueError("Lighting values changed since fitting")
        changes.append((obj, attr, actual if count > 1 else actual[0], value if count > 1 else value[0]))

    originals = {row["name"]: row for row in patch["original_lights"]}
    for row in targets:
        data, old = by_name[row["name"]], originals[row["name"]]
        stage(data, "energy", old["energy"], row["energy"])
        stage(data, "color", old["color"], row["color"], 3)
    fields = {"fixed": (), "strength_only": ("strength",), "constant": ("strength", "color")}[mode]
    if set(patch["world"]) != set(fields):
        raise ValueError("Incompatible world patch")
    for key in fields:
        stage(background.inputs[key.title()], "default_value", patch["original_world"][key],
              patch["world"][key], 4 if key == "color" else 1)

    applied = []
    try:
        for obj, attr, old, value in changes:
            setattr(obj, attr, value)
            applied.append((obj, attr, old))
    except Exception:
        for obj, attr, old in reversed(applied):
            setattr(obj, attr, old)
        raise
    return {"lights": len(targets), "world_mode": mode}


def apply_patch_in_blender(patch_path):
    """Apply only a successful fit_lighting patch. The caller inspects and saves the scene."""
    import bpy

    path = Path(patch_path).resolve(strict=True)
    receipt = read(path.parent / "result.json", {})
    patch = read(path)
    metrics = receipt.get("metrics", {})
    if (patch.get("kind") != "lighting" or receipt.get("status") != "candidate"
            or receipt.get("operation") != "fit_lighting"
            or not metrics["after"]["holdout_rgb_mae"] < metrics["before"]["holdout_rgb_mae"]
            or receipt["output_hashes"].get(receipt["patch_path"]) != digest(path)):
        raise ValueError("Expected an intact, accepted lighting candidate")
    if (not bpy.data.filepath or patch["source_sha256"] != receipt["source_sha256"]
            or digest(Path(bpy.data.filepath)) != patch["source_sha256"]):
        raise ValueError("Open the exact saved source used for this lighting fit")
    return _apply(bpy.context.scene, patch)
