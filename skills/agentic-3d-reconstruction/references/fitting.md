# Lighting & Optional Camera Fitting

## [Core Objective & Principles]

1. **Run `fit_lighting` Directly by Default—Skip `fit_camera`**:
   - Single-chain 3-stage Perception already provides an accurate calibrated Camera-0 Z-up camera (`fov_source=vp_*` achieves < 0.5° median focal error on orthogonal scenes), and `fit_lighting` runs its own internal probes **without requiring `fit_camera` beforehand**.
   - After importing assets, snapping contacts, and placing key/fill lights, call `fit_lighting(run_id, scene_path, perception_ref)` directly to calibrate world ambient and light intensities (linear response + real held-out spatial region validation).
2. **Single-Object Adjustment Discipline When the Camera Is Already Accurate**:
   - If wall-corner perspective, horizon, and overall framing already match the reference and only 1–2 standalone objects look slightly oversized, undersized, or shifted, **do not adjust global camera FOV or position to chase one item** (narrowing FOV immediately crops ceiling beams, bookcases, and foreground floor); tune those specific objects directly instead.
3. **Keep `fit_camera` Strictly as a Rare Fallback**:
   - Only invoke `fit_camera(run_id, scene_path, perception_ref)` when Perception fell back to `fov_source="moge2_fallback"` and the whole image exhibits systematic view/pitch drift, or when refining with explicit multi-object `anchors`.
   - Note: when large composite packages fuse many sub-props into one host, `fit_camera`'s mask-group matching may return `unchanged`—never treat `unchanged` as a reason to manually narrow global FOV.

## [Format & Explicit Prohibitions]

- **Call Interface**: `fit_lighting(run_id, scene_path, perception_ref)` (pass the retained `perception.json` path on first use; triggers no new Perception or Creator calls); optional arguments: `evidence_overrides`, `anchors`, `light_ids`.
- **Applying Fit Results**. Compare the real previews and held-out errors. For an accepted `fit_lighting` candidate with lower holdout MAE and a visually better match, open the exact saved source and apply the returned lighting patch inside Blender. Inspect the result and use `save_scene` to save a new version. The helper changes only the fitted lights and adjustable World inputs. If the source or lighting changed, keep the current scene and skip the stale patch. Camera candidates are separate.
  ```python
  from native3d.fitting_apply_blender import apply_patch_in_blender
  apply_patch_in_blender(result["patch_path"])
  ```
- **Explicit Prohibitions**:
  - Never claim a fit rejected on held-out metrics (`rejected_holdout`) is a verified improvement;
  - Never manually alter global `FOV` just to resize a single object when the calibrated camera is already accurate;
  - Never leave active Blender constraints (`cam.constraints`) attached to a free perspective camera (breaks fitting).

## [Examples]

- **Example 1 (Standard indoor/outdoor workflow: keep Perception camera and run `fit_lighting` directly)**
  - Scenario: Perception receipt reports `fov_source="vp_h1_v"`; initial render shows accurate wall corners and framing, only overall exposure is too bright and flat.
  - Action: Skip `fit_camera` and call `fit_lighting(run_id, scene_path, perception_ref)` directly; apply `light_patch.json` once held-out MAE drops and the preview looks closer to reference lighting.
  - Rationale: `fit_lighting` does not require `fit_camera`, preserving the high-accuracy VP camera without risking framing drift.

- **Example 2 (Single object looks slightly small: adjust the object rather than narrowing global FOV)**
  - Scenario: In a ticket hall the door frame, wall map and both corners line up. One freestanding bin looks too small near the right edge.
  - [Bad] Narrowing camera `FOV` from `66°` to `63°` enlarges the bin but clips the door frame and shifts the mapped corners.
  - [Good] Keep the calibrated camera fixed. Adjust only `bin_right` in scale and position, then recheck its floor contact.
  - Rationale: Local single-item errors require local edits so global perspective and framing stay intact.
