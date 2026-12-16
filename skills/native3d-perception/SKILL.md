---
name: native3d-perception
description: Run single-chain 3-stage local perception on a reference image and interpret calibrated Camera-0 Z-up camera, background primitives, node assets, scene relations and audited 3D layout. No scene edits.
---
# Reference Scene Perception

## [Core Objective & Principles]

The Perception module parses a reference image via a single isolated background script `scripts/run_bricks_perception.py` in **recommended-chain-first atomic Brick Chain mode** (`planning_mode="subagent_chain"`): by default it executes the `camera0_constrained_3stage` chain (`Stage 1 background skeleton & VP/wall-axis calibration -> Stage 2 open-vocabulary foreground detection & support tagging -> parallel indoor/outdoor Scene Graph & Fronts orientation constraints + SAM2 segmentation -> Stage 3 physics- and relation-constrained 3D pose solving with reprojection/BEV visual audit`), triggering targeted `SAM3` mask repair or alternative geometry fallback only on crashes, high plane residuals, or low per-node reprojection IoU. It never edits Blender scenes or submits asset generation jobs:
1. **Milestone 1 (`--wait-for inventory`)**: Immediately after Stage 1 and Stage 2, `inventory_ready.json` publishes the calibrated **Camera-0 Z-up `camera`, `bg_primitives`, `scene_topology`**, all top-level node IDs, 2D boxes, support IDs, geometry kinds, routing hints, and crop paths so the main agent can launch Creator and build the shell in the same frame right away.
2. **Milestone 2 (`--wait-for core` or `--wait-for complete`)**: The same background task finishes parallel foreground `SAM2` segmentation, `relations_fronts` (`against`/`along`/`facing`/`row_groups`), and `assets` descriptions, then runs geometry-gated OBB solving with monotonic protection and Stage 3 reprojection/BEV audit (with localized `SAM3` mask repair if needed) to emit final `perception.json`, `reprojection_overlay.png`, `bev_overview.png`, `chain/chain_trace.json`, plus downstream `reference_geometry.json` and `reference_mask_bindings.json`.
3. **Evidence Role**: `camera`, `primitives`, and `layout` form a consistent **initial spatial skeleton** (use directly for initial shell construction and placement); once real asset meshes are fitted and iterated through renders/`fit_camera`/`verify_scene`, do not stay locked to initial perception estimates—refine directly for reference visual alignment and physical contact while preserving top-level node IDs and evidence paths verbatim.

4. **Exceptional recovery only**: Always launch the original recommended chain first, unchanged. Only after a confirmed terminal crash or a clearly wrong result, consider one targeted alternative. Never branch on a pending job, low confidence alone, or normal placement drift. Use the same launcher, image and config with a fresh output name. For retained evidence use `--reuse-run <task> --target-ids <ids> --brick-task <output>`: `localization` (DINO), `segmentation_boxes` (DINO → SAM2, add `--allow-priors` only for trustworthy inventory boxes), `segmentation_text` (SAM3), `asset_depth` / `bounds_from_depth` (DA3), `asset_points` / `bounds_from_points` (point map), or `oriented_layout` (SAM3D, bound `--pose-cache <file>` or explicit `--fresh-pose` for one target). For intrinsics use `--brick-task camera` (VGGT). Keep partial evidence separate. If a crash left no usable inventory, the full fallback is `--planning-mode subagent_chain --chain-selection explicit --detector-provider dino --mask-provider sam2` when compatible with existing constraints.

## [Format & Explicit Prohibitions]

- **Core `perception.json` Fields**:
  - `assets`: Nested dict keyed by globally unique short IDs. Top-level entries list independent foreground entities and background surfaces; small props clearly hosted on a parent live under the host's `attached` dict (never emitted as top-level `scene_graph` or `layout` entries).
  - `scene_graph`: Key spatial relation triples among top-level nodes only: `[[node_a, relation, node_b], ...]`.
  - `layout`: 3D estimates for top-level nodes `{node_id: {position_xyz, size_wdh, yaw_deg}}` (values may be `null`).
  - `frame_convention` / `scene_topology` / `camera` / `primitives`: Declares `"camera0_zup"`, scene topology, calibrated camera parameters, and background structural primitives.
- **Coordinate Convention (Camera-0 Z-up)**: Right-handed metric world frame with **`+X` = image right, `+Y` = forward away from reference camera, `+Z` = vertical up**; reference camera at `[0, 0, cam_h]`, `yaw_deg = 0`; lowest visible floor at `z = 0.0`; `position_xyz` is object bottom center (meters); at `yaw_deg = 0`, local `+Y` points along world `+Y` and positive yaw rotates counter-clockwise around `+Z` (front vector `[-sin(yaw), cos(yaw), 0]`: facing image-left ≈ `+90°`, image-right ≈ `-90°`, camera ≈ `±180°`).
- **Explicit Prohibitions**: Never treat estimated `layout` as immutable ground truth; never promote attached sub-prop IDs into top-level `scene_graph` or `layout`; never rename top-level node IDs (breaks downstream bindings); never assume an uncalibrated generated mesh's local `+Y` is a verified semantic front.

## [Examples]

- **Example 1 (Interpreting a standard Camera-0 Z-up `perception.json`)**
  - Scenario: Indoor reference shows 1 round dining table, 1 wooden chair on its left facing right toward the table, plus back wall and floor.
  - Report structure:
    ```json
    {
      "frame_convention": "camera0_zup",
      "scene_topology": "enclosed_indoor",
      "camera": {"position_m": [0.0, 0.0, 1.55], "yaw_deg": 0.0, "pitch_deg": -12.0, "roll_deg": 0.0, "fov_x_deg": 60.5},
      "primitives": [{"primitive_id": "floor", "role": "ground", "shape": "sloped_plane", "polygon_xyz": [[-2.0, 1.0, 0.0], [2.0, 1.0, 0.0], [2.0, 4.5, 0.0], [-2.0, 4.5, 0.0]]}],
      "assets": {
        "table": {"description": "Dark round wooden dining table.", "attached": {"vase": "White ceramic vase at table center."}},
        "chair_1": {"description": "Wooden dining chair on left of table facing table.", "attached": {"cushion": "Beige seat cushion."}},
        "floor": "Light oak plank floor."
      },
      "scene_graph": [["chair_1", "left_of", "table"], ["table", "on", "floor"]],
      "layout": {
        "table": {"position_xyz": [0.0, 2.8, 0.0], "size_wdh": [1.2, 1.2, 0.75], "yaw_deg": 0.0},
        "chair_1": {"position_xyz": [-0.95, 2.8, 0.0], "size_wdh": [0.5, 0.5, 0.85], "yaw_deg": -90.0},
        "floor": null
      }
    }
    ```
  - Rationale: `+X` is right so the left chair sits at `x = -0.95`, `+Y` is forward so table/chair sit at `y = 2.8`, `yaw_deg = -90.0` points front along `+X` (right toward the table), and `vase`/`cushion` nest under `attached`.

- **Example 2 (Handling `null` fields or initial depth drift)**
  - Scenario: An occluded piece of furniture appears 15cm too deep in the first render, or a node has `null` size.
  - Action: Keep the returned top-level node IDs and `perception.json` path, and refine that object's pose or scale directly in Blender from visual alignment and real mesh contact without rerunning Perception.
  - Rationale: Single-view perception gives a strong initial skeleton, while final accuracy is governed by real mesh contact and rendered alignment.

- **Example 3 (Semantic orientation vs. calibrated mesh front)**
  - Scenario: Report gives `cabinet` `yaw_deg = 180.0` (facing the reference camera `-Y`), while the generated `cabinet` package declares `front_axis="unknown"`.
  - Action: Check the asset package preview renders first to see which local axis holds the cabinet doors, then compute the corresponding Blender root Z rotation.
  - Rationale: `perception.json` describes the reference object's semantic facing, not whether an uncalibrated mesh already aligned its doors to `+Y`.
