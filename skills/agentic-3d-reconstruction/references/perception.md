# Single-Chain 3-Stage Perception Launch

## [Core Objective & Principles]

Perception parses a reference image using the **recommended-chain-first atomic Brick Chain mode** (`planning_mode="subagent_chain"`), defaulting directly to the `camera0_constrained_3stage` chain (`Stage 1 background & vanishing-point / wall-axis calibration -> Stage 2 open-vocabulary foreground detection & support tagging -> parallel foreground SAM2 segmentation + indoor/outdoor Scene Graph & Fronts orientation constraints -> Stage 3 physics- and relation-constrained 3D pose solving with reprojection/BEV visual audit`, triggering targeted `SAM3` mask repair or alternative geometry fallback only on crashes or low-IoU / high-residual anomalies), delivered asynchronously across two milestones:
1. **Milestone 1 (`--wait-for inventory`, fast calibrated skeleton & inventory)**: Immediately after Stage 1 (`bg_camera` + VP/wall-axis calibration + planar depth calibration) and Stage 2 (`detect_inventory`), `inventory_ready.json` is written containing the **calibrated Camera-0 Z-up `camera`, `bg_primitives`, `scene_topology`, all foreground node IDs/2D boxes, support IDs, routing hints, and crop paths**. Use it right away to submit `create_asset_batch` and build the shell in the exact same coordinate frame without waiting for Stage 3.
2. **Milestone 2 (`--wait-for core` or `--wait-for complete`)**: The same background job continues running parallel foreground `SAM2` segmentation, `relations_fronts` (`against`/`along`/`facing`/`row_groups`), and `assets` descriptions, followed by geometry-gated OBB solving with monotonic protection and Stage 3 reprojection/BEV auditing (plus localized `SAM3` repair when needed), delivering final `perception.json`, `reprojection_overlay.png`, `bev_overview.png`, `chain/chain_trace.json`, and downstream geometry/mask bindings for `fit_camera` and `verify_scene`.
3. **Consumption Principle**: Directly adopt `camera`, `primitives`, and `layout` for initial shell construction and first-pass placement so coordinate frames align identically; once real meshes are fitted and rendered, do not stay locked to initial perception estimates—adjust freely to match reference visual alignment and collision-free physical contact.

## [Format & Explicit Prohibitions]

- **Active Paths, Config & Models**:
  - Python: `{{MATHES_PYTHON}}`
  - Launcher: `{{MATHES_ROOT}}/scripts/run_bricks_perception.py`
  - Default config: `{{MATHES_CONFIG}}` (defaults to `planning_mode="subagent_chain"`, running all visual/relation/topology/pose-audit roles on `GPT-6.1-Sol` with `high` reasoning effort; API credentials load internally).
- **Report Structure & Unified Frame (Camera-0 Z-up)**:
  - `perception.json` includes `assets`, `scene_graph`, `layout`, `frame_convention` (`"camera0_zup"`), `scene_topology`, `camera` (`position_m`, `yaw_deg`, `pitch_deg`, `roll_deg`, `fov_x_deg`, `look_at_m`), and `primitives` (floor/wall/facade/structure primitives); always preserve top-level `node ID` strings verbatim when binding.
  - **Coordinate Convention**: Right-handed metric world frame with **`+X` = image right, `+Y` = forward away from reference camera, `+Z` = vertical up**; reference camera sits at `[0, 0, cam_h]` with `yaw_deg = 0`; lowest visible floor (or main tabletop in close-ups) sits at `z = 0.0`; `position_xyz` is object bottom center (meters); at `yaw_deg = 0`, local `+Y` points toward world `+Y` and positive yaw rotates counter-clockwise around `+Z` (front vector `[-sin(yaw), cos(yaw), 0]`). Total `--deadline` is fixed at launch (default 900s) and never extended on collection.
- **Explicit Prohibitions**:
  - Never put credentials in commands, prompts, or reports; never change `--config` or provider flags when collecting an existing task (use a new `--out` or `--name` for new inputs);
  - Never resubmit the same job because status is `running` or `partial`. Never bypass `inventory_ready.json`'s camera and `bg_primitives` to guess a separate coordinate frame.

## [Examples]

- **Example 1 (First step: collect `inventory` with calibrated camera & primitives to start immediately)**
  - Scenario: Right after `initialize`, you need the calibrated camera, background primitives, and stable node list to launch Creator and build the Camera-0 Z-up shell.
  - Command:
    ```powershell
    & "{{MATHES_PYTHON}}" `
      "{{MATHES_ROOT}}/scripts/run_bricks_perception.py" `
      --config "{{MATHES_CONFIG}}" `
      --image ABSOLUTE_REFERENCE --out ABSOLUTE_RUN_DIR/perception --name reference `
      --wait-for inventory --wait-seconds 90
    ```
  - Rationale: `--wait-for inventory` returns `inventory_ready.json` immediately after Stage 1+2 so asset generation and shell building start while Stage 3 refines poses in the background.

- **Example 2 (After building the shell: collect full `perception.json` and audit overlays)**
  - Scenario: Creator is submitted and the room/street shell is built from `bg_primitives`; you are ready to import assets and place them.
  - Command:
    ```powershell
    & "{{MATHES_PYTHON}}" `
      "{{MATHES_ROOT}}/scripts/run_bricks_perception.py" `
      --config "{{MATHES_CONFIG}}" `
      --image ABSOLUTE_REFERENCE --out ABSOLUTE_RUN_DIR/perception --name reference `
      --wait-for core --wait-seconds 90
    ```
  - Rationale: Reusing identical `--config`, `--out`, and `--name` attaches to the running task and collects `report_path` (`perception.json`), `reprojection_overlay_path`, `bev_overview_path`, and `evidence_ref` without restarting inference.

- **Example 3 (Distinguishing `running` vs. `failed`)**
  - Scenario: Collection returns `status="running"` or returns `status="failed"` due to a transient remote API error.
  - Action:
    - On `status="running"`, keep the same `--name` and continue independent work or wait again;
    - On explicit `status="failed"`, launch a fresh retry with a **new `--name`** (e.g., `reference_retry`).
  - Rationale: `running` means the background job is still making progress (never duplicate), whereas a `failed` folder preserves failure diagnostics and cannot be re-collected.
