# Verify the Saved Scene

## [Core Objective & Principles]

Call `verify_scene(run_id, scene_path, perception_ref)` to run independent multi-modal verification on a real saved `.blend` file:
1. **Unified Top-6 Priority Ranking**: Internally, the service runs parallel local visual observers (including single-image physical plausibility), physics/semantic/3D numerical checks, parallel priority/standard global adjudication, and repair advice generation, ranking at most 6 top issues by `max(0, severity - 10 * actual_attempts)` (collisions fold into one slot so they never starve other issues; single-asset appearance and global items automatically receive a 0.9 weight when geometry/pose focus is active), returning one advisory starting point per item.
2. **Execution Autonomy & Multi-Save Journal Aggregation**: Verifier recommendations are starting points only—you may adopt, modify, or replace them with a better solution (global camera, lighting, and primary wall/floor materials have no single-attempt cap and may iterate across renders). Every `save_scene` appends to the shared `native3d_repair_journal.jsonl` in the same folder, so even if you save multiple versions between verifications (`scene_v4.blend -> scene_v5.blend`), the next `verify_scene` aggregates all repairs and links before/after snapshots automatically.
3. **Interpreting Evidence & Default Stop Criteria**:
   - Inspect the short receipt first: mechanism summaries, `repair_outcomes` (clearly separating executed `improved/unchanged/regressed/unknown` from intentionally skipped `not_executed`), `learning` counts, and limitations; before editing, read full cards via `full_receipt_path` and `strategy_plans.json_pointer` when detailed steps or parameter rules are needed. Historical strategy templates transfer decision rules only—never copy coordinates from another object.
   - **Default Stop Criteria**. Default to **at most two calls to `verify_scene`**, each followed by a targeted batch of repairs when warranted. Review the initial build, repair it, then use the second review to assess those changes and address remaining major issues. Stop early when no major errors remain or one repair batch makes no net progress on core issues. Only run another review at the user's explicit request.
   - **Final repairs**. Save the last repairs with `save_scene(..., repair_attempts=...)`, audit bindings, check affected contacts and inspect a fresh preview of the saved result. Call `finish` with the final absolute `scene_path`. Disclose unresolved issues and identify any changes since the last independent review as unverified. Never treat `finish.ok=true` as a pass. Do not submit an unchanged scene solely to obtain a final score. Leave the effect of unreviewed repairs unknown.

## [Format & Explicit Prohibitions]

- **Verification Call & Binding Format**:
  - `verify_scene(run_id=..., scene_path=ABSOLUTE_BLEND, perception_ref=ABSOLUTE_PERCEPTION_JSON)`;
  - If the scene lacks stable `native3d_instance_id` tags, pass `asset_bindings` in the same call (update only when membership/IDs change; existing bindings persist automatically; never write current scene poses back into the reference target).
- **Repair Journal Format** (submitted via `save_scene(..., repair_attempts=[...])` or the next `verify_scene`—choose one, never duplicate):
  - Required fields: `issue_ids`, `actual_operation` (`root_pose` / `uniform_scale` / `quality_replacement` / `geometry_edit` / `material_edit` / `camera` / `lighting` / `combined` / `procedural_rebuild`), `motivation` (observed evidence), `mechanism` (decision rule & method), `execution_status` (`executed` / `partial` / `failed` / `not_executed`).
  - Recommended fields: stable unique `attempt_id` (new ID only for a genuinely new edit), structured `steps` (`op`/`target`/`params`), and unit-bearing `parameters`; `execution_ref` is linked automatically by the service.
  - If a test proves a recommendation infeasible without modifying the scene, submit `execution_status="not_executed"`, `failure_reason`, and `basis_refs`/`source_refs` (does not increment attempt decay).
- **Explicit Prohibitions**:
  - Never self-fill `effect_score`, fabricate audit IDs, or mark a deferred/untouched item as `executed`;
  - Never infer "passed" solely because an issue left the Top-6, never spawn a separate Verifier Agent outside `verify_scene`, and never rerun verification merely because branch coverage is `partial`.

## [Examples]

- **Example 1 (Supplying `asset_bindings` when tags are missing)**
  - Scenario: Rebuilt a sofa and an extra standalone vase procedurally but forgot `tag_instance`, so explicit instance mappings are passed on verification.
  - Output (`asset_bindings` argument):
    ```json
    [
      {"instance_id": "sofa", "root_object": "ActualSofaRoot", "include_children": true},
      {"instance_id": "phys_vase_1", "root_object": "VaseRoot", "include_children": true, "target_status": "extra"}
    ]
    ```
  - Rationale: Uses real report node IDs and Blender root names, marking non-inventory props `target_status="extra"`; bindings persist across later rounds unless membership changes.

- **Example 2 (Standard measured single-step `repair_attempts` entry)**
  - Scenario: Verifier flags `I1` (`chair_1` floating 24mm); after probing floor top `Z=0.000m` and lowest chair vertex `Z=0.024m`, you translate the root onto the floor.
  - Output (`save_scene(..., repair_attempts=[...])`):
    ```json
    {
      "attempt_id": "r2_chair_support",
      "issue_ids": ["I1"],
      "actual_operation": "root_pose",
      "motivation": "Chair legs measure 24mm above the floor while all four legs rest on the floor in the reference",
      "mechanism": "Measured actual floor top Z=0.000m and chair bottom Z=0.024m inside footprint, shifting root by delta_z=support_z+0.001-bottom_z",
      "steps": [{"op": "root_pose", "target": "chair_1", "params": {"delta_z": -0.023, "unit": "m"}}],
      "parameters": {"unit": "m", "frame": "world"},
      "execution_status": "executed"
    }
    ```
  - Rationale: Captures evidence, formulaic decision rule, primary operation, and unit-bearing parameters so strategy learning records a reusable support-anchoring mechanism.

- **Example 3 (Whole-package replacement + pose seating across multi-version saves)**
  - Scenario: After 1 failed local fix on `piano`, you import regenerated `piano_v2` in `scene_v4.blend` and re-seat it, then brighten the key light in `scene_v5.blend` before calling `verify_scene` on `scene_v5.blend`.
  - Output (`scene_v4.blend` journal entry):
    ```json
    {
      "attempt_id": "r4_piano_regen",
      "issue_ids": ["I_piano"],
      "actual_operation": "quality_replacement",
      "motivation": "Piano body was warped and missing its lid despite prior local edit",
      "mechanism": "Issued repair_of with explicit lid constraint to generate piano_v2, replaced old package, and re-seated at original bottom center aligned to wall axis",
      "steps": [
        {"op": "quality_replacement", "target": "piano", "params": {"asset_id": "piano_v2"}},
        {"op": "root_pose", "target": "piano", "params": {"bottom_center": [1.2, -0.5, 0.0], "yaw_deg": -90}}
      ],
      "parameters": {"unit": "m/deg"},
      "execution_status": "executed"
    }
    ```
  - Rationale: Primary operation is `quality_replacement` (paired with `root_pose` seating), and `native3d_repair_journal.jsonl` automatically aggregates both `scene_v4` and `scene_v5` entries when verifying `scene_v5.blend`.

- **Example 4 (Reporting `not_executed` strategy feedback when a probe refutes a suggestion)**
  - Scenario: Verifier suggests translating `box` by -8cm in depth, but local probe `probe_box.json` proves any shift past 4cm causes 18 interior penetration vertices against the steel table frame below; you decline the edit without altering the scene.
  - Output:
    ```json
    {
      "issue_ids": ["I_box"],
      "proposal_ref": "SUGa1b2c3...",
      "execution_status": "not_executed",
      "failure_reason": "Pure depth shift beyond 4cm creates 18 interior penetration vertices with the fixed table frame underneath",
      "basis_refs": ["/absolute/run/probe_box.json#/box_recess_candidates"]
    }
    ```
  - Rationale: Honestly logging `not_executed` with machine-readable evidence preserves attempt budget while feeding verifiable negative-applicability data to the experience bank. Note: `basis_refs` only accepts `.json`/`.txt`/`.log` (not `.png`) and expanded content must stay under 8000 chars—point precisely to a small sub-node via `#/json_pointer`.

- **Example 5 (Bad example: vague journal entries are rejected by the classifier)**
  - Scenario: After moving and re-texturing a chair, you write only a generic one-liner.
  - Bad output: `{"issue_ids": ["I1"], "actual_operation": "fixed chair to match reference"}`
  - Rationale: Lacks `motivation`, `mechanism`, and unit-bearing parameters—states only the goal without the repair method, causing the taxonomy learner to mark it `invalid / NO_REPAIR_STRATEGY`.
