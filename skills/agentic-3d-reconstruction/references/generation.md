# Asset Routing, Composite Generation Scale & Quality Correction

## [Core Objective & Principles]

Once `inventory_ready.json` arrives, inspect the reference image and node crops, decide the build path for every entity, and submit `create_asset_batch` in one shot (without waiting for Stage 3 pose completion):
1. **Strict Binary Routing (Whole-Package 3D Generation vs. Whole Procedural—Never Split & Reassemble)**:
   - Architectural shells (walls/floors/ceilings/window-door openings/roads/street building volumes) always use procedural `bpy`; identical repeated items (such as matching dining chairs or stools) generate 1 prototype and are reused in Blender; independently movable or differently oriented major items (such as a dining table and surrounding chairs) stay split.
   - For any continuous host with attached props (including **multi-tier open bookcases**, credenzas, display shelves, coffee tables, workbenches), enforce a clean **binary choice**: **either bundle the host and all its attached props into 1 complete 3D generation package, or build the entire unit procedurally in `bpy`**—never split a three-tier bookcase into three separate shelf layers or dozens of individual books to generate and manually assemble.
2. **When to Choose 3D Generation (Three Core Criteria & Budget Truncation Order)**:
   - **Complex Standalone Forms**: Organic curves, sculpted silhouettes, or soft upholstery difficult to script in Blender (sofas, chairs, people, vehicles, globes, skulls, pianos, plants, vintage lamps, etc.);
   - **Dense Attached Props**: Hosts carrying many small props where per-item `bpy` scripting is prohibitively costly;
   - **Complex Spatial Contacts (Key Advantage)**: Hosts and props with intricate leaning, stacking, or interleaved contacts (e.g., rows of leaning and stacked books and jars on a multi-tier bookcase, cluttered workbench tools), which a single composite 3D generation captures naturally at once.
   - **Four-Tier Truncation Order When `initialize` Returns `execution_profile.creator_run_max_jobs` (Hard Run Budget Enabled)**: Total 3D generation calls across the run (including later `repair_of`) must not exceed that cap (reserve 1–2 slots for necessary corrections—e.g., submit **4–5** initial jobs when cap is `6`); when candidates exceed available slots, allocate strictly in this order and route dropped items to procedural `bpy` (when absent, route normally using the three criteria above):
     - **P0 — Top Priority**: Complex organic/sculpted/irregular hero assets hardest to approximate procedurally (sofas, armchairs, statues, people, vehicles, plants, pianos, skulls, ornate lamps; identical repeats take only 1 prototype slot);
     - **P1 — High-Leverage Composites**: High-density whole packages where 1 slot replaces 10–30 small props plus complex stacked contacts (loaded bookcases, loaded workbenches, loaded credenzas);
     - **P2 — Downgrade to Procedural `bpy` Under Tight Budgets**: Rectilinear or frame-based routine furniture (square wooden stools, plain rectangular tables, regular drawer cabinets, simple round side tables, simple geometric lamps);
     - **P3 — Never Consume a Slot**: Architectural shells, rectilinear counters needing > 1.2x stretch to fit wall spans, and simple planes or revolution solids (chalkboards, framed art, rugs, plain boxes, simple bowls/cups/jars).
3. **Two Composite Pitfalls & Stop-Loss Bounds**:
   - **Stretch-Induced Distortion Limit**: Non-uniformly stretching a generated composite distorts every attached prop inside it. **Allow mild single-axis adjustment within roughly 1.1–1.2x**; if fitting a wall span requires **excessive stretching (clearly beyond 1.2x)**, drop the generated composite and rebuild the entire unit procedurally in `bpy` (if known upfront that a rectilinear host must stretch significantly to span between walls, start procedurally).
   - **Defect Stop-Loss & Targeted Sub-Part Surgery**:
     - Never spend 2–3 rounds tweaking only textures/UVs on a shattered, hollow, or warped fused sub-mesh; never paint across a large merged mesh with a coarse 3D spherical radius (risks bleeding onto nearby shelves/books);
     - **Single Localized Bad Sub-Part**: If ~95% of a large composite is solid and only 1 localized protruding sub-part has an obvious structural defect (e.g., a crushed cable spool), **precisely hide/cut out that bad sub-mesh and place a clean procedural or single-generated replacement at the same world coordinates**;
     - **Widespread / Whole-Host Defects**: If the host itself is heavily warped, shelves sag, or large regions merge into blobs, optionally issue 1 defect-focused whole-package `repair_of`, or **discard the generated asset and switch the whole unit to `procedural_rebuild`**.
4. **Exact Descriptions & Counts**: Specify a single primary subject and key included contents clearly in `description` and `required_parts`; put only logical attached prop IDs in `members` (not structural parts like legs or shelves).

## [Format & Explicit Prohibitions]

- **Composite `create_asset_batch` Item Format**: Include `asset_id`, `description` (< 900 chars), `idempotency_key`, `reference_image_uri` (prefer a clear crop covering the full host and attached props), and optional `required_parts` and `members`.
- **Quality Correction Item Format**: Pass `repair_of` (prior job ID or asset ID), a brand-new `idempotency_key`, and a defect-focused `description` to the same endpoint.
- **Explicit Prohibitions**:
  - Never split a continuous host (like a multi-tier bookcase) into separate shelf layers or dozens of tiny items for 3D generation and manual reassembly;
  - Never merge independently movable/rotatable major items (table + differently oriented chairs) into one package;
  - Never stretch a generated composite non-uniformly past 1.2x; never run multi-round texture/UV-only fixes on shattered/hollow geometry or paint across parts with a coarse spherical radius;
  - Never script duplicate `bpy` copies of attached props already included in an imported composite; never submit an unchanged duplicate request as `repair_of`.

## [Examples]

- **Example 1 (Open bookcase with complex stacked contacts -> 1 complete composite 3D generation package)**
  - Scenario: A three-tier wooden bookcase along a wall is packed with leaning and stacked hardcover books, ceramic jugs, and small bottles with intricate contacts.
  - Output (single batch entry JSON):
    ```json
    {
      "asset_id": "wall_bookcase_set",
      "description": "One complete three-tier wooden shelving unit filled with leaning and stacked hardcover books, ceramic jugs, and small bottles arranged across all shelves as in the crop; exclude room walls",
      "idempotency_key": "bookcase-set-v1",
      "reference_image_uri": "/absolute/run/perception/reference/inventory_crops/001.jpg",
      "required_parts": ["three-tier wooden shelving unit", "stacked and leaning books", "ceramic jugs"],
      "members": ["shelf_books", "shelf_jug_1", "shelf_jug_2"]
    }
    ```
  - Rationale: High prop count and complex stacked contacts justify 1 complete package; never split into three tiers; scale uniformly or within 1.1–1.2x on import.

- **Example 2 (Excessive stretch or structural defect -> localized cut-and-replace or full procedural fallback)**
  - Scenario A: A custom wall-to-wall bench must stretch 1.5x along X to span between walls and has simple rectilinear geometry.
  - Scenario B: Imported `wall_bookcase_set` from Example 1 has severely warped shelves and solid fused blobs filling the middle bays.
  - Scenario C: A tool rack with many intact parts has one collapsed spool on the front rail.
  - Action: Scenario A -> build procedurally in `bpy` from the start; Scenario B -> cancel and switch to `procedural_rebuild`; Scenario C -> **isolate only the damaged spool, replace it with a hub and two flanges or one generated substitute, and keep its rail attachment**. Preserve the intact rack. Skip repeated UV edits.
  - Rationale: Matches the stop-loss intervention to the scope of damage while preserving the efficiency of intact composites.

- **Example 3 (Keep independently movable major items split + reuse prototypes)**
  - Scenario: Reference shows one long dining table surrounded by 4 identical dining chairs facing different angles.
  - [Bad] Merging the table and all 4 chairs into one `dining_set` package (prevents rotating individual chairs).
  - [Good] Submit 1 `dining_table` package + 1 `dining_chair` prototype (2 jobs total) and instantiate `dining_chair` 4 times in Blender.
  - Rationale: Saves generation slots while preserving independent pose and yaw control for each chair.

- **Example 4 (Defect-focused `repair_of` and respecting `split`/`local` handbacks)**
  - Scenario: Standalone `piano_set` (`job_abc123`) came out flat without a lid; or correction diagnosis returns `mode="local"` / `mode="split"`.
  - Action: Issue 1 `repair_of` with a fresh `idempotency_key` naming the exact defect; if diagnosis returns `local` or `split`, edit locally, split, or rebuild procedurally instead of blindly redrawing.
  - Rationale: Prevents endless rerolls and puts compute where it yields real improvement.

- **Example 5 (Four-tier truncation when `creator_run_max_jobs=6` is active)**
  - Scenario: `initialize` returns `execution_profile.creator_run_max_jobs=6`. A shop has a sculpted mannequin, three stocked displays (shoes, scarves, bags), a plain bench, a side table, a simple lamp, a flat directory panel and a mat.
  - Action: Submit the mannequin (P0) and three distinct displays (P1). Build the bench, table and lamp (P2) and the panel and mat (P3) in `bpy`. Leave two slots for later `repair_of` or localized replacement.
  - Rationale: Covers the hardest organic hero and dozens of stacked props with 4 slots, avoids `E_ASSET_JOB_BUDGET_EXCEEDED`, and keeps correction headroom.
