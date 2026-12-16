# Creator Asset Batch Interface, Scaling Budget & Failure Recovery

## [Core Objective & Principles]

Asset generation is decoupled from scene placement: submit `create_asset_batch` once so image generation, mesh generation, and fast quality screening run concurrently in the background, publishing qualified packages automatically; after finishing independent shell construction, call `await_asset_batch` to collect `asset_package.index_path`, measured local bounds, orientation previews, and pass/fail summaries:
1. **Asset Package Geometry & Stretch Convention**: Every published package includes a root object, collection, packed textures, measured local bounds, orientation evidence, and baked correction records. Coordinates are right-handed, metric, verified `+Z` up, with origin at overall bottom center; only evidence-calibrated packages declare `front_axis="+Y"`, otherwise orientation is unknown and must be verified from preview images (never re-apply baked rotations). **For composites with attached props, prefer uniform scaling and allow mild single-axis tweaks within roughly 1.1–1.2x; if excessive stretching is required to fit the space, discard the asset and build it procedurally instead.**
2. **Job Budget & Polycount Budget**: If `initialize` returns `execution_profile.creator_run_max_jobs`, total 3D generation jobs across the run (including `repair_of`) are hard-capped and tracked via `job_budget` (`max_jobs` / `used_jobs` / `remaining_jobs`) in batch receipts; reserve 1–2 slots for corrections, since exceeding the cap returns `E_ASSET_JOB_BUDGET_EXCEEDED` without consuming slots (trim to top priorities and resubmit), and once `remaining_jobs == 0`, build everything remaining procedurally in `bpy`. When no hard cap is returned, focus the initial `create_asset_batch` on **6–10** high-value prototypes or composite packages reserved for complex forms, dense prop collections, or intricate stacked contacts. Decimate very heavy meshes (> 80k faces or > 15MB single file) or share Mesh datablocks so `.blend` stays responsive during fitting and verification.
3. **Separate Technical States From Quality Rejections**:
   - Cloud quota queueing (`queued`), wait timeouts (`timeout`), or temporary review-gateway unavailability (`FAILED_RETRYABLE`) are **technical states** handled via existing queues or `next_allowed_actions` / `review_recovery` in the receipt—not mesh quality failures;
   - Only when an asset reaches terminal failure with no recovery (`FAILED_FINAL`) or shows obvious structural defects upon import should you switch that object cleanly to procedural reconstruction (`procedural_rebuild`) with proper `tag_instance`—never silently omit an object.

## [Format & Explicit Prohibitions]

- **Per-Item Field Constraints**:
  - `description` must be **strictly under 900 characters** (max 899 chars including spaces and punctuation; exceeding this aborts the text fallback immediately with no auto-truncation);
  - `size_wdh` (`[width, depth, height]` in meters) is an advisory hint, not ground truth; omitting `reference_image_uri` defaults to the full run reference image, though clear per-asset crops are strongly recommended;
  - Submit all initial targets together in one batch—do not split or re-submit batches to chase concurrency (concurrency slots are scheduled server-side).
- **Waiting Discipline**: `await_asset_batch` defaults to 600s; if an outer orchestrator yields control early, wait 50–60s per turn on the **same `batch_id`**.
- **Explicit Prohibitions**:
  - Never poll at 1-second intervals or resubmit duplicate jobs on `timeout`/`queued`/`unknown`;
  - Never try to "bypass" review timeouts via regeneration or `text2mesh` (only run a single review recovery on a retained mesh when explicitly authorized in the receipt);
  - Never redo an entire batch over minor detail differences in accepted packages, or regenerate a mesh simply because camera or placement changed;
  - Never probe ports or launch background review services from the main process; if you create a temporary procedural placeholder while a remote job is still unknown, keep the original task record and never import duplicate copies of the same instance later.

## [Examples]

- **Example 1 (Standard single `create_asset_batch` item)**
  - Scenario: Generate a freestanding wooden cabinet with stacked books and a ceramic bowl from a clear crop.
  - Output:
    ```json
    {
      "asset_id": "cabinet_set",
      "description": "One freestanding wooden cabinet with its stacked books and ceramic bowl arranged as in the crop; exclude room walls",
      "idempotency_key": "cabinet-set-v1",
      "reference_image_uri": "/absolute/run/crops/cabinet_crop.png",
      "members": ["books", "bowl"]
    }
    ```
  - Rationale: Concise description (well under 899 chars), explicitly specifies one complete unit excluding walls, attaches crop URI and logical member IDs.

- **Example 2 (1 item still queued after 600s `await_asset_batch`)**
  - Scenario: 7 of 8 assets are published while the 8th is still queued in the cloud when `await_asset_batch(batch_id="B1", timeout_seconds=600)` returns timed out.
  - Action: Call `await_asset_batch` again on the **same `batch_id="B1"`** (e.g., 300s) to collect the final asset; do not resubmit a new `create_asset_batch` for the 8th item.
  - Rationale: Timeout ends only the wait window while the remote job continues; resubmitting wastes quota and produces duplicate packages.

- **Example 3 (Single terminal failure or unacceptable defect / excessive stretch on import)**
  - Scenario: 7 assets publish cleanly, while 1 bookcase ends in `FAILED_FINAL`, or imports with severely warped shelves / requires 1.5x stretch to fit a wall span.
  - Action: Import the 7 valid packages normally; drop the failed/defective bookcase and rebuild it cleanly via `procedural_rebuild` using `perception.json` heights and bounds with proper `tag_instance`.
  - Rationale: Single-item stop-loss keeps overall progress unblocked while preserving accurate geometry and proportions.
