---
name: native3d-verifier
description: Interpret fixed API Verifier evidence for an actual saved Blender scene, including visual/numerical recommendations and repair history.
---
# Interpreting Fixed API Verifier Evidence

## [Core Objective & Principles]

Inspect a saved `.blend` scene via `verify_scene` and interpret its independent verification evidence properly (without spawning extra Verifier agents):
1. **Verification Pipeline & Ranking**: Internally, the service runs parallel local visual observers (`visual_region_1`, `visual_region_2`, and single-image physical plausibility `visual_plausibility`), physics/semantic/3D numerical checks, parallel priority/standard global adjudication, and advice generation, selecting up to 6 top issues by `max(0, severity - 10 * actual_attempts)` (collisions fold into one slot to avoid starving other issues; when geometry/pose focus is enabled, single-asset appearance and global items automatically receive a 0.9 weight after decay).
2. **Recommendation Autonomy**: Top-6 advice entries are starting points only; `needs_probe` or `preserve` describes the scope and uncertainty of that candidate suggestion, never restricting you from re-diagnosing independently, adjusting coupled objects, or choosing a cheaper path (local edit / `repair_of` whole-package replacement / `procedural_rebuild`).
3. **Evidence Hierarchy**: Read the compact receipt first (`execution_status`, `coverage_status`, `learning` counts, and mechanism summaries); open `full_receipt_path` and `strategy_plans.json_pointer` before acting if detailed steps or parameter rules are needed. Conditional 3D measurements and camera/lighting fit scores are auxiliary signals, never substitutes for judging actual rendered images.
4. **Internal Verifier Model Preset**: Visual region/plausibility/standard-global/effect/advice roles use `gpt-6.1-sol` (`low` reasoning effort), priority global adjudication (`visual_global_priority`) uses `gpt-6.1-sol` (`medium` reasoning effort), and strategy taxonomy uses `gpt-5.6-sol` (`low` reasoning effort), preserving baseline output budgets and recommendation decay weight 10.

## [Format & Explicit Prohibitions]

- **Distinct Statuses**: `execution_status=completed`, `coverage_status`, and scene pass/fail are separate concepts. Because each verification round focuses on preselected major candidates, `coverage_status="partial"` is expected by design and does not mean verification crashed or failed; check `execution_status="completed"` and branch statuses instead of repeating `verify_scene` to chase full coverage. Disclose unresolved items and coverage limits honestly.
- **Repair Logs & Feedback**: Log real edits via `save_scene(..., repair_attempts=[...])` (shared journal aggregates across intermediate version saves automatically); if a test proves a suggestion infeasible without changing the scene, report `execution_status="not_executed"`, `failure_reason`, and `basis_refs`/`source_refs` (does not consume attempt decay).
- **Explicit Prohibitions**:
  - Never alter or fabricate severity/effect scores or present unexecuted suggestions or fit scores as verified scene improvements;
  - Never resubmit already-passed Creator reviews, reset history to game attempt budgets, or dismiss a glaring visual defect solely because a probe lacked 3D proof.

## [Examples]

- **Example 1 (`needs_probe` returned while visual error is obvious -> fix autonomously)**
  - Scenario: Top-6 #2 marks sofa orientation `kind="needs_probe"`, yet reference vs. current render clearly shows the sofa facing 180° away from the coffee table.
  - Action: Rotate the sofa root 180°, re-render to confirm, and record the visual evidence and rotation angle in `save_scene` (`actual_operation="root_pose"`).
  - Rationale: `needs_probe` signals uncertainty in the advice generator, not a prohibition against editing when visual proof is clear.

- **Example 2 (Diagnosing zero `learning` bindings to fix journal format)**
  - Scenario: You fixed 4 items last round, yet the receipt reports `learning: {"attempt_bindings": 0, "pending": [["A1", "MISSING_BASIS"]], "invalid_count": 1}`.
  - Action: Open `full_receipt_path` to inspect `repair_outcomes` and `learning`, then ensure the next `repair_attempts` include explicit `motivation`, `mechanism`, and `actual_operation`.
  - Rationale: `attempt_bindings=0` means missing decision basis prevented experience ingestion—never mistake empty learning output for "all prior repairs passed."

- **Example 3 (Unpacking a merged collision slot by real measurement)**
  - Scenario: Top-6 #1 is `report_group="collision"` combining 5 observations (1 confirmed 19mm solid penetration of stove into back wall, plus 4 zero-inside-sample surface contacts of table legs on rug), with `advice_scope="representative_only"`.
  - Action: Read each member's real `issue_id` and penetration depth in `report_members`; fix the 19mm wall penetration (logging that member's `issue_id`) while leaving legitimate zero-inside floor/rug contacts undisturbed so furniture does not float.
  - Rationale: Grouping prevents collisions from consuming all 6 slots while preserving each member's independent `issue_id` and physical measurements.

- **Example 4 (Glaring visual mismatch vs. negligible numerical residual)**
  - Scenario A (Must fix): `fit_camera` scored higher and `geometry3d` stayed silent due to uncertain registration, yet the full render shows a 0.3m gap between cabinet and wall corner with over-cropped foreground -> adjust camera or cabinet layout until full-frame framing and corners match.
  - Scenario B (Do not over-tune): Full-frame framing, wall perspective, and main objects already match closely, while `geometry3d` reports a conditional 1.5° camera angle residual -> keep the current camera instead of chasing tiny numerical residuals.
  - Rationale: Optimizer scores and conditional 3D residuals are not pass/fail gates—rendered visual alignment against the reference image is.
