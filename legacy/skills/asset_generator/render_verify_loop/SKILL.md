---
name: render_verify_loop
audience: asset_generator
description: After geometry changes, verify before finish
always: true
max_chars: 1200
---

# Verify freshness loop

## Required sequence after geometry changes

Any successful `execute_code`, `generate_3d`, or `select_candidate` that changes geometry makes previous renders **stale**.

Before `finish_asset`, call `verify_asset` on the active candidate and inspect the returned views/facts yourself.

## Forbidden patterns

- Calling `finish_asset` while renders are stale (system will reject).
- Trusting stale renders after geometry edits.
- Burning budget on many tiny executes; batch related fixes, then verify once.

## When evidence shows mismatch

Read verification facts/images, update the plan if needed, then refine with `execute_code` or regenerate. Re-verify after each geometry-changing action.

Planned `size_wdh` is scene occupancy (footprint x standing height), not a required mesh bbox. Thin tops should stay thin. Size mismatch is a warning for you to judge; it does not block `finish_asset`. Prefer the reference image over numeric size when they conflict.
