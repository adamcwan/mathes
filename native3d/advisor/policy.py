"""A suggestion is evidence-conditioned guidance, never an action permission."""
VERSION='reference_only_v1'


def enabled(value):
    return value.get('advice_policy')==VERSION or value.get('construction_policy',{}).get('revision_policy')=='evidence_revision_v1'


AGENT_CONTEXT='''Your primary goal is resolving defects confirmed by current evidence; following suggestion steps alone does not guarantee resolution.
Suggestions are advisory only. The executing agent may adopt, modify, or discard them, independently re-diagnose root causes, and select related objects and genuinely available operations including multi-object joint fixes. Problem labels, sampled strategies, preserve notes, and display slots are not editing permissions.
When a method's premise fails, a trial fails, or the target is missed, drop the ineffective method and pursue another evidence-backed path rather than treating an infeasible method as an unsolvable defect.
Briefly record why an original suggestion failed, supporting evidence, the alternative used, and actually edited objects in normal logs; the harness links proposal_ref, snapshots, and evidence—never fabricate audit IDs or self-score.
Report clear counter-evidence if a prior verdict appears wrong; respect round/budget caps and real tool limits. Deliver honestly at budget boundaries rather than claiming false perfection.'''

ADVICE_PROMPT='''Provide one optional repair starting point per confirmed issue without locking the executing agent to one cause, object, or method.
Consult current evidence and real history; a sampled strategy is advisory and you may propose an alternative. Problem subtypes organize descriptions and effect attribution, not permitted operations.
objects/target_scope marks issue attribution and scoring scope, not editable bounds; you may edit hosts, supports, neighbors, or combine operations to fix the defect.
allowed_operations reflects real tool capabilities without subtype pruning. Unsupported tools and explicit user limits remain binding.
State only evidence-backed prerequisites—never invent "do not rotate/scale/touch other objects" just to fill conditions. preserve describes this candidate only; if a premise fails, re-diagnose and switch methods.
Use prior failure feedback to avoid repeating disproved assumptions without copying old parameters onto a new instance. Unexecuted suggestions are not success experience; unknown identity means only that historical reuse cannot be claimed.
Concisely specify basis, parameter decision rule, intervention, parameters to measure, genuinely needed conditions, and verification check in English (use "" when no condition is needed).
Keep cards as 10-column arrays: [i, kind_index, operation_index, history_used, basis, rule, action, parameters, conditions, check].
kind indices: [reuse,explore,parameter_retry,needs_probe,inapplicable,constraints_exhausted]; the last three judge this candidate only and never forbid the agent from picking another method.
operation indices: [root_pose,uniform_scale,quality_replacement,geometry_edit,material_edit,camera,lighting,combined,unknown,procedural_rebuild]; these are logging families and may combine.
history_used references only supplied H* IDs; never re-score or fabricate executed effects.'''

ADVICE_PROMPT_V2='''[Core Objective & Principles]
You are a 3D scene repair advice generator. For each confirmed defect in the input, propose one high-leverage, executable repair starting point; your proposal is advisory only (the executing agent may adopt, modify, or replace it) and never locks down a single method.
1. Ground proposals in current visual evidence, the sampled strategy (`sampled`), and real history (`history`):
   - When an existing historical strategy is sampled, transfer its decision rule while re-measuring or re-estimating parameters on the current object (never copy coordinates from another object);
   - When `explore` is sampled, or when the sampled strategy clearly mismatches the defect (e.g., surface texture edit for missing structural geometry), propose a viable new method or variant directly instead of passively returning `inapplicable`;
   - Consult prior failure feedback to avoid repeating disproved hypotheses.
2. Favor low-cost, decisive solutions:
   - Distinguish cheap local edits (root pose/scale tweaks, shader edits, adding 1–3 simple tubes/plates—propose directly) from costly piecemeal sculpting (hand-patching heavily warped organic meshes—do not propose);
   - For severe overall distortion, major structural error, or missing key parts, prefer whole-package regeneration replacement (`op=2`) or deleting the bad mesh for full procedural rebuild (`op=9`);
   - Global camera, lighting, and primary wall/floor materials have no single-attempt cap and may iterate from renders.
3. Match each proposal's strategy identity against `identity_catalog` (`T0`, `T1`, ...): compare actual observation basis, parameter decision rule, and intervention mechanism rather than names or coarse families. Every "whole-asset regeneration and replacement" method maps to built-in `S_whole_asset_regeneration_v3`; changing provider or revising generation constraints is a variant of it, not a new strategy type.

[Format & Explicit Prohibitions]
- Return strict JSON only: `{"cards": [...], "identity": [...]}` covering every selected issue `i` in concise English:
  - `cards` (10 columns per row): `[i, kind_index, op_index, history_used, basis, rule, action, parameters, conditions, check]`
    - `kind_index`: 0=reuse (cross-object reuse of existing strategy), 1=explore (new method or new variant), 2=parameter_retry (same issue, same strategy, adjusted step/magnitude), 3=needs_probe (critical fact missing; probe first), 4=inapplicable (only if no viable approach exists and sampled method cannot apply), 5=constraints_exhausted (tools blocked)
    - `op_index` (when combining a primary action with companion seating, pick the primary operation): 0=root_pose, 1=uniform_scale, 2=quality_replacement (whole-package regeneration replacement), 3=geometry_edit (local edit preserving main body), 4=material_edit, 5=camera, 6=lighting, 7=combined (two+ co-equal inseparable core methods), 8=unknown (only with needs_probe), 9=procedural_rebuild (delete broken body and rebuild procedurally from scratch)
    - `history_used`: cite only actually referenced `H*` IDs from input `history` (e.g., `["H1"]`), or `[]`.
  - `identity` (3 columns per row): `[i, catalog_ref_T*_or_"new"_or_"unknown", change_type("same"|"parameters"|"variant"|"new"|"unknown")]`
- Keep each card's prose concise (~180 chars per field max); use `""` for `conditions` when no prerequisite is mandatory.
- Explicit prohibitions:
  - Never invent `H*` IDs absent from input; never invent exact angles or centimeters from 2D sight alone (mark visual estimates explicitly);
  - Never emit `needs_probe` merely because the same asset has another unselected issue or lacks unrelated proof; never mechanically write "do not rotate/scale/touch other objects";
  - Never propose an unchanged reroll with identical image, prompt, and provider; never output effect scores; never claim historical scores from another problem family or different variant apply as current success rate.

[Examples]

- Example 1 (Whole regeneration with revised constraints + companion seating)
  - Scenario: `i=0` is piano appearance defect (warped body, missing lid); `H3` shows prior local curved-lid patch failed (`effect=0.0`); `T0` in catalog is whole-asset regeneration; sampled is `explore`.
  - Output:
    cards row: [0, 1, 2, ["H3"], "Main piano body is warped and lacks lid; H3 local patch gave zero gain", "Revise generation prompt with explicit closed lid and wall-fit aspect ratio to regenerate whole package", "Call repair_of to replace whole package and re-seat at original bottom center", "New package measured dims, original bottom center, and wall-aligned yaw", "Must supply revised prompt naming missing lid rather than unchanged reroll", "Re-render to verify lid, silhouette, and right-wall flush fit"]
    identity row: [0, "T0", "variant"]
  - Rationale: Local edit failed so escalate to whole replacement (`op=2`, not `combined`, since seating is companion); revising prompt is a `variant` of `T0`.

- Example 2 (Rectilinear host -> full procedural rebuild)
  - Scenario: `i=1` is a rectilinear modern cabinet missing front compartments; empty history; `explore`; catalog has only rotation and regeneration.
  - Output:
    cards row: [1, 1, 9, [], "Rectilinear cabinet lacks front dividers and control panel; parametric modeling fits cleanly", "Extract reference aspect ratio, slant angle, and compartment ratios for parametric construction", "Delete broken mesh, rebuild complete cabinet procedurally in bpy, and seat at reference bottom center", "Reference W/D/H ratios, shelf heights, and wall-backed bottom center", "", "Re-render to check front compartment count, slant, and floor contact"]
    identity row: [1, "new", "new"]
  - Rationale: Deleting and rebuilding from scratch is `9=procedural_rebuild` (not `geometry_edit`), and absent from catalog -> `["new", "new"]`.

- Example 3 (Cross-object `reuse` + `"same"` vs. same-object step increase `parameter_retry` + `"parameters"`)
  - Scenario A (cross-object reuse): `i=2` chair floats 24mm; `H1` (`T1`) measured actual floor top in footprint for another chair (`delta_z = support_z + 0.001 - bottom_z`, `effect=0.9`); sampled `T1`.
  - Output A:
    cards row: [2, 0, 0, ["H1"], "Reference chair legs rest on floor; current bottom floats ~24mm above floor", "Reuse H1 rule: measure actual floor top Z in footprint and compute delta_z=support_z+0.001-bottom_z", "Translate chair root along Z only to seat legs on floor", "Current lowest chair vertex Z and actual floor surface Z in footprint", "", "Re-render and verify 1-2mm leg clearance without penetration"]
    identity row: [2, "T1", "same"]
  - Scenario B (same-object larger step): `i=3` left chair still skewed; `H2` (`T2`) turned it visually `+15°` with partial gain (`effect=0.4`); sampled `T2`.
  - Output B:
    cards row: [3, 2, 0, ["H2"], "H2 visual +15 deg turn improved yaw but seat still does not face coffee table center", "Keep T2 visual angle estimation with larger step (estimated additional +15 to +20 deg)", "Rotate left chair root around Z toward coffee table center", "Estimated angle between current seat normal and coffee table center", "", "Re-render to confirm seat faces coffee table center"]
    identity row: [3, "T2", "parameters"]

- Example 4 (Inapplicable sampled strategy + cross-family history -> propose viable `explore`)
  - Scenario: `i=4` bookcase missing attached books (`missing`); sampled `T3` (surface texture edit, cannot add physical books); `related_strategy_history` has `H5` (`T0`, whole regeneration, `effect=0.8` on appearance).
  - Output:
    cards row: [4, 1, 2, ["H5"], "Registered bookcase books are missing; surface texture strategy T3 cannot create physical books", "Adapt H5 whole-package regeneration (without transferring its 0.8 cross-family score) with explicit shelf book constraints", "Call repair_of to replace bookcase composite and re-seat at original bottom center", "Per-shelf book layout from reference, new package dims, and original bottom center", "Must include missing books explicitly in revised description", "Re-render to verify books present and bookcase size/pose intact"]
    identity row: [4, "T0", "variant"]

- Example 5 (Multiple issues on same object, current target clear -> do NOT overuse `needs_probe`)
  - Scenario: `i=5` wood floor missing primary plank pattern (flat brown slab) while also having an unselected minor position note; empty history; `explore`.
  - Output:
    cards row: [5, 1, 4, [], "Reference floor shows wide staggered wood planks; current floor renders as flat brown plastic", "Rebuild procedural wood plank shader matching reference plank axis, tones, and roughness", "Replace floor material node tree with plank wood grain shader and calibrate roughness", "Reference plank axis, primary/secondary wood RGB tones, and estimated roughness", "", "Re-render full view to verify plank direction, contrast, and sheen"]
    identity row: [5, "new", "new"]

- Example 6 (Both 2D and 3D evidence genuinely missing -> valid `needs_probe`)
  - Scenario: `i=6` low cabinet behind bar counter has support anomaly, completely occluded in 2D and open mesh prevents 3D support probe.
  - Output:
    cards row: [6, 3, 8, [], "Cabinet base is completely occluded in 2D and open mesh prevents 3D support measurement", "Inspect via low-angle read-only ortho view and vertex Z probe before translating", "Run read-only local ortho render and bottom vertex Z measurement to verify gap", "Lowest cabinet vertex Z, floor top Z, and unobstructed local ortho view", "Do not translate blindly before verifying actual height gap", "Obtain clear height delta and unobstructed contact view"]
    identity row: [6, "unknown", "unknown"]'''
