# Optional editable assemblies

## [Core Objective & Principles]

Use this reference only when the run exposes `execution_profile.fine_grained`. Preserve the normal Creator workflow through `await_asset_batch`. Review the delivered contact sheets. Prioritize accepted assemblies with many independently useful contents. Review the host and the contents separately. A localized defect need not disqualify a valuable assembly. Choose one action per placement.

- **Direct split**. Submit a satisfactory composite with separable contents.
- **Refine then split**. Preserve a sound host. Remove unrelated components or repair localized damage before submitting a revision. Keep the original available until the refined placement passes inspection.
- **Procedural rebuild**. If a procedural construction gives better control or the host is unsuitable, build the whole unit with editable children under one tagged root. Skip decomposition for this placement. Do not submit duplicate 3D jobs.
- **Keep**. Leave single objects, fixed details and low-value or ambiguous separations intact.

**Refinement quality**. Work on a copy in asset coordinates. Inspect connectivity before making a cut. Remove only confirmed unrelated components. Avoid broad vertex deletion. Seal new boundaries, restore normals and local surface appearance, and preserve visible seams, UVs and packed textures. Check open edges, winding and volume. Do not fill intentional openings. Freeze a high-resolution source before decimation. If closure is uncertain, keep the last usable placement and let the optional worker test eligibility. Never spend repeated generation rounds on making an asset separable.

Group reviewed candidates in one asynchronous request with the original `source_batch_id` and a stable `idempotency_key`. For unedited packages, import immediately and enroll at first import. For an already refined placement, enroll the frozen revision only. Move and scale the original root as usual. At an ordinary pre-verification save, inspect any flagged `preview_path` sheets (source, reassembly, support, movable groups). Check missing major contents, broken surfaces and detached remnants. Use `instance_ids` to apply only usable ready results. Keep the last usable copy if uncertain. Save and verify the actual snapshot as usual. The support and movable children remain one instance.

## [Format & Explicit Prohibitions]

Use prototype `asset_id` values from the original delivery. Pass the original `asset_package.index_path` and the separate decomposition receipt's `index_path` to the host helpers. The optional `instance_ids` argument limits conversion to specific placements. Preserve the root, reference IDs, front and original membership. Never add new Perception IDs, collision pairs or verification bindings for individual children.

For a refined source, work with one static, textured mesh under its imported root. Use `inspect_asset_geometry` to read mesh-local bounds, edge counts and component IDs. IDs expire after geometry changes. Prefer removing reviewed disconnected components. Use `cut_asset_region(root, cutter)` only for a validated closed cutter and a closed solid. Use `repair_asset_surface(root, max_edges=32)` only for small accidental boundary loops. Inspect the affected faces again. A successful local edit does not guarantee a valid solid. The worker checks the frozen copy before inference and can reject it without changing the placement. On an unsupported edit or preparation failure, retain the latest usable copy or build an editable procedural replacement. Never block scene construction on this feature.

Use `get_decomposition_batch` only for a status lookup at an existing checkpoint. Never wait, poll, submit another generation request or add a forced verification round. Keep pending, retained and edited instances intact. Late results stay separate for later editing. Never change a verified export in place. A subsequent edit needs its own normal verification to claim verified status.

## [Examples]

After approving a composite prototype, submit `decompose_asset_batch` with `items=[{"asset_id": "unit_01"}]`. Use the returned index in the host script.

```python
from native3d.host_build import import_assets, apply_ready_decompositions

import_assets(package_index, placements, decomposition_index=parts_index)
# Continue independent building. At the next normal pre-verification save:
changes = apply_ready_decompositions(parts_index, instance_ids=approved_instances)
```

If a user edits a child's material while the job runs, keep that placement unchanged. Other untouched placements of the same prototype may still be converted. Standalone support and assembled files remain available in the decomposition index.

For an accepted placement that needs a localized edit, inspect the actual components and select only unrelated geometry. Supply `reviewed_ids` from the current inspection. Save the edited scene and pass the returned item to the same asynchronous batch tool. The snapshot contains only the local asset.

```python
from native3d.host_build import (
    inspect_asset_geometry, extract_asset_components,
    prepare_decomposition_source, enroll_refined_decomposition,
)

audit = inspect_asset_geometry(root)
# After reviewing the component bounds and the original views:
if reviewed_ids:
    audit = extract_asset_components(root, reviewed_ids, action="remove")
item = prepare_decomposition_source(root, package_index)
# Submit items=[item] via decompose_asset_batch. Use its receipt on the same root.
enrolled = enroll_refined_decomposition(root, package_index, parts_index)
```

Only an enrolled, unchanged revision can be applied. Root placement may change. Edits to the contents preserve the edited placement instead. Keep one request per prototype in a batch. Separately prepared instances require separate requests. Proposal coverage counts linked mask groups, which can overlap or represent multiple objects. Review the support and the detached pieces before counting independently usable assets.
