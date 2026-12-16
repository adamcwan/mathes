# Native Blender Construction & Binding

## [Core Objective & Principles]

When building and iterating the working `.blend` scene in native Blender, reuse existing builders, geometry primitives, and helpers so effort goes into matching the reference's 3D spatial layout, proportions, and appearance:
1. **Single Managed Process & Unified Frame**: Run all `bpy` scripts inside Blender via `scripts/run_blender_build.py` (never invoke `bpy` from ordinary Python) and log stage timings with `build_stage`. Build the initial shell directly from `inventory_ready.json`'s calibrated **Camera-0 Z-up** `camera` and `bg_primitives` (`+X` right, `+Y` forward away from camera, `+Z` up) so importing `perception.json`'s `layout` skeleton needs zero frame conversion; for later pose, material, or lighting edits, open the saved `.blend` directly instead of rebuilding the floor or re-importing every package.
2. **Bind as You Build (Clean Instance Identity)**:
   - Every major node's `instance_id` must strictly match a top-level key in Perception's `assets`; one generated prototype `asset_id` may be imported multiple times for repeated instances.
   - `import_assets` writes asset tags automatically; bind custom procedural objects with `make_group` or `tag_instance` (root object first; pass `structural_role` for walls/floors/ceilings); every independent physical object must remain at scene top level (`parent=None`), never parented under another independent object.
3. **Asset Import, Stretch Protection & Safe Replacement**:
   - Before importing or replacing a package, inspect its `up_axis`, `front_axis`, `baked_corrections`, measured dimensions, and preview images; never stack guessed 90°/180° rotations onto already-baked front corrections; on replacement, set `yaw_deg` in the new package's frame (right-handed +Z rotation where verified `+Y` front points along `[-sin(yaw), cos(yaw), 0]`) instead of copying an old package's compensation Euler angles.
   - **Composite Stretch Limit**: Prefer uniform scaling after placement, allowing mild non-uniform tweaks within roughly **1.1–1.2x**; if fitting requires excessive stretching (clearly past 1.2x) or major generation defects appear, cancel that asset and switch to procedural reconstruction.
4. **Fast `bpy.ops`-Free Modeling**: Use `host_primitives` and `host_helpers` pure mesh constructors and shader nodes; avoid `bpy.ops` loops creating tiny parts and thrashing the dependency graph.
5. **Match Prominent Exterior Facades at the Reference View**
   - **Establish the visible mass.** Start with the Camera-0 Z-up camera and `bg_primitives` from `inventory_ready.json`. For each prominent plane, compare its visible outer edges, turns, roof slope, setbacks and ground line with the reference. Continue cropped surfaces beyond the frame where supported. A frame edge alone gives no evidence of a roof ridge or building end.
   - **Reserve exceptions before repeating bays.** Locate the entrance, changes in floor height, large openings and interruptions in the repetition. Trace their visible heads, sills and jambs in the facade plane. Derive spacing from several matching bays on that plane and repeat only across the observed run. Give the ground floor its own layout when its openings differ from those above.
   - **Build the depth that reads in the image.** Where visible, leave actual openings in the wall, add reveals and recessed glazing, and match the depth of canopies, trim and mounted details. Preserve the reference's pattern of light, dark and reflective areas. Reuse geometry for repeated units and spend detail on features that affect the silhouette, occlusion or shadows at delivery scale.
   - **Check the existing preview.** Compare the projected outer edges first, then the opening centers, widths and floor lines relative to those edges. If the outline agrees but a bay is displaced, edit that bay locally. Revisit the camera only when independent landmarks at different depths show a consistent framing error. Keep correctly aligned foreground objects stable. Use the existing build and preview schedule.

## [Format & Explicit Prohibitions]

- **Fixed Executable Paths & Tools**:
  - Blender: `{{MATHES_BLENDER}}`
  - Python: `{{MATHES_PYTHON}}`
  - Release root: `{{MATHES_ROOT}}`
  - Managed build launcher: `scripts/run_blender_build.py` (automatically records `build_scene.blender.log` and `build_scene.blender.process.json`)
  - Service CLI: `scripts/native3d_call.py` (supports `--serve` / `--call` / `--stop` and persists receipts)
- **Built-In Python Helper Quick Reference**:
  - `native3d.host_build`: `import_assets`, `tag_instance`, `save_scene`
  - `native3d.host_primitives`: `mesh_object`, `box`, `quad_batch`, `world_bounds`, `place_root`, `build_stage`
  - `native3d.host_helpers` (check parameter signatures from the module quick reference):
    - Asset replacement, ownership & lightweight binding audit: `instance_root`, `replace_instance_package`, `retag_hierarchy`, `detach_independent_instance`, `audit_bindings`, `sync_and_clean_bindings`
    - Approximate bounds and support placement: `mesh_world_bounds`, `snap_bottom_to_z`, `snap_onto_host`, `probe_pair_clearance`
    - `transform_about(root, *, pivot="bounds_center", rotation_deg=None, scale=None, translation=None, space="WORLD")` applies a relative edit about the chosen pivot. Use a uniform scale factor, an XYZ rotation delta in degrees and a translation in metres. Apply scale and rotation before translation. In world space, choose `"bounds_center"`, `"bottom_center"`, `"origin"` or a measured XYZ pivot. Operate on the intended instance only.
    - `plane_frame(point, normal, up=None)` builds a frame from a world-space point on the exposed surface, a normal pointing toward free space and an optional up direction. For a transformed mesh, use the inverse transpose of the linear transform for its normal.
    - `project_uv_to_plane(camera, uv, plane)` maps a normalized reference-image point to a world-space `Vector`. Use the matching Blender camera and image aspect. The top-left pixel boundary is `(0, 0)`, with U increasing right and V increasing down. A parallel ray or a hit behind the camera returns `None`. After changing the camera, call `bpy.context.view_layer.update()` once before projecting. The plane is infinite. Reject grazing or off-face estimates and check against visible landmarks.
    - `snap_to_plane(root, plane, *, side="back", align_rotation=False, clearance=0.001)` moves the instance along the plane normal to the requested clearance in metres. Preserve the current orientation by default. Enable alignment only when the asset's mounting face and front direction have been verified. Check that the footprint fits the finite support and clears neighboring geometry.
    - [Volume and support checks](#volume-and-support-checks) use `build_building_mass(name, footprint, *, base_z, eave_z, roof="flat", rise=0.0, material=None, roof_material=None, collection=None)` and `render_structure_overview(output_path, *, objects=None, view_dir=(.48, -1, .85), resolution=512)`. The direction points from the subject to the temporary camera.
    - `bpy.ops`-free geometry & materials: `make_group`, `cylinder_mesh`, `tube_between`, `ring_mesh`, `make_pbr_material`, `make_wood_material`, `setup_cycles_scene`, `add_aimed_area_light`, `render_isolated_ortho`
- **Asset Binding Hygiene & Cleanup Rule (Zero `unmapped_*` Before `verify_scene`)**:
  - **Single-Root Rule (Never Duplicate `native3d_is_root`)**: Each `instance_id` must have **exactly one** object with `native3d_is_root=True`. Because `tag_instance(objs, iid)` marks `objs[0]` as a root, **never call `tag_instance([new_child], iid)` on a single newly-added or replaced child mesh under an already-tagged parent root** (that creates two roots under the same `instance_id`, triggering `missing_or_conflicting_root_tag` and demoting the entire instance to `unmapped_*`). Always call `retag_hierarchy(existing_root, iid, skip_other_instances=True)` from the existing parent root, or leave the child untagged under the parent and run `sync_and_clean_bindings(inherit_parent_tags=True)`.
  - **Why strict binding matters**: Any mesh left without `native3d_instance_id` (such as untagged beadboard slats, window/door trims, baseboards, door panels, or stale leftovers from rebuilds) is split by the Verifier into dozens of anonymous `unmapped_*` objects, flooding physics checks with false collision noise that crowds out genuine furniture penetrations.
  - **Tool usage (in-memory `<5ms`)**:
    - `audit_bindings()`: returns `unmapped_with_tagged_parent` (child meshes under a tagged parent missing `native3d_instance_id`), `unmapped_orphan_meshes` (top-level untagged meshes), `empty_instance_roots` (stale tagged Empty roots left after deleting geometry), `nested_instance_conflicts` (independent instances mistakenly parented under another instance), and `summary`;
    - `sync_and_clean_bindings(inherit_parent_tags=True, remove_empty_roots=True, remove_orphan_names=())`: inherits parent `instance_id` onto untagged children in one call, purges empty roots, and deletes explicitly listed obsolete orphan meshes via `remove_orphan_names=[...]`.
  - **Mandatory check points**: After `build_shell.py`, `assemble.py`, and every delete/rebuild/cut operation, run `sync_and_clean_bindings()` + `audit_bindings()` before `save_scene(...)` and confirm `summary["ok"] == True`; if `save_scene` prints a `[BINDING_AUDIT]` warning, assign or remove the flagged items before calling `verify_scene`.
- **Toolchain Pitfall Tips**:
  - Import index path: Always pass `asset_package.index_path` from the `await_asset_batch` receipt to `import_assets(asset_index, ...)`, never `library/index.json` (incompatible schema);
  - Preinstalled Python libraries: `numpy`, `scipy`, and `PIL` are installed, while **`cv2` is not installed**—use `PIL + numpy/scipy` for image processing and never install packages or `import cv2`;
  - Initial save journal: Do not pass `repair_attempts` with empty `issue_ids` on initial shell/assembly `save_scene` calls before the first `verify_scene`.
- **Deleting an Independent Bound Object**: If an independent instance is later removed, include `{"instance_id": ID, "remove": true}` in the next explicit `asset_bindings` update.
- **Explicit Prohibitions**:
  - Never invoke bare `python`/`blender` or reinstall environments; never launch a second concurrent Blender build while one is running or kill unrelated Blender processes; never rerun a failed script unmodified;
  - Never crop pixels from `reference.png` or perception crops to tile/texture surfaces (walls, floors, rugs, wood, fabrics—use procedural shaders or independently synthesized textures). Save any final repair batch as a new version. Inspect its render, bindings and affected contacts before delivery and disclose edits made after the last review.
  - Never create floor tiles/grids in large `bpy.ops` loops or save after every single object tweak; never let one mesh belong to two instances or bind all separate furniture in a room into one instance.

## [Examples]

- **Example 1 (Managed Blender build invocation)**
  - Scenario: Run `build_scene.py` in a single managed process with a 900s timeout and log capture.
  - Command:
    ```powershell
    & "{{MATHES_PYTHON}}" `
      "{{MATHES_ROOT}}/scripts/run_blender_build.py" `
      --script "ABSOLUTE_RUN/build_scene.py" --timeout 900
    ```
  - Rationale: Uses fixed absolute paths and records logs/process metadata; if output is quiet during rendering, check `build_progress.jsonl` and the log tail instead of spawning a second process.

- **Example 2 (Initialize Camera-0 Z-up shell from `inventory_ready.json`, then place & snap from `perception.json`)**
  - Scenario: Build the calibrated camera and floor/walls from `inventory_ready.json`, then place imported assets from `perception.json`'s `layout` and enforce real vertex contact.
  - Core Blender snippet:
    ```python
    import json, math, sys, bpy
    from pathlib import Path
    from mathutils import Vector
    sys.path.insert(0, r"{{MATHES_ROOT}}")
    from native3d.host_build import import_assets, tag_instance, save_scene
    from native3d.host_primitives import box, build_stage
    from native3d.host_helpers import (
        make_group, cylinder_mesh, make_wood_material, make_pbr_material,
        snap_onto_host, snap_bottom_to_z, setup_cycles_scene,
    )

    early = json.loads((Path(run_dir) / "perception/reference/inventory_ready.json").read_text(encoding="utf-8"))
    perc = json.loads((Path(run_dir) / "perception/reference/perception.json").read_text(encoding="utf-8"))
    cam_spec = perc.get("camera") or early["camera"]
    progress = Path(run_dir) / "build_progress.jsonl"

    with build_stage("camera_and_shell", progress):
        cam_data = bpy.data.cameras.new("RefCam")
        cam_data.angle_x = math.radians(cam_spec["fov_x_deg"])
        cam_obj = bpy.data.objects.new("RefCam", cam_data)
        bpy.context.scene.collection.objects.link(cam_obj)
        cam_obj.location = Vector(cam_spec["position_m"])
        target = Vector(cam_spec["look_at_m"])
        cam_obj.rotation_euler = (target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.scene.camera = cam_obj

        wood = make_wood_material("OakFloor", (0.35, 0.22, 0.12), (0.18, 0.11, 0.06))
        floor = box("Floor", [0, 3.0, -0.05], [6, 6, 0.1], material=wood)
        tag_instance([floor], "floor", structural_role="floor")

    with build_stage("import_and_place", progress):
        lay = perc["layout"]
        rows = import_assets(asset_index, [
            {"asset_id": "dining_chair", "instance_id": "chair_1",
             "position_xyz": lay["chair_1"]["position_xyz"], "yaw_deg": lay["chair_1"]["yaw_deg"]},
            {"asset_id": "bookcase_set", "instance_id": "bookcase",
             "position_xyz": lay["bookcase"]["position_xyz"], "yaw_deg": lay["bookcase"]["yaw_deg"]},
        ])
        snap_bottom_to_z(bpy.data.objects["chair_1"], 0.0)
        glass = make_pbr_material("Glass", (0.85, 0.92, 0.95), roughness=0.05, transmission=0.9)
        vase = make_group("phys_vase", [cylinder_mesh("VaseBody", [0, 3.0, 1.5], 0.08, 0.24, material=glass)])
        snap_onto_host(vase, bpy.data.objects["coffee_table"], clearance=0.002)

    with build_stage("save_and_render", progress):
        setup_cycles_scene(samples=48, resolution=(1024, 1024))
        save_scene(work_blend, intent="Camera-0 Z-up shell, perception skeleton placement and contact snap")
        bpy.context.scene.render.filepath = str(Path(run_dir) / "render_v1.png")
        bpy.ops.render.render(write_still=True)
    ```
  - Rationale: Uses Camera-0 Z-up from minute one, consumes the audited `layout` skeleton, snaps real vertices with `snap_bottom_to_z`/`snap_onto_host`, and keeps composite scaling within 1.1–1.2x.

- **Example 3 (Repair phase: safe whole-package replacement, retagging added parts & detaching nested instances)**
  - Scenario: Replace `piano` with regenerated `piano_v2`, add a stand tube to `drum_kit`, and detach an independent vase accidentally parented under the coffee table.
  - Snippet:
    ```python
    from native3d.host_helpers import (
        replace_instance_package, tube_between, retag_hierarchy, detach_independent_instance, probe_pair_clearance,
    )
    info = replace_instance_package(new_index, "piano", "piano_v2", target_size_wdh=[1.7, 1.5, 1.0], yaw_deg=-12)
    stand = tube_between("DrumStand", [-0.5, 2.8, 0.0], [-0.5, 2.8, 0.65], 0.014, material=chrome)
    stand.parent = bpy.data.objects["drum_kit_root"]
    retag_hierarchy(bpy.data.objects["drum_kit_root"], "drum_kit", skip_other_instances=True)
    detach_independent_instance(bpy.data.objects["phys_vase"])
    gap = probe_pair_clearance(bpy.data.objects["piano"], bpy.data.objects["right_wall"])
    ```
  - Rationale: `replace_instance_package` preserves bottom center and safely removes old child meshes; `retag_hierarchy` tags added parts without swallowing independent instances; `probe_pair_clearance` screens world-axis bounds of raw mesh vertices. Overlap alone cannot establish contact or penetration. Check the relevant surfaces.

- **Example 4 (Clean Binding A — Architectural shell with beadboard, baseboards & door hardware with zero `unmapped_*`)**
  - Scenario: Building `back_wall` (with beadboard slats and baseboard) and `left_door` (door leaf, raised panels, and door knob) without leaking untagged trims or floating hardware.
  - Snippet:
    ```python
    from native3d.host_helpers import make_group, mesh_world_bounds, sync_and_clean_bindings, audit_bindings
    back_wall = make_group("back_wall", [wall_slab, beadboard_mesh, baseboard_mesh], structural_role="wall")
    d_lo, d_hi = mesh_world_bounds(door_slab)
    assert handle_x <= d_hi.x - 0.03  # keep door knob strictly inside door leaf bounds to prevent overhang
    left_door = make_group("left_door", [door_slab, panel_top, panel_bot, knob_plate, knob_ball], structural_role="structure")
    sync_and_clean_bindings(inherit_parent_tags=True, remove_empty_roots=True)
    assert audit_bindings()["summary"]["ok"]
    ```
  - Rationale: Grouping every trim/baseboard/hardware part under its parent structural instance and verifying with `sync_and_clean_bindings` eliminates `unmapped_*` collision noise at the source.

- **Example 5 (Clean Binding B — Rebuilding or partially replacing parts without leaving stale empties or split geometry)**
  - Scenario: Rebuilding `woven_tray` procedurally, or cutting an opaque vessel off `flower_vase` to substitute a transparent glass vase.
  - Snippet:
    ```python
    old = instance_root("woven_tray")
    for obj in list(old.children_recursive) + [old]:
        bpy.data.objects.remove(obj, do_unlink=True)
    make_group("woven_tray", rebuilt_cane_parts)
    # When replacing a cut vessel, align the new neck to the true world centroid of the cut stem base
    retag_hierarchy(instance_root("flower_vase"), "flower_vase", skip_other_instances=True)
    rep = sync_and_clean_bindings(inherit_parent_tags=True, remove_empty_roots=True, remove_orphan_names=["StaleTempMesh"])
    assert rep["summary"]["unmapped_count"] == 0 and rep["summary"]["empty_roots_count"] == 0
    ```
  - Rationale: Recursively deleting old roots/children, explicitly removing orphan scraps, and aligning cut cross-sections prevents empty roots, stray fragments, and split-in-half geometry.

- **Example 6 (Clean Binding C — Independent foreground objects vs. multi-part single instances)**
  - Scenario: `dining_table` (tabletop, 4 legs, apron) supports independent registered nodes `table_runner`, `table_bowl`, and `flower_vase`.
  - Rule: All sub-parts of `dining_table` share the single `dining_table` tag, whereas `table_runner`, `table_bowl`, and `flower_vase` must each stay top-level (`parent=None`) with their own `instance_id` and rest on the tabletop via `snap_onto_host`; never parent them under `dining_table` (if `audit_bindings()` flags `nested_instance_conflicts`, immediately call `detach_independent_instance(obj)`).

- **Example 7 (Resize a mounted instance or turn a floor-standing asset about its base)**
  - **Scenario**
    A package has an offset origin. Resize a mounted item in place, or correct the yaw of a floor-standing item while keeping its base fixed. Use the measured size ratio or yaw error for the relevant edit.
  - **Snippet**
    ```python
    from native3d.host_helpers import instance_root, transform_about, snap_bottom_to_z

    def resize_in_place(instance_id, measured_width_m, target_width_m):
        root = instance_root(instance_id)
        transform_about(root, pivot="bounds_center",
                        scale=target_width_m / measured_width_m, space="WORLD")

    def correct_yaw(instance_id, yaw_delta_deg, support_z_m):
        root = instance_root(instance_id)
        transform_about(root, pivot="bottom_center",
                        rotation_deg=(0.0, 0.0, yaw_delta_deg), space="WORLD")
        snap_bottom_to_z(root, support_z_m)
    ```
  - **Rationale**
    The pivot comes from the owned geometry. A distant package origin can otherwise turn a small scale or yaw change into a large translation. Recheck the actual support after the edit.

- **Example 8 (Locate an opening in an oblique facade and build its recess)**
  - **Scenario**
    A rectangular, upright opening interrupts a repeated row on a vertical wall. Pick its four visible corners in the reference image, ordered bottom-left, bottom-right, top-right, top-left. Use real corner correspondences on the exposed wall plane. For occluded corners, use adjacent bay spacing and floor levels. Do not project the corners of a detection box or a clipped outline. Leave this opening clear when building the surrounding wall strips.
  - **Snippet**
    ```python
    from mathutils import Vector
    from native3d.host_helpers import plane_frame, project_uv_to_plane
    from native3d.host_primitives import mesh_object

    def add_recess(camera, point_world, outward_world, corners_uv, depth_m,
                   wall_mat, glass_mat, facade_parts):
        normal = Vector(outward_world).normalized()
        plane = plane_frame(point_world, normal, up=(0.0, 0.0, 1.0))
        rim = [project_uv_to_plane(camera, uv, plane) for uv in corners_uv]
        if len(rim) != 4 or any(p is None for p in rim) or depth_m <= 0:
            raise ValueError("Check the opening corners, camera, plane and recess depth")
        right, up, origin = plane["right"], plane["up"], plane["point"]
        if abs(normal.z) > 1e-5:
            raise ValueError("This example requires a vertical host")
        def edge_mean(i, j, axis):
            return ((rim[i] + rim[j]) * 0.5 - origin).dot(axis)
        left, right_edge = edge_mean(0, 3, right), edge_mean(1, 2, right)
        bottom, top = edge_mean(0, 1, up), edge_mean(2, 3, up)
        if left >= right_edge or bottom >= top:
            raise ValueError("Check corner order and outward normal")
        rim = [origin + right * x + up * z for x, z in
               [(left, bottom), (right_edge, bottom), (right_edge, top), (left, top)]]
        inset = [p - normal * depth_m for p in rim]
        faces = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6),
                 (3, 0, 4, 7), (4, 5, 6, 7)]
        part = mesh_object("Recess and pane", rim + inset, faces,
                           materials=[wall_mat, glass_mat],
                           material_indices=[0, 0, 0, 0, 1])
        facade_parts.append(part)
        return rim
    ```
  - **Rationale**
    Averaging each edge in wall coordinates keeps the opening rectangular. Check the resulting span against the finite bay and adjacent openings before adding the part. Preserve genuinely irregular outlines separately. The visible returns and recessed pane add depth. Estimate that depth from visible reveals or shadow cues. A single projected outline does not determine it. Include the new mesh in the facade's existing construction group before binding. Give separately registered openings their own instance identity.

- **Example 9 (Seat a separately registered fixture against a transformed surface)**
  - **Scenario**
    A mounted fixture is already positioned along the wall. The wall has been rotated or scaled. Use a verified face of the actual support mesh, with its normal pointing toward the fixture. Refresh the evaluated face after edits to the wall.
  - **Snippet**
    ```python
    import bpy
    from native3d.host_helpers import instance_root, plane_frame, snap_to_plane

    def seat_fixture(instance_id, wall_mesh, evaluated_face_index):
        deps = bpy.context.evaluated_depsgraph_get()
        wall = wall_mesh.evaluated_get(deps)
        face = wall.data.polygons[evaluated_face_index]
        matrix = wall.matrix_world
        point = matrix @ face.center
        normal = (matrix.to_3x3().inverted().transposed() @ face.normal).normalized()
        plane = plane_frame(point, normal, up=(0.0, 0.0, 1.0))
        root = instance_root(instance_id)
        snap_to_plane(root, plane, side="back", align_rotation=False,
                      clearance=0.001)
    ```
  - **Rationale**
    The evaluated face accounts for the wall transform. The normal correction preserves placement along the wall and keeps the fixture independently bound. Check the mounting footprint against openings and wall edges. For lettering, fit the evaluated glyph bounds in the panel’s own right/up frame, excluding posts and brackets. Verify the readable side and margins. Raw mesh bounds omit live text. For a verified back-facing mount that also needs rotation, use `align_rotation=True` and recheck the silhouette and clearances.

### Volume and support checks

- **When** building a shell from partial views, reconcile three sources of evidence before repeating details.
  - **Action**
    - Match reference corners, ground contacts, rooflines and occlusion order in the calibrated view. Check footprints, depth, shared edges and access from above. A visible facade is a boundary of a volume. Give it plausible side returns and a connected roof. Keep a free-standing screen or open structure thin when the evidence supports it.
    - Perspective already shrinks distant objects. Compare metric floor heights, openings and widths with nearby peers before accepting abrupt scale changes. Preserve genuine turns, slopes, setbacks and height differences. Where a continuous row disappears behind an occluder, continue supported massing conservatively. Keep actual alleys, courtyards and passages open. Treat hidden depth as inferred and avoid inventing new instance IDs or unseen detail.
    - Locate entrances at the local landing, including steps. Keep windows within distinct bays without overlap. Anchor signs, railings and their posts to real supporting geometry. Indoors, check the same host relationships, such as a handle on the correct door leaf. Confirm contact on the actual meshes.
    - Use `spatial_structure.groups` and `alerts` when present. Reconcile later `modeling_constraints` locally during assembly. A questionable plane alone is insufficient reason to change the camera, move reliable neighbors or rerun Perception.
  - **Example**
    ```python
    from native3d.host_helpers import build_building_mass, make_group, render_structure_overview

    # Measured front corners first, then inferred returns in perimeter order.
    mass = build_building_mass("Shell", [front_l, front_r, back_r, back_l],
                               base_z=landing_z, eave_z=eave_z, roof="gable",
                               rise=ridge_z-eave_z, material=wall, roof_material=tile)
    shell = make_group(instance_id, [mass], structural_role="structure")
    # At the scheduled preview, include adjacent shells and supports for context.
    render_structure_overview(work_dir / "structure.png", objects=[shell, *neighbors])
    ```
  - **Rationale**
    Shared eave vertices close the roof and wall seam. Use `flat` with zero rise for a simple polygon, or `gable` / `hip` with positive rise on a convex quadrilateral. Use separate joined volumes for more complex roofs. The temporary oblique view uses a local Workbench render and leaves the calibrated camera intact. Exclude oversized terrain or an occluding ceiling from the selection. Inspect the result alongside the reference preview, without delaying Creator or adding a verification round.
