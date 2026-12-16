"""Single-chain 3-stage serial Perception (bg_camera -> detect_inventory -> pose_audit_spatial).

Reuses the existing local GPU worker (moge2/sam2/sam3), staged task milestones
(inventory_ready.json / core_ready.json / receipt.json), and downstream fitting/verifier
evidence contracts (reference_geometry.json / reference_mask_bindings.json), while unifying
all coordinates into Camera-0 Z-up (+X right, +Y forward away from camera, +Z up).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import sys
from pathlib import Path
import shutil
import time

from native3d.perception import inference as base
from native3d.perception.geometry import solver
from native3d.perception import wire
from native3d.perception.geometry import spatial_structure
from native3d.perception.geometry import camera_fit as vpcam
from native3d.runtime.storage import digest, read, write

PROTOCOL = 'single_chain_3stage_v1'


def _scale_primitives(primitives: list[dict], scale_adj: float) -> list[dict]:
    if abs(scale_adj - 1.0) <= 1e-4:
        return deepcopy(primitives)
    out = deepcopy(primitives)
    for pr in out:
        if 'polygon_xyz' in pr:
            pr['polygon_xyz'] = [[round(float(c) * scale_adj, 4) for c in pt] for pt in pr['polygon_xyz']]
        if 'bottom_center_m' in pr:
            pr['bottom_center_m'] = [round(float(c) * scale_adj, 4) for c in pr['bottom_center_m']]
        if 'size_m' in pr:
            pr['size_m'] = [round(float(c) * scale_adj, 4) for c in pr['size_m']]
        for k in ('width_m', 'height_m', 'thickness_m'):
            if k in pr:
                pr[k] = round(float(pr[k]) * scale_adj, 4)
    return out


def _run_gpu_batch(worker, requests: list[dict], gpu_path: str | None, left_fn, folder: Path, stage_tag: str, gpu_timeout: float):
    from native3d.creator.generation.local_mesh import LocalGPUQueue, MeshDeadline
    from native3d.creator.local import process_identity

    t0 = time.monotonic()
    rem = left_fn()
    if rem <= 0:
        raise TimeoutError(f'Perception deadline exhausted before {stage_tag}')
    admission = (
        LocalGPUQueue(gpu_path).slot(MeshDeadline(min(rem, gpu_timeout)), f'perception_3stage:{stage_tag}:{folder}')
        if gpu_path
        else nullcontext()
    )
    with admission as lease:
        gpu_wait = time.monotonic() - t0
        proc = getattr(worker, 'proc', None)
        if lease and proc:
            child_identity = {'pid': proc.pid, 'birth': process_identity(proc.pid)}
            lease.update(child=child_identity, stage=stage_tag)
        try:
            if hasattr(worker, 'timeout'):
                worker.timeout = min(worker.timeout, max(0.001, left_fn()))
            value = worker.run(requests)
        finally:
            if hasattr(worker, 'release_models'):
                if lease and proc:
                    proof = worker.release_models(lease_id=lease.key)
                    if proof:
                        lease.release_persistent_worker(proof, child_identity)
                else:
                    worker.release_models()
    return value, {'wall_seconds': round(time.monotonic() - t0, 3), 'gpu_queue_seconds': round(gpu_wait, 3)}


def _mask_map_from_results(results: list[dict], expected_ids: list[str] | None = None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for res in results:
        if res.get('status') != 'completed':
            continue
        for key in ('masks', 'shell_masks'):
            for m in res.get(key, []):
                mp = m.get('mask_path')
                if not mp or not Path(mp).is_file():
                    continue
                iid = m.get('instance_id')
                if iid and (expected_ids is None or iid in expected_ids) and iid not in mapping:
                    mapping[iid] = mp
    return mapping


def _merge_scene_graphs(initial_graph: list[list[str]], stage3_graph: list[list[str]], overrides: dict[str, dict]) -> list[list[str]]:
    """Combine pre-solve relations with Stage 3 audited scene_graph, letting Stage 3 win on conflicts."""
    merged: list[list[str]] = []
    seen: set[tuple[str, str, str]] = set()
    # Stage 3 explicit triples first
    s3_against_subjects = {str(e[0]) for e in stage3_graph if isinstance(e, (list, tuple)) and len(e) == 3 and str(e[1]).lower() in ('against', 'along')}
    for e in stage3_graph:
        if isinstance(e, (list, tuple)) and len(e) == 3:
            key = (str(e[0]), str(e[1]).strip().lower(), str(e[2]))
            if key[0] != key[2] and key not in seen:
                seen.add(key)
                merged.append([key[0], key[1], key[2]])
    # Keep initial structural/orientation edges (against/along/on/mounted_on) unless Stage 3 overrode yaw or replaced them
    for e in initial_graph:
        if isinstance(e, (list, tuple)) and len(e) == 3:
            key = (str(e[0]), str(e[1]).strip().lower(), str(e[2]))
            if key[0] == key[2] or key in seen:
                continue
            if key[1] in ('against', 'along'):
                if key[0] in s3_against_subjects or overrides.get(key[0], {}).get('yaw_deg') is not None:
                    continue
            seen.add(key)
            merged.append([key[0], key[1], key[2]])
    return merged


def _match_sam3_mask_for_node(node: dict, results: list[dict], img_wh: tuple[int, int]) -> str | None:
    """Pick the SAM3 mask with highest 2D bbox IoU against the target node's bbox_xyxy (min IoU 0.35)."""
    bx = node.get('bbox_xyxy')
    if not bx:
        return None
    w, h = img_wh
    target_bb = [bx[0] * w, bx[1] * h, bx[2] * w, bx[3] * h]
    best_path = None
    best_iou = 0.35
    for res in results:
        if res.get('status') != 'completed':
            continue
        for key in ('masks', 'shell_masks'):
            for m in res.get(key, []):
                mp = m.get('mask_path')
                if not mp or not Path(mp).is_file():
                    continue
                mb = m.get('bbox_xyxy')
                if not mb:
                    continue
                cand_bb = [mb[0] * w, mb[1] * h, mb[2] * w, mb[3] * h]
                iou = solver.bbox_iou_2d(cand_bb, target_bb, img_wh)
                if iou > best_iou:
                    best_iou = iou
                    best_path = mp
    return best_path


def run(
    image,
    folder,
    config,
    *,
    selected,
    model,
    effort,
    with_sam,
    worker_factory,
    call,
    constraints=None,
    scale_reference=None,
    enable_pre_relations: bool = False,
    enable_mask_repair: bool = False,
    planning_mode_label: str = 'single_chain_3stage',
    protocol_label: str | None = None,
    chain_meta: dict | None = None,
    write_receipt: bool = True,
    chain_options: dict | None = None,
):
    from native3d.perception import inventory as flow
    from native3d.perception.reference_bricks import publish_geometry_context

    cfg = config['perception']
    use_sam3 = 'mathes' not in config or 'sam3' in config['mathes']['install']
    enable_mask_repair = enable_mask_repair and use_sam3
    policy = cfg.get('single_chain_3stage', {})
    deadline = float(policy.get('deadline_seconds', cfg.get('bounded_subagent', {}).get('deadline_seconds', 900)))
    gpu_timeout = float(cfg.get('gpu_timeout_seconds', 900))
    active_protocol = protocol_label or PROTOCOL

    folder, image = Path(folder).resolve(), Path(image).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copy2(image, folder / 'reference.png')
    image = folder / 'reference.png'

    started, clock = time.time(), time.monotonic()
    kwargs = {'model': model, 'effort': effort}
    write(
        folder / 'invocation.json',
        {
            'protocol': active_protocol,
            'planning_mode': planning_mode_label,
            'frame_convention': 'camera0_zup',
            'model': model,
            'effort': effort,
            'entry_epoch': started,
            'providers': selected,
            'provider_constraints': constraints or {},
            'enable_pre_relations': bool(enable_pre_relations),
            'enable_mask_repair': bool(enable_mask_repair),
            'reference_sha256': digest(image),
        },
    )

    def left() -> float:
        return max(0.0, deadline - (time.monotonic() - clock))

    def event(stage: str, **extra) -> None:
        write(folder / 'progress.json', {'stage': stage, 'elapsed_seconds': round(time.monotonic() - clock, 3), **extra})

    planned = trace = None
    deferred = []
    if chain_options:
        from native3d.perception import routing as routes

    def api(role: str, packet: dict, images: list[Path], destination: Path) -> dict:
        if left() <= 0:
            raise TimeoutError(f'Perception deadline exhausted before role {role}')
        options = {**kwargs, **cfg.get('role_options', {}).get(role, {})}
        prepared = wire.prepare(role, packet, pose_allowed=bool(with_sam))
        if chain_options and selected['geometry'] != 'moge2':
            prepared = routes.alternate_wire(role, prepared, selected['geometry'])
            role = {'bg_camera':'bg_camera_alt','pose_audit_spatial':'pose_audit_alt'}.get(role,role)
        write(destination / 'canonical_input.json', packet)
        raw = call(
            cfg,
            role,
            prepared['system'],
            prepared['payload'],
            images,
            destination,
            timeout=min(float(cfg.get('api_timeout_seconds', 360)), left()),
            **options,
        )
        decoded = prepared['decode'](raw)
        write(destination / 'decoded.json', decoded)
        return decoded

    vision_python = cfg.get('vision_python') or sys.executable
    worker = worker_factory(image, folder / 'inference', vision_python)
    gpu_path = cfg.get('gpu_lock_path') or config.get('generation', {}).get('trellis', {}).get('gpu_lock_path')
    timings: dict[str, dict] = {}
    all_raw_results: list[dict] = []

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            # Pre-Stage 1: Warm GPU worker & run MoGe2 geometry + CPU VP probe
            event('pre_stage1_geometry_and_vp')
            warm_fut = pool.submit(worker.start)
            stage1_dir = folder / 'stage1_bg'
            stage1_dir.mkdir(parents=True, exist_ok=True)
            # First run VP probe without moge_fov_deg while worker starts; re-evaluate with moge_fov_deg after MoGe2
            if chain_options:
                selected, planned, trace = routes.plan_for(
                    image, cfg, chain_options, constraints, folder, api, call, warm_fut, left, deferred, model=model)
                write(folder/'invocation.json', dict(read(folder/'invocation.json'),
                      providers=selected, plan_id=trace['plan_id']))
                enable_mask_repair &= selected['mask'] == 'sam2' and 'mask' not in constraints
            warm_fut.result()

            geo_req = [{'request_id': 'geo_moge', 'recipe': 'geometry', 'provider': selected['geometry']}]
            if trace:
                geo_req[0]['request_id'] = 'geo_' + selected['geometry']
            geo_val, timings['pre_geometry'] = _run_gpu_batch(worker, geo_req, gpu_path, left, folder, 'pre_geometry', gpu_timeout)
            geo_results = geo_val.get('packet', {}).get('results', [])
            all_raw_results.extend(geo_results)
            geo_row = next((r for r in geo_results if r.get('status') == 'completed' and r.get('geometry_path')), None)
            if geo_row is None:
                raise RuntimeError('Stage 1 geometry provider failed to produce point map')
            geometry_npz = Path(geo_row['geometry_path'])

            import numpy as np
            import math
            with np.load(geometry_npz) as g:
                K_raw = g['K']
                dw = int(g['depth'].shape[1])
                moge_fov_deg = round(float(math.degrees(2.0 * math.atan((dw * 0.5) / max(float(K_raw[0, 0]), 1e-6)))), 3)

            vp_kwargs = {'intrinsics_label':selected['geometry']} if trace and selected['geometry']!='moge2' else {}
            vp_probe = vpcam.probe_vanishing_points(image, moge_fov_deg=moge_fov_deg, out_dir=stage1_dir, **vp_kwargs)
            write(stage1_dir / 'vp_probe.json', vp_probe)

            depth_preview = geometry_npz.with_name(selected['geometry'] + '_depth.png')
            stage1_imgs = [image]
            if vp_probe.get('overlay_path') and Path(vp_probe['overlay_path']).is_file():
                stage1_imgs.append(Path(vp_probe['overlay_path']))
            if depth_preview.is_file():
                stage1_imgs.append(depth_preview)

            # Serial API #1: bg_camera (topology, VP trust, scale anchor, bg surfaces)
            event('stage1_bg_camera_api')
            vp_summary = {
                'status': vp_probe.get('status'),
                'fov_x_deg': vp_probe.get('fov_x_deg'),
                'selected_pair': vp_probe.get('selected_pair'),
                'vp_pitch_deg': vp_probe.get('vp_pitch_deg'),
                'vp_roll_deg': vp_probe.get('vp_roll_deg'),
                'candidates': [
                    {k: c[k] for k in ('pair', 'fov_x_deg', 'max_err_px', 'min_inliers', 'min_length_px', 'vp_pitch_deg') if k in c}
                    for c in (vp_probe.get('candidates') or [])
                ],
            }
            api1_packet = {
                'image_size_wh': vp_probe['image_size_wh'],
                'moge_fov_deg': moge_fov_deg,
                'vp_probe': vp_summary,
                **({'scale_reference': scale_reference} if scale_reference else {}),
            }
            api1_spec = api('bg_camera', api1_packet, stage1_imgs, stage1_dir / 'api')

            # Deterministic Step 1B: segment bg surfaces & fit calibrated Camera-0 Z-up + bg_primitives + depth
            event('stage1_bg_camera_fit')
            bg_reqs = []
            box_targets = [
                {'instance_id': s['id'], 'label': s['query'], 'bbox_xyxy': s['bbox_xyxy']}
                for s in api1_spec['surfaces']
                if s.get('bbox_xyxy') is not None
            ]
            text_queries = list(dict.fromkeys(s['query'] for s in api1_spec['surfaces'] if s.get('bbox_xyxy') is None))
            if box_targets:
                bg_reqs.append({'request_id': 'bg_masks_sam2', 'recipe': 'segment', 'provider': 'sam2', 'targets': box_targets})
            if text_queries and use_sam3:
                bg_reqs.append({'request_id': 'bg_masks_sam3', 'recipe': 'segment', 'provider': 'sam3', 'prompt': ' . '.join(text_queries)})

            bg_mask_map: dict[str, str] = {}
            if bg_reqs:
                bg_val, timings['stage1_bg_masks'] = _run_gpu_batch(worker, bg_reqs, gpu_path, left, folder, 'stage1_bg_masks', gpu_timeout)
                bg_res_rows = bg_val.get('packet', {}).get('results', [])
                all_raw_results.extend(bg_res_rows)
                bg_mask_map = _mask_map_from_results(bg_res_rows, [s['id'] for s in api1_spec['surfaces']])

            bg_data = vpcam.fit_camera_and_background(
                image,
                geometry_npz,
                bg_mask_map,
                api1_spec,
                vp_probe,
                stage1_dir,
                scale_reference=scale_reference,
            )

            # Serial API #2: detect_inventory (all foreground objects + supports + kinds)
            event('stage2_detect_inventory_api')
            stage2_dir = folder / 'stage2_detect'
            stage2_dir.mkdir(parents=True, exist_ok=True)
            api2_packet = {
                'scene_topology': bg_data['scene_topology'],
                'bg_primitives': [[p['primitive_id'], p['role'], p['shape']] for p in bg_data['primitives']],
                **({'scale_reference': scale_reference} if scale_reference else {}),
            }
            # Topology is known now. Ordinary rooms keep the original camera and detection prompts.
            surfaces = api1_spec['surfaces']
            if bg_data['scene_topology'] != 'partial_surface' and any(
                    s['role'] in ('facade', 'building_volume') for s in surfaces):
                api2_packet['structural_surfaces'] = [{'id': s['id'], 'role': s['role']} for s in surfaces]
            stage2_imgs = [image, Path(bg_data['wireframe_path']), Path(bg_data['details_2x2_path'])]
            if trace:
                routes.expose_source(bg_data, selected['geometry'])
            if planned:
                detect_out = routes.bounded_foreground(planned, api1_spec)
            else:
                detect_out = api('detect_inventory', api2_packet, stage2_imgs, stage2_dir / 'api')
            if detect_out.get('structure_groups'):
                api1_spec = dict(api1_spec, structure_groups=detect_out['structure_groups'])

            if deferred:
                selected,trace = routes.finalize_selection(deferred,selected,trace,folder)
                enable_mask_repair &= selected['mask']=='sam2'
            fg_nodes = detect_out['nodes']
            # Combine foreground nodes + visible background surfaces into one canonical inventory
            fg_ids = {n['id'] for n in fg_nodes}
            bg_nodes = []
            for s in api1_spec['surfaces']:
                if s['id'] in fg_ids:
                    continue
                role_canon = 'floor' if s['role'] == 'floor' else ('ground' if s['role'] == 'ground' else ('wall' if s['role'] in ('wall', 'facade') else ('ceiling' if s['role'] == 'ceiling' else 'object')))
                bg_nodes.append({
                    'id': s['id'],
                    'label': s['query'],
                    'query': s['query'],
                    'bbox_xyxy': s['bbox_xyxy'],
                    'role': role_canon,
                    'orientation_check': False,
                    'has_attached': False,
                    'is_bg_surface': True,
                })
            full_nodes = [*fg_nodes, *bg_nodes]
            inventory = {'nodes': full_nodes, 'anchor_id': detect_out['anchor_id']}
            write(folder / 'inventory.json', inventory)

            # Early publish inventory_ready.json ENRICHED with calibrated Camera-0 Z-up camera & bg_primitives!
            host_crops = flow.context_crops(image, inventory, folder / 'host_crops')
            structure = spatial_structure.assess(api1_spec, bg_data)
            background = dict(
                protocol=active_protocol,
                planning_mode=planning_mode_label,
                frame_convention='camera0_zup',
                scene_topology=bg_data['scene_topology'],
                camera=bg_data['camera'],
                bg_primitives=bg_data['primitives'],
                wireframe_path=bg_data['wireframe_path'],
            )
            if structure:
                background['spatial_structure'] = structure
            # Publish once, before foreground masks, pose audit and asset descriptions.
            early = flow.publish_inventory(image, inventory, folder, selected, started, background=background)

            # Deterministic Step 2B: Foreground SAM2 masks (+ Parallel relations_fronts & assets) -> Pass 1 OBB solve
            event('stage2_masks_and_pass1_solve')
            front_ids, front_crops = flow.orientation_crops(image, inventory, folder / 'orientation_crops')
            assets_future = None
            rel_future = None
            if enable_pre_relations:
                assets_future = pool.submit(
                    api,
                    'assets',
                    {'nodes': full_nodes, 'host_crop_order': [r['node_id'] for r in read(folder / 'host_crops/manifest.json')]},
                    [image, *host_crops],
                    folder / 'assets',
                )
                rel_crops = front_crops[:10]
                rel_future = pool.submit(
                    api,
                    'relations_fronts',
                    {
                        'scene_topology': bg_data['scene_topology'],
                        'nodes': full_nodes,
                        'orientation_node_ids': front_ids,
                        'crop_node_order': [r['node_id'] for r in rel_crops],
                    },
                    [image, Path(bg_data['wireframe_path']), *[Path(r['path']) for r in rel_crops]],
                    folder / 'relations_fronts',
                )

            fg_targets = [
                {'instance_id': n['id'], 'label': n['query'], 'bbox_xyxy': n['bbox_xyxy']}
                for n in fg_nodes
                if n.get('bbox_xyxy') is not None
            ]
            fg_mask_map: dict[str, str] = {}
            if trace:
                def batch(tag, requests):
                    value, timings[tag] = _run_gpu_batch(worker, requests, gpu_path, left, folder, tag, gpu_timeout)
                    rows = value['packet']['results']
                    all_raw_results.extend(rows)
                    return rows
                fg_mask_map = routes.foreground(fg_nodes, selected, trace, batch)
                routes.publish(folder, trace)
            elif fg_targets:
                fg_reqs = [{'request_id': 'fg_masks_sam2', 'recipe': 'segment', 'provider': 'sam2', 'targets': fg_targets}]
                fg_val, timings['stage2_fg_masks'] = _run_gpu_batch(worker, fg_reqs, gpu_path, left, folder, 'stage2_fg_masks', gpu_timeout)
                fg_res_rows = fg_val.get('packet', {}).get('results', [])
                all_raw_results.extend(fg_res_rows)
                fg_mask_map = _mask_map_from_results(fg_res_rows, [n['id'] for n in fg_nodes])

            # Persist unified raw measurements and build standard evidence bundle for fit_camera / verify_scene
            raw_path = folder / 'measurements.json'
            write(raw_path, {'results': all_raw_results})
            bundle_dir = folder / 'evidence'
            bundle, private = flow.adapt_measurements(image, raw_path, inventory, selected, bundle_dir)
            bound_nodes = flow.bind_inventory(inventory, bundle, private)
            if trace:
                routes.align_bindings(bound_nodes, private, {**bg_mask_map, **fg_mask_map})
            # Attach candidate index (1-based) to each node for Stage 3 binding review
            cand_index = {c['id']: i + 1 for i, c in enumerate(bundle['candidates'])}
            bound_by_id = {n['id']: n['candidates'] for n in bound_nodes['nodes']}
            for n in full_nodes:
                cids = bound_by_id.get(n['id'], [])
                n['candidate_idx'] = cand_index.get(cids[0], 0) if cids else 0

            # Collect parallel pre-relations result (resilient fallback to empty constraints on error)
            rel_out = {'scene_graph': [], 'row_groups': [], 'fronts': {}, 'decode_warnings': []}
            relations_error = None
            if rel_future is not None:
                try:
                    rel_out = rel_future.result()
                except Exception as exc:
                    relations_error = f'{type(exc).__name__}: {exc}'
                    write(folder / 'relations_fronts_failure.json', {'status': 'failed', 'error': relations_error})

            # Fuse calibrated depth & run Pass 1 deterministic physics + scene-graph constrained OBB solve
            cal_depth_path = Path(bg_data['depth_calibration']['calibrated_depth_path'])
            merged_masks = {**bg_mask_map, **fg_mask_map}
            mask_stats = solver.extract_mask_depth_stats(fg_nodes, merged_masks, cal_depth_path, bg_data['camera'])
            write(stage2_dir / 'mask_depth_stats.json', mask_stats)

            pass1_dir = folder / 'stage3_pose/pass1'
            pass1 = solver.solve_scene_objects(
                bg_data,
                full_nodes,
                mask_stats,
                overrides={},
                scene_graph=rel_out.get('scene_graph') or None,
                fronts=rel_out.get('fronts') or None,
                row_groups=rel_out.get('row_groups') or None,
            )
            pass1_arts = solver.render_audit_artifacts(image, bg_data, pass1, pass1_dir)

            # Serial API #3 (pose_audit_spatial) + Parallel assets & fronts APIs (legacy mode)
            event('stage3_pose_audit_and_parallel_semantics')
            if assets_future is None:
                assets_future = pool.submit(
                    api,
                    'assets',
                    {**bound_nodes, 'host_crop_order': [r['node_id'] for r in read(folder / 'host_crops/manifest.json')]},
                    [image, *host_crops],
                    folder / 'assets',
                )
            fronts_future = None
            if not enable_pre_relations and front_ids:
                fronts_future = pool.submit(
                    api,
                    'fronts',
                    {
                        'card_node_order': front_ids,
                        'crop_node_order': [r['node_id'] for r in front_crops],
                        'possible_target_nodes': [{'id': n['id'], 'label': n['label']} for n in full_nodes],
                    },
                    [image, *[Path(r['path']) for r in front_crops]],
                    folder / 'fronts',
                )

            compact_objs = [
                [
                    r['id'],
                    r['support_id'],
                    r['geom_kind'],
                    r['bottom_center_m'],
                    r['size_wdh'],
                    r['yaw_deg'],
                    r['shape_iou'],
                ]
                for r in pass1['audit']['objects']
            ]
            pass1_diag = solver.build_scene_diagnostics(bg_data, pass1['camera'], pass1['audit']['objects'], vp_probe=vp_probe)
            api3_packet = {
                'frame_convention': 'camera0_zup',
                'scene_topology': bg_data['scene_topology'],
                'camera': bg_data['camera'],
                'bg_primitives': [[p['primitive_id'], p['role'], p['shape']] for p in bg_data['primitives']],
                'nodes': full_nodes,
                'candidates': bundle['candidates'],
                'audit_summary': {
                    k: pass1['audit'][k]
                    for k in ('object_count', 'median_obb_iou', 'median_shape_iou', 'low_iou_count', 'wall_clamped_count')
                },
                'flagged_top_k': pass1['audit']['flagged_top_k'],
                'all_objects_compact': compact_objs,
                'scene_diagnostics': pass1_diag,
                **({'initial_scene_graph': rel_out.get('scene_graph', []), 'initial_row_groups': rel_out.get('row_groups', []), 'constraint_audit': pass1['audit'].get('constraint_audit', [])[:24]} if enable_pre_relations else {}),
            }
            review = spatial_structure.assess(api1_spec, bg_data, layout=pass1['layout'],
                                              relations=rel_out.get('scene_graph') or ())
            if review.get('overview'):
                api3_packet['spatial_review'] = review
            stage3_imgs = [
                image,
                Path(pass1_arts['reprojection_overlay_path']),
                Path(pass1_arts['bev_overview_path']),
                bundle_dir / 'candidates.jpg',
            ]
            pose_audit = api('pose_audit_spatial', api3_packet, stage3_imgs, folder / 'stage3_pose/api')

            # Deterministic Step 3B: Intra-Chain 2s CPU fov_choice re-calib + optional SAM3 mask repair -> Pass 2
            event('stage3_final_solve_and_merge')
            intra_chain_revisions: list[dict] = []
            req_fov_choice = pose_audit.get('fov_choice')
            cur_fov_src = str(bg_data.get('camera', {}).get('fov_source', ''))
            cur_choice_norm = 'moge2' if 'moge2' in cur_fov_src else cur_fov_src.removeprefix('vp_')
            if trace and cur_fov_src.startswith(selected['geometry'] + '_'):
                cur_choice_norm = 'moge2'
            if req_fov_choice and req_fov_choice != cur_choice_norm:
                t_rc = time.monotonic()
                bg_data = vpcam.fit_camera_and_background(
                    image,
                    geometry_npz,
                    bg_mask_map,
                    api1_spec,
                    vp_probe,
                    folder / 'stage3_pose/recalib_bg',
                    scale_reference=scale_reference,
                    fov_choice_override=req_fov_choice,
                )
                if trace:
                    routes.expose_source(bg_data, selected['geometry'])
                cal_depth_path = Path(bg_data['depth_calibration']['calibrated_depth_path'])
                intra_chain_revisions.append({
                    'kind': 'camera_to_scene_fov_switch',
                    'from_fov_source': cur_fov_src,
                    'to_fov_source': bg_data['camera']['fov_source'],
                    'new_fov_x_deg': bg_data['camera']['fov_x_deg'],
                    'seconds': round(time.monotonic() - t_rc, 3),
                })

            final_nodes = (
                flow.apply_binding_updates(bound_nodes, pose_audit['bindings'], bundle)
                if pose_audit.get('bindings')
                else bound_nodes
            )
            masks_changed = bool(intra_chain_revisions)
            if pose_audit.get('bindings'):
                for n in final_nodes['nodes']:
                    if n['candidates']:
                        if trace and n['id'] not in pose_audit['bindings']:
                            continue
                        merged_masks[n['id']] = private['candidates'][n['candidates'][0]]['mask_path']
                    elif trace and n['id'] in pose_audit['bindings']:
                        merged_masks.pop(n['id'], None)
                masks_changed = True

            mask_repair_report: dict = {'enabled': bool(enable_mask_repair), 'triggered': False, 'repaired_nodes': [], 'requested_nodes': []}
            if enable_mask_repair and left() > 45.0:
                fg_by_id = {n['id']: n for n in fg_nodes}
                explicit_rm = [nid for nid in pose_audit.get('repair_masks', []) if nid in fg_by_id]
                low_iou_auto = [
                    r['id'] for r in pass1['audit']['flagged_top_k']
                    if r['id'] in fg_by_id and (float(r.get('shape_iou', 1.0)) < 0.48 or 'no_depth_samples' in r.get('flags', []))
                ]
                repair_ids = list(dict.fromkeys([*explicit_rm, *low_iou_auto]))[:3]
                if repair_ids:
                    mask_repair_report['triggered'] = True
                    mask_repair_report['requested_nodes'] = repair_ids
                    rep_queries = list(dict.fromkeys(fg_by_id[nid]['query'] for nid in repair_ids))
                    try:
                        rep_reqs = [{'request_id': 'repair_masks_sam3', 'recipe': 'segment', 'provider': 'sam3', 'prompt': ' . '.join(rep_queries)}]
                        rep_val, timings['stage3_mask_repair_sam3'] = _run_gpu_batch(worker, rep_reqs, gpu_path, left, folder, 'stage3_mask_repair_sam3', gpu_timeout)
                        rep_rows = rep_val.get('packet', {}).get('results', [])
                        all_raw_results.extend(rep_rows)
                        img_wh = tuple(bg_data['camera']['image_size_wh'])
                        for nid in repair_ids:
                            mp = _match_sam3_mask_for_node(fg_by_id[nid], rep_rows, img_wh)
                            if mp and (not trace or mp not in merged_masks.values()):
                                merged_masks[nid] = mp
                                mask_repair_report['repaired_nodes'].append(nid)
                                masks_changed = True
                        if mask_repair_report['repaired_nodes']:
                            intra_chain_revisions.append({
                                'kind': 'targeted_sam3_mask_repair',
                                'repaired_nodes': list(mask_repair_report['repaired_nodes']),
                            })
                    except Exception as exc:
                        mask_repair_report['error'] = f'{type(exc).__name__}: {exc}'

            if masks_changed:
                mask_stats = solver.extract_mask_depth_stats(fg_nodes, merged_masks, cal_depth_path, bg_data['camera'])
                write(stage2_dir / 'mask_depth_stats_final.json', mask_stats)

            if trace and chain_options.get('pose',{}).get('mode','off')!='off':
                from native3d.perception.chains.optional import use_pose
                routes.align_bindings(final_nodes, private, merged_masks)
                if (any(r['kind']=='camera_to_scene_fov_switch' for r in intra_chain_revisions)
                        or abs(float(pose_audit.get('scale_adj',1.0))-1.0)>1e-4):
                    trace['pose'] = dict(status='skipped_changed_calibration',used={})
                else:
                    trace['pose'] = use_pose(chain_options,folder,private,final_nodes,fg_nodes,
                                             pass1,pose_audit,config,left,gpu_path,
                                             changed_masks=mask_repair_report['repaired_nodes'])
            scale_adj = float(pose_audit.get('scale_adj', 1.0))
            final_graph = (
                _merge_scene_graphs(rel_out.get('scene_graph', []), pose_audit.get('scene_graph', []), pose_audit.get('overrides', {}))
                if enable_pre_relations
                else pose_audit.get('scene_graph', [])
            )
            final_rows = (pose_audit.get('row_groups') or rel_out.get('row_groups', [])) if enable_pre_relations else (pose_audit.get('row_groups') or [])
            pass2 = solver.solve_scene_objects(
                bg_data,
                full_nodes,
                mask_stats,
                overrides=pose_audit.get('overrides', {}),
                scale_adj=scale_adj,
                scene_graph=final_graph or None,
                fronts=rel_out.get('fronts') or None,
                row_groups=final_rows or None,
            )
            final_primitives = _scale_primitives(bg_data['primitives'], scale_adj)
            final_bg_data = (
                {**bg_data, 'primitives': final_primitives, 'camera': pass2['camera']}
                if abs(scale_adj - 1.0) > 1e-4
                else bg_data
            )
            final_dir = folder / 'stage3_pose/final'
            final_arts = solver.render_audit_artifacts(image, final_bg_data, pass2, final_dir)
            # Copy top-level convenience views directly under perception run folder
            shutil.copy2(final_arts['reprojection_overlay_path'], folder / 'reprojection_overlay.png')
            shutil.copy2(final_arts['bev_overview_path'], folder / 'bev_overview.png')

            final_camera = pass2['camera']

            try:
                assets_res = assets_future.result()
            except Exception as exc:
                write(folder / 'assets_failure.json', {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'})
                assets_res = {'assets': {n['id']: n['label'] for n in full_nodes}}
            space = {'scene_graph': list(final_graph), 'layout': pass2['layout']}
            fronts_error = relations_error
            if enable_pre_relations:
                # Append semantic facing edges cleanly without overwriting wall-aligned or Stage-3-overridden yaws
                seen_edges = {(str(e[0]), str(e[1]), str(e[2])) for e in space['scene_graph'] if len(e) == 3}
                for iid, dec in (rel_out.get('fronts') or {}).items():
                    tgt = dec.get('target_id')
                    al = dec.get('alignment')
                    if al in ('centered', 'roughly_toward') and tgt and tgt in space['layout'] and tgt != iid:
                        key = (iid, 'facing', tgt)
                        if key not in seen_edges:
                            seen_edges.add(key)
                            space['scene_graph'].append([iid, 'facing', tgt])
            elif fronts_future is not None:
                try:
                    space = base.apply_front_targets(space, fronts_future.result(), front_ids)
                except Exception as exc:
                    fronts_error = f'{type(exc).__name__}: {exc}'
                    write(folder / 'fronts_failure.json', {'status': 'failed', 'error': fronts_error})

            merged = base.merge_result(assets_res['assets'], space, final_nodes)
            # Expose Camera-0 Z-up calibrated camera & primitives directly alongside backward-compatible keys
            perception_out = {
                **merged,
                'frame_convention': 'camera0_zup',
                'scene_topology': bg_data['scene_topology'],
                'camera': final_camera,
                'primitives': final_primitives,
            }
            # Recompute distances after the existing pass-2 scale / FOV and pose corrections.
            structure = spatial_structure.assess(api1_spec, final_bg_data, layout=pass2['layout'],
                                                 relations=final_graph, scale=scale_adj)
            if structure:
                if pose_audit.get('modeling_constraints'):
                    structure['modeling_constraints'] = pose_audit['modeling_constraints']
                perception_out['spatial_structure'] = structure
            write(folder / 'perception.json', perception_out)
            write(folder / 'perception_package.json', perception_out)

            # Publish downstream fitting / verification evidence contracts
            publish_geometry_context(folder, private)
            bindings = {
                n['id']: private['candidates'][n['candidates'][0]]['mask_path']
                for n in final_nodes['nodes']
                if n['candidates']
            }
            if trace:
                bindings = dict(merged_masks)
                if chain_options.get('depth_packet'):
                    from native3d.perception.chains.optional import measure_depth
                    final_fg = {i:path for i,path in bindings.items() if i in fg_ids}
                    trace['executed'].append(measure_depth(chain_options,private,final_fg,folder))
                routes.align_bindings(final_nodes, private, bindings)
                routes.finish(folder, trace, bindings, fg_nodes, geometry_npz, mask_stats, intra_chain_revisions)
            write(folder / 'reference_mask_bindings.json', bindings)
            write(folder / 'bindings_audit.json', final_nodes)

            core_seconds = round(time.monotonic() - clock, 3)
            write(
                folder / 'core_ready.json',
                {
                    'submission_accepted': True,
                    'core_seconds': core_seconds,
                    'review_status': 'accept',
                    'reference3d_status': 'disabled',
                    'frame_convention': 'camera0_zup',
                },
            )

            evidence = {
                'protocol': active_protocol,
                'planning_mode': planning_mode_label,
                'frame_convention': 'camera0_zup',
                'scene_topology': bg_data['scene_topology'],
                'main_yaw_deg': bg_data.get('main_yaw_deg', 0.0),
                'main_yaw_source': bg_data.get('main_yaw_source', 'camera_default'),
                'providers': selected,
                'reference_sha256': digest(image),
                'layout_is_advisory': True,
                'camera': final_camera,
                'primitives': final_primitives,
                **({'spatial_structure': structure} if structure else {}),
                'vp_probe': vp_probe,
                'depth_calibration': bg_data['depth_calibration'],
                'audit': pass2['audit'],
                'row_groups': final_rows,
                'mask_repair': mask_repair_report,
                'pose_audit_notes': pose_audit.get('notes', ''),
                'overrides_applied': pose_audit.get('overrides', {}),
                'bindings': final_nodes,
                'images': [
                    str(folder / 'reprojection_overlay.png'),
                    str(folder / 'bev_overview.png'),
                    bg_data['wireframe_path'],
                    str(bundle_dir / 'candidates.jpg'),
                ],
                'reprojection_overlay_path': str(folder / 'reprojection_overlay.png'),
                'bev_overview_path': str(folder / 'bev_overview.png'),
                'candidate_overlay_path': str(bundle_dir / 'candidates.jpg'),
                'detail_crop_manifest': str(folder / 'host_crops/manifest.json'),
                'orientation_semantics_ref': str(folder / ('relations_fronts/decoded.json' if enable_pre_relations else 'fronts/result.json')) if (enable_pre_relations or fronts_future) else None,
                'raw_measurements_ref': str(raw_path),
                **({'chain_meta': chain_meta} if chain_meta else {}),
                'coverage': {
                    'node_ids': [n['id'] for n in full_nodes],
                    'foreground_node_ids': [n['id'] for n in fg_nodes],
                    'mask_bound_node_ids': list(bindings),
                },
                'limitations': [
                    'Single-view Camera-0 Z-up geometry; occluded backs use physics priors and reprojection optimization.',
                    'Layout and camera are strong initial skeletons; refine against actual imported meshes and renders.',
                ],
            }
            write(folder / 'perception_evidence.json', evidence)

            calls = [read(p) for p in sorted(folder.rglob('telemetry.json'))]
            usage = {'input_tokens': 0, 'output_tokens': 0, 'cached_input_tokens': 0, 'reasoning_tokens': 0}
            for c in calls:
                u = c.get('usage') or {}
                usage['input_tokens'] += u.get('input_tokens', 0)
                usage['output_tokens'] += u.get('output_tokens', 0)
                usage['cached_input_tokens'] += (u.get('input_tokens_details') or {}).get('cached_tokens', 0)
                usage['reasoning_tokens'] += (u.get('output_tokens_details') or {}).get('reasoning_tokens', 0)

            early_saved = read(folder / 'inventory_ready.json')
            wall_residuals = [float(w.get('residual_p50_m', 0.0)) for w in bg_data.get('wall_planes', [])]
            receipt = {
                'submission_accepted': True,
                'protocol': active_protocol,
                'planning_mode': planning_mode_label,
                'frame_convention': 'camera0_zup',
                'scene_topology': bg_data['scene_topology'],
                'main_yaw_deg': bg_data.get('main_yaw_deg', 0.0),
                'main_yaw_source': bg_data.get('main_yaw_source', 'camera_default'),
                'status': 'completed',
                'io_profile': cfg.get('io_profile', 'compact_v1'),
                'inventory_ready_epoch': early_saved['epoch'],
                'inventory_seconds': early_saved['inventory_seconds'],
                'report_path': str(folder / 'perception.json'),
                'package_path': str(folder / 'perception_package.json'),
                'evidence_ref': str(folder / 'perception_evidence.json'),
                'reprojection_overlay_path': str(folder / 'reprojection_overlay.png'),
                'bev_overview_path': str(folder / 'bev_overview.png'),
                'reference3d_status': 'disabled',
                'providers': selected,
                'model': model,
                'effort': effort,
                'api_calls': len(calls),
                'usage': usage,
                'node_count': len(merged['assets']),
                'camera_summary': final_camera,
                'primitive_count': len(final_primitives),
                'median_shape_iou': pass2['audit']['median_shape_iou'],
                'low_iou_count': pass2['audit']['low_iou_count'],
                'wall_residual_median_m': round(float(np.median(wall_residuals)), 4) if wall_residuals else None,
                'mask_repair': mask_repair_report,
                'intra_chain_revisions': intra_chain_revisions,
                'timings': timings,
                'core_seconds': core_seconds,
                'wall_seconds': round(time.monotonic() - clock, 3),
                'layout_policy': 'initial_skeleton_refine_by_evidence',
            }
            if trace:
                if trace.get('pose'):
                    receipt['reference3d_status']=trace['pose']['status']
                routes.review(folder, cfg, receipt, trace)
            if write_receipt:
                write(folder / 'receipt.json', receipt)
                write(folder / 'run_summary.json', {**receipt, 'entry_epoch': started, 'exit_epoch': time.time(), 'calls': calls})
                event('completed', median_shape_iou=pass2['audit']['median_shape_iou'])
            return receipt
    finally:
        worker.close()
