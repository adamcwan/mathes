"""Inventory-first, provider-selectable Perception. Evidence is advisory.

No scene imports/edits, required world mapping, or automatic layout application.
Raw brick outputs remain immutable; public geometry is a derived evidence pack.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from native3d.perception import inference as base
from native3d.runtime.storage import digest, read, write

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = 'inventory_bricks_v1'
GEOMETRY_PROVIDERS = ('moge2', 'da3_small', 'vggt')
MASK_PROVIDERS = ('sam3', 'sam2')
DETECTOR_PROVIDERS = ('dino', 'yolo_world')

INVENTORY_PROMPT = base.COMMON + '''This is the first view before tool execution. List major nodes only; omit attached small props, do not compute 3D layout, and do not request tools.
Output {nodes:[{id:short_english_id,label:very_short_identity,query:open_vocab_english_noun_phrase,bbox_xyxy:[x0,y0,x1,y1]_or_null,role:"object"|"floor"|"ground"|"wall"|"ceiling",orientation_check:bool}],anchor_id:stable_grounded_node_id_or_null}.
2D boxes are normalized coarse boxes (clip border-cropped objects to 0..1) used to separate similar instances, not exact masks. Give each independent chair its own node; matching instances may share a query. Derive queries from actual visible categories without fixed indoor vocab limits. Include visible pendant lamps, large appliances, and major structural surfaces; list only visible structures without assuming rectangular rooms or hidden walls.
Set orientation_check=true for any category needing front/functional orientation review; symmetric or directionless items are false. Keep the list concise with no long descriptions or attached props.
Optionally include has_attached:bool when a node visibly carries small props so local host crops can be scheduled; do not list those props here.
'''
LAYOUT_PROMPT = base.SPACE_PROMPT + '''
Input includes visible object measurements, camera, and independent room planes; consult actual geometric evidence first, then use the image to complete occluded full dimensions. Never equate visible point spans with full sizes, and never force orthogonal walls.
Bindings are preliminary coarse-box matches built by the harness, not ground truth; verify against the image and candidate numbers. Use bindings={node_id:candidate_id_or_null} only to fix wrong bindings without renaming node IDs or rewriting correct ones.
Besides scene_graph and layout, you may return bindings and layout_sources={node_id:"geometry_assisted"|"visual_only"|"unknown"} without long prose; never claim unprovided SAM3D or other modules were used.
room.primary_plane_pairs normal_angle_deg is the normal angle and supplement_deg its supplement; do not treat either as a confirmed interior corner angle without topological confirmation. Check residuals and preserve uncertainty when measurements are unreliable.
The supplied geometry uses a unified relative frame and disclosed scale assumption, not GT. Keep unprovided fields unknown.
'''
FRONT_PROMPT = base.TARGET_FRONT_PROMPT.replace('seating/sofa', 'asset').replace('given seating', 'given asset').replace('seat_node_id', 'node_id') + '''
This branch applies to any given directed node, not just chairs. Check outward door/drawer/open-shelf faces for cabinets, display faces for screens, and primary operating faces for equipment; return uncertain when there is no clear target node rather than forcing room-center pointing.
'''


def providers(config):
    result = {'mask': config.get('mask_provider', 'sam3'),
              'geometry': config.get('geometry_provider', 'moge2'),
              'detector': config.get('detector_provider', 'dino')}
    for field, allowed in [('mask', MASK_PROVIDERS), ('geometry', GEOMETRY_PROVIDERS), ('detector', DETECTOR_PROVIDERS)]:
        if result[field] not in allowed:
            raise ValueError('Unsupported ' + field + ' provider')
    return result


def query_key(value):
    return ' '.join(value.strip().strip('.').lower().split())


def validate_inventory(raw):
    if set(raw) != {'nodes', 'anchor_id'} or not isinstance(raw['nodes'], list) or not raw['nodes']:
        raise ValueError('Inventory must contain nodes and anchor_id')
    ids = set()
    out = copy.deepcopy(raw)
    for row in out['nodes']:
        required = {'id', 'label', 'query', 'bbox_xyxy', 'role', 'orientation_check'}
        if set(row)-{'has_attached'} != required or not isinstance(row['id'], str) or not row['id'] or row['id'] in ids:
            raise ValueError('Invalid/duplicate inventory node')
        ids.add(row['id'])
        if not isinstance(row['label'], str) or not row['label'].strip() or not isinstance(row['query'], str):
            raise ValueError('Node identity/query must be text')
        row['query'] = query_key(row['query'])
        if not row['query'] or '.' in row['query'] or len(row['query']) > 120:
            raise ValueError('Use one short query phrase per node')
        if row['role'] not in ('object', 'floor', 'ground', 'wall', 'ceiling') or not isinstance(row['orientation_check'], bool):
            raise ValueError('Invalid role/orientation request')
        if 'has_attached' in row and not isinstance(row['has_attached'], bool):
            raise ValueError('has_attached must be boolean')
        box = row['bbox_xyxy']
        if box is not None:
            if not isinstance(box, list) or len(box) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in box) or box[0] >= box[2] or box[1] >= box[3]:
                raise ValueError('Invalid normalized inventory bbox')
    if out['anchor_id'] is not None and out['anchor_id'] not in ids:
        raise ValueError('Unknown inventory anchor')
    return out


def build_requests(inventory, selected):
    def queries(shell):
        return list(dict.fromkeys(n['query'] for n in inventory['nodes'] if (n['role'] != 'object') == shell))
    obj, shell = queries(False), queries(True)
    segmentation = {'mask_provider': selected['mask'], 'detector': selected['detector']}
    requests = []
    if obj:
        prompt = ' . '.join(obj)
        requests += [{'recipe': 'segment', 'provider': selected['mask'], 'detector': selected['detector'], 'prompt': prompt},
                     {'recipe': 'objects_spatial', **segmentation, 'prompt': prompt, 'mode': 'visible_geometry', 'provider': selected['geometry']}]
    else:
        requests.append({'recipe': 'geometry', 'provider': selected['geometry']})
    if shell:
        requests.append({'recipe': 'room_structure', **segmentation, 'prompt': ' . '.join(shell), 'provider': selected['geometry']})
    return requests


def make_worker(image, out, vision_python):
    base.stack_modules()
    from pipeline.bricks_worker import BricksWorker
    return BricksWorker(image, out, timeout=240, startup_timeout=150,
        command=[str(vision_python), str(base.STACK / 'scripts/perception_bricks_worker.py'), '--image', str(image), '--out', str(out)])


def adapt_measurements(image, report_path, inventory, selected, out):
    """Preserve raw labels/provider; canonical surface roles only aid geometry."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = read(Path(report_path))
    report = copy.deepcopy(raw)
    def role_for_label(label):
        key = query_key(label)
        exact = {n['role'] for n in inventory['nodes'] if n['query'] == key}
        if len(exact) == 1:
            return next(iter(exact))
        # Detectors may shorten "light wooden floor" to "floor". Canonicalize
        # only when the inventory supplies an unambiguous surface role.
        partial = {n['role'] for n in inventory['nodes'] if key and (key in n['query'] or n['query'] in key)}
        return next(iter(partial)) if len(partial) == 1 else None
    for result in report['results']:
        for key in ('masks', 'shell_masks'):
            for mask in result.get(key, []):
                original = mask.get('label', '')
                role = role_for_label(original)
                mask['source_query_label'] = original
                mask['surface_role'] = role
                if role in ('floor', 'ground', 'wall'):
                    mask['label'] = 'floor' if role in ('floor', 'ground') else 'wall'
    canonical = out / 'canonical_measurements.json'
    write(canonical, report)
    public, private = base.build_bundle(image, canonical, out)
    geometry_rows = [r for r in report['results'] if r.get('geometry_path') and r.get('status') == 'completed']
    status = geometry_rows[0].get('scale_status', 'unknown') if geometry_rows else 'unavailable'
    public.update(protocol=PROTOCOL, providers=selected, geometry_scale_status=status,
                  query_source='first_image_inventory', inventory_node_ids=[n['id'] for n in inventory['nodes']])
    private.update(geometry_provider=selected['geometry'], geometry_scale_status=status, providers=selected,
                   raw_report_path=str(Path(report_path).resolve()), raw_report_sha256=digest(Path(report_path)),
                   reference_sha256=digest(Path(image)))
    write(out / 'bundle.json', public)
    write(out / 'bundle_private.json', private)
    return public, private


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return intersection / max((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection, 1e-8)


def bind_inventory(inventory, bundle, private):
    """Provisional text/bbox assignment; C can correct it in the same call."""
    nodes = [{'id': n['id'], 'label': n['label'], 'candidates': []} for n in inventory['nodes']]
    candidates = bundle['candidates']
    if candidates:
        costs = np.full((len(nodes), len(candidates)), 100., float)
        for i, node in enumerate(inventory['nodes']):
            for j, candidate in enumerate(candidates):
                source = private['candidates'][candidate['id']]
                role = source.get('surface_role', 'object') or 'object'
                if (node['role'] == 'object') != (role == 'object'):
                    continue
                a, b = set(re.findall(r'\w+', node['query'])), set(re.findall(r'\w+', source.get('source_query_label', candidate['label']).lower()))
                overlap = len(a & b) / max(len(a | b), 1)
                box_overlap = iou(node['bbox_xyxy'], candidate['box']) if node['bbox_xyxy'] else 0
                costs[i, j] = 1 - box_overlap + .2 * (1 - overlap)
        ii, jj = linear_sum_assignment(costs)
        for i, j in zip(ii, jj):
            n, c = inventory['nodes'][i], candidates[j]
            if costs[i, j] >= 100:
                continue
            source = private['candidates'][c['id']]
            exact_query = query_key(source.get('source_query_label', c['label'])) == n['query']
            if (n['bbox_xyxy'] and iou(n['bbox_xyxy'], c['box']) > 0) or exact_query:
                nodes[i]['candidates'] = [c['id']]
    anchor = inventory['anchor_id'] or nodes[0]['id']
    return {'nodes': nodes, 'anchor_id': anchor}


def frame_packet(bundle, nodes):
    packet = base.spatial_packet(bundle, nodes)
    packet['source_scale_status'] = bundle.get('geometry_scale_status', 'unknown')
    packet['metric_scale_assumption']['source'] = 'legacy_height_prior_not_provider_measurement'
    return packet


def geometry_evidence(bundle, private, nodes):
    packet = frame_packet(bundle, nodes)
    origin = np.array(packet['relative_origin_xyz'])
    scale = packet['metric_scale_assumption']['scale_factor']
    camera = private['camera']
    T = np.asarray(camera['frame']['camera_to_relative']) if camera.get('frame') else None
    primary = []
    for p in camera.get('planes', []):
        row = {k: p.get(k) for k in ('plane_id', 'kind', 'normal_camera', 'point_camera', 'residual_p50', 'heldout_residual_p50', 'centroid_uv')}
        if T is not None:
            row['normal_relative'] = np.round(T[:3, :3] @ p['normal_camera'], 4).tolist()
            row['point_xyz_estimate'] = np.round((T[:3, :3] @ p['point_camera'] + T[:3, 3] - origin)*scale, 3).tolist()
        row['candidate_ids'] = [cid for cid, m in private['candidates'].items() if m['mask_path'] == p['mask_path']]
        row['bound_node_ids'] = [n['id'] for n in nodes['nodes'] if any(c in row['candidate_ids'] for c in n['candidates'])]
        row['label_status'] = 'provider_prediction_not_semantic_GT'
        primary.append(row)
    pairs = []
    for i, a in enumerate(primary):
        for b in primary[i+1:]:
            dot = np.dot(a['normal_camera'], b['normal_camera'])
            angle = float(np.degrees(np.arccos(np.clip(dot, -1, 1))))
            pairs.append({'planes': [a['plane_id'], b['plane_id']], 'normal_angle_deg': round(angle, 3),
                          'supplement_deg': round(180-angle, 3), 'interior_angle_status': 'requires_topology_confirmation'})
    raw = read(Path(private['raw_report_path']))
    fits = []
    for ri, result in enumerate(raw['results']):
        for pi, p in enumerate(result.get('planes', [])):
            fits.append({'id': f'fit_{ri}_{pi}', **{k: p.get(k) for k in ('instance_id', 'label', 'normal_camera', 'point_camera', 'residual', 'inlier_fraction')}})
    packet.update(evidence_id='reference_geometry', provider=bundle['providers']['geometry'],
        relative_frame_available=bool(camera.get('frame')),
        camera={k: camera.get(k) for k in ('status', 'K_pixels', 'image_size_wh', 'horizontal_fov_deg', 'limitations')},
        room={'primary_planes': primary, 'primary_plane_pairs': pairs, 'additional_plane_fits': fits,
              'frame_ground_plane_id': max((p for p in camera.get('planes', []) if p['kind']=='floor'), key=lambda p:p['visible_pixels'], default={}).get('plane_id'),
              'coordinate_frame': 'camera vectors explicitly named; relative vectors named separately',
              'limits': ['Independent plane predictions; no forced rectangular room or metric GT']})
    return packet


def candidate_geometry(bundle, frame):
    origin = np.asarray(frame['relative_origin_xyz'])
    scale = frame['metric_scale_assumption']['scale_factor']
    out = []
    for c in bundle['candidates']:
        row = {k: c[k] for k in ('id', 'label', 'box')}
        if c.get('visible_relative'):
            q = (np.array(c['visible_relative']) - origin) * scale
            row.update(visible_center_xyz=np.round(q[1], 3).tolist(), visible_bounds_xyz=np.round(q[[0, 2]], 3).tolist())
        out.append(row)
    return out


def frame_hash(private):
    return hashlib.sha256(base.packed(private['camera'].get('frame')).encode()).hexdigest()


def cached_pose(path, image_hash, private, nodes, frame):
    """Explicit cache only; no blind reuse across providers/frames/images."""
    if not path:
        return None
    data = read(Path(path))
    provenance = data.get('provenance', {}) if isinstance(data, dict) else {}
    expected = {'reference_sha256': image_hash, 'geometry_provider': private['geometry_provider'],
                'geometry_sha256': digest(Path(private['geometry'])) if private['geometry'] else None,
                'frame_sha256': frame_hash(private)}
    if not all(provenance.get(k) == v for k, v in expected.items()):
        return None
    mask_to_id = {digest(Path(private['candidates'][n['candidates'][0]]['mask_path'])): n['id'] for n in nodes['nodes'] if n['candidates']}
    result = []
    for row in data.get('nodes', []):
        iid = mask_to_id.get(row.get('mask_sha256'))
        if iid is None:
            continue
        item = copy.deepcopy(row)
        item['instance_id'] = iid
        if row.get('anchor_xyz') is not None:
            item['anchor_xyz_estimate'] = np.round((np.array(row['anchor_xyz']) - frame['relative_origin_xyz'])*frame['metric_scale_assumption']['scale_factor'], 3).tolist()
        item['source_frame'] = 'predicted_floor_camera_relative'
        item['anchor_estimate_frame'] = 'layout_input_frame_with_disclosed_scale_prior'
        result.append(item)
    return result or None


def orientation_crops(image, inventory, folder):
    folder.mkdir(parents=True, exist_ok=True)
    ids, paths = [], []
    with Image.open(image) as im:
        w, h = im.size
        for n in inventory['nodes']:
            if not n['orientation_check']:
                continue
            ids.append(n['id'])
            if n['bbox_xyxy']:
                box = [int(v*(w if i%2 == 0 else h)) for i, v in enumerate(n['bbox_xyxy'])]
                path = folder / f'{len(paths):02d}.jpg'
                im.crop(box).convert('RGB').save(path, quality=94)
                paths.append({'node_id': n['id'], 'path': str(path)})
    write(folder / 'manifest.json', paths)
    return ids, paths


def context_crops(image, inventory, folder):
    """A chooses attached hosts; no hard-coded furniture vocabulary here."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = [n for n in inventory['nodes'] if n['role'] == 'object' and n['bbox_xyxy']]
    rows.sort(key=lambda n: (n.get('has_attached', False),
                             (n['bbox_xyxy'][2]-n['bbox_xyxy'][0])*(n['bbox_xyxy'][3]-n['bbox_xyxy'][1])), reverse=True)
    result = []
    with Image.open(image) as im:
        w, h = im.size
        for n in rows[:4]:
            b = n['bbox_xyxy']
            dx, dy = (b[2]-b[0])*.08, (b[3]-b[1])
            box = [max(0, b[0]-dx), max(0, b[1]-dy*.35), min(1, b[2]+dx), min(1, b[3]+dy*.1)]
            path = folder / f'{len(result):02d}.jpg'
            im.crop([int(v*(w if i%2 == 0 else h)) for i,v in enumerate(box)]).convert('RGB').save(path, quality=94)
            result.append({'node_id': n['id'], 'path': str(path)})
    write(folder / 'manifest.json', result)
    return [Path(r['path']) for r in result]


def publish_inventory(image, inventory, folder, selected, started, *, background=None):
    """Usable crops/IDs before geometry; Creator selection remains with host."""
    crop_dir = folder / 'inventory_crops'
    crop_dir.mkdir(exist_ok=True)
    rows = []
    with Image.open(image) as im:
        w, h = im.size
        for i, node in enumerate(inventory['nodes']):
            row = dict(node)
            row['crop_path'] = None
            b = node['bbox_xyxy']
            if node['role'] == 'object' and b:
                path = crop_dir / f'{i:03d}.jpg'
                dx, height = (b[2]-b[0])*.08, b[3]-b[1]
                box = [max(0,b[0]-dx), max(0,b[1]-height*(.35 if node.get('has_attached') else .08)),
                       min(1,b[2]+dx), min(1,b[3]+height*.1)]
                pixels = [round(v*(w if j%2 == 0 else h)) for j,v in enumerate(box)]
                pixels[2], pixels[3] = max(pixels[0]+1,pixels[2]), max(pixels[1]+1,pixels[3])
                im.crop(pixels).convert('RGB').save(path, quality=94)
                row['crop_path'] = str(path)
            rows.append(row)
    packet = {'protocol': PROTOCOL, 'status': 'inventory_ready', 'epoch': time.time(),
              'inventory_seconds': time.time()-started, 'nodes': rows,
              'anchor_id': inventory['anchor_id'], 'reference_path': str(image),
              'providers': selected, 'full_result_status': 'running',
              'layout_status': 'not_ready', 'creator_dispatch_owner': 'main_agent'}
    if background:
        packet.update(background)
    write(folder / 'inventory_ready.json', packet)
    return packet


def apply_binding_updates(nodes, updates, bundle):
    out = copy.deepcopy(nodes)
    known = {c['id'] for c in bundle['candidates']}
    ids = {n['id'] for n in out['nodes']}
    if set(updates) - ids:
        raise ValueError('Binding update references unknown node')
    for n in out['nodes']:
        if n['id'] in updates:
            cid = updates[n['id']]
            if cid is not None and cid not in known:
                raise ValueError('Binding update references unknown candidate')
            n['candidates'] = [cid] if cid else []
    claimed = [n['candidates'][0] for n in out['nodes'] if n['candidates']]
    if len(claimed) != len(set(claimed)):
        raise ValueError('Two nodes claim the same primary mask')
    return out


def pose_delivery(sidecar, final_nodes, private, folder, layout_frame=None):
    """Associate SAM3D by actual source mask, including corrected bindings."""
    if not sidecar or not sidecar.get('request', {}).get('reference', {}).get('sam3d_path'):
        return sidecar, {'status': 'unavailable', 'nodes': []}
    data = read(Path(sidecar['request']['reference']['sam3d_path']))
    mask_to_id = {private['candidates'][n['candidates'][0]]['mask_path']: n['id'] for n in final_nodes['nodes'] if n['candidates']}
    measured, compact = [], []
    for job in data.get('jobs', []):
        retained = []
        for node in job['nodes']:
            iid = mask_to_id.get(node.get('mask_path'))
            if iid is None:
                continue
            row = copy.deepcopy(node)
            row['instance_id'] = iid
            row['association_basis'] = 'final_mask_binding'
            retained.append(row)
            measured.append(iid)
            compact.append({k: row.get(k) for k in ('instance_id', 'anchor_xyz', 'axis_yaws_deg', 'yaw_deg', 'front_status', 'front_evidence', 'overlay_path')})
            compact[-1]['mask_sha256'] = digest(Path(row['mask_path']))
            compact[-1]['anchor_frame'] = 'predicted_floor_camera_relative; units=relative_prediction'
            if layout_frame and row.get('anchor_xyz') is not None:
                compact[-1]['anchor_xyz_layout_estimate'] = np.round((np.array(row['anchor_xyz'])-layout_frame['relative_origin_xyz'])*layout_frame['metric_scale_assumption']['scale_factor'],3).tolist()
                compact[-1]['layout_anchor_basis'] = 'same disclosed origin/scale prior as layout input; not a required scene transform'
        job['nodes'] = retained
    dest = folder / 'reference3d_delivered.json'
    write(dest, data)
    out = copy.deepcopy(sidecar)
    out['request']['reference']['sam3d_path'] = str(dest)
    out['request']['orientation_asset_ids'] = measured
    out['request']['current']['seating_ids'] = [i for i in out['request']['current'].get('seating_ids', []) if i in measured]
    out['pose_coverage']['measured_ids'] = measured
    out['pose_coverage']['unmapped_major_ids'] = [i for i in out['pose_coverage'].get('requested_ids', []) if i not in measured]
    out['pose_coverage']['association_basis'] = 'final_confirmed_mask_binding'
    return out, {'status': 'ready' if measured else 'unavailable', 'nodes': compact,
        'provenance': {'reference_sha256': private['reference_sha256'], 'geometry_provider': private['geometry_provider'],
                       'geometry_sha256': digest(Path(private['geometry'])) if private['geometry'] else None,
                       'frame_sha256': frame_hash(private)},
        'limitations': ['Canonical axes/coarse back-height cues are not confirmed semantic fronts; no automatic mesh rotation']}


def run_pipeline(image, folder, config, *, selected=None, model=None, effort=None, with_sam=None,
                 worker_factory=make_worker, call=base.api_call, planning_mode=None, provider_constraints=None,
                 scale_reference=None):
    mode = planning_mode or config['perception'].get('planning_mode', 'fixed')
    if mode not in ('fixed', 'bounded', 'single_chain_3stage', 'subagent_chain'):
        raise ValueError('Unknown Perception planning mode')
    cfg = config['perception']
    if mode in ('subagent_chain', 'bounded') and cfg.get('expert_chain', {}).get('enabled'):
        from native3d.perception.routing import run
        return run(image, folder, config, selected=selected or providers(cfg),
                   model=model or cfg['model'], effort=effort or cfg['reasoning_effort'],
                   worker_factory=worker_factory, call=call, constraints=provider_constraints or {},
                   planning_mode_label=mode, scale_reference=scale_reference)
    if mode == 'subagent_chain':
        from native3d.perception.chains.default import run
        cfg = config['perception']
        return run(image, folder, config, selected=selected or providers(cfg),
                   model=model or cfg['model'], effort=effort or cfg['reasoning_effort'],
                   with_sam=cfg.get('pose_enabled', False) if with_sam is None else with_sam,
                   worker_factory=worker_factory, call=call, constraints=provider_constraints,
                   scale_reference=scale_reference)
    if mode == 'single_chain_3stage':
        from native3d.perception.chains.single_chain import run
        cfg = config['perception']
        return run(image, folder, config, selected=selected or providers(cfg),
                   model=model or cfg['model'], effort=effort or cfg['reasoning_effort'],
                   with_sam=cfg.get('pose_enabled', False) if with_sam is None else with_sam,
                   worker_factory=worker_factory, call=call, constraints=provider_constraints,
                   scale_reference=scale_reference)
    if mode == 'bounded':
        from native3d.perception.chains.bounded import run
        cfg = config['perception']
        return run(image, folder, config, selected=selected or providers(cfg),
                   model=model or cfg['model'], effort=effort or cfg['reasoning_effort'],
                   with_sam=cfg.get('pose_enabled', True) if with_sam is None else with_sam,
                   worker_factory=worker_factory, call=call, constraints=provider_constraints)
    image, folder = Path(image).resolve(), Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copy2(image, folder / 'reference.png')
    image = folder / 'reference.png'
    cfg = config['perception']
    selected = selected or providers(cfg)
    model, effort = model or cfg['model'], effort or cfg['reasoning_effort']
    with_sam = cfg.get('pose_enabled', True) if with_sam is None else with_sam
    started, clock = time.time(), time.perf_counter()
    write(folder / 'invocation.json', {'protocol': PROTOCOL, 'model': model, 'effort': effort, 'providers': selected,
        'reference_sha256': digest(image), 'entry_epoch': started, 'query_source': 'image_inventory',
        'layout_policy': 'advisory; main agent may revise or build its own assets; no required reference_to_world or pose application'})
    def event(stage, **fields):
        write(folder / 'progress.json', {'stage': stage, 'epoch': time.time(), 'elapsed_seconds': time.perf_counter()-clock, **fields})
    vision_python = cfg.get('vision_python') or sys.executable
    worker = worker_factory(image, folder / 'inference', vision_python)
    kwargs = {'model': model, 'effort': effort}
    with ThreadPoolExecutor(max_workers=2) as prep:
        warm = prep.submit(worker.start)
        try:
            event('inventory')
            inventory = validate_inventory(call(cfg, 'inventory', INVENTORY_PROMPT,
                {'image_only': True, 'query_vocabulary': 'derive_from_this_image'}, [image], folder / 'inventory', **kwargs))
            write(folder / 'inventory.json', inventory)
            crops = context_crops(image, inventory, folder / 'host_crops')
            publish_inventory(image, inventory, folder, selected, started)
            requests = build_requests(inventory, selected)
            write(folder / 'requests.json', requests)
            warm.result()
            event('bricks', node_count=len(inventory['nodes']))
            t = time.perf_counter()
            from native3d.creator.generation.local_mesh import LocalGPUQueue, MeshDeadline
            from native3d.creator.local import process_identity
            gpu_path = cfg.get('gpu_lock_path') or config.get('generation', {}).get('trellis', {}).get('gpu_lock_path')
            from contextlib import nullcontext
            gpu_clock = time.perf_counter()
            admission = LocalGPUQueue(gpu_path).slot(MeshDeadline(cfg.get('gpu_timeout_seconds', 900)), 'perception_bricks:'+str(folder)) if gpu_path else nullcontext()
            with admission as lease:
                gpu_wait = time.perf_counter()-gpu_clock
                proc = getattr(worker, 'proc', None)
                if lease and proc:
                    lease.update(child={'pid':proc.pid,'birth':process_identity(proc.pid)}, stage='perception_bricks')
                try:
                    value = worker.run(requests)
                finally:
                    # CUDA models must be gone before TRELLIS/SAM3D admission.
                    worker.close()
            raw = folder / 'measurements.json'
            write(raw, value['packet'])
            write(folder / 'bricks_timing.json', {'wall_seconds': time.perf_counter()-t, 'startup': worker.ready,
                  'transport': value['transport'], 'gpu_queue_seconds': gpu_wait, 'new_model_nodes': value.get('new_model_nodes', [])})
        finally:
            # A failed inventory can leave startup in progress; wait for that owned
            # startup before closing so it cannot create a late orphan worker.
            try:
                warm.result()
            finally:
                worker.close()
    event('evidence_preparation')
    bundle_dir = folder / 'evidence'
    bundle, private = adapt_measurements(image, raw, inventory, selected, bundle_dir)
    nodes = bind_inventory(inventory, bundle, private)
    write(folder / 'provisional_bindings.json', nodes)
    geometry = geometry_evidence(bundle, private, nodes)
    candidates = candidate_geometry(bundle, geometry)
    # Avoid duplicating the same geometry in node rows and candidate rows.
    layout_geometry = {k: v for k, v in geometry.items() if k != 'nodes'}
    layout_geometry['candidate_measurements'] = candidates
    poses = cached_pose(cfg.get('reference_pose_cache'), digest(image), private, nodes, geometry)
    if poses:
        layout_geometry['cached_sam3d'] = poses
    write(folder / 'layout_input_evidence.json', layout_geometry)
    front_ids, fronts = orientation_crops(image, inventory, folder / 'orientation_crops')
    geometry_images = []
    if private['geometry']:
        depth = Path(private['geometry']).with_name(selected['geometry'] + '_depth.png')
        if depth.exists():
            geometry_images.append(depth)
    if private['camera'].get('evidence_path'):
        geometry_images.append(Path(private['camera']['evidence_path']))
    event('parallel_semantics')
    pose_future = None
    with ThreadPoolExecutor(max_workers=4) as pool:
        if with_sam:
            geom_cfg = {**config.get('verification', {}).get('geometry_tools', {}),
                        'allow_auto_geometry': False, 'explicit_only': True, 'geometry_provider': selected['geometry']}
            if gpu_path:
                geom_cfg['gpu_lock_path'] = gpu_path
            pose_future = pool.submit(base.prepare_bound_sidecar, nodes, bundle_dir, folder / 'reference3d', geom_cfg)
        b = pool.submit(call, cfg, 'assets', base.ASSET_PROMPT, {**nodes,
            'host_crop_order': [r['node_id'] for r in read(folder / 'host_crops/manifest.json')]}, [image, *crops], folder / 'assets', **kwargs)
        c = pool.submit(call, cfg, 'spatial', LAYOUT_PROMPT, {'identities': nodes, 'geometry': layout_geometry,
            'binding_status': 'provisional; confirm against candidate overlay',
            'provided_evidence': ['reference_geometry', 'camera', 'room_planes'] + (['cached_sam3d'] if poses else [])},
            [image, bundle_dir / 'candidates.jpg', *geometry_images], folder / 'spatial', **kwargs)
        d = pool.submit(call, cfg, 'fronts', FRONT_PROMPT,
            {'card_node_order': front_ids, 'crop_node_order': [r['node_id'] for r in fronts],
             'possible_target_nodes': [{'id': n['id'], 'label': n['label']} for n in inventory['nodes']]},
            [image, *[Path(r['path']) for r in fronts]], folder / 'fronts', **kwargs) if front_ids else None
        assets, spatial = b.result(), c.result()
        if set(assets) != {'assets'} or set(spatial)-{'scene_graph', 'layout', 'bindings', 'layout_sources'}:
            raise ValueError('Unexpected specialist fields')
        final_nodes = apply_binding_updates(nodes, spatial.get('bindings', {}), bundle)
        space = {k: spatial[k] for k in ('scene_graph', 'layout')}
        if d:
            space = base.apply_front_targets(space, d.result(), front_ids)
        result = base.merge_result(assets['assets'], space, final_nodes)
        from .reference_bricks import publish_geometry_context
        publish_geometry_context(folder,private)
        write(folder / 'perception.json', result)
        core_seconds = time.perf_counter()-clock
        write(folder / 'core_ready.json', {'submission_accepted': True, 'core_seconds': core_seconds,
                                         'reference3d_status': 'running' if pose_future and not pose_future.done() else 'awaiting_delivery' if pose_future else 'disabled'})
        sidecar_error = None
        try:
            sidecar = pose_future.result() if pose_future else None
        except Exception as exc:
            sidecar, sidecar_error = None, type(exc).__name__
            import traceback
            write(folder/'reference3d_failure.json',{'error_type':sidecar_error,
                'error':str(exc),'traceback':traceback.format_exc()})
    delivered, pose_card = pose_delivery(sidecar, final_nodes, private, folder, geometry)
    if delivered and delivered.get('request'):
        write(folder / 'geometry3d_request.json', delivered)
    if sidecar_error:
        pose_card['error_type'] = sidecar_error
    write(folder / 'reference_pose_cache.json', pose_card)
    bindings = {n['id']: private['candidates'][n['candidates'][0]]['mask_path'] for n in final_nodes['nodes'] if n['candidates']}
    write(folder / 'reference_mask_bindings.json', bindings)
    write(folder / 'bindings_audit.json', final_nodes)
    report_sources = spatial.get('layout_sources', {})
    final_geometry = copy.deepcopy(geometry)
    candidate_rows = {r['id']:r for r in candidate_geometry(bundle,geometry)}
    final_geometry['nodes'] = [{'id':n['id'], **{k:v for k,v in candidate_rows.get(n['candidates'][0],{}).items() if k.startswith('visible_')}}
                               if n['candidates'] else {'id':n['id']} for n in final_nodes['nodes']]
    for plane in final_geometry['room']['primary_planes']:
        plane['bound_node_ids'] = [n['id'] for n in final_nodes['nodes'] if any(c in plane['candidate_ids'] for c in n['candidates'])]
    evidence = {'protocol': PROTOCOL, 'providers': selected, 'reference_sha256': digest(image),
        'layout_is_advisory': True, 'geometry': final_geometry,
        'node_measurements': candidate_geometry(bundle, geometry), 'bindings': final_nodes,
        'sam3d': pose_card, 'images': [str(p) for p in geometry_images],
        'candidate_overlay_path': str(bundle_dir/'candidates.jpg'),
        'detail_crop_manifest': str(folder/'host_crops/manifest.json'),
        'orientation_semantics_ref': str(folder/'fronts/result.json') if d else None,
        'layout_input_evidence': str(folder / 'layout_input_evidence.json'),
        'layout_received_fresh_sam3d': False, 'layout_received_cached_sam3d': bool(poses),
        'model_reported_layout_sources': report_sources,
        'raw_measurements_ref': str(raw),
        'coverage': {'node_ids': [n['id'] for n in inventory['nodes']], 'mask_bound_node_ids': list(bindings),
                     'sam3d_measured_node_ids': [r['instance_id'] for r in pose_card.get('nodes', [])],
                     'sam3d_unmeasured_node_ids': [n['id'] for n in inventory['nodes'] if n['id'] not in {r['instance_id'] for r in pose_card.get('nodes', [])}]},
        'limitations': ['Layout is a suggestion; main agent chooses construction and may revise it',
                       'Fresh SAM3D ran in parallel and was not consumed by the layout API',
                       'Visible extents, scale assumptions and semantic target estimates are not metric/pose GT']}
    write(folder / 'perception_evidence.json', evidence)
    usage = {'input_tokens': 0, 'cached_input_tokens': 0, 'output_tokens': 0, 'reasoning_tokens': 0}
    calls = []
    for role in ('inventory', 'assets', 'spatial', 'fronts'):
        record = read(folder / role / 'telemetry.json')
        if not record:
            continue
        calls.append(record)
        u = record.get('usage', {})
        for key, amount in [('input_tokens', u.get('input_tokens', 0)), ('cached_input_tokens', u.get('input_tokens_details', {}).get('cached_tokens', 0)),
                            ('output_tokens', u.get('output_tokens', 0)), ('reasoning_tokens', u.get('output_tokens_details', {}).get('reasoning_tokens', 0))]:
            usage[key] += amount
    receipt = {'submission_accepted': True, 'protocol': PROTOCOL, 'status': 'completed' if pose_card.get('status') == 'ready' or not with_sam else 'partial',
        'inventory_ready_epoch': read(folder / 'inventory_ready.json')['epoch'],
        'inventory_seconds': read(folder / 'inventory_ready.json')['inventory_seconds'],
        'report_path': str(folder / 'perception.json'), 'evidence_ref': str(folder / 'perception_evidence.json'),
        'geometry3d_ref': str(folder / 'geometry3d_request.json') if delivered and delivered.get('request') else None,
        'reference3d_status': pose_card.get('status') if with_sam else 'disabled', 'providers': selected,
        'model': model, 'effort': effort, 'api_calls': len(calls), 'usage': usage, 'node_count': len(result['assets']),
        'core_seconds': core_seconds, 'wall_seconds': time.perf_counter()-clock,
        'camera_summary': geometry['camera'], 'room_primary_plane_count': len(geometry['room']['primary_planes']),
        'layout_policy': 'advisory; no scene edits or mandatory pose application'}
    write(folder / 'receipt.json', receipt)
    write(folder / 'run_summary.json', {**receipt, 'entry_epoch': started, 'exit_epoch': time.time(), 'calls': calls})
    event('completed', reference3d_status=receipt['reference3d_status'])
    return receipt


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--folder', type=Path, required=True)
    p.add_argument('--geometry-provider', choices=GEOMETRY_PROVIDERS)
    p.add_argument('--mask-provider', choices=MASK_PROVIDERS)
    p.add_argument('--detector-provider', choices=DETECTOR_PROVIDERS)
    p.add_argument('--model')
    from native3d.config import config_path, load_config
    p.add_argument('--config',type=Path,default=config_path())
    p.add_argument('--effort', choices=['low','medium', 'high'])
    p.add_argument('--no-pose', action='store_true')
    p.add_argument('--planning-mode', choices=['fixed', 'bounded', 'single_chain_3stage', 'subagent_chain'])
    p.add_argument('--chain-selection', choices=['recommended','explicit','auto'])
    p.add_argument('--chain-template', choices=['camera0_constrained_3stage','bounded_hq'])
    p.add_argument('--chain-attempts', type=int, choices=[1, 2])
    args = p.parse_args()
    config = load_config(args.config)
    from native3d.dependencies import apply_backend
    apply_backend(config)
    if args.chain_attempts is not None and (args.planning_mode or config['perception'].get('planning_mode','fixed')) != 'bounded':
        p.error('--chain-attempts requires bounded planning')
    selected = providers(config['perception'])
    constraints = dict(config.get('mathes',{}).get('perception_choice',{}))
    selected.update(constraints)
    for k in ('geometry', 'mask', 'detector'):
        value = getattr(args, k + '_provider')
        if value:
            selected[k] = value
            constraints[k] = value
    if args.chain_selection or args.chain_template or constraints or config['perception'].get('expert_chain'):
        from native3d.perception.routing import configure
        configure(config['perception'], args.planning_mode or config['perception'].get('planning_mode','fixed'), args, constraints)
        expert=config['perception'].get('expert_chain',{})
        if 'mathes' in config and expert.get('selection')=='auto':
            enabled=set(config['mathes']['install'])|{'vlm_detect'}
            options={'geometry':['moge2','vggt','da3_small'],'mask':['sam2','sam3'],
                     'detector':['vlm_detect','dino','yolo_world']}
            allowed=expert.get('available',{})
            expert['available']={k:[x for x in values if x in enabled and x in allowed.get(k,values)]
                                 for k,values in options.items()}
    if args.chain_attempts is not None:
        config['perception'].setdefault('bounded_subagent', {})['max_attempts'] = args.chain_attempts
    try:
        result = run_pipeline(args.image, args.folder, config, selected=selected,
                              model=args.model, effort=args.effort, with_sam=False if args.no_pose else None,
                              planning_mode=args.planning_mode, provider_constraints=constraints)
    except Exception as exc:
        if args.folder.exists():
            write(args.folder / 'failure.json', {'status': 'failed', 'error_type': type(exc).__name__,
                                                'stage': read(args.folder / 'progress.json', {}).get('stage')})
        raise
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
