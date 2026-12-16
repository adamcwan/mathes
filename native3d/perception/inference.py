"""Shared Perception evidence, model requests and scene-graph assembly."""
from __future__ import annotations

import base64
import io
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from native3d.runtime.storage import read, write, digest

VERSION = 'fixed_perception_v5_semantic_target_front'
from native3d.dependencies import BACKEND as STACK


def stack_modules():
    if str(STACK) not in sys.path:
        sys.path.insert(0, str(STACK))
    from pipeline.camera_fit import reference_camera
    from pipeline.node_assets import normalize_node_assets
    return reference_camera, normalize_node_assets


def packed(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def unique_json(text):
    def pairs(rows):
        out = {}
        for key, value in rows:
            if key in out:
                raise ValueError('Duplicate JSON key: ' + key)
            out[key] = value
        return out
    return json.loads(text, object_pairs_hook=pairs)


def unit_yaw(vector):
    if vector is None:
        return None
    if not isinstance(vector, list) or len(vector) != 2:
        raise ValueError('front_xy/axis_xy must be a two-component vector or null')
    if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in vector):
        raise ValueError('Nonfinite direction')
    x, y = vector
    if math.hypot(x, y) < 1e-5:
        raise ValueError('A zero vector is not an orientation')
    return round((math.degrees(math.atan2(-x, y)) + 180) % 360 - 180, 3)


def canonical_layout(layout):
    out = {}
    for iid, row in layout.items():
        if row is None:
            out[iid] = None
            continue
        row = dict(row)
        # Models choose a visible semantic front; Harness only converts its axis.
        for key in ('front_xy', 'axis_xy'):
            if key in row:
                if 'yaw_deg' in row:
                    raise ValueError('Do not supply two orientation conventions')
                row['yaw_deg'] = unit_yaw(row.pop(key))
        size = row.get('size_wdh')
        if size is not None and (len(size) != 3 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in size)):
            raise ValueError('Full asset dimensions must be positive finite estimates')
        out[iid] = row
    return out


def build_bundle(image, evidence_report, out):
    """Only raw brick measurements enter here, never a previous LLM report."""
    start = time.perf_counter()
    image, evidence_report, out = Path(image), Path(evidence_report), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = read(evidence_report)
    original = Image.open(image).convert('RGB')
    masks = []
    geometry = None
    for result in report['results']:
        if result.get('geometry_path'):
            candidate = Path(result['geometry_path'])
            if geometry and geometry != candidate:
                raise ValueError('This flow requires one shared geometry provider')
            geometry = candidate
        for key in ('masks', 'shell_masks'):
            masks.extend(result.get(key, []))
    # Exact file identity only. Overlapping objects are not automatically merged.
    masks = list({str(Path(row['mask_path']).resolve()): row for row in masks}.values())
    reference_camera, _ = stack_modules()
    camera = reference_camera(image, geometry, masks, out / 'camera') if geometry else {'frame': None, 'status': 'unavailable'}
    T = np.asarray(camera['frame']['camera_to_relative']) if camera.get('frame') else None
    points = valid = None
    if geometry:
        with np.load(geometry) as data:
            points, valid = data['points_camera'], data['valid_mask']
    preview = original.copy()
    draw = ImageDraw.Draw(preview)
    try:
        font = ImageFont.truetype('arial.ttf', 20)
    except OSError:
        font = ImageFont.load_default()
    rows, private = [], {}
    for n, row in enumerate(masks):
        cid = f'c{n:02d}'
        mask_image = Image.open(row['mask_path']).convert('L')
        box = row.get('bbox_xyxy')
        if box is None:
            box = mask_image.getbbox()
            if box is None:
                continue
            box = [box[i] / mask_image.size[i % 2] for i in range(4)]
        public = {'id': cid, 'label': row.get('label', ''), 'box': [round(v, 3) for v in box]}
        private[cid] = {**row, 'source_report': str(evidence_report.resolve())}
        if points is not None and T is not None:
            h, w = valid.shape
            mask = np.asarray(mask_image.resize((w, h), Image.Resampling.NEAREST)) > 0
            samples = points[mask & valid]
            samples = samples[np.isfinite(samples).all(axis=1)]
            if len(samples) >= 30:
                samples = samples @ T[:3, :3].T + T[:3, 3]
                q = np.quantile(samples, [.1, .5, .9], axis=0)
                public['visible_relative'] = np.round(q, 3).tolist()
                private[cid]['sample_count'] = len(samples)
        rows.append(public)
        # Shell boxes obscure objects; still labelled, with thin grey outlines.
        color = '#666666' if row.get('label') in ('wall', 'floor') else '#ff1654'
        xy = [int(box[i] * original.size[i % 2]) for i in range(4)]
        draw.rectangle(xy, outline=color, width=2)
        x, y = xy[0], min(xy[1] + n % 3 * 18, original.height - 25)
        draw.rectangle([x, y, x + 45, y + 23], fill='white')
        draw.text((x, y), cid, fill=color, font=font)
    preview.save(out / 'candidates.jpg', quality=92)
    # Fixed tiles, derived from image alone; no old selected crop coordinates.
    tiles = Image.new('RGB', (1024, 1024), 'white')
    w, h = original.size
    for i, box in enumerate([(0, 0, .62, .57), (.38, 0, 1, .68), (0, .4, .64, 1), (.36, .4, 1, 1)]):
        crop = original.crop([int(box[j] * (w if j % 2 == 0 else h)) for j in range(4)])
        crop.thumbnail((512, 512))
        tiles.paste(crop, (i % 2 * 512, i // 2 * 512))
    tiles.save(out / 'details.jpg', quality=93)
    public = {'version': VERSION, 'reference_sha256': digest(image), 'candidates': rows,
              'frame': {'axes': '+X=image-left,+Y=toward-camera,Z=up', 'units': 'relative_prediction'},
              'camera': {'status': camera['status'], 'fov_deg': round(camera['horizontal_fov_deg'], 3) if camera.get('horizontal_fov_deg') else None},
              'limits': ['visible_relative=[p10,median,p90] of VISIBLE points in one floor-relative frame; not full object bounds or bottom centres',
                         'Scale, depth and intrinsics are predictions; no metric GT or semantic fronts',
                         'Candidate IDs are globally stable in this packet; aliases/occlusion may duplicate or miss assets']}
    private_data = {'image': str(image.resolve()), 'geometry': str(geometry.resolve()) if geometry else None,
                    'candidates': private, 'camera': camera,
                    'source_report_sha256': digest(evidence_report)}
    write(out / 'bundle.json', public)
    write(out / 'bundle_private.json', private_data)
    write(out / 'preparation.json', {'wall_seconds': time.perf_counter() - start,
                                   'public_text_characters': len(packed(public)), 'candidate_count': len(rows)})
    return public, private_data


COMMON = '''You are a reference-image Perception module. Base decisions strictly on the supplied image, candidate indices, and tool evidence; do not model, write process prose, explanatory reports, or tool plans; output only one valid JSON.
Complete assets differ from visible tool surfaces; keep occluded regions as rough estimates or null, and never treat predicted values as GT.
Candidates are not assets: duplicate masks may bind to one node, and undetected visible assets must still be included. Major independent furniture/chairs/lamps/rugs/room planes are nodes; tabletop/cabinet items, wall art, and curtains attach to their host rather than splitting leaves, drawers, or shelves.
One sentence per asset; never merge separate similar physical items into one node; all IDs unique. Never fabricate measurements or forced fronts.
'''
ASSETS = '''assets={node_id:{description:one_sentence,attached:{attached_id:one_sentence_or_recursive_description_attached}}}. Nodes without attached props may use a plain sentence. Attached IDs are globally unique and described once; nesting expresses tray->mug. Cover visible small props without splitting individual fruits; never emit layout or graph for attached props.
'''
SPACE = '''scene_graph uses node IDs only and returns a few key triples [a,relation,b]; do not enumerate all pairs or emit between.
layout uses node IDs only: {id:{position_xyz:[x,y,z]_or_null,size_wdh:[w,d,h]_or_null,front_xy:[x,y]_or_null}}.
position is bottom center, +X=image left, +Y=toward reference camera, +Z=up; width/depth/height follow local object axes.
The harness already performed frame and scale conversion—do not recompute matrices, radians, yaw, or re-copy raw stats.
front_xy is your horizontal semantic front vector from the image (harness converts to yaw); provide it when doors, chair seat opening, sofa approach, or screens have a clear front; never assume all chairs face tables. Symmetric or unclear objects use null. For geometric orientation of rectangular rugs/walls use axis_xy (local +Y) instead of front_xy, never both.
Round numbers to <=3 decimals. Give rough full-asset dimensions, never visible-only point extents. Refine draft positions instead of forcing occluded objects to visible point-cloud centers. Camera perspective skews projected arrows—do not copy 2D image arrows as world fronts.
'''
ASSET_PROMPT = COMMON + ASSETS + '''This call fills assets for the given nodes only; do not add/delete/rename nodes or emit coordinates, graph, or numeric fronts. Inspect attached props carefully and state clear fronts relative to the host. Output {assets:...}.
Check actual silhouettes and materials of prominent props from host crops without substituting common-object priors; describe uncertain items conservatively without confusing trays, stacked books, or cups by color alone. Preserve nesting when a support tray is visible and never add unseen utensils.
Before describing cabinet functional structure, verify divider lines and handles to distinguish drawers from doors; when unclear, describe only visible panels.
'''
SPACE_PROMPT = COMMON + SPACE + '''This call handles spatial layout and scene_graph for the given nodes only; do not add nodes or asset lists. Output {scene_graph:...,layout:...}.
scene_graph must not list only on: retain key left/right/front/back/against edges; include facing only with clear visual evidence, never by furniture stereotype. Judge all directed nodes including appliances/vacuums, checking crops for small objects.
'''
TARGET_FRONT_PROMPT = COMMON + '''This call judges semantic front target alignment for given seating/sofa nodes only—no coordinates, angles, or vectors.
Each numbered crop matches card_node_order; inspect seat opening and functional centerline alongside the full image (outer backrest is not the front).
If the visible functional axis clearly aims at a given node's center, return alignment="centered" and target_id (harness computes yaw from positions). If roughly angled/offset toward a target, return alignment="roughly_toward" without claiming centered; if front or target is occluded/unclear, return "uncertain" and null.
Never assume all chairs face tables or fabricate symmetry. Inspect each seating item individually.
Output {fronts:{seat_node_id:{alignment:"centered"|"roughly_toward"|"uncertain",target_id:given_node_id_or_null,cue:visual_cue_under_40_chars}}}, with no numeric angles or reports.
'''


def spatial_packet(bundle, nodes):
    """Deterministic coordinate origin and disclosed scale hypothesis, not GT."""
    by_id = {r['id']: r for r in bundle['candidates']}
    anchor = next(n for n in nodes['nodes'] if n['id'] == nodes['anchor_id'])
    samples = [by_id[c]['visible_relative'] for c in anchor['candidates'] if by_id[c].get('visible_relative')]
    origin = np.median([s[1] for s in samples], axis=0) if samples else np.zeros(3)
    origin[2] = 0
    # Generic explicit convention, not scene-specific GT. Model may revise it.
    expected_h = .75 if any(w in (anchor['label'] + anchor['id']).lower() for w in ('table', '桌')) else .85
    predicted_h = max([s[2][2] for s in samples], default=0)
    scale = expected_h / predicted_h if predicted_h > .1 else 1.
    rows = []
    for node in nodes['nodes']:
        data = [by_id[c]['visible_relative'] for c in node['candidates'] if by_id[c].get('visible_relative')]
        row = {'id': node['id']}
        if data:
            q = np.asarray(data)
            row['visible_center_xyz'] = np.round((np.median(q[:, 1], axis=0) - origin) * scale, 3).tolist()
            row['visible_bounds_xyz'] = np.round((np.stack([q[:, 0].min(axis=0), q[:, 2].max(axis=0)]) - origin) * scale, 3).tolist()
        rows.append(row)
    return {'nodes': rows, 'origin': nodes['anchor_id'] + ':visibleXY_projected_to_floor',
            'relative_origin_xyz': np.round(origin, 6).tolist(),
            'metric_scale_assumption': {'anchor_height_m': expected_h, 'scale_factor': round(scale, 4),
                                        'status': 'plausible_single_image_estimate_not_GT'},
            'limits': bundle['limits'], 'camera': bundle['camera']}


def prepare_bound_sidecar(nodes, bundle_dir, out, geometry_config):
    """Start current SAM3D brick after identities, alongside semantic calls.

    Placeholder JSON is a PRIVATE inference request, never the public report.
    Only confirmed mask bindings for large furniture enter this SAM3D batch.
    Existing coarse front estimates retain their uncertainty; no new front rule.
    """
    from .reference_bricks import prepare, kind, publish_geometry_context
    t0, epoch = time.perf_counter(), time.time()
    private = read(Path(bundle_dir) / 'bundle_private.json')
    out = Path(out)
    evidence = out / 'inference/evidence'
    evidence.mkdir(parents=True, exist_ok=True)
    def link(source, dest):
        source, dest = Path(source), Path(dest)
        if dest.exists():
            raise FileExistsError(str(dest))
        try:
            os.link(source, dest)
        except OSError:
            shutil.copy2(source, dest)
    link(private['image'], out / 'reference.png')
    if private['geometry']:
        link(private['geometry'], evidence / Path(private['geometry']).name)
    assets, bindings = {}, {}
    for n in nodes['nodes']:
        # Eligibility uses confirmed detector bindings as well as VLM naming.
        # E.g. a bilingual label must not lose SAM3D coverage just because its ID
        # differs from "shelf". This does not choose or change the binding.
        label = n['label'] + ' ' + ' '.join(private['candidates'][c].get('label', '') for c in n['candidates'])
        # Terminology aliases only; identities and masks were chosen by the VLM.
        if any(w in label.lower() for w in ('sideboard', 'dresser')):
            label += ' cabinet'
        assets[n['id']] = label
        sources = [private['candidates'][c] for c in n['candidates']]
        surface = any(m.get('surface_role') in ('floor', 'ground', 'wall', 'ceiling') for m in sources)
        query_label = ' '.join(m.get('source_query_label', m.get('label', '')) for m in sources)
        eligible_kind = kind(query_label) if query_label else kind(n['id'] + ' ' + label)
        if n['candidates'] and not surface and eligible_kind:
            bindings[n['id']] = private['candidates'][n['candidates'][0]]['mask_path']
    write(out / 'perception.json', {'assets': assets, 'scene_graph': [], 'layout': {i: None for i in assets}})
    write(out / 'reference_mask_bindings.json', bindings)
    masks = list(private['candidates'].values())
    write(evidence / 'results.json', {'results': [{'masks': masks}]})
    publish_geometry_context(out,private)
    result = prepare(out / 'perception.json', geometry_config)
    # Expose the bridge; never silently compare metre-layout with relative SAM3D.
    source = read(Path(bundle_dir) / 'bundle.json')
    scale = spatial_packet(source, nodes)
    result['layout_frame_assumption'] = {
        'source_frame': 'predicted_floor_camera_relative', 'target_frame': 'rough_node_layout',
        'relative_origin_xyz': scale['relative_origin_xyz'],
        'uniform_scale': scale['metric_scale_assumption']['scale_factor'],
        'status': 'estimated_anchor_height_not_world_registration',
        'orientation': 'shared_floor_relative_axes; semantic fronts remain uncertain'}
    write(out / 'geometry3d_request.json', result)
    write(out / 'pipeline_timing.json', {'started_epoch': epoch, 'completed_epoch': time.time(),
                                        'wall_seconds': time.perf_counter() - t0})
    return result


def image_part(path):
    with Image.open(path) as image:
        image = image.convert('RGB')
        image.thumbnail((1024, 1024))
        buf = io.BytesIO()
        image.save(buf, format='JPEG', quality=93)
    return {'type': 'input_image', 'image_url': 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode(), 'detail': 'high'}


def apply_front_targets(spatial, result, expected_ids):
    """Model confirms a centred semantic relation; Harness performs look-at math.

    A generic `facing` edge is deliberately insufficient. Approximate/unknown
    relations retain the original visual estimate, with no category-based default.
    """
    if set(result) != {'fronts'} or set(result['fronts']) != set(expected_ids):
        raise ValueError('Target-front call changed its node scope')
    out = json.loads(packed(spatial))
    for iid, decision in result['fronts'].items():
        target = decision.get('target_id')
        alignment = decision.get('alignment')
        if target not in out['layout'] or target == iid:
            continue
        if alignment in ('centered', 'roughly_toward'):
            out['scene_graph'].append([iid, 'facing', target])
        if alignment != 'centered':
            continue
        pose, goal = out['layout'].get(iid), out['layout'].get(target)
        a = pose.get('position_xyz') if pose else None
        b = goal.get('position_xyz') if goal else None
        if a is None or b is None:
            continue
        front = [b[0] - a[0], b[1] - a[1]]
        if math.hypot(*front) < 1e-5:
            continue
        pose.pop('front_xy', None)
        pose.pop('axis_xy', None)
        pose['yaw_deg'] = unit_yaw(front)
    return out


def api_call(config, role, prompt, packet, images, out, *, model=None, effort='high', timeout=360, max_output_tokens=12000):
    model = config.get('role_options', {}).get(role, {}).get('model') or model or config.get('model')
    if not model:
        from native3d.config import profile_model
        model = profile_model('perception')
    if config.get('request_limits'):
        from native3d.runtime.capacity import admission
        with admission(config,timeout) as left:
            return _api_call(config,role,prompt,packet,images,out,model=model,effort=effort,timeout=left,max_output_tokens=max_output_tokens)
    return _api_call(config,role,prompt,packet,images,out,model=model,effort=effort,timeout=timeout,max_output_tokens=max_output_tokens)


def _api_call(config, role, prompt, packet, images, out, *, model, effort, timeout, max_output_tokens):
    """Retain public JSON + numeric telemetry only, never response reasoning."""
    from openai import OpenAI
    from native3d.runtime.azure_api import credential
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'request_public.json', {'role': role, 'model': model, 'effort': effort, 'prompt': prompt, 'packet': packet,
                                      'images': [{'path': str(p), 'sha256': digest(Path(p))} for p in images]})
    # Azure JSON mode checks user input, not only the instructions field.
    text = 'Return JSON.\n' + packed(packet)
    content = [{'type': 'input_text', 'text': text}] + [image_part(p) for p in images]
    started = time.time()
    t0 = time.perf_counter()
    record = {'role': role, 'started_epoch': started, 'model': model, 'effort': effort,
              'public_input_characters': len(prompt) + len(text), 'image_count': len(images)}
    public = []
    try:
        from native3d.providers.language import key_for,stream_json
        key=key_for(config) if config.get('transport') else credential(config['api_key_file'])
        auth='header-auth' if config.get('transport','azure_responses')=='azure_responses' else key
        client = OpenAI(base_url=config['base_url'], api_key=auth, max_retries=0, timeout=timeout)
        with client:
            events = stream_json(client,config,model,prompt,content,effort,max_output_tokens,key)
            response = None
            try:
                for event in events:
                    if event.type == 'response.output_text.delta':
                        if not public:
                            record['first_visible_text_seconds'] = time.perf_counter() - t0
                        public.append(event.delta)
                    elif event.type in ('response.completed', 'response.incomplete', 'response.failed'):
                        response = event.response
            finally:
                events.close()
        if response is None:
            raise RuntimeError('No terminal API response')
        record.update(response_id=response.id, status=response.status)
        if response.usage:
            record['usage'] = response.usage.model_dump()
        if response.status != 'completed':
            raise RuntimeError('API response not completed')
        raw_text = ''.join(public)
        (out / 'output_public.txt').write_text(raw_text, encoding='utf-8')
        result = unique_json(raw_text)
        write(out / 'result.json', result)
        record['public_output_characters'] = len(raw_text)
        return result
    except Exception as exc:
        record.update(status='failed', error_type=type(exc).__name__)
        # Transport messages may include URLs/headers; preserve only typed code.
        if getattr(exc, 'status_code', None):
            record['http_status'] = exc.status_code
        body = getattr(exc, 'body', None)
        if isinstance(body, dict):
            error = body.get('error', body)
            if isinstance(error, dict):
                secret = key
                record['provider_error'] = {k: str(error[k]).replace(secret, '[redacted]')[:500]
                                            for k in ('code', 'param', 'message') if k in error}
        raise RuntimeError(f'Perception API role {role} failed ({type(exc).__name__}); inspect telemetry') from None
    finally:
        record['completed_epoch'] = time.time()
        record['wall_seconds'] = time.perf_counter() - t0
        write(out / 'telemetry.json', record)


def merge_result(assets, spatial, nodes=None):
    if nodes is not None and set(assets) != {n['id'] for n in nodes['nodes']}:
        raise ValueError('Parallel outputs changed the fixed node identities')
    if set(spatial) != {'scene_graph', 'layout'}:
        raise ValueError('Spatial call returned unexpected fields')
    if set(spatial['layout']) != set(assets):
        raise ValueError('Every node must have a layout row (null allowed)')
    _, normalize = stack_modules()
    result = normalize({'assets': assets, 'scene_graph': spatial['scene_graph'], 'layout': canonical_layout(spatial['layout'])})
    result['scene_graph'] = list(dict.fromkeys(tuple(r) for r in result['scene_graph']))
    result['scene_graph'] = [list(r) for r in result['scene_graph']]
    return result
