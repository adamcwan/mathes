"""Experimental bounded Perception calls over immutable, local brick evidence.

No reconstruction, recursive agent loop, provider switching, or hidden reasoning
logging. The default deployed CLI path remains unchanged during the experiment.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .storage import read, write, digest

VERSION = 'fixed_perception_experiment_v5_semantic_target_front'
from .dependencies import BACKEND as STACK
INDOOR_PROMPT = 'chair . dining table . cabinet . shelving unit . potted plant . floor lamp . vacuum cleaner . rug'
INDOOR_REQUESTS = [
    {'recipe': 'segment', 'provider': 'sam3', 'prompt': INDOOR_PROMPT},
    {'recipe': 'objects_spatial', 'mask_provider': 'sam3', 'prompt': INDOOR_PROMPT,
     'mode': 'visible_geometry', 'provider': 'moge2'},
    {'recipe': 'room_structure', 'mask_provider': 'sam3', 'prompt': 'floor . wall', 'provider': 'moge2'},
]


def stack_modules():
    if str(STACK) not in sys.path:
        sys.path.insert(0, str(STACK))
    from pipeline.camera_fit import reference_camera
    from pipeline.node_assets import normalize_node_assets
    return reference_camera, normalize_node_assets


def run_fixed_bricks(image, out, vision_python):
    """Fresh local worker, one preset chain, no model planning/discovery round."""
    stack_modules()
    from pipeline.bricks_worker import BricksWorker
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    worker = BricksWorker(image, out, timeout=180, startup_timeout=90,
        command=[str(vision_python), str(STACK / 'scripts/perception_bricks_worker.py'), '--image', str(image), '--out', str(out)])
    try:
        value = worker.run(INDOOR_REQUESTS)
        write(out / 'fixed_batch.json', value['packet'])
        write(out / 'fixed_timings.json', {'wall_seconds': time.perf_counter() - start,
              'worker_ready': worker.ready, 'transport': value['transport'],
              'new_model_nodes': value['new_model_nodes'], 'requests': INDOOR_REQUESTS})
        return out / 'fixed_batch.json'
    finally:
        worker.close()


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
ANCHOR_PROMPT = COMMON + '''This call confirms nodes and candidate bindings only; do not describe small props or compute layout/orientation/scene_graph.
Output {nodes:[{id:short_english_id,label:very_short_identity,candidates:[candidate_ids,...]}],anchor_id:stable_grounded_primary_node_id}.
Prefer a visible tabletop as scale anchor (else visible floor cabinet); nodes without tool candidates use candidates=[]. List main walls separately without forcing right angles.
'''
ASSET_PROMPT = COMMON + ASSETS + '''This call fills assets for the given nodes only; do not add/delete/rename nodes or emit coordinates, graph, or numeric fronts. Inspect attached props carefully and state clear fronts relative to the host. Output {assets:...}.
Check actual silhouettes and materials of prominent props from host crops without substituting common-object priors; describe uncertain items conservatively without confusing trays, stacked books, or cups by color alone. Preserve nesting when a support tray is visible and never add unseen utensils.
Before describing cabinet functional structure, verify divider lines and handles to distinguish drawers from doors; when unclear, describe only visible panels.
'''
SPACE_PROMPT = COMMON + SPACE + '''This call handles spatial layout and scene_graph for the given nodes only; do not add nodes or asset lists. Output {scene_graph:...,layout:...}.
scene_graph must not list only on: retain key left/right/front/back/against edges; include facing only with clear visual evidence, never by furniture stereotype. Judge all directed nodes including appliances/vacuums, checking crops for small objects.
'''
LAYOUT_PROMPT = COMMON + '''Judge only major node positions, full sizes, and key scene_graph; semantic fronts are handled by a separate call—do not derive or emit front_xy or yaw_deg.
Output {scene_graph:[[a,relation,b],...],layout:{id:{position_xyz:[x,y,z]_or_null,size_wdh:[w,d,h]_or_null,axis_xy:[x,y]_or_null}}}.
position_xyz is bottom center, +X=image left, +Y=toward camera, +Z=up; metric scale is only the disclosed anchor assumption. Tools already applied camera transform, scale, and origin; do not recompute matrices. Visible point center is not full asset center—refine using the image; full sizes are rough estimates and occluded unknowns stay null.
Use axis_xy only for rectangular rugs or room walls (local +Y), not furniture. Round tables need no axis. Round to 3 decimals.
scene_graph uses given nodes only, keeping key left/right/front/back/against/on relations without exhaustive pairs, attached duplicates, or facing.
'''
FRONT_PROMPT = COMMON + '''This call judges semantic fronts of major directed assets only—no positions, sizes, yaw, or vectors.
Each node_id card shows the asset crop on the left and 16 numbered candidate arrows on the right representing horizontal ground-plane directions projected by the predicted camera. Pick the arrow pointing outward from inside the asset through its functional front/opening (not the backrest or inward).
Chairs/sofas: open seat approach; cabinets: door/drawer/open-shelf face; devices: main panel/display. Never assume chairs face tables or cabinets face room center; return null when occluded or ambiguous.
Candidates are already projected on the ground plane by the harness—do not recompute angles or signs. 16 arrows span 360 deg (~22.5 deg steps) as a coarse estimate.
Output {fronts:{node_id:{choice:int_0_to_15_or_null,cue:visible_front_cue_under_40_chars}}}. Return only given card nodes, no reports or coordinates.
'''
TARGET_FRONT_PROMPT = COMMON + '''This call judges semantic front target alignment for given seating/sofa nodes only—no coordinates, angles, or vectors.
Each numbered crop matches card_node_order; inspect seat opening and functional centerline alongside the full image (outer backrest is not the front).
If the visible functional axis clearly aims at a given node's center, return alignment="centered" and target_id (harness computes yaw from positions). If roughly angled/offset toward a target, return alignment="roughly_toward" without claiming centered; if front or target is occluded/unclear, return "uncertain" and null.
Never assume all chairs face tables or fabricate symmetry. Inspect each seating item individually.
Output {fronts:{seat_node_id:{alignment:"centered"|"roughly_toward"|"uncertain",target_id:given_node_id_or_null,cue:visual_cue_under_40_chars}}}, with no numeric angles or reports.
'''
SINGLE_PROMPT = COMMON + ASSETS + SPACE + '''Complete all perception in one call. Also return bindings={node_id:[candidate_id,...]} and anchor_id (stable grounded table/cabinet) for explicit binding; no long explanations.
Verify prop shapes, materials, and support from host crops without inventing common utensils; describe uncertain small props conservatively. Include key left/right/front/back/against relations beyond on, and facing only with visual evidence. Provide fronts for all directed nodes including appliances.
Output must contain exactly assets,scene_graph,layout,bindings,anchor_id.
'''


def validate_nodes(raw, bundle):
    ids, bound = set(), set()
    candidates = {r['id'] for r in bundle['candidates']}
    if set(raw) != {'nodes', 'anchor_id'}:
        raise ValueError('Node anchoring returned unexpected fields')
    for node in raw['nodes']:
        if set(node) != {'id', 'label', 'candidates'} or not isinstance(node['id'], str) or not node['id'] or node['id'] in ids:
            raise ValueError('Invalid or duplicate node identity')
        ids.add(node['id'])
        if not isinstance(node['label'], str) or not node['label'].strip():
            raise ValueError('A node needs an identity label')
        for cid in node['candidates']:
            if cid not in candidates or cid in bound:
                raise ValueError('Unknown or multiply-bound candidate')
            bound.add(cid)
    if raw['anchor_id'] not in ids:
        raise ValueError('Unknown scale anchor')
    return raw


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


def metric_bundle(bundle):
    """Select a disclosed geometric scale proposal, not a semantic inventory."""
    tables = [r for r in bundle['candidates'] if 'table' in r['label'].lower() and r.get('visible_relative')]
    cabinets = [r for r in bundle['candidates'] if 'cabinet' in r['label'].lower() and r.get('visible_relative')]
    options = tables or cabinets
    if not options:
        return bundle
    anchor = max(options, key=lambda r: (r['box'][2] - r['box'][0]) * (r['box'][3] - r['box'][1]))
    nodes = {'nodes': [{'id': r['id'], 'label': r['label'], 'candidates': [r['id']]} for r in bundle['candidates']],
             'anchor_id': anchor['id']}
    packet = spatial_packet(bundle, nodes)
    values = {r['id']: r for r in packet['nodes']}
    rows = [{**{k: v for k, v in r.items() if k != 'visible_relative'},
             **{k: v for k, v in values[r['id']].items() if k != 'id'}} for r in bundle['candidates']]
    return {**bundle, 'candidates': rows, 'frame': {'axes': bundle['frame']['axes'], 'origin': packet['origin'],
             'units': 'estimated_metres', 'scale_assumption': packet['metric_scale_assumption']},
             'limits': ['visible_center/bounds are visible surfaces, NOT full dimensions or bottom centres',
                        'All metric values rely on the disclosed anchor-height assumption; rough estimates only']}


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


def host_crops(bundle, private, out, nodes=None, small_fronts=False):
    """Zoom by current candidate/identity boxes, never scene-specific answers."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    candidates = {r['id']: r for r in bundle['candidates']}
    if nodes is None:
        groups = [{'id': r['id'], 'label': r['label'], 'candidates': [r['id']]} for r in bundle['candidates']]
    else:
        groups = nodes['nodes']
    options = []
    for node in groups:
        label = (node['id'] + ' ' + node['label']).lower()
        rows = [candidates[c] for c in node['candidates']]
        if not rows:
            continue
        box = [min(r['box'][i] for r in rows) if i < 2 else max(r['box'][i] for r in rows) for i in range(4)]
        area = (box[2] - box[0]) * (box[3] - box[1])
        if small_fronts:
            if area >= .09 or not any(w in label for w in ('chair', 'sofa', 'vacuum', 'cabinet', 'dresser', 'sideboard')):
                continue
        elif not any(w in label for w in ('table', 'cabinet', 'dresser', 'sideboard', 'shelf', 'shelving', 'bookcase', '桌', '柜', '书架')):
            continue
        options.append((area, node['id'], box))
    kept = []
    for area, iid, box in sorted(options, reverse=True):
        duplicate = False
        for _, _, old in kept:
            intersection = max(0, min(box[2], old[2]) - max(box[0], old[0])) * max(0, min(box[3], old[3]) - max(box[1], old[1]))
            old_area = (old[2] - old[0]) * (old[3] - old[1])
            if intersection / max(area + old_area - intersection, 1e-8) > .6:
                duplicate = True
        if not duplicate:
            kept.append((area, iid, box))
        if len(kept) >= (2 if small_fronts else 4):
            break
    paths = []
    if not kept:
        write(out / 'manifest.json', [])
        return paths
    with Image.open(private['image']) as image:
        w, h = image.size
        for n, (_, iid, b) in enumerate(kept):
            # Include the host's top edge and nearby attached items, not just mask pixels.
            dx, dy = (b[2] - b[0]) * .08, (b[3] - b[1]) * .12
            box = [max(0, b[0] - dx), max(0, b[1] - dy), min(1, b[2] + dx), min(1, b[3] + dy)]
            crop = image.crop([int(box[i] * (w if i % 2 == 0 else h)) for i in range(4)]).convert('RGB')
            crop.thumbnail((1024, 1024))
            path = out / f'{n:02d}.jpg'
            crop.save(path, quality=94)
            paths.append(path)
    write(out / 'manifest.json', [{'node_id': kept[i][1], 'candidate_bbox': kept[i][2], 'path': str(p)} for i, p in enumerate(paths)])
    return paths


def front_choice_cards(bundle, private, nodes, out, scope='all'):
    """Project known horizontal hypotheses; never infer the semantic front."""
    from .reference_bricks import kind
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    by_id = {r['id']: r for r in bundle['candidates']}
    camera = private['camera']
    if not camera.get('frame'):
        write(out / 'manifest.json', [])
        return []
    T = np.asarray(camera['frame']['camera_to_relative'], float)
    K = np.asarray(camera['K_pixels'], float)
    original = Image.open(private['image']).convert('RGB')
    try:
        font = ImageFont.truetype('arial.ttf', 16)
    except OSError:
        font = ImageFont.load_default()
    manifest = []
    for node in nodes['nodes']:
        rows = [by_id[c] for c in node['candidates'] if by_id[c].get('visible_relative')]
        if not rows:
            continue
        text = (node['id'] + ' ' + node['label'] + ' ' + ' '.join(r['label'] for r in rows)).lower()
        k = kind(text)
        if scope == 'seating' and k not in ('chair', 'armchair', 'sofa'):
            continue
        if k is None and not any(w in text for w in ('vacuum', '吸尘', '电视', 'screen', 'monitor')):
            continue
        # This is eligibility for a VLM query, not a direction decision.
        point_rel = np.median([r['visible_relative'][1] for r in rows], axis=0)
        point = T[:3, :3].T @ (point_rel - T[:3, 3])
        if point[2] <= .1:
            continue
        b = [min(r['box'][i] for r in rows) if i < 2 else max(r['box'][i] for r in rows) for i in range(4)]
        dx, dy = (b[2] - b[0]) * .12, (b[3] - b[1]) * .12
        b = [max(0, b[0] - dx), max(0, b[1] - dy), min(1, b[2] + dx), min(1, b[3] + dy)]
        w, h = original.size
        crop = original.crop([int(b[i] * (w if i % 2 == 0 else h)) for i in range(4)])
        crop.thumbnail((330, 380))
        card = Image.new('RGB', (700, 430), 'white')
        card.paste(crop, ((340 - crop.width) // 2, 40 + (380 - crop.height) // 2))
        draw = ImageDraw.Draw(card)
        draw.text((8, 8), node['id'], fill='black', font=font)
        draw.text((355, 8), 'Projected FRONT choices (horizontal)', fill='black', font=font)
        directions = []
        base = (K @ point)[:2] / point[2]
        for i in range(16):
            yaw = math.radians(i * 22.5)
            front = np.array([-math.sin(yaw), math.cos(yaw), 0.])
            # Infinitesimal projected direction, not a semantic/geometric guess.
            q = point + T[:3, :3].T @ front * .001
            delta = (K @ q)[:2] / q[2] - base
            delta = delta / max(np.linalg.norm(delta), 1e-8)
            cx, cy = 390 + (i % 4) * 85, 85 + (i // 4) * 95
            tip = np.array([cx, cy]) + delta * 25
            origin = np.array([cx, cy]) - delta * 16
            draw.line([tuple(origin), tuple(tip)], fill='#b00020', width=3)
            perpendicular = np.array([-delta[1], delta[0]])
            draw.polygon([tuple(tip), tuple(tip - 9*delta + 5*perpendicular), tuple(tip - 9*delta - 5*perpendicular)], fill='#b00020')
            draw.text((cx - 8, cy + 30), str(i), fill='black', font=font)
            directions.append({'choice': i, 'yaw_deg': (i*22.5 + 180) % 360 - 180,
                               'projected_direction_xy': np.round(delta, 4).tolist()})
        path = out / f'{len(manifest):02d}.jpg'
        card.save(path, quality=95)
        manifest.append({'node_id': node['id'], 'path': str(path), 'choices': directions,
                         'basis': 'camera Jacobian of a horizontal unit direction at visible node centre; semantic choice remains VLM-only'})
    write(out / 'manifest.json', manifest)
    return [Path(r['path']) for r in manifest]


def apply_front_choices(spatial, result, manifest):
    expected = {r['node_id'] for r in manifest}
    if set(result) != {'fronts'} or set(result['fronts']) != expected:
        raise ValueError('Orientation call changed the frozen node scope')
    out = json.loads(packed(spatial))
    for iid, row in result['fronts'].items():
        choice = row['choice']
        if choice is not None and (isinstance(choice, bool) or not isinstance(choice, int) or not 0 <= choice < 16):
            raise ValueError('Unknown projected front choice')
        pose = out['layout'].get(iid)
        if pose is None:
            pose = {}
            out['layout'][iid] = pose
        # Direction routing is owned by Harness: the dedicated semantic call
        # owns these IDs, including an explicit unknown. Null layout placeholders
        # are not competing evidence and must never trigger an extra model call.
        pose.pop('axis_xy', None)
        pose.pop('front_xy', None)
        pose['yaw_deg'] = None if choice is None else (choice * 22.5 + 180) % 360 - 180
        target = row.get('faces_node')
        if target and target != iid and target in out['layout']:
            out['scene_graph'].append([iid, 'facing', target])
    return out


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
        from .config import profile_model
        model = profile_model('perception')
    if config.get('request_limits'):
        from .capacity import admission
        with admission(config,timeout) as left:
            return _api_call(config,role,prompt,packet,images,out,model=model,effort=effort,timeout=left,max_output_tokens=max_output_tokens)
    return _api_call(config,role,prompt,packet,images,out,model=model,effort=effort,timeout=timeout,max_output_tokens=max_output_tokens)


def _api_call(config, role, prompt, packet, images, out, *, model, effort, timeout, max_output_tokens):
    """Retain public JSON + numeric telemetry only, never response reasoning."""
    from openai import OpenAI
    from .azure_api import credential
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
        from .providers.language import key_for,stream_json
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


def run_flow(config, bundle_dir, out, mode, *, model=None, effort='high', node_callback=None):
    """Bounded one call, or A -> parallel(B,C); no LLM merge/confirmation."""
    start = time.perf_counter()
    from .config import profile_model
    model = model or config.get('model') or profile_model('perception')
    bundle_dir, out = Path(bundle_dir), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    bundle, private = read(bundle_dir / 'bundle.json'), read(bundle_dir / 'bundle_private.json')
    image = Path(private['image'])
    kwargs = {'model': model, 'effort': effort}
    annotated, details = bundle_dir / 'candidates.jpg', bundle_dir / 'details.jpg'
    if mode == 'single':
        crops = host_crops(bundle, private, out / 'host_crops')
        packet = metric_bundle(bundle)
        packet['host_crop_order'] = [r['node_id'] for r in read(out / 'host_crops/manifest.json')]
        raw = api_call(config, 'single', SINGLE_PROMPT, packet, [image, annotated, *crops], out / 'single', **kwargs)
        if set(raw) != {'assets', 'scene_graph', 'layout', 'bindings', 'anchor_id'}:
            raise ValueError('Single-call output changed the contract')
        nodes = {'nodes': [{'id': iid, 'label': (a if isinstance(a, str) else a['description']),
                            'candidates': raw['bindings'].get(iid, [])} for iid, a in raw['assets'].items()], 'anchor_id': raw['anchor_id']}
        validate_nodes(nodes, bundle)
        result = merge_result(raw['assets'], {k: raw[k] for k in ('scene_graph', 'layout')}, nodes)
        if node_callback:
            node_callback(nodes)
    elif mode in ('split', 'split_pose', 'split_seating', 'split_targets'):
        anchor_input = {k: v for k, v in bundle.items() if k != 'candidates'}
        anchor_input['candidates'] = [{k: v for k, v in r.items() if k != 'visible_relative'} for r in bundle['candidates']]
        nodes = validate_nodes(api_call(config, 'anchor', ANCHOR_PROMPT, anchor_input, [image, annotated], out / 'anchor', **kwargs), bundle)
        write(out / 'nodes.json', nodes)
        if node_callback:
            node_callback(nodes)
        spatial = spatial_packet(bundle, nodes)
        write(out / 'spatial_packet.json', spatial)
        crops = host_crops(bundle, private, out / 'host_crops', nodes)
        fronts = host_crops(bundle, private, out / 'front_crops', nodes, small_fronts=True)
        separated_front = mode in ('split_pose', 'split_seating', 'split_targets')
        cards = front_choice_cards(bundle, private, nodes, out / 'front_choices', scope='seating' if mode in ('split_seating', 'split_targets') else 'all') if separated_front else []
        if mode == 'split_targets':
            target_images = []
            for card in cards:
                path = card.with_name(card.stem + '_source_only.jpg')
                with Image.open(card) as im:
                    im.crop((0, 0, 340, 430)).save(path, quality=95)
                target_images.append(path)
        spatial_prompt = LAYOUT_PROMPT if mode == 'split_pose' else SPACE_PROMPT
        if mode == 'split_seating':
            spatial_prompt += '\nSeating/sofa fronts are assigned to a separate local orientation call; judge only their positions and sizes here, omitting their front_xy and facing relations, while still providing fronts for cabinets and appliances.'
        with ThreadPoolExecutor(max_workers=3) as pool:
            b = pool.submit(api_call, config, 'assets', ASSET_PROMPT, {**nodes,
                'host_crop_order': [r['node_id'] for r in read(out / 'host_crops/manifest.json')]}, [image, *crops], out / 'assets', **kwargs)
            c = pool.submit(api_call, config, 'spatial', spatial_prompt, {'identities': nodes, 'geometry': spatial,
                'front_crop_order': [r['node_id'] for r in read(out / 'front_crops/manifest.json')]}, [image, annotated, *fronts], out / 'spatial', **kwargs)
            if separated_front:
                front_prompt = TARGET_FRONT_PROMPT if mode == 'split_targets' else FRONT_PROMPT + '\nIf the visible functional front clearly points to a given node, also return faces_node: that node ID; else null (never stereotype chairs toward tables).'
                d = pool.submit(api_call, config, 'fronts', front_prompt,
                    {'card_node_order': [r['node_id'] for r in read(out / 'front_choices/manifest.json')],
                     'possible_target_nodes': [{'id': n['id'], 'label': n['label']} for n in nodes['nodes']],
                     'limits': 'Choose visible semantic front only; arrows are horizontal projections, not suggestions to face other furniture'},
                    [image, *(target_images if mode == 'split_targets' else cards)], out / 'fronts', **kwargs)
            assets, space = b.result(), c.result()
            if separated_front:
                if mode == 'split_pose' and any(r and ('front_xy' in r or 'yaw_deg' in r) for r in space['layout'].values()):
                    raise ValueError('Layout-only call must not duplicate orientation judgement')
                if mode == 'split_targets':
                    space = apply_front_targets(space, d.result(), [r['node_id'] for r in read(out / 'front_choices/manifest.json')])
                else:
                    space = apply_front_choices(space, d.result(), read(out / 'front_choices/manifest.json'))
        if set(assets) != {'assets'}:
            raise ValueError('Asset call returned unexpected fields')
        result = merge_result(assets['assets'], space, nodes)
    else:
        raise ValueError('Unknown fixed flow')
    bindings = {n['id']: private['candidates'][n['candidates'][0]]['mask_path'] for n in nodes['nodes'] if n['candidates']}
    write(out / 'perception.json', result)
    write(out / 'reference_mask_bindings.json', bindings)
    write(out / 'bindings_audit.json', nodes)
    calls = [read(p) for p in sorted(out.glob('*/telemetry.json'))]
    usage = {}
    for call in calls:
        u = call.get('usage', {})
        for key, value in [('input_tokens', u.get('input_tokens', 0)), ('cached_input_tokens', u.get('input_tokens_details', {}).get('cached_tokens', 0)),
                           ('output_tokens', u.get('output_tokens', 0)), ('reasoning_tokens', u.get('output_tokens_details', {}).get('reasoning_tokens', 0))]:
            usage[key] = usage.get(key, 0) + value
    receipt = {'submission_accepted': True, 'protocol': VERSION, 'mode': mode, 'model': model, 'effort': effort,
               'report_path': str(out / 'perception.json'), 'wall_seconds': time.perf_counter() - start,
               'node_count': len(result['assets']), 'usage': usage, 'api_calls': len(calls),
               'limitations': ['One-image rough estimates, not GT; no quality acceptance implied by schema acceptance',
                               'This experiment reuses raw brick evidence; cold GPU inference and SAM3D are separately timed']}
    write(out / 'receipt.json', receipt)
    return receipt
