"""Additive planning for the Camera-0 executor. Legacy templates use no code here."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from native3d.perception.bricks import chain as brick_chain
from native3d.perception import wire
from native3d.perception.geometry import spatial_structure
from native3d.perception.bricks.contracts import PROVIDERS
from native3d.runtime.chain_plan import Decision, InvalidRoute, compile_steps, planner_options, publish, require, route_record
from native3d.runtime.storage import read, write

TEMPLATES = ('camera0_constrained_3stage', 'bounded_hq')
DEFAULT = dict(geometry='moge2', detector='vlm_detect', mask='sam2')

PLAN = """[Core Objective & Principles]
Select one executable perception chain for a single image. Keep the calibrated default
unless concrete evidence justifies a different geometry or localization provider.
Do not infer quality from a name. One point map, one foreground segmentation policy.
[Format & Explicit Prohibitions]
Return JSON {geometry,detector,mask,reason_code} using only available IDs. Obey locked.
SAM2 needs instance boxes, SAM3 uses text with inventory priors and no extra detector.
Never generate coordinates or tool code. Prefer separate boxes for repeated objects.
[Examples]
Crowded repeated chairs: {"geometry":"moge2","detector":"vlm_detect","mask":"sam2","reason_code":"repeat"}.
An isolated irregular plant with an uncertain box can use mask=sam3 and detector=vlm_detect."""

ALT_BG = """[Core Objective & Principles]
Calibrate a Camera-0 Z-up scene from the source image, VP lines and provider depth preview.
Check vertical and horizontal line families against architectural edges. Reject contaminated
pairs even with low residual. Prefer a well supported pair. Use provider_k only if no
architectural evidence is reliable. Reject a narrow horizontal pair if a vertical pair
better fits the building. Use two or three independent visible, unoccluded, near-to-mid
field scale anchors whenever possible. Prefer door height, table height or known fixtures
to uncertain decorations and partially cropped objects. Check that their implied camera
height and horizon agree. Preserve a supplied scale_reference. Include each visible floor,
wall, facade and fixed architectural support. Identify each structural surface by its
exposed material and geometry. Exclude movable objects and removable coverings from
its box, even when they occlude most of the support. Keep them in the object inventory.
[Format & Explicit Prohibitions]
JSON only. topology: enclosed_indoor|partial_surface|open_outdoor_street|open_outdoor_general.
fov_choice: a supplied VP candidate pair or provider_k. vp_trust: false for provider_k.
vp_axis_note: short evidence. scale_anchors: [{label,bbox_xyxy,axis,length_m}], axis width,
height or depth. surfaces: [[id,query,bbox_xyxy,role,z_hint_m_or_null]], role floor, ground,
wall, facade, ceiling, structure or building_volume. Use normalized xyxy, no imaginary walls.
[Examples]
Use a door's visible height as an anchor. Give visible main floor z_hint_m 0.0."""

ALT_AUDIT = """[Core Objective & Principles]
Audit reference, reprojected OBBs, BEV, mask candidates and room diagnostics together.
Check global scale and provider-K calibration against independent structural evidence first.
Review walls, floating objects, clipped dimensions, hidden bases, occlusions and facing.
Keep healthy estimates. Never infer metric confidence just from a plausible 2D overlay.
[Format & Explicit Prohibitions]
Camera-0 Z-up, +X right, +Y forward. Return JSON only, one-based indices.
o: [[node_index,{support_id,geom_kind,hidden_base,size_prior_wdh,yaw_deg,depth_bias_m}]]
only changed keys. g: [[subject_index,predicate,object_index]] for on, against, along,
mounted_on, facing, left_of, right_of, in_front_of or behind. rows: arrays of aligned node
indices. b: [[node_index,candidate_index]] to correct bindings. rm: up to 3 indices with
bleeding masks. fov_choice: available VP pair, provider_k or null. scale_adj: multiplier.
[Examples]
If the room is well calibrated and one chair is too narrow, correct that chair only.
Preserve existing support and row constraints unless contradicted by the image."""

def configure(cfg, mode, args, constraints):
    opt = dict(cfg.get('expert_chain', {}))
    selection = args.chain_selection or opt.get('selection', 'recommended')
    template = args.chain_template or opt.get('template', TEMPLATES[0])
    if mode not in ('bounded', 'subagent_chain'):
        if args.chain_template or args.chain_selection:
            raise InvalidRoute('Enhanced selection requires subagent_chain or bounded')
        return
    if mode == 'bounded' and template != 'bounded_hq':
        cfg.pop('expert_chain',None)
        if args.chain_selection or args.chain_template:
            raise InvalidRoute('Use bounded_hq to combine bounded planning with Camera-0')
        return
    if template == 'bounded_hq' and mode != 'bounded':
        raise InvalidRoute('bounded_hq requires --planning-mode bounded')
    if template == 'bounded_hq' and getattr(args,'chain_attempts',None) == 2:
        raise InvalidRoute('bounded_hq permits one execution only')
    if getattr(args,'no_pose',False):
        opt.pop('pose',None)
    if selection == 'recommended' and template == TEMPLATES[0] and not constraints and not (
            opt.get('depth_packet') or opt.get('pose',{}).get('mode','off')!='off'):
        cfg.pop('expert_chain',None)
        return
    if selection == 'recommended' and constraints:
        selection = 'explicit'
    cfg['expert_chain'] = dict(opt, selection=selection, template=template, enabled=True)


def _validate(choice, locked):
    if not isinstance(choice, dict) or set(choice) - set(DEFAULT) - {'reason_code'}:
        raise InvalidRoute('Invalid perception proposal')
    selected = {k: choice.get(k, v) for k, v in DEFAULT.items()}
    for k, v in selected.items():
        require(v, PROVIDERS[k] + (('vlm_detect',) if k == 'detector' else ()), k)
    if any(selected.get(k) != v for k, v in locked.items()):
        raise InvalidRoute('Conflicting hard provider selection')
    if selected['mask'] == 'sam3' and selected['detector'] != 'vlm_detect':
        raise InvalidRoute('Text SAM3 does not consume a box detector')
    return selected


def _available_routes(cards, locked):
    """Prefer the recommended chain among compatible, enabled combinations."""
    from itertools import product
    choices = []
    for k, default in DEFAULT.items():
        values = list(dict.fromkeys(cards[k]))
        if default in values:
            values.remove(default)
            values.insert(0, default)
        choices.append(values)
    routes = []
    for values in product(*choices):
        try:
            routes.append(_validate(dict(zip(DEFAULT, values)), locked))
        except InvalidRoute:
            continue
    if not routes:
        raise InvalidRoute('No compatible Perception chain among the enabled providers')
    return routes


def plan_for(image, cfg, options, locked, folder, api, call, warm, left, deferred=None, *, model=None):
    """Plan once while the worker starts. Bounded uses its own existing inventory turn."""
    from native3d.perception.inventory import validate_inventory
    template = require(options.get('template', TEMPLATES[0]), TEMPLATES, 'template')
    selection = require(options.get('selection', 'explicit'), ('recommended','auto','explicit'), 'selection')
    inventory = chain = None
    detail = {}
    if template == 'bounded_hq':
        defaults = {'geometry':'moge2','mask':'sam2','detector':'dino', **locked}
        proposed = api('inventory', dict(provider_defaults=defaults, provider_constraints=locked,
                                         pose_allowed=False), [image], folder/'inventory_plan')
        raw = proposed.pop('chain_plan')
        inventory = validate_inventory(proposed)
        from native3d.perception import inventory as flow
        flow.context_crops(image,inventory,folder/'host_crops')
        flow.publish_inventory(image,inventory,folder,defaults,read(folder/'invocation.json').get('entry_epoch',time.time()))
        try:
            chain = brick_chain.complete(raw, inventory, defaults, locked, pose_allowed=False, dataflow=True)
        except (brick_chain.PlanError,KeyError,TypeError) as exc:
            if not cfg.get('bounded_subagent',{}).get('plan_repairs',1) or left()<45:
                raise
            detail['repair'] = str(exc)
            revised = api('plan_revise', dict(inventory=inventory, previous_plan=raw,
                completion_error=str(exc), provider_defaults=defaults,
                provider_constraints=locked,pose_allowed=False), [image],folder/'plan_revise')
            chain = brick_chain.complete(revised['chain_plan'],inventory,defaults,locked,
                                         pose_allowed=False,dataflow=True)
        inventory = chain['inventory']
        selected = dict(chain['providers'])
        if selected['mask'] == 'sam3':
            if locked.get('detector'):
                raise InvalidRoute('Conflicting locked detector for text segmentation')
            selected['detector'] = 'vlm_detect'
        source = 'bounded_model'
    elif selection == 'auto' and len(locked) < 3:
        available = options.get('available', {})
        cards = {k:list(available.get(k, [v])) for k, v in DEFAULT.items()}
        for k, v in locked.items():
            cards[k] = [v]
        routes = _available_routes(cards, locked)
        cards = {k:[v for v in values if any(row[k] == v for row in routes)]
                 for k,values in cards.items()}
        def choose():
            from PIL import Image
            target = folder/'planner'
            target.mkdir(exist_ok=True)
            with Image.open(image) as im:
                im.thumbnail((512,512))
                im.convert('RGB').save(target/'thumb.jpg')
            return call(cfg, 'perception_plan', PLAN, dict(available=cards, locked=locked),
                        [target/'thumb.jpg'], target, timeout=min(15, left()),
                        **planner_options(cfg, model=model))
        future = Decision(choose) if len(routes)>1 else None
        warm.result()
        raw, detail = future.consume(min(options.get('wait_seconds',0),left())) if future else (None,{'status':'only_route'})
        try:
            if not raw:
                raise InvalidRoute('No selection')
            selected = _validate(raw, locked)
            for k, v in selected.items():
                require(v, cards[k], k)
            source = 'model'
            detail['reason_code'] = str(raw.get('reason_code',''))[:80]
        except (TypeError, InvalidRoute):
            selected = routes[0]
            source = 'recommended_fallback'
            if future and detail['status']=='timeout' and deferred is not None:
                deferred.append((future, cards))
    else:
        selected = _validate(locked, locked)
        source = 'explicit' if locked else 'recommended'
    trace = make_trace(source,template,locked,selection,selected,detail)
    if chain:
        trace['completed_plan'] = chain
    publish(folder,trace)
    return selected,inventory,trace


def make_trace(source,template,locked,selection,selected,detail):
    steps = compile_steps(['layout'], {
        'layout':('camera0','masks','relations_fronts'), 'camera0':('point_map','background'),
        'masks':('inventory','boxes') if selected['mask']=='sam2' else ('inventory',),
        'boxes':('inventory',), 'relations_fronts':('inventory',),
        'background':('point_map',), 'inventory':(), 'point_map':()})
    trace = route_record('perception', source, dict(template=template, locked=locked, selection=selection),
                         dict(providers=selected, steps=steps))
    trace['decision'] = detail
    return trace


def finalize_selection(deferred,selected,trace,folder):
    # The point map is committed. Reuse a late decision only before foreground dispatch.
    future,cards=deferred.pop()
    raw,detail=future.consume(0)
    spec=trace['requested']
    detail['geometry_decision']=trace['decision']
    try:
        if not raw:raise InvalidRoute('No proposal')
        candidate=_validate(raw,{**spec['locked'],'geometry':selected['geometry']})
        for k,v in candidate.items():
            require(v,cards[k],k)
        detail['reason_code']=str(raw.get('reason_code',''))[:80]
        trace=make_trace('model',spec['template'],spec['locked'],spec['selection'],candidate,detail)
        selected=candidate
    except (InvalidRoute, TypeError):
        detail['ignored']=True
        trace['decision']=detail
    publish(folder,trace)
    write(folder/'invocation.json',dict(read(folder/'invocation.json'),providers=selected,plan_id=trace['plan_id']))
    return selected,trace


def alternate_wire(role, prepared, provider):
    if provider == 'moge2' or role not in ('bg_camera','pose_audit_spatial'):
        return prepared
    payload = deepcopy(prepared['payload'])
    if 'moge_fov_deg' in payload:
        payload['provider_fov_deg'] = payload.pop('moge_fov_deg')
    payload['intrinsics_provider'] = provider

    def canonical(x):
        if isinstance(x, dict):
            return {canonical(k): canonical(v) for k,v in x.items()}
        if isinstance(x, list):
            return [canonical(v) for v in x]
        if isinstance(x, str):
            return x.replace('moge2', 'provider_k').replace('moge_fov_deg', 'provider_fov_deg')
        return x

    def decode(raw):
        # Old calibration internals name the point-map fallback "moge2".
        if raw.get('fov_choice') == 'provider_k':
            raw = dict(raw, fov_choice='moge2')
        return prepared['decode'](raw)
    system = ALT_BG if role=='bg_camera' else ALT_AUDIT
    if role=='pose_audit_spatial' and payload.get('spatial_review'):
        system += spatial_structure.REVIEW
    return dict(system=system, payload=canonical(payload),decode=decode)


def expose_source(bg, provider):
    if provider == 'moge2':
        return
    meta = bg['depth_calibration']
    if 'moge_fov_deg' in meta:
        meta['provider_fov_deg'] = meta.pop('moge_fov_deg')
    meta['intrinsics_provider'] = provider
    for data in (bg['camera'],meta):
        for k in ('fov_source','scale_source'):
            if k in data:
                data[k] = data[k].replace('moge2',provider)
    if bg['camera'].get('scale_source') == provider+'_metric_default':
        bg['camera']['scale_source'] = provider+'_unanchored'
        meta['metric_confidence'] = 'unanchored'
    if bg.get('wireframe_path'):
        write(Path(bg['wireframe_path']).parent/'bg_camera.json',bg)


def bounded_foreground(inventory, bg_spec):
    """Use planned IDs once, keeping uncertain sizes for the shared geometric solver."""
    ground = next((s['id'] for s in bg_spec['surfaces'] if s['role'] in ('floor','ground')), 'floor')
    rows = []
    for n in inventory['nodes']:
        if n['role'] != 'object':
            continue
        words = set(re.findall('[a-z]+',n['query'].lower()))
        kind = ('chair_seat' if words & {'chair','armchair','stool'} else
                'flat_rect' if words & {'rug','carpet','picture','frame','screen','painting','mat'} else
                'rotational' if words & {'pot','vase','bottle'} else 'furniture_box')
        rows.append(dict(n, support_id=ground, geom_kind=kind,
                         flags=int(n['orientation_check'])+2*int(n.get('has_attached',False)),
                         route_hint='whole_composite_3dgen' if n.get('has_attached') else 'hero_3dgen'))
    if not rows:
        raise InvalidRoute('No foreground IDs in planned inventory')
    anchor = inventory['anchor_id']
    return dict(nodes=rows, anchor_id=anchor if anchor in {n['id'] for n in rows} else rows[0]['id'])


def _spans_neighbours(node, box, nodes):
    """A merged group can have high IoU with a partly occluded central object."""
    prior = node.get('bbox_xyxy')
    if not prior:
        return False
    phrase = node['query'].lower().split()[-2:]
    for other in nodes:
        b = other.get('bbox_xyxy')
        if not b or other['id']==node['id'] or other['query'].lower().split()[-2:]!=phrase:
            continue
        x,y=(b[0]+b[2])*.5,(b[1]+b[3])*.5
        if (box[0]<x<box[2] and box[1]<y<box[3] and
                not (prior[0]<x<prior[2] and prior[1]<y<prior[3])):
            return True
    return False


def match_instances(nodes, candidates):
    """One detection/mask per ID. Unmatched targets keep their own priors."""
    from native3d.perception.inventory import iou
    unique = []
    for c in sorted(candidates, key=lambda c: -float(c.get('score') or 0)):
        box = c.get('bbox_xyxy')
        if not box or len(box)!=4 or not np.isfinite(box).all() or not (
                0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            continue
        if any(iou(box, p['bbox_xyxy']) > .96 or
               (c.get('mask_path') and c['mask_path']==p['mask_path']) for p in unique):
            continue
        unique.append(c)
    scores = np.zeros((len(nodes),len(unique)))
    for i, n in enumerate(nodes):
        a = n.get('bbox_xyxy')
        query = set(re.findall(r'\w+',n['query'].lower()))
        for j, c in enumerate(unique):
            b = c['bbox_xyxy']
            label = set(re.findall(r'\w+', str(c.get('label','')).lower()))
            overlap = len(query & label) / max(len(query | label), 1)
            if a:
                area = iou(a,b)
                delta = np.linalg.norm((np.add(a[:2],a[2:])-np.add(b[:2],b[2:]))*.5)
                if area>=.27 and _spans_neighbours(n,b,nodes):
                    continue
                if area >= (.27 if overlap else .52):
                    scores[i,j] = area + .12*overlap - .25*delta
            elif overlap and sum(n2['query']==n['query'] for n2 in nodes)==1:
                scores[i,j] = .2*overlap
    return {nodes[i]['id']:unique[j] for i,j in zip(*linear_sum_assignment(-scores))
            if scores[i,j] > 0}


def _dino_queries(phrases):
    """Pack whole labels under the 256-token GroundingDINO text limit, without IO to the network."""
    try:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache('IDEA-Research/grounding-dino-tiny', 'vocab.txt')
        vocab = set(Path(path).read_text('utf-8').splitlines()) if isinstance(path, str) else set()
    except (ImportError, OSError, ValueError):
        vocab = set()

    def cost(text):
        # BERT basic tokenization + greedy WordPiece for ASCII. Without the local
        # vocabulary or for other scripts, use a conservative UTF-8 byte bound.
        if not vocab or not text.isascii():
            return len(text.encode('utf-8'))
        count = 0
        for word in re.findall(r'[a-z0-9]+|[^a-z0-9\s]', text.lower()):
            start = 0
            while start < len(word):
                end = len(word)
                while end > start and (('##' if start else '') + word[start:end]) not in vocab:
                    end -= 1
                count += 1
                start = max(start + 1, end)
        return count

    parts, used = [], 0
    for phrase in dict.fromkeys(phrases):
        # Includes one delimiter per label and reserves room for special tokens.
        if not phrase.strip() or len(phrase) > 4096:
            raise InvalidRoute('Invalid DINO label length')
        size = cost(phrase) + 1
        if size > 252:
            raise InvalidRoute('Individual label exceeds DINO text capacity')
        if used + size > 252:
            yield ' . '.join(parts)
            parts, used = [], 0
        parts.append(phrase)
        used += size
    if parts:
        yield ' . '.join(parts)


def foreground(nodes, providers, trace, batch):
    from native3d.perception.chains.single_chain import _mask_map_from_results
    det, mask = providers['detector'],providers['mask']
    plan = trace.get('completed_plan', {})
    scopes = {}
    for n in plan.get('nodes', []):
        scopes.setdefault(n['brick'],set()).update(n['targets'])
    priors = {n['id']:n['bbox_xyxy'] for n in nodes}
    boxes = dict(priors)
    selected = [n for n in nodes if not plan or n['id'] in scopes.get('get_bbox',set())
                or not n.get('bbox_xyxy')]
    matches = {}
    def query(rows):
        return ' . '.join(dict.fromkeys(n['query'] for n in rows))

    if det != 'vlm_detect' and selected:
        prompts = (_dino_queries(n['query'] for n in selected) if det == 'dino'
                   else [query(selected)])
        requests = [dict(request_id='fg_bbox_'+det+(f'_{i}' if i else ''), recipe='locate',
                         provider=det, prompt=text) for i,text in enumerate(prompts)]
        rows = batch('stage2_locate', requests)
        if len(rows) != len(requests) or any(r.get('status') != 'completed' for r in rows):
            raise RuntimeError(f'{det} did not complete')
        # Assign globally so overlapping proposals across chunks cannot claim two IDs.
        matches = match_instances(selected, [b for r in rows for b in r.get('boxes', [])])
        boxes.update({iid:r['bbox_xyxy'] for iid,r in matches.items()})
        trace['executed'].append(dict(brick='get_bbox', provider=det,
                                      requested=[n['id'] for n in selected], matched=list(matches),
                                      query_groups=len(requests)))
    else:
        trace['skipped'].append(dict(brick='get_bbox', reason='inventory_priors'))
    req = dict(request_id='fg_masks_'+mask, recipe='segment', provider=mask)
    if mask == 'sam2':
        req['targets'] = [dict(instance_id=n['id'],label=n['query'],bbox_xyxy=boxes[n['id']])
                          for n in nodes if boxes[n['id']]]
        if not req['targets']:
            raise InvalidRoute('No valid boxes for SAM2')
    else:
        req['prompt'] = query(nodes)
    rows = batch('stage2_fg_masks',[req])
    if not rows or rows[0].get('status') != 'completed':
        raise RuntimeError(f'{mask} did not complete')
    if mask == 'sam3':
        masks = {iid:c['mask_path'] for iid,c in match_instances(nodes,
                 [m for m in rows[0].get('masks',[]) if m.get('mask_path') and
                  Path(m['mask_path']).is_file()]).items()}
    else:
        masks = _mask_map_from_results(rows, list(priors))
    trace['executed'].append(dict(brick='get_mask',provider=mask, matched=list(masks)))
    trace['target_evidence'] = {
        iid:dict(inventory_box=box, segment_box=boxes[iid] if mask=='sam2' else None,
                 box_source=det if iid in matches else 'inventory',
                 proposed_mask=masks.get(iid)) for iid,box in priors.items()}
    trace['missing_masks'] = sorted(set(priors)-set(masks))
    trace['degraded'] = bool(trace['missing_masks'] or
                            (det!='vlm_detect' and selected and not matches))
    return masks


def align_bindings(bound, private, mapping):
    lookup = {row['mask_path']:cid for cid,row in private['candidates'].items()}
    for n in bound['nodes']:
        # A provisional association must not survive an unbound or removed ID.
        key = lookup.get(mapping.get(n['id']))
        n['candidates'] = [key] if key else []


def finish(folder,trace,bindings,fg_nodes,geometry,stats,revisions):
    from native3d.runtime.storage import digest
    trace['revisions'].extend(revisions)
    trace['plan_execution'] = []
    trace['final_missing_masks'] = sorted(n['id'] for n in fg_nodes if n['id'] not in bindings)
    trace['degraded'] = bool(trace['degraded'] or trace['final_missing_masks'])
    for node in trace.get('completed_plan',{}).get('nodes',[]):
        kind = node['brick']
        done = [iid for iid in node['targets'] if (
            (kind=='get_bbox' and trace['target_evidence'].get(iid,{}).get('box_source') not in (None,'inventory'))
            or (kind=='get_mask' and iid in bindings)
            or (kind=='get_visible_geometry' and stats.get(iid,{}).get('valid')))]
        if kind=='room_structure':
            # Stage 1 may rename a surface. Never certify an unmatched planned ID.
            done=[iid for iid in node['targets'] if iid in bindings and iid not in stats]
        trace['plan_execution'].append(dict(node=node['id'],brick=kind,consumed=done,
                unresolved=sorted(set(node['targets'])-set(done))))
    trace['executed'].append(dict(brick='get_point_map', provider=trace['resolved']['providers']['geometry'],
                                  geometry_path=str(geometry)))
    for n in fg_nodes:
        iid = n['id']
        path = bindings.get(iid)
        record = trace['target_evidence'][iid]
        trace['consumed'].append(dict(id=iid, mask=path,
                                      sha256=digest(Path(path)) if path else None,
                                      retained=bool(path and record['proposed_mask']==path),
                                      statistics=stats.get(iid,{})))
    publish(folder,trace)


def review(folder,cfg,receipt,trace):
    from native3d.perception.chains.default import _review_attempt_health
    policy = cfg.get('subagent_chain',{})
    gate = _review_attempt_health(receipt, wall_residual_limit=policy.get('wall_residual_revise_m',.15),
                                  min_median_iou=policy.get('min_median_shape_iou',.65))
    trace['review'] = gate
    publish(folder,trace)
    write(folder/'chain/chain_trace.json',trace)
    receipt.update(chain_attempts=1, chain_max_attempts=1, chain_review=gate,
                   chain_selection=trace['requested']['selection'],chain_template=trace['requested']['template'],
                   plan_id=trace['plan_id'], chain_degraded=trace['degraded'],
                   chain_trace_path=str(folder/'expert_chain.json'))


def run(image, folder, config, **kwargs):
    from native3d.perception.chains import single_chain as perception_single_chain
    from native3d.perception.chains import default as perception_subagent_chain
    cfg = config['perception']
    options = cfg['expert_chain']
    if (kwargs['planning_mode_label']=='bounded') != (options.get('template')=='bounded_hq'):
        raise InvalidRoute('bounded_hq must be paired with bounded mode')
    return perception_single_chain.run(
        image, folder, config, **kwargs, with_sam=False, enable_pre_relations=True,
        enable_mask_repair=cfg.get('subagent_chain',{}).get('enable_mask_repair',True),
        protocol_label=perception_subagent_chain.PROTOCOL, chain_options=options)
