"""Typed dependency completion lowered to existing cached worker recipes."""
from copy import deepcopy
import hashlib
import json
import re

from native3d.perception.bricks.contracts import (
    ATOMIC_BRICK_CARDS,
    ATOMIC_PROVIDERS,
    CARDS,
    PROVIDERS,
    PROTOCOL,
    RECOMMENDED_CHAINS,
)


def resolve_recommended_chain(name='camera0_constrained_3stage', provider_overrides=None, constraints=None):
    """Expand and validate a named Recommended Chain DAG with explicit providers and Harness adapters."""
    if name not in RECOMMENDED_CHAINS:
        raise PlanError('Unknown recommended chain: ' + str(name))
    tpl = deepcopy(RECOMMENDED_CHAINS[name])
    chosen = {**tpl['default_providers'], **(provider_overrides or {})}
    for k, v in chosen.items():
        if k not in ATOMIC_PROVIDERS or v not in ATOMIC_PROVIDERS[k]:
            raise PlanError(f'Unsupported atomic provider {k}={v}')
    for k, v in (constraints or {}).items():
        if k in ATOMIC_PROVIDERS and chosen.get(k) != v:
            # Map legacy mask constraint 'sam3' only when explicitly forced; allow recommended chain defaults otherwise
            if v in ATOMIC_PROVIDERS[k]:
                chosen[k] = v
            else:
                raise PlanError(f'Explicit provider constraint violated: {k}={v}')
    nodes = {}
    for raw in tpl['nodes']:
        nid, brick = raw['id'], raw['brick']
        if brick not in ATOMIC_BRICK_CARDS:
            raise PlanError('Unsupported atomic brick: ' + str(brick))
        card = ATOMIC_BRICK_CARDS[brick]
        pfield = card.get('provider_field')
        nodes[nid] = {
            **deepcopy(raw),
            'kind': card['kind'],
            'provider': chosen[pfield] if pfield else None,
            'output': card['output'],
        }
    ordered, visiting, visited = [], set(), set()

    def visit(nid):
        if nid in visiting:
            raise PlanError('Cyclic recommended chain')
        if nid in visited:
            return
        visiting.add(nid)
        for ref in nodes[nid]['inputs'].values():
            if ref not in nodes:
                raise PlanError(f'Missing dependency {ref} for {nid}')
            visit(ref)
        visiting.remove(nid)
        visited.add(nid)
        ordered.append(nodes[nid])

    for nid in nodes:
        visit(nid)

    plan_obj = {
        'protocol': 'subagent_brick_chain_v1',
        'recommended_chain': name,
        'providers': chosen,
        'nodes': ordered,
        'adapters': list(tpl['adapters']),
        'revise_rules': list(tpl['revise_rules']),
    }
    plan_obj['plan_id'] = signature(plan_obj)
    return plan_obj


class PlanError(ValueError):
    pass


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def complete(plan, inventory, defaults, constraints=None, *, pose_allowed=True, dataflow=False):
    if not isinstance(plan, dict) or set(plan)-{'providers', 'nodes', 'queries', 'pose'}:
        raise PlanError('Invalid chain_plan fields')
    chosen = {**defaults, **plan.get('providers', {})}
    if set(chosen) != set(PROVIDERS) or any(chosen[k] not in v for k, v in PROVIDERS.items()):
        raise PlanError('Unsupported provider')
    for k, v in (constraints or {}).items():
        if k not in PROVIDERS or chosen[k] != v:
            raise PlanError('Explicit provider constraint violated: '+k)
    pose = plan.get('pose', 'optional' if pose_allowed else 'off')
    if pose not in ('off', 'optional', 'required') or (not pose_allowed and pose != 'off'):
        raise PlanError('Invalid/forbidden pose policy')
    inv = deepcopy(inventory)
    by_id = {n['id']: n for n in inv['nodes']}
    queries = plan.get('queries', {})
    if not isinstance(queries, dict) or set(queries)-set(by_id):
        raise PlanError('Queries must refer to inventory IDs')
    for iid, query in queries.items():
        if not isinstance(query, str) or not query.strip() or '.' in query or len(query)>120:
            raise PlanError('Query must be one short phrase')
        by_id[iid]['query'] = ' '.join(query.strip().lower().split())
    original = plan.get('nodes')
    if not isinstance(original, list) or not 1 <= len(original) <= 16:
        raise PlanError('Plan requires 1..16 explicit nodes')
    nodes = {}
    for raw in original:
        if not isinstance(raw, dict) or set(raw)-{'id', 'brick', 'targets', 'inputs'}:
            raise PlanError('Invalid node fields')
        iid, brick = raw.get('id'), raw.get('brick')
        if not isinstance(iid, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,47}', iid) or iid in nodes or brick not in CARDS:
            raise PlanError('Invalid/duplicate node ID or unsupported brick')
        targets = raw.get('targets', [])
        if not isinstance(targets, list) or any(not isinstance(t, str) or t not in by_id for t in targets) or len(set(targets)) != len(targets):
            raise PlanError('Invalid target IDs')
        if bool(targets) != CARDS[brick]['targets']:
            raise PlanError('Targets do not match brick contract')
        # The legacy recipes bind dependencies by canonical query/provider keys.
        # Normalize equivalent target sets so producer and consumer truly share
        # the same inference, even when an agent reverses input target order.
        targets = sorted(targets, key=list(by_id).index)
        if brick == 'room_structure' and any(by_id[t]['role']=='object' for t in targets):
            raise PlanError('room_structure requires visible structural targets')
        if brick == 'get_visible_geometry' and any(by_id[t]['role']!='object' for t in targets):
            raise PlanError('get_visible_geometry requires object targets')
        if not isinstance(raw.get('inputs', {}), dict):
            raise PlanError('inputs must map ports to node IDs')
        nodes[iid] = {'id': iid, 'brick': brick, 'targets': targets,
                      'inputs': deepcopy(raw.get('inputs', {})), 'origin': 'agent'}
    if sum(n['brick']=='get_point_map' for n in nodes.values())>1:
        raise PlanError('Use one shared point-map node')
    output_bricks = {'masks': 'get_mask', 'geometry': 'get_point_map', 'boxes': 'get_bbox'}

    def dependency(kind, targets):
        brick = output_bricks[kind]
        matches = [n for n in nodes.values() if n['brick']==brick and sorted(n['targets'])==sorted(targets)]
        if not matches and dataflow and targets:
            supersets = [n for n in nodes.values() if n['brick']==brick and set(targets)<=set(n['targets'])]
            if supersets:
                smallest = min(len(n['targets']) for n in supersets)
                matches = [n for n in supersets if len(n['targets'])==smallest]
        if len(matches)>1:
            raise PlanError('Ambiguous dependency; supply explicit inputs')
        if matches:
            return matches[0]['id']
        iid = 'auto_'+str(len(nodes))
        while iid in nodes:
            iid += '_'
        nodes[iid] = {'id': iid, 'brick': brick, 'targets': targets, 'inputs': {}, 'origin': 'harness'}
        return iid

    done = set()
    while len(done)<len(nodes):
        for iid in list(nodes):
            if iid in done:
                continue
            node = nodes[iid]
            required = dict(CARDS[node['brick']]['inputs'])
            if node['brick']=='get_mask' and chosen['mask']=='sam2':
                required['boxes'] = 'boxes'
            if set(node['inputs'])-set(required):
                raise PlanError('Unsupported input port: '+iid)
            for port, kind in required.items():
                targets = [] if kind=='geometry' else node['targets']
                ref = node['inputs'].get(port)
                if ref is None:
                    ref = dependency(kind, targets)
                    node['inputs'][port] = ref
                if not isinstance(ref, str) or ref not in nodes or CARDS[nodes[ref]['brick']]['output'] != kind:
                    raise PlanError('Missing or mistyped dependency: '+iid+'.'+port)
                if not (set(targets)<=set(nodes[ref]['targets']) if dataflow else sorted(nodes[ref]['targets'])==sorted(targets)):
                    raise PlanError('Dependency targets must match consumer')
            done.add(iid)
    ordered, visiting, visited = [], set(), set()
    def visit(iid):
        if iid in visiting:
            raise PlanError('Cyclic chain')
        if iid in visited:
            return
        visiting.add(iid)
        for ref in nodes[iid]['inputs'].values():
            visit(ref)
        visiting.remove(iid); visited.add(iid); ordered.append(nodes[iid])
    for iid in nodes:
        visit(iid)
    requests = []
    for node in ordered:
        brick = node['brick']
        r = {'request_id': node['id']}
        if dataflow:
            r.update(inputs=deepcopy(node['inputs']), target_queries=[by_id[t]['query'] for t in node['targets']],
                     target_ids=list(node['targets']))
        if node['targets']:
            r['prompt'] = ' . '.join(dict.fromkeys(by_id[t]['query'] for t in node['targets']))
        if brick=='get_bbox':
            r.update(recipe='locate', provider=chosen['detector'])
        elif brick=='get_mask':
            r.update(recipe='segment', provider=chosen['mask'], detector=chosen['detector'])
        elif brick=='get_point_map':
            r.update(recipe='geometry', provider=chosen['geometry'])
        else:
            r.update(recipe='objects_spatial' if brick=='get_visible_geometry' else 'room_structure',
                     provider=chosen['geometry'], mask_provider=chosen['mask'], detector=chosen['detector'])
            if brick=='get_visible_geometry':
                r['mode'] = 'visible_geometry'
        requests.append(r)
    return {'protocol': PROTOCOL, 'plan_id': signature(plan), 'proposed': deepcopy(plan),
            'nodes': ordered, 'requests': requests, 'providers': chosen, 'inventory': inv, 'pose': pose,
            'execution': 'topological recipes; provider nodes shared by persistent worker cache'}


def review(raw, chain, *, remaining):
    if not isinstance(raw, dict) or set(raw)-{'decision','reason','evidence_ids','plan'}:
        raise PlanError('Invalid chain_review')
    if raw.get('decision') not in ('accept','revise','partial') or not isinstance(raw.get('reason'), str) or not raw['reason'].strip():
        raise PlanError('Review requires decision and reason')
    ids = raw.get('evidence_ids')
    if not isinstance(ids, list) or any(i not in {n['id'] for n in chain['nodes']} for i in ids):
        raise PlanError('Review cites unknown evidence')
    if raw['decision']=='accept' and not ids:
        raise PlanError('Acceptance must cite observed evidence')
    result = deepcopy(raw)
    if result['decision']=='revise' and remaining<=0:
        result.update(decision='partial', budget_exhausted=True)
    elif result['decision']=='revise' and not isinstance(result.get('plan'), dict):
        raise PlanError('Revision requires a complete replacement plan')
    return result


def validate_paper(nodes):
    """Validate ordered, provider-specific input and output ports before any inference."""
    from native3d.perception.bricks.contracts import PAPER_BRICKS, PAPER_ADAPTERS, PAPER_PORTS
    produced = {}
    for node in nodes:
        nid, brick, provider = node['id'], node['brick'], node['provider']
        key = (brick,provider)
        adapter = brick in PAPER_ADAPTERS
        expected = PAPER_ADAPTERS[brick] if adapter and provider=='harness' else PAPER_BRICKS.get(brick,{}).get(provider)
        if not expected or nid in produced or node['output']!=expected:
            raise PlanError('Unknown or duplicate brick or incorrect output: '+nid)
        if node['kind'] != ('adapter' if adapter else 'brick'):
            raise PlanError('Incorrect operation kind: '+nid)
        actual = {port:produced.get(parent) for port,parent in node['inputs'].items()}
        if actual!=PAPER_PORTS.get(key,{}):
            raise PlanError('Missing, unordered or incompatible edges for '+nid)
        produced[nid] = expected
    return produced


def complete_paper(tasks, *, geometry='moge2', detector=None, mask=None,
                   retained=False, has_boxes=False, inventory_boxes=False):
    """Compile result requests into shared, typed dependencies in execution order.

    The source RGB, target queries and scene calibration are external inputs.
    A provider is a node attribute. It is never a separate stage or a callable
    supplied by the agent. The resulting graph also drives the executor.
    """
    from native3d.perception.bricks.contracts import PAPER_BRICKS, PAPER_ADAPTERS, PAPER_TASKS, PAPER_PROTOCOL
    if (not tasks or any(t not in PAPER_TASKS for t in tasks)
            or ('trace' in tasks and set(tasks) != {'trace'})):
        raise PlanError('Specify supported outputs or trace alone')
    if detector and inventory_boxes:
        raise PlanError('Choose a detector or retained boxes')
    if geometry not in PROVIDERS['geometry'] or (mask and mask not in PROVIDERS['mask']):
        raise PlanError('Invalid geometry or segmentation provider')
    if detector and detector not in PROVIDERS['detector']:
        raise PlanError('Invalid detector')
    if inventory_boxes and not has_boxes:
        raise PlanError('Missing inventory boxes')
    if detector and mask == 'sam3' and not set(tasks).intersection(('localization','segmentation_boxes')):
        raise PlanError('Text segmentation cannot consume detections')
    if mask == 'sam3' and 'segmentation_boxes' in tasks:
        raise PlanError('Box segmentation requires SAM2')
    if mask == 'sam2' and 'segmentation_text' in tasks:
        raise PlanError('Text segmentation requires SAM3')
    outputs, nodes, shared = {}, [], {}

    def add(brick, provider, **inputs):
        key = (brick, provider, tuple(sorted(inputs.items())))
        if key in shared:
            return shared[key]
        kind = 'adapter' if brick in PAPER_ADAPTERS else 'brick'
        out = PAPER_ADAPTERS[brick] if kind == 'adapter' else PAPER_BRICKS[brick][provider]
        nid = 'n' + str(len(nodes) + 1)
        nodes.append(dict(id=nid, kind=kind, brick=brick, provider=provider,
                          inputs=inputs, output=out))
        shared[key] = nid
        return nid

    def boxes():
        return add('get_bbox', 'vlm_detect' if inventory_boxes else detector or 'dino')

    def masks():
        if mask == 'sam3':
            return add('get_mask','sam3')
        if inventory_boxes or detector or 'segmentation_boxes' in tasks:
            return add('get_mask','sam2', boxes=boxes())
        if retained and mask is None:
            return add('get_mask','retained')
        if has_boxes:
            return add('get_mask','sam2', boxes=add('get_bbox','vlm_detect'))
        return add('get_mask','sam2', boxes=boxes())

    for task in dict.fromkeys(tasks):
        if task == 'trace':
            continue
        if task == 'localization':
            result = boxes()
        elif task == 'segmentation_text':
            result = add('get_mask','sam3')
        elif task == 'segmentation_boxes':
            result = add('get_mask','sam2', boxes=boxes())
        elif task == 'camera':
            result = add('get_camera','vggt')
        elif task == 'depth':
            result = add('get_depth','da3_small')
        elif task == 'point_map':
            result = add('get_point_map',geometry)
        elif task == 'oriented_layout':
            pose = add('get_layout','sam3d', masks=masks(),
                       geometry=add('get_point_map',geometry))
            result = add('camera_to_scene','pose', pose=pose)
        else:
            mode = 'depth' if task in ('asset_depth','bounds_from_depth') else 'points'
            grid = add('get_depth','da3_small') if mode == 'depth' else add('get_point_map',geometry)
            result = add('sample_'+mode, 'harness', grid=grid, masks=masks())
            if task.startswith('bounds_from_'):
                points = add('camera_to_scene', mode, samples=result)
                result = add('get_layout','geometry', points_scene=points)
        outputs[task] = result
    validate_paper(nodes)
    return dict(protocol=PAPER_PROTOCOL, tasks=list(dict.fromkeys(tasks)),
                nodes=nodes, outputs=outputs, plan_id=signature([nodes,outputs]))
