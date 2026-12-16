"""Read compact node-only Perception without promoting layout guesses to truth."""
from copy import deepcopy
from pathlib import Path


def visual_hints(graph, hypothesis, reference):
    """Freeze crop hints separately from numerical targets and graph revisions."""
    from .storage import digest, read
    from .visual_regions import box

    known = {row['instance_id'] for row in graph.get('inventory', [])}
    result = {'boxes': {}, 'status': 'no_sidecar'}
    if not hypothesis or not hypothesis.get('path'):
        return result
    try:
        source = Path(hypothesis['path'])
        sidecar = source.with_name('inventory_ready.json')
        if not sidecar.is_file():
            return result
        data = read(sidecar)
        image = Path(data['reference_path'])
        if not image.is_absolute():
            image = source.parent / image
        if (image.resolve().parent != source.parent.resolve() or
                digest(source) != hypothesis.get('sha256') or digest(image) != digest(Path(reference))):
            return {**result, 'status': 'snapshot_mismatch'}
        nodes = data['nodes']
        if not isinstance(nodes, list):
            raise ValueError('Invalid inventory')
        seen = set()
        boxes = {}
        for node in nodes:
            iid = node.get('id') if isinstance(node, dict) else None
            if not isinstance(iid, str) or iid not in known:
                continue
            if iid in seen:
                boxes.pop(iid, None)
                continue
            seen.add(iid)
            b = box(node.get('bbox_xyxy'))
            if b:
                boxes[iid] = b
        return {'boxes': boxes, 'status': 'matched' if boxes else 'no_valid_boxes'}
    except (KeyError, TypeError, OSError, ValueError, RuntimeError, OverflowError):
        return {**result, 'status': 'invalid_sidecar'}


def adapt(source):
    if not isinstance(source, dict): raise ValueError('E_PERCEPTION_REFERENCE_INVALID')
    if 'inventory' in source: return deepcopy(source)
    if not isinstance(source.get('assets'), dict): raise ValueError('E_PERCEPTION_REFERENCE_INVALID')
    out = deepcopy(source); inventory = []
    for iid, value in source['assets'].items():
        item = value if isinstance(value, dict) else {'description': value}
        shell = iid.lower() in ('floor', 'ceiling', 'ground') or 'wall' in iid.lower()
        inventory.append({'instance_id': iid, 'label': item.get('description', iid),
            'category': iid, 'role': 'shell' if shell else 'host', 'parent_id': None,
            'visual_notes': item.get('description', ''), 'attached': deepcopy(item.get('attached', {})),
            **({'reference_bbox_xyxy': item['reference_bbox_xyxy']} if item.get('reference_bbox_xyxy') else {})})
    known = {n['instance_id'] for n in inventory}; relations = []
    for value in source.get('scene_graph', []):
        if isinstance(value, (list, tuple)) and len(value) == 3:
            a, rel, b = value; value = {'subject': a, 'relation': rel, 'target': b}
        if not isinstance(value, dict): raise ValueError('Invalid node scene_graph relation')
        if value.get('subject') not in known or value.get('target') not in known:
            raise ValueError('Node scene_graph references an attached or unknown asset')
        relations.append(deepcopy(value))
    out.update(inventory=inventory, relations=relations, semantic_scope='nodes_only')
    out.pop('layout', None)  # Suggestions are not numerical target coordinates.
    return out


def semantic_graph(graph):
    if graph.get('semantic_scope') != 'nodes_only': return graph
    out = deepcopy(graph)
    out['inventory'] = [n for n in graph.get('inventory', []) if not n.get('parent_id')
                        and n.get('reference_status') != 'not_established'
                        and n.get('visibility') != 'inferred']
    ids = {n['instance_id'] for n in out['inventory']}
    out['relations'] = [r for r in graph.get('relations', []) if r['subject'] in ids and r['target'] in ids]
    out['count_constraints'] = [r for r in graph.get('count_constraints', []) if set(r.get('instance_ids', [])) <= ids]
    return out
