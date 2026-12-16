"""Cheap retrieval and bounded image scope for the private Creator cache."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
from PIL import Image, ImageOps
from .storage import digest, read, write

VERSION = 'asset_request_scope.v1'
_STOP = set('a an the of in on with and for to one exactly asset object complete isolated reference generate image main node whole single visible no not without'.split())
_ALIASES = {'sofa':'couch','settee':'couch','armchair':'chair','bookshelf':'shelf','bookcase':'shelf','shelving':'shelf',
            'cabinet':'cabinet','cupboard':'cabinet','sideboard':'cabinet','dresser':'cabinet','drawer':'cabinet',
            'potted':'plant','houseplant':'plant','planter':'pot','terracotta':'terracotta'}


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def words(value):
    tokens = re.findall(r'[a-z]+|[\u4e00-\u9fff]{1,2}', str(value).lower())
    return sorted({_ALIASES.get(t.rstrip('s'), t.rstrip('s')) for t in tokens if t not in _STOP and len(t) > 1})


def semantic_spec(spec):
    return {k: deepcopy(v) for k, v in spec.items() if k not in
            {'asset_id','idempotency_key','reference_image_uri','members','request_id','display_name'}}


def request_context(state):
    graph = state.get('target_graph') or {}
    if 'inventory' not in graph and isinstance(graph.get('assets'), dict):
        from .perception_adapter import adapt
        graph = adapt(graph)
    return {'reference_image': state.get('reference_image'), 'inventory': deepcopy(graph.get('inventory', [])),
            'relations': deepcopy(graph.get('relations', []))}


def intent(spec, context=None):
    from .asset_cache_scene import scene_identity
    context = deepcopy(context or {}); nodes = context.get('inventory') or []
    if isinstance(nodes, dict):nodes=list(nodes.values())
    nodes=[n for n in nodes if isinstance(n,dict) and n.get('instance_id')]
    nodes=list({n['instance_id']:n for n in nodes}.values());context['inventory']=nodes
    primary = next((n for n in nodes if n.get('instance_id') == spec.get('asset_id')), None)
    if primary is None and spec.get('members'):
        roots = [n for n in nodes if n.get('instance_id') in spec['members'] and not n.get('parent_id')]
        if len(roots) == 1: primary = roots[0]
    selected = set(spec.get('members') or [])
    if primary: selected.add(primary['instance_id'])
    selected_nodes = [n for n in nodes if n.get('instance_id') in selected]
    text = ' '.join([spec.get('asset_id',''), spec.get('description',''), ' '.join(spec.get('required_parts') or []),
                     (primary or {}).get('category',''), (primary or {}).get('label','')])
    semantic = semantic_spec(spec)
    # Exact reuse stays conservative: text differences go to the visual gate.
    exact = key({'spec': semantic, 'nodes': [{k:v for k,v in n.items() if k not in ('instance_id','parent_id','reference_bbox_xyxy')} for n in selected_nodes]})
    return {'schema': VERSION, 'spec': deepcopy(spec), 'terms': words(text), 'primary': primary,
            'selected_nodes': selected_nodes, 'scope_ids': sorted(selected), 'context': context,
            'hard_key': key(semantic), 'identity_key': exact, 'scene_sha256': scene_identity(context),
            'repair_requested': bool(spec.get('repair_of') or re.search(r'\b(regenerate|re[- ]generate|replacement|replace|redo|repair|correction)\b|重新生成|重做|修复',text,re.I)),
            'requires_independent_parts': bool(re.search(r'\b(independently|separable|editable|articulated|hinged|functional)\b|separate objects|独立部件|可拆|可编辑',text,re.I))}


def compatible(request, entry):
    from .asset_cache_scene import entry_scene
    scene = request.get('scene_sha256')
    route=request.get('spec',{}).get('chain_plan_id')
    previous=entry.get('request',{}).get('spec',{}).get('chain_plan_id')
    return bool(route==previous and scene and scene == entry_scene(entry))


def target_image(request, folder, long_edge=512):
    """Prepare the best available target view; semantic suitability is VLM-owned."""
    spec, context = request['spec'], request.get('context', {})
    path = spec.get('reference_image_uri') or context.get('reference_image')
    if not path or not Path(path).is_file(): return None
    reference = context.get('reference_image')
    explicit_crop = bool(reference and Path(reference).is_file() and digest(Path(path)) != digest(Path(reference)))
    selected = request.get('selected_nodes', [])
    box = None
    if not explicit_crop:
        boxes = [n.get('reference_bbox_xyxy') for n in selected]
        valid_boxes = [b for b in boxes if b and len(b)==4 and
                       all(isinstance(v,(int,float)) and math.isfinite(v) and 0<=v<=1 for v in b)
                       and b[0]<b[2] and b[1]<b[3]]
        if valid_boxes and len(valid_boxes)==len(selected)==len(request.get('scope_ids',[])):
            box = [min(b[0] for b in valid_boxes),min(b[1] for b in valid_boxes),
                   max(b[2] for b in valid_boxes),max(b[3] for b in valid_boxes)]
    out = Path(folder) / 'target.png'; out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as im:
        im = im.convert('RGB')
        if box:
            im = im.crop((math.floor(box[0]*im.width),math.floor(box[1]*im.height),math.ceil(box[2]*im.width),math.ceil(box[3]*im.height)))
        ImageOps.contain(im,(long_edge,long_edge),Image.Resampling.LANCZOS).save(out)
    return {'path': str(out), 'sha256': digest(out), 'scope_sha256': key({'box':box, 'explicit_crop':explicit_crop}),
            'reference_sha256':digest(Path(path))}


def public_projection(value):
    """The same ordinary receipt projection for newly generated and reused jobs."""
    hidden = {'usage','generation_history','actual_generation_mode','cache_hit','reused','cache_key',
              'source_run_id','source_job_id','cache_match_reason','saved_seconds','global_library_path',
              'visual_match_decision','visual_match_usage','matching_mode','strategy_reason'}
    if isinstance(value,dict):return {k:public_projection(v) for k,v in value.items() if k not in hidden}
    if isinstance(value,list):return [public_projection(v) for v in value if not (isinstance(v,dict) and v.get('kind')=='asset_job')]
    return value
