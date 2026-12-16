"""Scene and asset identities, matching inputs, and preview creation."""

from functools import lru_cache
import hashlib
import json
import math
import re
from pathlib import Path
from copy import deepcopy

from PIL import Image, ImageOps, ImageDraw

from native3d.runtime.storage import digest, read, write, locked


POLICY = 'scene_visual_v2'


@lru_cache(maxsize=256)
def _image_identity(path, size, mtime_ns):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
        h = hashlib.sha256(('scene_rgb_v1:' + str(image.size)).encode())
        h.update(image.tobytes())
        return h.hexdigest()


def scene_identity(context):
    path = (context or {}).get('reference_image')
    if not path:
        return None
    try:
        path = Path(path).resolve(); stat = path.stat()
        return _image_identity(str(path), stat.st_size, stat.st_mtime_ns)
    except (OSError, ValueError):
        return None


def prepared_package(package):
    """The library contains +Z-up/+Y-front, bottom-centred metre packages."""
    if any(package.get(k) != v for k, v in {
        'schema_version': 'native3d_asset_package.v1', 'collection': 'N3D_ASSET',
        'root_object': 'N3D_ROOT', 'up_axis': '+Z', 'front_axis': '+Y',
        'units': 'm', 'origin': 'assembly_bottom_center',
        'size_source': 'measured_packaged_geometry',
    }.items()):
        return False
    size = package.get('size_wdh')
    return (isinstance(size, (list, tuple)) and len(size) == 3 and
            all(isinstance(v, (int, float)) and not isinstance(v, bool) and
                math.isfinite(v) and v > 0 for v in size))


def entry_scene(entry):
    return entry.get('scene_sha256') or scene_identity(entry.get('request', {}).get('context'))


def migrate_index(cache):
    """Idempotent metadata migration; never render, guess a front or edit blobs."""
    from native3d.runtime.storage import locked, write
    with locked(cache.root / 'scene_index.lock'):
        with cache.db() as db:
            rows = db.execute('SELECT id,record FROM entries WHERE id NOT IN '
                              '(SELECT id FROM entry_scenes)').fetchall()
        for entry_id, raw in rows:
            entry = json.loads(raw)
            scene = entry_scene(entry)
            state = ('needs_preparation' if not prepared_package(entry.get('package', {}))
                     else 'ready' if scene else 'needs_scene_identity')
            entry.update(scene_sha256=scene, state=state, reuse_policy=POLICY)
            write(cache.root / 'entries' / (entry_id + '.json'), entry)
            with cache.db() as db:
                db.execute('UPDATE entries SET state=?,record=? WHERE id=?',
                           (state, json.dumps(entry), entry_id))
                db.execute('INSERT OR REPLACE INTO entry_scenes VALUES(?,?)', (entry_id, scene))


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
        from native3d.perception.contracts import adapt
        graph = adapt(graph)
    return {'reference_image': state.get('reference_image'), 'inventory': deepcopy(graph.get('inventory', [])),
            'relations': deepcopy(graph.get('relations', []))}


def intent(spec, context=None):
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


def contact_preview(package,previews,folder):
    sources=list(map(Path,previews[:2]))
    evidence=package.get('canonical_front_evidence') or {}
    if evidence.get('decision_ref'):
        views=read(Path(evidence['decision_ref']).parent/'views.json',{})
        paths=list(map(Path,views.get('images',[])));hashes=views.get('hashes',[])
        if len(paths)==len(hashes)==4 and all(p.is_file() and digest(p)==h for p,h in zip(paths,hashes)):
            sources=paths
    if len(sources)<2:return sources[0] if sources else None
    checksums=[digest(p) for p in sources]
    target=Path(folder)/(key(['asset_multiview.v1',checksums])+'.png');target.parent.mkdir(parents=True,exist_ok=True)
    with locked(target.with_suffix('.lock')):
        if not target.is_file():
            rows=(len(sources)+1)//2
            sheet=Image.new('RGB',(512,rows*272),'white');draw=ImageDraw.Draw(sheet)
            for i,p in enumerate(sources):
                x=(i%2)*256;y=(i//2)*272
                draw.text((x+5,y+2),'Same asset - view '+str(i+1),fill='black')
                with Image.open(p) as im:sheet.paste(ImageOps.contain(im.convert('RGB'),(256,256)),(x,y+16))
            temp=target.with_suffix('.tmp.png');sheet.save(temp);temp.replace(target)
    return target

def refresh_entry_preview(cache,entry):
    """Upgrade preview metadata only; asset bytes and the gate stay unchanged."""
    if entry.get('preview_format')=='multiview.v1':return False
    if not cache.valid(entry):return False
    import shutil
    from native3d.runtime.storage import write,locked
    blob=cache.root/'blobs'/entry['package_sha256']
    previews=[blob/r['name'] for r in entry['files'] if r['name'].startswith('preview_')]
    gallery=contact_preview(entry['package'],previews,cache.root/'preview_gallery')
    if not gallery or gallery in previews:return False
    sha=digest(gallery);name='preview_gallery_'+sha[:20]+'.png'
    with locked(blob/'entry.lock'):
        target=blob/name
        if not target.is_file():
            temp=target.with_suffix('.tmp');shutil.copyfile(gallery,temp);temp.replace(target)
        if digest(target)!=sha:raise ValueError('E_CACHE_PREVIEW_CHANGED')
        entry['files']=[r for r in entry['files'] if r['name']!=name]
        entry['files'].insert(1,{'name':name,'sha256':sha})
        entry.update(preview_name=name,preview_format='multiview.v1')
        write(cache.root/'entries'/(entry['id']+'.json'),entry)
        with cache.db() as db:db.execute('UPDATE entries SET record=? WHERE id=?',(json.dumps(entry),entry['id']))
    return True
