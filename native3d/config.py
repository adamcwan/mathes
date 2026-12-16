"""Compile user settings into the existing engine contract. Never resolve a key here."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = ROOT / 'configs/deployed_codex_compact.json'
EXAMPLE = ROOT / 'mathes.json.example'


def profile_model(expert):
    """Resolve the packaged deployment for low-level calls without a bound model."""
    defaults=json.loads(DEFAULTS.read_text('utf8'))
    api=defaults['verification']['api'] if expert=='verifier' else defaults[expert]
    return api['model']


def config_path(explicit=None):
    if explicit or os.environ.get('MATHES_CONFIG'):
        return Path(explicit or os.environ['MATHES_CONFIG']).expanduser().resolve()
    for parent in (Path.cwd(), ROOT):
        if (parent/'mathes.json').is_file():
            return (parent/'mathes.json').resolve()
    return EXAMPLE


def _fields(data, allowed, label):
    if not isinstance(data, dict):
        raise ValueError(label+' must be an object')
    extra = set(data)-set(allowed)
    if extra:
        raise ValueError('Unknown '+label+' field: '+', '.join(sorted(extra)))


def _clean(data):
    if isinstance(data, list):
        for x in data:
            _clean(x)
    if isinstance(data, dict):
        for key, val in data.items():
            if key.lower() in ('api_key','password','access_token','secret','authorization','headers','token'):
                raise ValueError('Use api_key_env or api_key_file, never an inline secret')
            _clean(val)


def merge(d, patch):
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            merge(d[k], v)
        else:
            d[k] = deepcopy(v)
    return d


def _path(base, name):
    p = Path(os.path.expandvars(str(name))).expanduser()
    return (base/p).resolve().as_posix()


def _blender():
    known = Path('C:/Program Files/Blender Foundation/Blender 5.2/blender.exe')
    return shutil.which('blender') or (str(known) if known.is_file() else 'blender')


def _endpoint(url, *, allow_unset=False):
    if not url:
        raise ValueError('Missing provider URL')
    if re.fullmatch(r'\x24\{[A-Za-z_]\w*\}',url):
        if allow_unset and not os.environ.get(url[2:-1]):
            return url
        url = os.environ.get(url[2:-1])
        if not url:
            raise ValueError('Set the environment variable referenced by the provider URL')
    u = urlsplit(url)
    if u.scheme not in ('http','https') or not u.hostname or u.username or u.password or u.query or u.fragment:
        raise ValueError('Provider URLs require an HTTP(S) host without credentials, query or fragment')
    return url


def _options(c, user, base):
    paths = user.get('paths', {})
    _fields(paths, ['workspace','models','blender','keys','gpu_lock','layout_stack','vision_python',
                    'reference_python','vggt_python','harmony_root','weights','third_party','sam3d_python'], 'paths')
    workspace = Path(_path(base,paths.get('workspace','.runtime')))
    models = Path(_path(base,paths.get('models',workspace/'models')))
    keys = _path(base,paths.get('keys',base/'keys'))
    gpu = _path(base,paths.get('gpu_lock',workspace/'gpu.lock'))
    b = paths.get('blender','auto')
    rt = c['runtime']
    rt.update(NATIVE3D_RUNS_ROOT=str(workspace/'runs'),NATIVE3D_DEPENDENCY_ROOT=str(base),
              NATIVE3D_KEYS_ROOT=keys,NATIVE3D_CURSOR_WORKSPACE=str(base),
              NATIVE3D_PERCEPTION_CACHE_ROOT=str(workspace/'perception_cache'),
              NATIVE3D_VERIFIER_SHARED_ROOT=str(workspace/'verifier_slots'),
              NATIVE3D_BLENDER=_blender() if b=='auto' else _path(base,b))
    for key,folder in [('state_root','provider_resources'),('local_state_root','local_resources'),
                       ('gateway_state_root','creator_lanes')]:
        c['creator_resources'][key]=str(workspace/folder)
    for key,folder in [('asset_cache','assets'),('mesh_cache','geometry')]:
        c[key]['root']=str(workspace/'cache'/folder)
    py = workspace/'environments/vision'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    vision = _path(base,paths.get('vision_python',py))
    c['local_models'].update(vision_python=_path(base,paths.get('reference_python',vision)),
            vggt_python=_path(base,paths.get('vggt_python',vision)),
            layout_stack=_path(base,paths.get('layout_stack',ROOT/'backends/vision')),
            weights=_path(base,paths.get('weights',models/'weights')),
            third_party=_path(base,paths.get('third_party',models/'third_party')),
            sam3d_python=_path(base,paths.get('sam3d_python',workspace/'environments/sam3d'/py.parent.name/py.name)),
            harmony_root=_path(base,paths.get('harmony_root',models/'harmony')))
    c['perception']['vision_python']=vision
    for section in (c['perception'], c['verification']['geometry_tools'], c['scene_fitting'], c['generation']['trellis']):
        section['gpu_lock_path']=gpu
    local=user.get('local_models',{})
    install=local.get('install',['moge2','sam2','sam3','trellis_cpp'])
    if not isinstance(install,list) or not all(isinstance(n,str) for n in install):
        raise ValueError('local_models.install must be a list of model IDs')
    from .dependencies import model_ids
    unknown=set(install)-model_ids()
    if unknown:raise ValueError('Unknown local model: '+', '.join(sorted(unknown)))
    for name in ('trellis','triposr'):
        target=c['generation'][name]
        spec=local.get(name,{})
        target.update(python=_path(base,spec.get('python',sys.executable)),
                      model_dir=_path(base,spec.get('model_dir',models/('trellis_cpp' if name=='trellis' else name))))
        if name=='trellis':
            target['executable']=_path(base,spec.get('executable',models/'trellis_cpp'/('trellis-cli.exe' if os.name=='nt' else 'trellis-cli')))
        if 'source_dir' in spec or name=='triposr':
            target['source_dir']=_path(base,spec.get('source_dir',models/name/'source'))
    return dict(workspace=str(workspace),models=str(models),install=install,
                local={k:v for k,v in local.items() if k!='install'},base=str(base))


def _compile(c,user,base,*,offline=False):
    _clean(user)
    _fields(user,['version','paths','modules','providers','accounts','concurrency','local_models','overrides'],'configuration')
    if type(user.get('version')) is not int or user['version']!=1:
        raise ValueError('Unsupported Mathes configuration version')
    meta=_options(c,user,base)
    mods=user.get('modules',{})
    _fields(mods,['perception','creator','verifier','advisor'],'modules')
    per,creator,ver,adv=[mods.get(k,{}) for k in ('perception','creator','verifier','advisor')]
    _fields(per,['llm','geometry','segmentation','detector'],'perception')
    _fields(creator,['llm','review','correction','cache_judge','image','mesh','mesh_fallback','fine_grained'],'creator')
    _fields(ver,['llm','roles','visual_overview'],'verifier')
    if type(ver.get('visual_overview', True)) is not bool:
        raise ValueError('modules.verifier.visual_overview must be a boolean')
    _fields(adv,['llm','embedding'],'advisor')
    table=user.get('providers',{})
    def provider(name):
        if not isinstance(name,str) or name not in table:
            raise ValueError('Unknown provider binding: '+str(name))
        return deepcopy(table[name])
    def llm(name):
        spec=provider(name)
        kind=spec.pop('type',None)
        _fields(spec,['model','api_key_env','api_key_file','base_url','models','max_concurrency'],'LLM provider')
        if kind not in ('azure_responses','openai_responses','chat_completions'):
            raise ValueError('Unsupported language provider: '+str(kind))
        spec['base_url']=_endpoint(spec.get('base_url'),allow_unset=offline)
        models=spec.get('models',{})
        if not isinstance(models,dict):
            raise ValueError('Expected a role-to-model mapping for '+name)
        names=list(models.values())
        if 'model' in spec:
            names.append(spec['model'])
        if any(not isinstance(value,str) or not value.strip() for value in names):
            raise ValueError('Provider model names must be nonempty strings: '+name)
        if 'api_key_file' in spec:
            spec['api_key_file']=_path(base,spec['api_key_file'])
        spec.update(provider='azure_openai' if kind=='azure_responses' else 'openai',
                    api_protocol='chat_completions' if kind=='chat_completions' else 'responses',
                    transport=kind,provider_id=name)
        return spec
    def bind(target,name,role):
        spec=llm(name)
        for key in ('api_key_file','api_key_env'):
            target[key]=None
        models=spec.pop('models',{})
        target.update(spec)
        if role in ('perception','creator','verifier') and role+'_plan' in models:
            target['plan_model']=models[role+'_plan']
        if role=='perception':
            for subrole,options in target.get('role_options',{}).items():
                if subrole in models:
                    options['model']=models[subrole]
        if role in ('asset_verifier','clean_view_gate') and 'review' in models:
            target['model']=models['review']
        if role in models:
            target['model']=models[role]
    main=creator.get('llm','main_llm')
    fine=creator.get('fine_grained',{})
    _fields(fine,['enabled','max_assets','deadline_seconds','repair_review','cache','llm'],'creator.fine_grained')
    for key in ('enabled','repair_review','cache'):
        if type(fine.get(key,False)) is not bool:
            raise ValueError('Expected boolean for creator.fine_grained.'+key)
    for key in ('max_assets','deadline_seconds'):
        if type(fine.get(key,1)) is not int or fine.get(key,1)<1:
            raise ValueError('Expected positive integer for creator.fine_grained.'+key)
    vname=ver.get('llm','main_llm')
    c['llm_api']=llm(main)
    bind(c['perception'],per.get('llm','main_llm'),'perception')
    bind(c['asset_generator'],main,'creator')
    review=creator.get('review',main)
    for role in ('asset_verifier','clean_view_gate'):
        bind(c[role],review,role)
    bind(c['creator_correction']['api'],creator.get('correction',main),'correction')
    bind(c['asset_cache']['api'],creator.get('cache_judge',review),'cache_judge')
    vc=c['verification']
    bind(vc['api'],vname,'verifier')
    _fields(ver.get('roles',{}),vc['observer_apis'],'verifier.roles')
    for role,target in vc['observer_apis'].items():
        source=adv.get('llm',vname) if role in ('taxonomy','global_advice','effect') else vname
        source=ver.get('roles',{}).get(role,source)
        spec=llm(source)
        if source!=vname:
            bind(target,source,role)
            for k in ('api_key_env','api_key_file'):
                target.setdefault(k,None)
        elif role in spec.get('models',{}):
            target['model']=spec['models'][role]
        elif spec.get('model') and role!='taxonomy':
            target['model']=spec['model']
    vc['parallel']['similarity_hints']=adv.get('embedding',False)
    vc['parallel']['visual_overview']=ver.get('visual_overview',True)
    choice=dict(geometry=per.get('geometry','moge2'),mask=per.get('segmentation','sam2'),detector=per.get('detector','vlm_detect'))
    for k,opts in [('geometry',('moge2','vggt','da3_small')),('mask',('sam2','sam3')),('detector',('vlm_detect','dino','yolo_world'))]:
        if choice[k] not in opts:raise ValueError('Unsupported perception '+k)
    if choice['mask']=='sam3' and choice['detector']!='vlm_detect':
        raise ValueError('Text segmentation cannot take detector boxes')
    if choice!=dict(geometry='moge2',mask='sam2',detector='vlm_detect'):
        meta['perception_choice']=choice
    image=provider(creator.get('image','image_gen'))
    mesh=provider(creator.get('mesh','cloud_mesh'))
    fallback=creator.get('mesh_fallback','local_mesh' if mesh['type']=='hunyuan3d' and 'local_mesh' in table else None)
    back=provider(fallback) if fallback else None
    gen=c['generation']
    if back and (back['type']!='trellis' or mesh['type']!='hunyuan3d'):
        raise ValueError('Fallback requires Hunyuan3D primary and TRELLIS secondary')
    gen['mesh_fallback']['enabled']=bool(back)
    for k in ('hunyuan3d','trellis','triposr'):
        gen[k]['enabled']=False
    gen['mesh_provider']=mesh['type']
    pools={}
    for stage,spec in [('image',image),('mesh',mesh),('fallback',back)]:
        if spec is None:continue
        kind=spec.pop('type')
        if stage=='image':
            if kind not in ('tokenhub_image','openrouter','openai_image'):
                raise ValueError('Unknown image adapter '+kind)
            target=gen['image']
            target['provider']='tokenhub_hy_image' if kind=='tokenhub_image' else kind
            if kind!='tokenhub_image':
                target.pop('endpoint',None)
                if not spec.get('model'):raise ValueError('Specify image model')
        else:
            if kind not in ('hunyuan3d','trellis','triposr','http_mesh'):
                raise ValueError('Unknown mesh adapter '+kind)
            target=gen.setdefault(kind,{})
            target['enabled']=True
        direct = kind=='hunyuan3d' and spec.get('backend')=='hunyuan36_direct'
        if direct:
            target.pop('model',None)
        url_fields = {
            'tokenhub_image': {'endpoint'},
            'openai_image': {'base_url'},
            'openrouter': {'base_url'},
            'hunyuan3d': {'base_url'} if direct else {'submit_url','query_url'},
            'http_mesh': {'base_url'},
        }
        if kind in url_fields:
            urls = set(spec) & {'endpoint','base_url','submit_url','query_url'}
            if urls - url_fields[kind]:
                raise ValueError(f"{kind} accepts URL fields: {', '.join(sorted(url_fields[kind]))}")
            if 'model' in spec and (not isinstance(spec['model'],str) or not spec['model'].strip()):
                raise ValueError('Expected a nonempty model name for '+kind)
        group=spec.pop('accounts',None)
        if group is not None:
            rows=deepcopy(user.get('accounts',{}).get(group))
            if not isinstance(rows,list) or not rows:raise ValueError('Missing account group '+str(group))
            for i,row in enumerate(rows):
                row.setdefault('id',group+'-'+str(i+1))
                if 'api_key_env' in row:row['key_env']=row.pop('api_key_env')
                if 'api_key_file' in row:row['key_file']=_path(base,row.pop('api_key_file'))
            pools[stage]=rows
        elif stage=='image' or kind in ('hunyuan3d','http_mesh'):
            alias=creator.get(stage,'image_gen' if stage=='image' else 'cloud_mesh')
            row={'id':alias,'quota_group':spec.pop('quota_group',alias),
                 'image_slots':spec.pop('image_slots',6) if stage=='image' else 0,
                 'mesh_slots':spec.pop('mesh_slots',6) if stage=='mesh' else 0}
            if spec.get('api_key_env'):row['key_env']=spec['api_key_env']
            if spec.get('api_key_file'):row['key_file']=_path(base,spec['api_key_file'])
            if not (row.get('key_env') or row.get('key_file')):
                raise ValueError('Specify accounts or a credential reference for '+alias)
            pools[stage]=[row]
        if kind=='http_mesh' and not spec.get('base_url'):
            raise ValueError('http_mesh needs base_url')
        if kind=='openai_image':spec.setdefault('base_url','https://api.openai.com/v1')
        for key in ('endpoint','base_url','submit_url','query_url'):
            if key in spec:spec[key]=_endpoint(spec[key],allow_unset=offline)
        if 'api_key_file' in spec:spec['api_key_file']=_path(base,spec['api_key_file'])
        target.update(spec)
    if gen['trellis'].get('enabled') and gen['trellis'].get('backend')!='cpp':
        if not meta['local'].get('trellis',{}).get('model_dir'):
            gen['trellis']['model_dir']=str(Path(meta['models'])/'trellis')
        gen['trellis'].setdefault('source_dir',str(Path(meta['models'])/'trellis/source'))
    resources=c['creator_resources']
    resources['accounts']=pools.get('mesh',pools.get('image',[]))
    meta.update(pools=pools,providers=dict(image=creator.get('image','image_gen'),mesh=creator.get('mesh','cloud_mesh')))
    limits=user.get('concurrency',{})
    _fields(limits,['image','mesh','creator_llm','perception_llm','verifier_llm','local_blender','local_gpu','verifier_mesh_workers','cache_judges','decomposition_assets','decomposition_llm'],'concurrency')
    for k,value in limits.items():
        if value is None and k in ('image','mesh','creator_llm','perception_llm','verifier_llm'):continue
        if type(value) is not int or value<1:raise ValueError('Expected positive concurrency for '+k)
    limits=dict(limits)
    decomp_limits={k:limits.pop('decomposition_'+k,v) for k,v in [('assets',5),('llm',4)]}
    decomp_models=meta['local'].pop('decomposition',{})
    meta['limits']=limits
    for name in ('image','mesh'):
        c['creator_batch'][name+'_stage_slots']=limits.get(name,6)
    resources.update(local_blender_slots=limits.get('local_blender',3),inference_slots=limits.get('creator_llm'))
    vc['parallel']['mesh']['workers']=limits.get('verifier_mesh_workers',4)
    c['asset_cache']['max_concurrent_judges']=limits.get('cache_judges',8)
    patch=user.get('overrides',{})
    _fields(patch,set(c)-{'runtime','llm_api','local_models'},'overrides')
    merge(c,patch)
    if fine.get('enabled'):
        _fields(decomp_models,['python','sam2','geosam2_source','geosam2','extra_packages'],'local_models.decomposition')
        local=c['local_models']
        paths=dict(python=local['vision_python'],sam2=Path(local['weights'])/'sam2/sam2.1_hiera_tiny.pt',
                   geosam2_source=Path(local['third_party'])/'GeoSAM2',geosam2=Path(local['weights'])/'geosam2/geosam2.pt')
        paths={k:_path(base,v) for k,v in {**paths,**decomp_models}.items()}
        api={'model':c['asset_generator']['model']}
        bind(api,fine.get('llm',main),'decomposition')
        api['reasoning_effort']='high'
        c['decomposition']=dict(enabled=True,api=api,paths=paths,limits=decomp_limits,
            deadline_seconds=fine.get('deadline_seconds',240),max_assets=fine.get('max_assets',5),
            repair_review=fine.get('repair_review',True),cache=fine.get('cache',True))
    c['mathes']=meta
    from native3d.runtime.capacity import apply
    return apply(c)


def load_config(path=None, *, raw=None, offline=False):
    path=config_path(path)
    obj=json.loads((raw if raw is not None else path.read_bytes()).decode('utf-8-sig'))
    if not isinstance(obj,dict):raise ValueError('Expected JSON object')
    if 'version' not in obj:
        if 'modules' in obj or 'providers' in obj:raise ValueError('Missing Mathes configuration version')
        return obj
    return _compile(json.loads(DEFAULTS.read_text('utf8')), obj, path.parent,offline=offline)
