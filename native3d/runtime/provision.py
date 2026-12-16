"""Explicit local setup and diagnostics. No inference, downloads or service calls at import."""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .capacity import summary
from native3d.config import ROOT
from native3d.dependencies import model_status

COMMON = ['numpy>=1.26,<3','scipy>=1.12','Pillow>=10','psutil>=5.9','tqdm>=4.66']
VISION = {
    'moge2': ['opencv-python>=4.9','einops','huggingface-hub','safetensors','matplotlib','trimesh',
              'utils3d @ git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183'],
    'sam2':['hydra-core>=1.3','iopath','opencv-python>=4.9'],
    'sam3':['transformers>=5.17,<6','safetensors'],
    'dino':['transformers>=5.17,<6','safetensors'],
    'da3_small':['depth-anything-3','addict','omegaconf'],
    'yolo_world':['ultralytics>=8.3','clip @ git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'],
}


def setup(c, apply=False, *, torch_index=None):
    """Build only the managed vision environment. Existing interpreters are external."""
    selected=set(c['mathes']['install'])
    names=sorted(selected & VISION.keys())
    py=Path(c['perception']['vision_python'])
    managed=Path(c['mathes']['workspace'])/'environments/vision'
    expected=managed/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    report={'vision_models':names,'external':py!=expected,
            'separate_backends':sorted(selected - VISION.keys()),'commands':[]}
    if not names or py!=expected:
        return report
    target=report['commands']
    if not py.is_file():
        target.append([sys.executable,'-m','venv',str(managed)])
    elif not (managed/'pyvenv.cfg').is_file() or managed.is_symlink():
        raise ValueError('Expected a managed virtual environment')
    pip=[str(py),'-m','pip','install']
    index=['--index-url',torch_index] if torch_index else []
    target.append(pip+index+['torch','torchvision'])
    reqs=COMMON+[r for model in names for r in VISION[model]]
    target.append(pip+list(dict.fromkeys(reqs)))
    if apply:
        for cmd in target:
            subprocess.run(cmd,check=True)
    return report


def _probe(python, packages, *, cuda=False, search_paths=()):
    if not Path(python).is_file():
        return ['interpreter']
    script = """import sys,json,importlib.util
sys.path[:0]=json.loads(sys.argv[2])
missing=[k for k in sys.argv[3:] if importlib.util.find_spec(k) is None]
if sys.argv[1]=='1' and 'torch' not in missing:
    import torch
    if not torch.cuda.is_available():missing.append('CUDA')
print(json.dumps(missing))"""
    try:
        p=subprocess.run([python,'-B','-c',script,str(int(cuda)),json.dumps(search_paths),*packages],
                         capture_output=True,text=True,timeout=45,check=True)
        return json.loads(p.stdout.strip().splitlines()[-1])
    except (OSError,subprocess.SubprocessError,ValueError,IndexError):
        return ['probe_failed']


def doctor(c):
    from native3d.providers.language import key_for
    from native3d.verifier.runtime import _validate
    model_rows=list(model_status(c))
    failures=[]
    warnings=[]
    selected=set(c['mathes']['install'])
    for m in model_rows:
        if m['required'] and not m['selected']:
            failures.append('Add to local_models.install: '+m['model'])
        if m['selected'] and m['missing']:
            failures.append('Missing '+m['model']+' files: '+', '.join(m['missing']))
    if 'sam3' not in selected:
        warnings.append('SAM3 text-only background masks and targeted mask repair unavailable')
    if not shutil.which(c['runtime']['NATIVE3D_BLENDER']):
        failures.append('Configure paths.blender')
    local=c['local_models']
    modules=['torch','torchvision','numpy','scipy','PIL','psutil']
    for name,imports in [('sam2',['hydra','iopath']),('moge2',['utils3d','cv2']),
                         ('sam3',['transformers']),('dino',['transformers']),
                         ('yolo_world',['ultralytics','clip']),('da3_small',['depth_anything_3'])]:
        if name in selected:modules+=imports
    probes={'vision':_probe(c['perception']['vision_python'],sorted(set(modules)),cuda=True)}
    if 'vggt' in selected:
        probes['vggt']=_probe(local['vggt_python'],['torch','PIL','numpy'],cuda=True)
    if 'sam3d' in selected:
        probes['sam3d']=_probe(local['sam3d_python'],['torch','hydra','pytorch3d'],cuda=True)
    if 'advisor_minilm' in selected:
        probes['advisor']=[n for n in ('onnxruntime','tokenizers') if importlib.util.find_spec(n) is None]
    for backend,missing in probes.items():
        if missing:failures.append(backend+' missing: '+', '.join(missing))
    effective=_validate(c,'compact')
    roles={}
    ver=c['verification']
    targets={'perception':c['perception'],'creator':c['asset_generator'],
             'review':c['asset_verifier'],'correction':c['creator_correction']['api'],
             'cache_judge':c['asset_cache']['api'],'verifier':ver['api']}
    targets['clean_view_gate']=c['clean_view_gate']
    targets.update({k:{**ver['api'],**v} for k,v in ver['observer_apis'].items()})
    from .chain_plan import planner_options
    for name in ('perception','creator','verifier'):
        api=targets[name]
        options=planner_options(api)
        policy=(api.get('expert_chain',{}) if name=='perception' else
                c.get('expert_chains',{}).get(name,{}))
        roles[name+'_plan']=dict(provider_id=api['provider_id'],model=options['model'],
            reasoning_effort=options['effort'],max_output_tokens=options['max_output_tokens'],
            selection=policy.get('selection','recommended'))
    seen=set()
    for role,api in targets.items():
        name=api['provider_id']
        roles[role]={k:api.get(k) for k in ('provider_id','model','reasoning_effort','max_output_tokens')}
        if name in seen:continue
        seen.add(name)
        if api.get('base_url','').startswith('$'):
            failures.append('Set the endpoint for '+name)
        try:key_for(api)
        except (ValueError,OSError):failures.append('Missing credential for '+name)
    decomp=c.get('decomposition',{})
    if decomp.get('enabled'):
        api,paths=decomp['api'],decomp['paths']
        roles['decomposition']={k:api.get(k) for k in ('provider_id','model','reasoning_effort')}
        roles['decomposition'].update(planning_tokens=6144,repair_review_tokens=1900 if decomp['repair_review'] else 0)
        try:key_for(api)
        except (ValueError,OSError):warnings.append('Optional decomposition credential missing for '+api['provider_id'])
        if str(api.get('base_url','')).startswith('$'):warnings.append('Optional decomposition provider endpoint is unset')
        sam=str(Path(local['third_party'])/'sam2')
        search=[sam]+([paths['extra_packages']] if paths.get('extra_packages') else [])
        missing=_probe(paths['python'],['torch','torchvision','sam2','manifold3d','pymeshfix','moderngl','trimesh','PIL','cv2','scipy','numpy','hydra','iopath'],cuda=True,search_paths=search)
        missing.extend(k for k in ('sam2','geosam2') if not Path(paths[k]).is_file())
        if not (Path(paths['geosam2_source'])/'sam2/sam2_video_predictor_geosam2.py').is_file():
            missing.append('geosam2_source')
        if missing:warnings.append('Optional decomposition unavailable, original packages remain usable. Missing '+', '.join(missing))
    for row in (c['generation']['image'],c['generation'][c['generation']['mesh_provider']]):
        if any(str(row.get(k,'')).startswith('$') for k in ('endpoint','base_url','submit_url','query_url')):
            failures.append('Set generation provider endpoint')
    caps=summary(c)
    try:caps=summary(c,installed=True)
    except (ValueError,OSError):
        failures.append('Check generation credentials and quota groups')
    return dict(ok=not failures,errors=failures,warnings=warnings,capacity=caps,limits=c['mathes']['limits'],
                models=model_rows,providers=c['mathes']['providers'],roles=roles,verifier=effective)


def render_skills(c,config_path,folder):
    """Replace only host-specific path literals in a staging directory."""
    source=ROOT/'skills'
    def quoted(label,body):
        match=re.search(r'- '+label+r': \x60([^\x60]+)\x60',body)
        if not match:raise ValueError('Missing path field: '+label)
        return match.group(1)
    refs=source/'agentic-3d-reconstruction/references'
    build=(refs/'building.md').read_text('utf8')
    perception=(refs/'perception.md').read_text('utf8')
    paths=[(quoted('Default config',perception),config_path.as_posix()),
           (quoted('Python',build),Path(sys.executable).as_posix()),
           (quoted('Blender',build),Path(c['runtime']['NATIVE3D_BLENDER']).as_posix()),
           (quoted('Release root',build),ROOT.as_posix())]
    replacements=dict(paths)
    pattern=re.compile('|'.join(re.escape(x) for x in sorted(replacements,key=len,reverse=True)))
    for p in source.rglob('*.md'):
        dst=folder/p.relative_to(source)
        dst.parent.mkdir(exist_ok=True,parents=True)
        text=p.read_bytes().decode('utf8')
        text=pattern.sub(lambda m:replacements[m.group()],text)
        dst.write_bytes(text.encode('utf8'))
    return folder
