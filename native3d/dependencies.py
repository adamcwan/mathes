"""Resolve optional local runtimes without importing ML packages or reading keys."""
import json
import os
from pathlib import Path
import hashlib
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / 'backends/vision'


def catalog():
    return json.loads((ROOT/'configs/models.json').read_text(encoding='utf8'))


def model_ids():
    return set(catalog())


def apply_backend(config):
    """Called once on process startup, before importing the worker stack."""
    if 'mathes' not in config:
        return
    m = config['mathes']
    local = config['local_models']
    weights = Path(local['weights'])
    os.environ.update(
        MATHES_REFERENCE_PYTHON=local['vision_python'],
        MATHES_WEIGHTS=str(weights), MATHES_VENDOR=local['third_party'],
        MATHES_ADVISOR_DIR=str(Path(m['models'])/'advisor'),
        MATHES_MODELS=','.join(m['install']),
        MATHES_HARMONY=local['harmony_root'], NATIVE3D_VGGT_PYTHON=local['vggt_python'],
        MATHES_SAM3D_PYTHON=local['sam3d_python'],
        MATHES_GPU_SLOTS=str(m['limits'].get('local_gpu',1)),
        NATIVE3D_PERCEPTION_CACHE_ROOT=config['runtime']['NATIVE3D_PERCEPTION_CACHE_ROOT'],
        MATHES_VGGT_CHECKPOINT=str(weights/'vggt') if (weights/'vggt/model.safetensors').is_file() else 'facebook/VGGT-1B',
        GROUNDING_DINO_HF_PATH=str(weights/'dino'),
    )


def required(c):
    """Only capabilities on the selected route. SAM3 also handles surface prompts and repair."""
    m = c['mathes']
    choice = m.get('perception_choice', {'geometry':'moge2','mask':'sam2'})
    names = {'sam2'} | (set(choice.values()) - {'vlm_detect'})
    g = c['generation']
    if g['mesh_provider'] == 'triposr':
        names.add('triposr')
    if g['mesh_provider'] == 'trellis' or g['mesh_fallback']['enabled']:
        names.add('trellis_cpp' if g['trellis'].get('backend')=='cpp' else 'trellis')
    if c['verification']['parallel']['similarity_hints']:
        names.add('advisor_minilm')
    return names


def artifacts(c, name):
    """Map bundle-relative names to configured destinations and expected files."""
    local = c['local_models']
    g = c['generation']
    model_dir = Path(c['mathes']['models'])
    paths = list(catalog()[name])
    if name=='trellis_cpp':
        if int(g['trellis'].get('resolution',512))>512:
            paths.extend(['trellis_cpp/shape_flow_1024.gguf','trellis_cpp/tex_flow_1024.gguf'])
        paths.append('trellis_cpp/'+Path(g['trellis']['executable']).name)
    for path in paths:
        top, rel = path.split('/',1)
        if top in ('weights','third_party'):
            key = top+'/'+rel.split('/')[0]
            dest = Path(local[top])/rel.split('/')[0]
        elif top=='harmony':
            key,dest = top,Path(local['harmony_root'])
        elif top in ('trellis','trellis_cpp','triposr'):
            cfg=g[top.split('_')[0]]
            key,dest=top,Path(cfg['model_dir'])
            if rel.startswith('source/'):
                key,dest=top+'/source',Path(cfg.get('source_dir',model_dir/key))
            elif top=='trellis_cpp' and rel==Path(cfg['executable']).name:
                yield path,Path(cfg['executable']),Path('.')
                continue
        else:
            key,dest = top,model_dir/top
        yield key,dest,Path(path).relative_to(key)


def _cached(name):
    if name not in ('vggt','dino'):
        return False
    slug={'vggt':'facebook--VGGT-1B','dino':'IDEA-Research--grounding-dino-tiny'}[name]
    cache=Path(os.getenv('HF_HUB_CACHE',Path(os.getenv('HF_HOME',Path.home()/'.cache/huggingface'))/'hub'))
    folder=cache/('models--'+slug)/'snapshots'
    return any((p/'config.json').exists() and any((p/n).is_file() for n in ['model.safetensors','pytorch_model.bin'])
               for p in folder.glob('*'))


def model_status(c):
    selected=set(c['mathes']['install'])
    needed=required(c)
    for name in catalog():
        missing=[]
        for key,dest,rel in artifacts(c,name):
            target=dest/rel
            if (target.is_dir() and rel.suffix=='' and not key.endswith(('.exe','trellis-cli'))) or (target.is_file() and target.stat().st_size>0):
                continue
            if key in ('weights/dino','weights/vggt') and not (dest/'model.safetensors').is_file() and _cached(name):
                continue
            missing.append((Path(key)/rel).as_posix())
        if name=='sam3d' and not Path(c['local_models']['sam3d_python']).is_file():
            missing.append('paths.sam3d_python')
        if name in ('trellis','trellis_cpp','triposr') and not Path(c['generation'][name.split('_')[0]]['python']).is_file():
            missing.append('local_models.'+name.split('_')[0]+'.python')
        yield dict(model=name,selected=name in selected,required=name in needed,missing=missing)


def checksum(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def install_bundle(c, source, names=None, *, dry_run=False):
    """Import trusted local trees only. Never overwrite different files or follow escaping links."""
    selected=set(c['mathes']['install'])
    names=set(names or selected)
    if not names <= selected:
        raise ValueError('Only IDs selected by local_models.install can be installed')
    source=Path(source).expanduser().resolve(strict=True)
    checks=source/'sha256.json'
    hashes=json.loads(checks.read_text(encoding='utf8')) if checks.is_file() else {}
    roots={}
    for name in sorted(names):
        for key,dest,rel in artifacts(c,name):
            src=source/key
            path=src/rel
            if not path.exists() or not path.resolve().is_relative_to(source):
                raise ValueError('Missing or unsafe local model artifact: '+str(Path(key)/rel))
            roots[key]=dest
    plan={}
    for key,dest in roots.items():
        directory=source/key
        if directory.is_symlink() or not directory.resolve().is_relative_to(source):
            raise ValueError('Unsafe bundle path: '+key)
        candidates=directory.rglob('*') if directory.is_dir() else [directory]
        for p in candidates:
            rel=p.relative_to(directory)
            if set(rel.parts)&{'.git','.cache','__pycache__','.venv','.env'}:
                continue
            if p.is_symlink() or not p.resolve().is_relative_to(directory.resolve()):
                raise ValueError('Bundle links are unsupported')
            if not p.is_file():
                continue
            if key in ('trellis_cpp','triposr','trellis'):
                if rel.parts[0]=='source' or (key=='trellis_cpp' and p.suffix.lower()!='.gguf'):
                    continue
            destfile=dest/rel
            if not destfile.resolve().is_relative_to(dest.resolve()) or destfile.is_symlink():
                raise ValueError('Unsafe destination')
            published=p.relative_to(source).as_posix()
            if checks.exists() and checksum(p)!=hashes.get(published):
                raise ValueError('Checksum mismatch: '+published)
            if destfile.exists():
                if destfile.is_file() and checksum(destfile)==checksum(p):
                    continue
                raise FileExistsError('Refusing to overwrite '+published)
            if destfile in plan and plan[destfile]!=p:
                raise ValueError('Overlapping model destinations')
            plan[destfile]=p
    if not dry_run:
        for dst,src in plan.items():
            dst.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dst.parent,prefix='.install-') as scratch:
                tmp=Path(scratch)/'artifact'
                shutil.copy2(src,tmp)
                if checksum(tmp)!=checksum(src):
                    raise ValueError('Copy failed integrity check')
                os.link(tmp,dst)
    return {'models':sorted(names),'new_files':len(plan),'dry_run':dry_run,'manifest_checked':checks.is_file()}
