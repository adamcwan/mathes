"""Optional model registration and offline installation, with no inference API."""
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import pytest
from native3d.config import EXAMPLE, load_config
from native3d.dependencies import BACKEND, model_status, install_bundle, required
from native3d.perception_subagent_chain import _next_geometry_provider


def configure(path, names, monkeypatch):
    monkeypatch.setenv('MATHES_LLM_URL','https://example.invalid/v1')
    user=json.loads(EXAMPLE.read_text('utf8'))
    user['modules']['creator']['mesh_fallback']=None
    user['local_models']['install']=names
    path.write_text(json.dumps(user),'utf8')
    return load_config(path)


def bundle(tmp_path):
    src=tmp_path/'bundle'
    for f in ('weights/sam2/sam2.1_hiera_tiny.pt','third_party/sam2/sam2/build_sam.py',
              'weights/moge/model.pt','third_party/MoGe/moge/model/v2.py','weights/unselected/other.pt'):
        p=src/f
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_bytes(b'fixture')
    return src


def test_selective_idempotent(tmp_path,monkeypatch):
    c=configure(tmp_path/'mathes.json',['moge2','sam2'],monkeypatch)
    assert required(c)=={'moge2','sam2'}
    src=bundle(tmp_path)
    assert install_bundle(c,src,dry_run=True)['new_files']==4
    assert not Path(c['mathes']['models']).exists()
    assert install_bundle(c,src,['moge2'])['new_files']==2
    assert install_bundle(c,src)['new_files']==2
    assert install_bundle(c,src)['new_files']==0
    assert all(not m['missing'] for m in model_status(c) if m['required'])
    assert not (Path(c['local_models']['weights'])/'unselected').exists()
    with pytest.raises(ValueError):install_bundle(c,src,['sam3'])
    (src/'weights/moge/model.pt').write_bytes(b'changed')
    with pytest.raises(FileExistsError):install_bundle(c,src)
    assert (Path(c['local_models']['weights'])/'moge/model.pt').read_bytes()==b'fixture'


def test_integrity(tmp_path,monkeypatch):
    c=configure(tmp_path/'mathes.json',['moge2'],monkeypatch)
    src=bundle(tmp_path)
    (src/'sha256.json').write_text('{}')
    with pytest.raises(ValueError,match='Checksum'):install_bundle(c,src)
    assert not Path(c['mathes']['models']).exists()
    (src/'sha256.json').write_text(json.dumps({
        f.relative_to(src).as_posix():hashlib.sha256(f.read_bytes()).hexdigest()
        for f in src.rglob('*') if f.is_file()}))
    assert install_bundle(c,src)['manifest_checked']


def test_no_implicit_extra_models(tmp_path,monkeypatch):
    with pytest.raises(ValueError,match='Unknown local model'):
        configure(tmp_path/'mathes.json',['typo'],monkeypatch)
    assert _next_geometry_provider('moge2',installed=['moge2']) is None
    assert _next_geometry_provider('moge2',installed=['moge2','da3_small'])=='da3_small'
    assert _next_geometry_provider('moge2')=='vggt'


def test_isolated_import_and_backend(tmp_path,monkeypatch):
    cfg=tmp_path/'mathes.json'
    c=configure(cfg,['moge2','sam2'],monkeypatch)
    assert Path(c['local_models']['layout_stack'])==BACKEND
    code="""import os,sys
sys.path.insert(0,sys.argv[1])
from native3d.dependencies import apply_backend
from native3d.config import load_config
apply_backend(load_config(sys.argv[2]))
from native3d.perception_fixed_flow import stack_modules
stack_modules()
from pipeline import paths,bricks,bricks_worker,planes
assert os.environ['MATHES_MODELS']=='moge2,sam2'
assert paths.WEIGHTS==paths.ROOT.__class__(sys.argv[3])
assert not any(x in sys.modules for x in ('torch','transformers','onnxruntime','sam2'))
"""
    subprocess.run([sys.executable,'-I','-B','-c',code,str(BACKEND.parents[1]),str(cfg),
                    c['local_models']['weights']],cwd=tmp_path,check=True)


def test_selected_model_only_missing_optional(tmp_path,monkeypatch):
    c=configure(tmp_path/'mathes.json',['sam2'],monkeypatch)
    summary={s['model']:s for s in model_status(c)}
    assert summary['moge2']['required'] and not summary['moge2']['selected']
    assert not summary['trellis_cpp']['required']
    assert not summary['sam3']['required']
