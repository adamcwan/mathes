"""Explicit provider routing and one-image generation without extra gate calls."""
import json
import sys
from pathlib import Path
from unittest.mock import Mock
from PIL import Image
import pytest
from native3d.specialists import legacy_imports
legacy_imports()
from providers.registry import build_offline_registry
from providers.local_image_mesh import LocalImageMeshProvider
from providers.contracts import GenerationRequest
from tools.asset.generate_clean_view import run_generate_clean_view_set
from test_creator_fixed_fast import fixture
from state.tool_result import ToolResult


def test_single_three_quarter_image_no_fanout(tmp_path):
    client=Mock();client.provider='test'
    def generate(**kw):Image.new('RGB',(64,64),'white').save(kw['output_path']);return str(kw['output_path'])
    client.generate.side_effect=generate
    result=run_generate_clean_view_set(masks_dir=tmp_path,target_description='wooden chair',prompt='brown chair',
        image_client=client,view_strategy='single_3q',output_id='mask_one')
    assert client.generate.call_count==1 and set(result.view_paths)=={'front'}
    prompt=client.generate.call_args.kwargs['prompt']
    assert 'three-quarter view' in prompt and 'strict canonical front view' not in prompt
    assert result.strategy=='single_3q'


def test_fixed_route_uses_selected_mesh_and_one_image_without_planner(tmp_path):
    sub,job,loop=fixture(tmp_path);sub.config.clean_view_strategy='single_3q';sub.config.mesh_provider='triposr'
    result=ToolResult(ok=True,tool='reference_to_mesh',summary='mesh',data={})
    sub._reference_to_mesh=Mock(return_value=result)
    def finish(j,l,r,**kw):l.finished=True;return r
    sub._fast_after_generation=finish
    sub._fixed_fast_initial(job,loop)
    args=sub._reference_to_mesh.call_args.args[2]
    assert args['view_strategy']=='single_3q' and args['provider']=='triposr'
    sub.backend.decide.assert_not_called()


def test_registry_selects_explicit_unavailable_local_provider_without_cloud_fallback(tmp_path):
    reg=build_offline_registry(str(tmp_path),generation_cfg={'mesh_provider':'trellis','trellis':{'enabled':True},'hunyuan3d':{'enabled':False}})
    assert isinstance(reg.resolve_generation('trellis'),LocalImageMeshProvider)
    assert not reg.resolve_generation('trellis').capabilities()[0].available
    assert type(reg.resolve_generation('auto')).__name__=='UnavailableGenerationProvider'


def test_local_cache_fingerprint_and_no_extra_views(tmp_path):
    source=tmp_path/'source';source.mkdir();model=tmp_path/'model';model.mkdir()
    (model/'model.ckpt').write_bytes(b'fixture');(model/'config.yaml').write_text('{}')
    image=tmp_path/'image.png';Image.new('RGB',(32,32)).save(image)
    provider=LocalImageMeshProvider('triposr',tmp_path/'out',{'python':sys.executable,'source_dir':str(source),'model_dir':str(model)})
    request=GenerationRequest(asset_id='chair',display_name='chair',reference_type='image',reference_image_uri=str(image))
    signature=provider.request_fingerprint(request);folder=provider._folder('chair',signature);folder.mkdir(parents=True)
    (folder/'mesh.glb').write_bytes(b'fixture-only');(folder/'result.json').write_text(json.dumps(
        {'provider':'triposr','host_status':'completed','host_total_seconds':1}))
    result=provider.generate(request)
    assert result.metadata['cache_hit'] and result.metadata['reused']
    Image.new('RGB',(32,32),'red').save(image)
    assert provider.request_fingerprint(request)!=signature
    request.reference_views=[{'view_type':'left_front','image_uri':str(image)}]
    with pytest.raises(ValueError,match='extra views'):provider.generate(request)


@pytest.mark.parametrize('provider',['triposr','trellis'])
def test_candidate_creator_wires_independent_providers_without_model_calls(tmp_path,monkeypatch,provider):
    from types import SimpleNamespace
    from native3d.specialists import Specialists
    from native3d.storage import RunPaths
    monkeypatch.setattr('native3d.deployment.check_creator_endpoint',lambda config:None)
    monkeypatch.setenv('NATIVE3D_API_KEY','offline-construction-only')
    monkeypatch.setenv('HUNYUAN3D_API_KEY','offline-provider-only')
    monkeypatch.setenv('MATHES_GEN_KEY','offline-second-provider-only')
    monkeypatch.setenv('NATIVE3D_MODEL','offline-model')
    root=Path(__file__).resolve().parents[1]
    cfg=json.loads((root/'configs/deployed_codex_compact.json').read_text('utf-8'))
    monkeypatch.setattr('native3d.azure_api.credential',lambda *_:'offline-review')
    for i,account in enumerate(cfg['creator_resources']['accounts']):
        monkeypatch.setenv(account['key_env'],f'offline-provider-{i}')
    generation=cfg['generation']
    generation['mesh_provider']=provider
    generation['mesh_fallback']['enabled']=False
    generation['hunyuan3d']['enabled']=False
    weights=tmp_path/'weights'
    weights.mkdir()
    options=dict(enabled=True,python=sys.executable,model_dir=str(weights),source_dir=str(tmp_path))
    files=['config.yaml','model.ckpt']
    if provider=='trellis':
        options.update(backend='cpp',executable=sys.executable,resolution=512)
        files=[s+'.gguf' for s in ('ss_flow','shape_flow_512','tex_flow_512','dinov3','ss_dec','shape_dec','tex_dec')]
    for f in files:(weights/f).write_bytes(b'test-only')
    generation[provider]=options
    cfg['creator_resources'].update(state_root=str(tmp_path/'remote'),local_state_root=str(tmp_path/'local'))
    paths=RunPaths(tmp_path/'run');paths.ensure()
    def initialize(source,target):target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b'fixture')
    service=Specialists(cfg).creator(paths,SimpleNamespace(executable='offline-blender',initialize=initialize))
    sub=service.worker.llm_runner.__self__
    assert sub.config.mesh_provider==provider and sub.config.clean_view_strategy=='single_3q'
    assert sub.clean_view_verifier is None and not sub.native_text_fallback
    assert service.providers.resolve_generation('auto').name==provider


def test_cpp_capability_requires_native_weights_instead_of_python_pipeline(tmp_path):
    model=tmp_path/'weights';model.mkdir();executable=tmp_path/'trellis-cli.exe';executable.write_bytes(b'native')
    weights=('ss_flow','shape_flow_512','tex_flow_512','dinov3','ss_dec','shape_dec','tex_dec')
    for name in weights:(model/(name+'.gguf')).write_bytes(b'fixture')
    provider=LocalImageMeshProvider('trellis',tmp_path/'out',{
        'python':sys.executable,'backend':'cpp','executable':str(executable),'model_dir':str(model)})
    assert provider.capabilities()[0].available
    provider.config['resolution']=1024
    assert not provider.capabilities()[0].available
    assert 'shape_flow_1024.gguf' in provider.capabilities()[0].reason
    provider.config['resolution']=512
    (model/'shape_flow_512.gguf').unlink()
    assert not provider.capabilities()[0].available
    assert 'shape_flow_512.gguf' in provider.capabilities()[0].reason


def test_cpp_runner_exports_metadata_and_uses_supported_cli_options(tmp_path,monkeypatch):
    import importlib.util
    import struct
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('creator_mesh_runner',root/'scripts/creator_mesh_runner.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    output=tmp_path/'mesh.glb';captured=[]
    def execute(command,check,stdin):
        import subprocess
        assert stdin==subprocess.DEVNULL
        captured.extend(command)
        document={'meshes':[{'primitives':[{'attributes':{'POSITION':0},'indices':1}]}],
            'accessors':[{'count':4},{'count':6}],'materials':[{}],'textures':[{}]}
        payload=json.dumps(document).encode();payload+=b' '*((-len(payload))%4)
        output.write_bytes(struct.pack('<IIIII',0x46546C67,2,20+len(payload),len(payload),0x4E4F534A)+payload)
    monkeypatch.setattr('subprocess.run',execute)
    runner.run_cpp({'settings':{'executable':str(tmp_path/'trellis-cli.exe'),'model_dir':str(tmp_path)},
        'image':str(tmp_path/'image.png'),'output':str(output)},runner.time.perf_counter())
    assert '--require-gpu' in captured and '--faces' not in captured and '--verbose' not in captured
    record=json.loads((tmp_path/'result.json').read_text())
    assert record['vertices']==4 and record['faces']==2 and record['texture_count']==1
    assert record['backend']=='trellis.cpp' and record['mesh_up_axis']=='Y'
