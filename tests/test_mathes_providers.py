"""Transport, account and recovery tests. All requests terminate at a test double."""
import base64
from io import BytesIO
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest
from PIL import Image
from native3d import fixed_api, perception_fixed_flow, inference
from native3d.config import load_config, EXAMPLE
from native3d.specialists import Specialists,legacy_imports
from native3d.storage import RunPaths
from test_service import Engine

legacy_imports()
from providers.contracts import GenerationRequest


@pytest.fixture
def sample(tmp_path,monkeypatch):
    d=json.loads(EXAMPLE.read_text('utf8'))
    for name in ['GEN','CORE','REVIEW','SECOND','PICTURE','MESH']:
        monkeypatch.setenv('MOCK_'+name,'test-'+name)
    d['providers'].update(main_llm=dict(type='azure_responses',base_url='https://azure.example.invalid/v1',api_key_env='MOCK_CORE'),
        other=dict(type='openai_responses',base_url='https://other.invalid/v1',api_key_env='MOCK_REVIEW'),
        chat=dict(type='chat_completions',base_url='https://chat.invalid/v1',api_key_env='MOCK_SECOND'),
        pics=dict(type='openai_image',api_key_env='MOCK_PICTURE',model='fake-image'),
        meshes=dict(type='http_mesh',base_url='https://mesh.example.invalid',api_key_env='MOCK_MESH'))
    d['accounts']['generation_pool'][0]['api_key_env']='MOCK_GEN'
    d['modules']['creator'].update(review='other',correction='chat')
    d['modules']['verifier'].update(roles=dict(taxonomy='other'))
    def compile_with(**kw):
        d['modules']['creator'].update(kw)
        p=tmp_path/'mathes.json'
        p.write_text(json.dumps(d),'utf8')
        return load_config(p)
    return d,compile_with


def create(config,tmp_path):
    paths=RunPaths(tmp_path/'run');paths.ensure()
    engine=Engine();engine.executable='unused'
    return Specialists(config).creator(paths,engine)


def test_independent_clients(sample,tmp_path,monkeypatch):
    _,compile_with=sample
    cfg=compile_with()
    service=create(cfg,tmp_path)
    sub=service.worker.llm_runner.__self__
    assert sub.backend.client.api_key=='test-CORE'
    assert sub.verifier.backend.client.api_key=='test-REVIEW'
    assert cfg['creator_correction']['api']['api_key_env']=='MOCK_SECOND'
    assert service.providers.resolve_generation('hunyuan3d').providers['primary'].api_key=='test-GEN'
    assert sub.image_gen_client.clients['primary'].api_key=='test-GEN'
    assert 'test-CORE' not in json.dumps(cfg)


@pytest.mark.parametrize('kind',['main_llm','other','chat'])
def test_perception_auth_and_input(sample,tmp_path,monkeypatch,kind):
    d,compile_with=sample
    d['modules']['perception']['llm']=kind
    api=compile_with()['perception']
    client=Mock()
    factory=Mock(return_value=client)
    monkeypatch.setattr('openai.OpenAI',factory)
    completed=NS(id='offline',status='completed',usage=None)
    stream=Mock()
    stream.__iter__=Mock(return_value=iter([NS(type='response.output_text.delta',delta='{"x":1}'),
        NS(type='response.completed',response=completed)]))
    client.__enter__=Mock(return_value=client)
    client.__exit__=Mock(return_value=False)
    client.responses.create.return_value=stream
    client.chat.completions.create.return_value=NS(choices=[NS(finish_reason='stop',message=NS(content='{"x":1}'))],id='a',usage=None)
    p=tmp_path/'in.png';Image.new('RGB',(8,8)).save(p)
    assert perception_fixed_flow.api_call(api,'inventory','unchanged',{},[p],tmp_path/'out')=={'x':1}
    assert factory.call_args.kwargs['max_retries']==0
    if kind=='chat':
        wire=client.chat.completions.create.call_args.kwargs
        assert wire['messages'][0]['content']=='unchanged' and wire['reasoning_effort']=='high'
        assert factory.call_args.kwargs['api_key']=='test-SECOND'
    else:
        wire=client.responses.create.call_args.kwargs
        assert wire['instructions']=='unchanged' and wire['max_output_tokens']==12000
        if kind=='main_llm':assert wire['extra_headers']=={'api-key':'test-CORE'}
        else:assert 'extra_headers' not in wire and factory.call_args.kwargs['api_key']=='test-REVIEW'


def test_clean_image_and_remote_mesh_recover(sample,tmp_path,monkeypatch):
    _,compile_with=sample
    cfg=compile_with(image='pics',mesh='meshes',mesh_fallback=None)
    service=create(cfg,tmp_path)
    sub=service.worker.llm_runner.__self__
    source=tmp_path/'input.png';Image.new('RGB',(4,4)).save(source)
    image=tmp_path/'view.png'
    image_data=base64.b64encode(source.read_bytes()).decode()
    def post(url,**kw):
        if url.endswith('edits'):
            assert kw['headers']['Authorization']=='Bearer test-PICTURE' and kw['files']
            return NS(status_code=200,json=lambda:{'data':[dict(b64_json=image_data)]})
        assert url.endswith('jobs') and kw['headers']['Authorization']=='Bearer test-MESH'
        return NS(status_code=200,json=lambda:dict(task_id='job1'),raise_for_status=lambda:None)
    send=Mock(side_effect=post)
    monkeypatch.setattr('requests.post',send)
    for _ in range(2):
        sub.image_gen_client.generate(prompt='clean',output_path=image,reference_image_uris=[str(source)])
    assert image.read_bytes()==source.read_bytes()
    mesh=service.providers.resolve_generation('auto')
    request=GenerationRequest(asset_id='one',display_name='one',reference_type='image',reference_image_uri=str(image))
    glb=b'glTF'+(2).to_bytes(4,'little')+(100).to_bytes(4,'little')+b'x'*88
    ok=NS(raise_for_status=lambda:None,content=glb,json=lambda:dict(status='completed'))
    get=Mock(side_effect=[ok,TimeoutError('download interrupted'),ok])
    monkeypatch.setattr('requests.get',get)
    with pytest.raises(TimeoutError):mesh.generate(request)
    assert mesh.generate(request).provider=='http_mesh'
    assert mesh.generate(request).metadata['reused']
    assert send.call_count==2 and get.call_count==3
    assert all('test-MESH' not in p.read_text('utf8') for p in tmp_path.rglob('*.json'))


def test_local_mesh_without_any_cloud_mesh_key(sample,tmp_path,monkeypatch):
    d,compile_with=sample
    monkeypatch.delenv('MOCK_GEN')
    cfg=compile_with(image='pics',mesh='local_mesh',mesh_fallback=None)
    svc=create(cfg,tmp_path)
    assert not svc.providers.has_generation('hunyuan3d')
    assert svc.providers.resolve_generation('trellis').name=='trellis'


def test_v1_role_wire_matches_config(sample,tmp_path,monkeypatch):
    _,compile_with=sample
    cfg=compile_with()['verification']
    for name,override in cfg['observer_apis'].items():
        api={**cfg['api'],**override}
        mock=Mock()
        client=mock.return_value
        client.responses.create.return_value=NS(id='offline',model=api['model'],status='completed',created_at=1,usage=None,
            output=[NS(type='function_call',name='submit_assessment',call_id='offline',arguments='{"ok":true}')])
        monkeypatch.setattr('openai.OpenAI',mock)
        schema={'type':'object','properties':{'ok':{'type':'boolean'}},'required':['ok'],'additionalProperties':False}
        fixed_api.structured_request('test',{},schema,[],tmp_path/name,api)
        wire=client.responses.create.call_args.kwargs
        assert wire['model']==api['model'] and wire['max_output_tokens']==api['max_output_tokens']
        assert wire['reasoning']['effort']==api['reasoning_effort']
        if name=='taxonomy':
            assert mock.call_args.kwargs['api_key']=='test-REVIEW' and 'extra_headers' not in wire
        else:assert wire['extra_headers']=={'api-key':'test-CORE'}


def test_correction_and_judge_own_their_limits(sample, tmp_path):
    from native3d.creator_correction import diagnose
    from native3d.providers.language import role_api
    data, compile_with = sample
    data['concurrency']['verifier_llm'] = 2
    data['providers']['main_llm']['max_concurrency'] = 6
    data['providers']['other']['models'] = {'cache_judge': 'judge-deployment'}
    data['providers']['chat']['models'] = {'correction': 'repair-deployment'}
    cfg = compile_with()
    assert cfg['verification']['api']['request_limits']
    assert cfg['asset_generator']['request_limits']
    req = Mock(return_value={'result': {'mode': 'inspect'}})
    diagnose({'description': 'test object'}, dict(old_description='', old_provider='',
        image_roles=[], images=[]), cfg, tmp_path, ['trellis'], request=req)
    correction = req.call_args.args[-1]
    judge = role_api(cfg['asset_generator'], cfg['asset_cache']['api'])
    assert correction['schema_transport'] == cfg['verification']['api']['schema_transport']
    assert correction['model'] == 'repair-deployment'
    assert correction['api_key_env'] == 'MOCK_SECOND'
    assert judge['model'] == 'judge-deployment'
    assert judge['api_key_env'] == 'MOCK_REVIEW'
    for binding in (correction, judge):
        assert not binding.get('request_limits') and not binding.get('max_concurrency')


def test_explicit_role_deployments_survive_provider_binding(sample, tmp_path, monkeypatch):
    data, compile_with = sample
    data['providers']['main_llm']['models'] = dict(
        creator='asset', perception='scene', bg_camera='camera', verifier='review-scene',
        visual_global_priority='ranking')
    data['providers']['other']['models'] = dict(
        review='review-asset', clean_view_gate='input-gate', taxonomy='taxonomy-model',
        decomposition='parts')
    data['modules']['creator']['fine_grained'].update(enabled=True, llm='other')
    cfg = compile_with()
    assert cfg['asset_generator']['model'] == 'asset'
    assert cfg['asset_verifier']['model'] == 'review-asset'
    assert cfg['clean_view_gate']['model'] == 'input-gate'
    assert cfg['decomposition']['api']['model'] == 'parts'
    assert cfg['verification']['observer_apis']['visual_global_priority']['model'] == 'ranking'
    assert cfg['verification']['observer_apis']['taxonomy']['model'] == 'taxonomy-model'
    assert cfg['perception']['role_options']['bg_camera']['model'] == 'camera'
    assert cfg['perception']['role_options']['bg_camera']['max_output_tokens'] == 12288
    monkeypatch.setenv('NATIVE3D_MODEL', 'other-environment')
    specialists = Specialists(cfg)
    for name in ('verifier', 'visual_region', 'visual_planner', 'perception'):
        api = cfg['perception'] if name == 'perception' else cfg['verification']['api']
        backend = specialists.backend(name, tmp_path / name)
        assert backend.model == api['model']
        assert backend.client._mathes_transport == api
        backend.client.close()


@pytest.mark.parametrize('kind', ['http_mesh', 'triposr'])
def test_chain_accepts_configured_mesh_backend(sample, tmp_path, kind):
    from native3d.creator_routes import choices
    from native3d.storage import read
    from scripts.compose_expert_config import compose
    data, compile_with = sample
    if kind == 'triposr':
        data['providers']['meshes'] = {'type': kind}
    cfg = compose(compile_with(mesh='meshes', mesh_fallback=None),
                  read(EXAMPLE.parent / 'configs/expert_chains.example.json'), ['creator'])
    ref = tmp_path / 'image.png'
    Image.new('RGB', (80, 80)).save(ref)
    pairs, _ = choices(dict(reference_image_uri=str(ref)), cfg)
    assert pairs == [['clean', kind]]


def test_direct_mesh_preserves_model_and_url(sample, tmp_path):
    data, compile_with = sample
    data['providers']['cloud_mesh'].update(
        backend='hunyuan36_direct', base_url='https://custom.invalid', model='custom-deployment')
    cfg = compile_with(mesh_fallback=None)
    provider = Specialists(cfg).registry(tmp_path).resolve_generation('hunyuan3d').base
    assert provider.model == 'custom-deployment'
    assert provider.base_url == 'https://custom.invalid'
    assert provider.api_key == 'test-GEN'
    del data['providers']['cloud_mesh']['model']
    from providers.hunyuan36 import MODEL
    cfg = compile_with(mesh_fallback=None)
    assert Specialists(cfg).registry(tmp_path).resolve_generation('hunyuan3d').base.model == MODEL


@pytest.mark.parametrize('provider, field', [('image_gen','base_url'), ('cloud_mesh','endpoint')])
def test_invalid_endpoint_field_never_silently_uses_default(sample, provider, field):
    data, compile_with = sample
    data['providers'][provider][field] = 'https://other.invalid'
    with pytest.raises(ValueError, match='URL fields'):
        compile_with()


@pytest.mark.parametrize('value', ['', ' ', None, 1])
def test_reject_invalid_role_model(sample, value):
    data, compile_with = sample
    data['providers']['main_llm']['models'] = {'creator_plan': value}
    with pytest.raises(ValueError, match='model names'):
        compile_with()
