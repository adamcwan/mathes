from native3d.specialists import Specialists
from native3d.storage import RunPaths
from test_service import Engine

import pytest

@pytest.mark.parametrize('text_fallback',[False, True])
def test_copied_creator_constructs_without_network(monkeypatch,tmp_path,text_fallback):
    monkeypatch.setenv('NATIVE3D_MODEL','offline-construction-test')
    monkeypatch.setenv('NATIVE3D_API_KEY','offline-not-a-real-key')
    paths=RunPaths(tmp_path);paths.ensure();engine=Engine();engine.executable='unused-blender'
    specialists=Specialists({'generation':{'allow_native_text_fallback':text_fallback},'clean_view_gate':{'enabled':False},'front_yaw_picker':{'enabled':False}})
    creator=specialists.creator(paths,engine)
    assert creator.default_mode=='llm'
    assert creator.worker.llm_runner is not None
    sub=creator.worker.llm_runner.__self__
    assert sub.config.sub_creator_fast and not sub.config.require_initialize_first
    assert sub.config.require_visual_pass_on_finish and not sub.config.allow_best_effort_finish
    assert str(creator.store.jobs_root).startswith(str(tmp_path))
    created=creator.submit(asset_id='test_book',description='A book',size_wdh=[.2,.1,.03],strategy='3d_gen',idempotency_key='test',auto_start=False)
    job=creator.store.load(created.data['job_id'])
    names={t['function']['name'] for t in sub._tool_schemas(job)}
    assert 'finish_asset' not in names and 'verify_asset' not in names
    assert names==({'reference_to_mesh','text2mesh'} if text_fallback else {'reference_to_mesh'})
    assert job.budget.max_provider_calls>=2 and job.budget.max_verifier_calls>=4

def test_asset_request_retry_does_not_duplicate_memory(tmp_path):
    from native3d.service import SceneService
    class Candidates:
        def __init__(self):self.calls=0
        def create(self,*a):self.calls+=1;return [{'ok':True,'data':{'job_id':'one','status':'QUEUED'}}]
    c=Candidates();s=SceneService(tmp_path,Engine(),c);s.initialize('r')
    items=[{'asset_id':'a','idempotency_key':'a','size_wdh':[1,1,1]}]
    a=s.create_asset('r',items);b=s.create_asset('r',items)
    assert a==b and c.calls==1
    assert len(s.get_context('r')['context']['builder_history'])==1

def test_nested_tool_schemas_resolve_references():
    from jsonschema import Draft202012Validator
    from native3d.specialists import schema
    from native3d.cameras import CameraRequest,TypeAdapter
    s=schema('view','x',{'type':'object','properties':{'view':TypeAdapter(CameraRequest).json_schema()}})['function']['parameters']
    Draft202012Validator(s).validate({'view':{'mode':'existing','camera_id':'Camera'}})
