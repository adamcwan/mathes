from native3d.inference import task_messages
from native3d.refinement import refine
from native3d.inference import inline_schema

def test_tool_metadata_survives_gateway_content_flattening():
    messages=[{'role':'assistant','content':None,'tool_calls':[{'id':'c1','function':{'name':'refine_layout','arguments':'{"x":1}'}}]},
              {'role':'tool','tool_call_id':'c1','content':'refined'}]
    result=task_messages(messages)
    assert 'refine_layout' in result[0]['content'] and 'c1' in result[1]['content']
    assert messages[0]['content'] is None

def test_refine_preserves_raw_and_confidence():
    result=refine(estimates=[{'instance_id':'table','position_xyz':[0,0,0],'size_wdh':[.8,.8,.75],'confidence':.4}],edges=[],host_ids=[])
    assert result['raw_estimates'][0]['confidence']==.4
    assert result['refined_estimates'][0]['confidence']==.4
    assert result['coordinate_frame']=='reference_camera_canonical'

def test_gateway_camera_schema_is_fully_resolved():
    from native3d.cameras import TypeAdapter,CameraRequest
    schema=inline_schema(TypeAdapter(CameraRequest).json_schema())
    import json
    assert '$ref' not in json.dumps(schema)

def test_unknown_timeout_is_not_automatically_resubmitted(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import pytest
    from native3d.inference import complete
    class APITimeoutError(Exception):pass
    calls=[]
    def create(**kwargs):calls.append(kwargs);raise APITimeoutError('uncertain response')
    client=SimpleNamespace(base_url='http://127.0.0.1:8789/v1',chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setenv('NATIVE3D_GATEWAY_STATE',str(tmp_path))
    with pytest.raises(APITimeoutError):complete(client,{'messages':[],'model':'test'})
    with pytest.raises(RuntimeError,match='Previous gateway request'):complete(client,{'messages':[],'model':'test'})
    assert len(calls)==1
