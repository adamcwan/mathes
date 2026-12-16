import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from native3d import azure_api


def test_responses_converts_images_tools_and_history_without_key():
    kwargs={'model':'gpt-6.1-terra','max_tokens':6000,'temperature':0,
        'extra_body':{'reasoning':{'effort':'high'}},
        'messages':[{'role':'user','content':[{'type':'text','text':'reference'},
            {'type':'image_url','image_url':{'url':'data:image/png;base64,AAAA'}}]},
            {'role':'assistant','content':None,'tool_calls':[{'id':'c1','function':{'name':'inspect','arguments':'{}'}}]},
            {'role':'tool','tool_call_id':'c1','content':'observed'}],
        'tools':[{'type':'function','function':{'name':'submit','parameters':{'type':'object'}}}],
        'tool_choice':{'type':'function','function':{'name':'submit'}}}
    r=azure_api.responses_request(kwargs)
    assert r['reasoning']=={'effort':'high'} and r['store'] is False
    assert 'temperature' not in r and 'extra_body' not in r
    assert r['input'][0]['content'][1]['type']=='input_image'
    assert r['input'][1]['type']=='function_call' and r['input'][2]['type']=='function_call_output'
    assert r['tools'][0]['strict'] is False and r['tool_choice']['name']=='submit'


def test_adapter_keeps_public_tool_and_usage_but_not_reasoning(monkeypatch):
    response=SimpleNamespace(id='resp_test',model='gpt-6.1-sol',created_at=1,status='completed',
        output=[SimpleNamespace(type='reasoning',secret='do not persist'),
                SimpleNamespace(type='function_call',call_id='call_1',name='submit',arguments='{"ok":true}')],
        usage=SimpleNamespace(input_tokens=100,output_tokens=30,total_tokens=130,
            input_tokens_details=SimpleNamespace(cached_tokens=50),output_tokens_details=SimpleNamespace(reasoning_tokens=20)))
    client=Mock();client.responses.create.return_value=response
    monkeypatch.setattr(azure_api,'credential',lambda *a:'unit-secret')
    result=azure_api.complete(client,{'model':'gpt-6.1-sol','messages':[]})
    wire=client.responses.create.call_args.kwargs
    assert wire['extra_headers']=={'api-key':'unit-secret'}
    public=result.model_dump_json()
    assert 'unit-secret' not in public and 'do not persist' not in public
    assert result.choices[0].message.tool_calls[0].function.name=='submit'
    assert result.usage.completion_tokens_details.reasoning_tokens==20


def test_live_configs_route_models_to_azure_without_managed_gateway():
    root=Path(__file__).resolve().parents[1]
    c=json.loads((root/'configs/deployed_codex_compact.json').read_text('utf-8'))
    for role in ['asset_generator','asset_verifier','clean_view_gate']:
        assert azure_api.is_azure(base_url=c[role]['base_url']) and c[role]['reasoning_effort']=='high'
    assert c['asset_generator']['model']=='gpt-6.1-sol'
    assert c['asset_verifier']['model']=='gpt-6.1-sol'
    assert c['verification']['api']['model']=='gpt-6.1-sol'
    assert c['perception']['model']=='gpt-6.1-sol'
    assert not c['verification']['api']['managed_gateway']
    assert not c['creator_resources'].get('managed_gateway')


def test_perception_credential_stays_out_of_artifacts(tmp_path, monkeypatch):
    from native3d.perception_fixed_flow import api_call
    from native3d.providers import language
    import secrets
    value = secrets.token_urlsafe()
    monkeypatch.setenv("TEST_MODEL_TOKEN", value)
    config = dict(transport="azure_responses", base_url="https://example.invalid/v1/",
                  api_key_env="TEST_MODEL_TOKEN")

    def stream(client, cfg, model, prompt, content, effort, budget, key):
        assert key == value
        assert value not in repr((cfg, content, prompt))
        yield SimpleNamespace(type="response.output_text.delta", delta='{"ok":true}')
        yield SimpleNamespace(type="response.completed",
                              response=SimpleNamespace(id="stub", status="completed", usage=None))

    monkeypatch.setattr(language, "stream_json", stream)
    assert api_call(config, "inventory", "Observe.", {}, [], tmp_path) == {"ok": True}
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert value.encode() not in path.read_bytes()
