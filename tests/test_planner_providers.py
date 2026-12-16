"""Exercise expert routing through the real config compiler and SDK request builders."""
from concurrent.futures import Future
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock
import time

import pytest
from PIL import Image, ImageDraw

from native3d import capacity, creator_routes, perception_fixed_flow, perception_routes, provision, verifier_routes
from native3d.config import EXAMPLE, load_config
from native3d.storage import read
from scripts.compose_expert_config import compose

EXPERTS = ('perception', 'creator', 'verifier')
KINDS = ('azure_responses', 'openai_responses', 'chat_completions')


def settings(tmp_path, monkeypatch, *, override=False, automatic=EXPERTS, offset=0):
    data = read(EXAMPLE)
    data['modules']['creator']['mesh_fallback'] = None
    data['local_models']['install'] = ['moge2', 'sam2', 'dino']
    data['providers'].pop('main_llm')
    for i, expert in enumerate(EXPERTS):
        alias = expert + '_service'
        env = 'TEST_' + expert.upper()
        monkeypatch.setenv(env, 'offline-' + expert)
        data['modules'][expert]['llm'] = alias
        models = {expert: expert + '_ordinary'}
        if override:
            models[expert + '_plan'] = expert + '_custom'
        data['providers'][alias] = dict(
            type=KINDS[(offset + i) % 3], base_url=f'https://{expert}.invalid/v1/',
            api_key_env=env, model=expert + '_base', models=models, max_concurrency=11 + i)
        data['concurrency'][expert + '_llm'] = 2 + i
    path = tmp_path / 'mathes.json'
    path.write_text(json.dumps(data), 'utf8')
    cfg = compose(load_config(path), read(EXAMPLE.parent / 'configs/expert_chains.example.json'), automatic)
    for policy in [cfg['perception']['expert_chain'], *cfg['expert_chains'].values()]:
        policy['wait_seconds'] = 4
    expanded = tmp_path / 'expanded.json'
    expanded.write_text(json.dumps(cfg), 'utf8')
    return load_config(expanded)


def exercise(tmp_path, cfg):
    ref = tmp_path / 'input.png'
    im = Image.new('RGB', (96, 96), 'white')
    ImageDraw.Draw(im).rectangle((20, 20, 75, 75), fill='blue')
    im.save(ref)
    ready = Future()
    ready.set_result(None)
    pc = cfg['perception']
    perception_routes.configure(pc, pc['planning_mode'], NS(chain_selection=None, chain_template=None), {})
    p = 'bypassed'
    if pc.get('expert_chain'):
        _, _, trace = perception_routes.plan_for(
            ref, pc, pc['expert_chain'], {}, tmp_path, None, perception_fixed_flow.api_call,
            ready, lambda: 15, model=pc['model'])
        p = trace['source']
    item = dict(asset_id='a', idempotency_key='a', description='sample', reference_image_uri=str(ref))
    routes = creator_routes.resolve([item], cfg, tmp_path, time.time() + 15, lambda *_: None)
    select = verifier_routes.begin(tmp_path, cfg, None)
    checks, v, _ = select([{'action': 'material'}], True)
    assert verifier_routes.begin(tmp_path, cfg, None)([{'action': 'material'}], True)[0] == checks
    return p, routes.get('a', {}).get('source', 'bypassed'), v


def mock_sdk(monkeypatch, calls, fail=False):
    replies = {
        perception_routes.PLAN: {'geometry': 'moge2', 'mask': 'sam2', 'detector': 'dino'},
        creator_routes.PROMPT: {'choices': [[1, 'direct', 'hunyuan3d']]},
        verifier_routes.PROMPT: {phase: list(verifier_routes.FULL) for phase in verifier_routes.TYPES},
    }

    def factory(**client_args):
        client = Mock()
        client.__enter__ = Mock(return_value=client)
        client.__exit__ = Mock(return_value=False)

        def answer(**kw):
            chat = 'messages' in kw
            prompt = kw['messages'][0]['content'] if chat else kw['instructions']
            auth = kw.get('extra_headers', {}).get('api-key', client_args['api_key'])
            kind = 'chat_completions' if chat else 'azure_responses' if 'extra_headers' in kw else 'openai_responses'
            calls.append((client_args['base_url'], auth, kind, kw['model'],
                          kw['reasoning_effort'] if chat else kw['reasoning']['effort'],
                          kw['max_completion_tokens'] if chat else kw['max_output_tokens']))
            if fail:
                raise ValueError('Unavailable deployment')
            value = json.dumps(replies[prompt])
            if chat:
                return NS(id='test', choices=[NS(finish_reason='stop', message=NS(content=value))], usage=None)
            def events():
                yield NS(type='response.output_text.delta', delta=value)
                yield NS(type='response.completed', response=NS(id='test', status='completed', usage=None))
            return events()
        client.responses.create.side_effect = answer
        client.chat.completions.create.side_effect = answer
        return client

    monkeypatch.setattr('openai.OpenAI', factory)


@pytest.mark.parametrize('offset', range(3))
@pytest.mark.parametrize('override', [False, True])
def test_planners_use_owner_transport_and_budget(tmp_path, monkeypatch, offset, override):
    cfg = settings(tmp_path, monkeypatch, offset=offset, override=override)
    calls, limits = [], []
    mock_sdk(monkeypatch, calls)
    original = capacity.admission

    def track(api, seconds):
        limits.append((api['provider_id'], [n for _, n in api['request_limits']]))
        return original(api, seconds)

    monkeypatch.setattr(capacity, 'admission', track)
    assert exercise(tmp_path, cfg) == ('model',) * 3
    monkeypatch.setattr(provision, '_probe', lambda *a, **k: [])
    roles = provision.doctor(cfg)['roles']
    assert len(calls) == len(limits) == 3
    for i, expert in enumerate(EXPERTS):
        model = expert + ('_custom' if override else '_ordinary')
        assert calls[i] == (f'https://{expert}.invalid/v1/', 'offline-' + expert, KINDS[(offset+i) % 3],
                            model, 'high', 1536)
        assert limits[i] == (expert + '_service', [2+i, 11+i])
        assert roles[expert + '_plan'] == dict(provider_id=expert + '_service', model=model,
            reasoning_effort='high', max_output_tokens=1536, selection='auto')
        assert roles[expert]['model'] == expert + '_ordinary'
    assert sorted(read(f)['model'] for f in tmp_path.rglob('request_public.json')) == sorted(c[3] for c in calls)


@pytest.mark.parametrize('enabled', [(), ('creator',), ('verifier',), ('perception',), EXPERTS])
def test_planner_failure_and_recommended_path(tmp_path, monkeypatch, enabled):
    cfg = settings(tmp_path, monkeypatch, automatic=enabled)
    calls = []
    mock_sdk(monkeypatch, calls, fail=True)
    sources = exercise(tmp_path, cfg)
    assert len(calls) == len(enabled)
    assert [r[1] for r in calls] == ['offline-' + name for name in enabled]
    for role, source in zip(EXPERTS, sources):
        if role in enabled:
            assert source == 'recommended_fallback'
        else:
            assert source in ('bypassed', 'recommended')


def test_single_compatible_chain_stays_inside_allowlist(tmp_path):
    options = dict(selection='auto', available=dict(geometry=['vggt'], detector=['dino'], mask=['sam2', 'sam3']))
    call = Mock()
    selected, _, _ = perception_routes.plan_for(None, {}, options, {}, tmp_path, None, call, Mock(), lambda: 1)
    assert selected == dict(geometry='vggt', detector='dino', mask='sam2')
    call.assert_not_called()
