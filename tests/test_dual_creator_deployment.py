import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from native3d.credentials import read_credential
from native3d.creator_resources import configured_accounts, provider_pool
from native3d.deployment import load_environment, secret
from native3d.specialists import Specialists
from native3d.storage import RunPaths

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('text', [
    '\ufeffAccount description\nsk-offline-test\n',
    '# comment\nTOKEN="sk-offline-test"\n',
    '{"api_key":"sk-offline-test"}',
    'sk-offline-test',
])
def test_labels_bom_json_and_assignments_are_not_keys(tmp_path, text):
    path = tmp_path/'key.txt';path.write_text(text, encoding='utf-8')
    assert read_credential(path) == secret(path) == 'sk-offline-test'
    from native3d.specialists import legacy_imports
    legacy_imports()
    from providers.hunyuan3d import load_hunyuan3d_api_key
    assert load_hunyuan3d_api_key(path) == 'sk-offline-test'


@pytest.mark.parametrize('text', ['label one\nlabel two', 'sk-first\nsk-second',
                                '{"api_key":"sk-first","token":"sk-second"}'])
def test_ambiguous_credentials_are_rejected_without_exposing_values(tmp_path, text):
    path = tmp_path/'key.txt';path.write_text(text, encoding='utf-8')
    with pytest.raises(ValueError) as err:
        read_credential(path)
    assert text not in str(err.value) and 'sk-first' not in str(err.value)


def config_with_fake_files(tmp_path, monkeypatch):
    cfg = json.loads((ROOT/'configs/deployed_codex_compact.json').read_text(encoding='utf-8'))
    monkeypatch.setenv('NATIVE3D_KEYS_ROOT', str(tmp_path/'keys'))
    (tmp_path/'keys').mkdir()
    monkeypatch.setattr('native3d.azure_api.credential',lambda *_:'offline-review')
    cfg['creator_resources']['accounts'] = [
        dict(id=name, quota_group=name, key_env='TEST_PROVIDER_'+str(number), mesh_slots=3, image_slots=3)
        for number, name in enumerate(['primary', 'secondary'])
    ]
    for i, a in enumerate(cfg['creator_resources']['accounts']):
        monkeypatch.delenv(a['key_env'], raising=False)
        a['key_file']=f'provider-{i}.txt'
        (tmp_path/'keys'/a['key_file']).write_text(f'Account label\nsk-offline-{i}', encoding='utf-8')
    cfg['creator_resources'].update(state_root=str(tmp_path/'pool'), local_state_root=str(tmp_path/'local'))
    return cfg


def test_formal_profile_has_six_mesh_slots_sticky_recovery_and_no_secret_files(tmp_path, monkeypatch):
    cfg = config_with_fake_files(tmp_path, monkeypatch)
    accounts = configured_accounts(cfg)
    assert [a['limits'] for a in accounts] == [{'mesh':3,'image':3}]*2
    pool = provider_pool(cfg, accounts)
    with ThreadPoolExecutor(max_workers=6) as workers:
        leases = list(workers.map(lambda i: pool.reserve('mesh', str(i), timeout=3), range(6)))
    assert {a['used']['mesh'] for a in pool.snapshot()['groups']} == {3}
    with pytest.raises(TimeoutError):pool.reserve('mesh', 'overflow', timeout=0)
    resumed = provider_pool(cfg, configured_accounts(cfg)).reserve('mesh', leases[-1].operation_id, timeout=0)
    assert resumed.reused and resumed.account_id == leases[-1].account_id
    with pytest.raises(ValueError):pool.release(resumed, outcome='unknown')
    for p in (tmp_path/'pool').rglob('*.json'):
        assert 'sk-offline' not in p.read_text(encoding='utf-8')
    for lease in leases:pool.release(lease, outcome='completed')


def test_lazy_environment_and_complete_creator_wiring_need_no_network(tmp_path, monkeypatch):
    cfg = config_with_fake_files(tmp_path, monkeypatch)
    monkeypatch.setenv('NATIVE3D_API_KEY', 'offline-review-key')
    import requests
    monkeypatch.setattr(requests.sessions.Session, 'request',
                        lambda *a, **k: pytest.fail('No paid network calls in construction'))
    monkeypatch.setattr('native3d.deployment.check_creator_endpoint', lambda config: None)
    load_environment(include_creator=False, config=cfg)
    assert not __import__('os').environ.get('TEST_PROVIDER_1')
    load_environment(config=cfg)
    paths = RunPaths(tmp_path/'run');paths.ensure()
    def initialize(source, target):
        target.parent.mkdir(parents=True, exist_ok=True);target.write_bytes(b'not executed')
    service = Specialists(cfg).creator(paths, SimpleNamespace(executable='offline-blender', initialize=initialize))
    sub = service.worker.llm_runner.__self__
    assert service.scheduler.config.max_concurrent_jobs == service.scheduler.config.run_max_jobs
    provider = service.providers.resolve_generation('hunyuan3d')
    assert set(provider.providers) == {'primary','secondary'}
    assert set(sub.image_gen_client.clients) == {'primary','secondary'}
    assert sub.config.deterministic_fast_path and sub.config.joint_quality_front
    assert sub.config.fused_finalization and sub.config.fused_normalization
    assert sub.verifier.config.delivery_policy == 'binary_v1'
    assert sub.clean_view_verifier is None and sub.front_yaw_picker is not None
    assert not (tmp_path/'pool').exists(), 'Client construction must not reserve or submit work'


def test_explicit_environment_override_takes_precedence(tmp_path, monkeypatch):
    cfg = config_with_fake_files(tmp_path, monkeypatch)
    a = cfg['creator_resources']['accounts'][1]
    monkeypatch.setenv(a['key_env'], 'explicit-offline-key')
    assert configured_accounts(cfg)[1]['key'] == 'explicit-offline-key'


def test_start_and_resume_expose_active_routes_without_accounts_or_raw_config(tmp_path):
    from test_service import Engine
    from native3d.service import SceneService
    from native3d.delivery import project
    cfg = json.loads((ROOT/'configs/deployed_codex_compact.json').read_text(encoding='utf-8'))
    service = SceneService(tmp_path, Engine(), Specialists(cfg))
    for card in [service.initialize('case'), service.initialize('case')]:
        result = project(card, operation='initialize')
        profile = result['execution_profile']
        assert profile['creator_parallelism'] == 6 and profile['creator_quality'] == 'binary_v1'
        assert profile['perception'] == 'native_perception_fast_v1' and profile['verification'] == 'api_fixed'
        assert 'accounts' not in profile and 'asset_subagent' not in profile
        assert profile['creator_stage_slots']=={'image':6,'mesh':6}
        assert profile['creator_parallelism_scope']=='per_generation_stage'
        assert not set(profile).intersection({'key_env','api_key','key_file','base_url','creator_resources','generation'})
        assert len(json.dumps(profile)) < 1024
