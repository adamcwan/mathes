"""Public config regression without real credentials or model calls."""
import json
from pathlib import Path
import pytest
from native3d.config import EXAMPLE, DEFAULTS, load_config, config_path
from native3d.verifier_runtime import _validate, load_runtime


@pytest.fixture
def settings(tmp_path,monkeypatch):
    monkeypatch.setenv('MATHES_LLM_URL','https://example.openai.azure.com/openai/v1/')
    path=tmp_path/'mathes.json'
    path.write_bytes(EXAMPLE.read_bytes())
    return path


def update(path,change):
    obj=json.loads(path.read_text('utf8'))
    change(obj)
    path.write_text(json.dumps(obj),'utf8')
    return load_config(path)


def test_overview_can_be_disabled_without_changing_other_roles(settings):
    before = _validate(load_config(settings), 'compact')['roles']
    assert before.pop('visual_overview')['reasoning_effort'] == 'high'
    off = update(settings, lambda cfg: cfg['modules']['verifier'].update(visual_overview=False))
    assert _validate(off, 'compact')['roles'] == before
    with pytest.raises(ValueError, match='visual_overview'):
        update(settings, lambda cfg: cfg['modules']['verifier'].update(visual_overview='false'))


def test_role_and_chain_parity(settings):
    old,new=load_config(DEFAULTS),load_config(settings)
    assert _validate(old,'compact')==_validate(new,'compact')
    assert new['creator_batch']==old['creator_batch']
    assert 'perception_choice' not in new['mathes']
    for section in ('subagent_chain','single_chain_3stage','bounded_subagent','role_options'):
        assert new['perception'][section]==old['perception'][section]
    assert new['generation']['mesh_fallback']==old['generation']['mesh_fallback']
    assert new['asset_subagent']==old['asset_subagent']
    assert not new['verification']['parallel']['similarity_hints']


def test_explicit_over_env_and_relative_path(settings,tmp_path,monkeypatch):
    monkeypatch.setenv('MATHES_CONFIG',str(settings))
    assert config_path(DEFAULTS)==DEFAULTS
    r=load_runtime([])
    assert r.path==settings
    assert Path(r.config['runtime']['NATIVE3D_RUNS_ROOT'])==tmp_path/'.runtime/runs'
    r.assert_current()
    settings.write_text('{}')
    with pytest.raises(RuntimeError,match='STALE'):r.assert_current()


@pytest.mark.parametrize('patch',[
    lambda d:d.update(version=2),lambda d:d['concurrency'].update(image=False),
    lambda d:d['concurrency'].update(mesh=-1),lambda d:d['modules']['creator'].update(image='typo'),
    lambda d:d['providers']['main_llm'].update(api_key='not-a-secret'),
    lambda d:d['modules']['perception'].update(segmentation='sam3',detector='dino'),
    lambda d:d.update(concurreny={})])
def test_invalid_options_are_not_silent(settings,patch):
    with pytest.raises(ValueError):update(settings,patch)


def test_local_mesh_does_not_start_cloud(settings):
    c=update(settings,lambda d:d['modules']['creator'].update(mesh='local_mesh',mesh_fallback=None))
    assert not c['generation']['hunyuan3d']['enabled']
    assert c['generation']['mesh_provider']=='trellis'
    assert c['mathes']['pools'].keys()=={'image'}
