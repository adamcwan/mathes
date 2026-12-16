"""Configured limits may change on restart, active reservations keep their owner."""
from pathlib import Path
import pytest
from native3d.creator_local import configured_local_pool
from native3d.creator_resources import ResourcePool
from test_mathes_providers import sample


def test_capacity_change_requires_an_idle_configured_pool(sample):
    data,compile_settings=sample
    pool=configured_local_pool(compile_settings())
    data['concurrency']['local_blender']=2
    changed=configured_local_pool(compile_settings())
    with pool.slot():
        with pytest.raises(ValueError,match='shared local capacity differs'):
            changed._state()
    with changed.slot():
        assert changed._state()['capacity']==2


def test_immediate_admission_persists_only_the_lease(tmp_path):
    accounts=[{'id':'one','limits':{'mesh':1,'image':2}}]
    reserve=ResourcePool(tmp_path,accounts).reserve('mesh','first')
    second=ResourcePool(tmp_path,accounts)
    assert not (tmp_path/'waiting.json').exists()
    assert second.reserve('mesh','first').reused
    with pytest.raises(TimeoutError):
        second.reserve('mesh','next',timeout=0)
    assert (tmp_path/'waiting.json').is_file()
    second.release(reserve,outcome='completed')
    assert second.reserve('mesh','next',timeout=0).account_id=='one'


def test_explicit_trellis_python_and_account_path(sample,tmp_path):
    settings,load=sample
    settings['providers']['local_mesh']['backend']='python'
    account=settings['accounts']['generation_pool'][0]
    account.pop('api_key_env')
    account['api_key_file']='keys/generation.txt'
    c=load(mesh='local_mesh',mesh_fallback=None)
    assert Path(c['generation']['trellis']['model_dir'])==tmp_path/'.runtime/models/trellis'
    assert Path(c['mathes']['pools']['image'][0]['key_file'])==tmp_path/'keys/generation.txt'
