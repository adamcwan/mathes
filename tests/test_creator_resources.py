import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from native3d.creator_resources import ResourcePool, configured_accounts


def accounts(n=4):
    return [{'id': 'a'+str(i), 'quota_group': 'account-'+str(i),
             'limits': {'mesh': 3, 'image': 6}} for i in range(n)]


def test_twelve_mesh_reservations_across_four_accounts(tmp_path):
    pool = ResourcePool(tmp_path, accounts())
    with ThreadPoolExecutor(max_workers=12) as workers:
        leases = list(workers.map(lambda i: pool.reserve('mesh', str(i), timeout=3), range(12)))
    assert len({x.operation_id for x in leases}) == 12
    assert all(x['used']['mesh'] == 3 for x in pool.snapshot()['groups'])
    with pytest.raises(TimeoutError):
        pool.reserve('mesh', 'overflow', timeout=0)
    for x in leases:
        pool.release(x, outcome='completed')
    assert sum(x['used']['mesh'] for x in pool.snapshot()['groups']) == 0


def test_account_aliases_do_not_add_capacity(tmp_path):
    a = accounts(1)
    a.append({**a[0], 'id': 'alias'})
    pool = ResourcePool(tmp_path, a)
    for i in range(3):
        pool.reserve('mesh', str(i), timeout=0)
    with pytest.raises(TimeoutError):
        pool.reserve('mesh', 'fourth', timeout=0)
    assert len(pool.snapshot()['groups']) == 1


def test_mesh_and_image_capacity_independent_and_resume_binding(tmp_path):
    pool = ResourcePool(tmp_path, accounts(1))
    old = pool.reserve('mesh', 'one', timeout=0)
    for i in range(6):
        pool.reserve('image', str(i), timeout=0)
    new = ResourcePool(tmp_path, accounts(1)).reserve('mesh', 'one', timeout=0)
    assert new.reused and new.account_id == old.account_id
    assert pool.snapshot()['groups'][0]['used'] == {'mesh': 1, 'image': 6}
    with pytest.raises(ValueError, match='Uncertain'):
        pool.release(new, outcome='unknown')
    assert pool.snapshot()['groups'][0]['used']['mesh'] == 1


def test_restart_does_not_rebind_to_newly_freed_account(tmp_path):
    pool = ResourcePool(tmp_path, accounts(2))
    leases = [pool.reserve('mesh', str(i), timeout=0) for i in range(6)]
    retained = leases[-1]
    for x in leases[:-1]:
        pool.release(x, outcome='completed')
    for _ in range(3):
        resumed = ResourcePool(tmp_path, accounts(2)).reserve('mesh', retained.operation_id, timeout=0)
        assert resumed.account_id == retained.account_id and resumed.reused
    assert sum(x['used']['mesh'] for x in pool.snapshot()['groups']) == 1


def test_racing_same_operation_allocates_exactly_once(tmp_path):
    barrier = threading.Barrier(8)
    def reserve(_):
        barrier.wait(3)
        return ResourcePool(tmp_path, accounts()).reserve('mesh', 'same-operation', timeout=3)
    with ThreadPoolExecutor(max_workers=8) as workers:
        leases = list(workers.map(reserve, range(8)))
    assert len({x.account_id for x in leases}) == 1
    assert sum(x['used']['mesh'] for x in ResourcePool(tmp_path, accounts()).snapshot()['groups']) == 1


def test_same_key_cannot_multiply_quota_groups(monkeypatch):
    monkeypatch.setenv('C_TEST_KEY_1', 'private-test-key')
    monkeypatch.setenv('C_TEST_KEY_2', 'private-test-key')
    with pytest.raises(ValueError, match='Same credential'):
        configured_accounts({'creator_resources': {'accounts': [
            {'id': 'a', 'key_env': 'C_TEST_KEY_1'}, {'id': 'b', 'key_env': 'C_TEST_KEY_2'}]}})


def test_durable_files_do_not_contain_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv('C_TEST_KEY', 'private-never-persist')
    from native3d.creator_resources import provider_pool
    cfg = {'creator_resources': {'state_root': str(tmp_path), 'accounts': [
        {'id': 'a', 'key_env': 'C_TEST_KEY', 'quota_group': 'q'}]}}
    pool = provider_pool(cfg, configured_accounts(cfg))
    pool.reserve('mesh', 'op', timeout=0)
    for p in tmp_path.rglob('*.json'):
        assert 'private-never-persist' not in p.read_text(encoding='utf-8')


def test_alias_capacity_disagreement_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='identical capacities'):
        ResourcePool(tmp_path, [accounts(1)[0], {**accounts(1)[0], 'id': 'alias',
                      'limits': {'mesh': 8, 'image': 6}}])


@pytest.mark.parametrize('capacity',[True,3.5,'12',-1])
def test_configured_capacity_is_not_silently_coerced(monkeypatch,capacity):
    monkeypatch.setenv('C_SLOT_TEST_KEY','offline-only')
    with pytest.raises(ValueError,match='nonnegative integers'):
        configured_accounts({'creator_resources':{'accounts':[
            {'id':'a','key_env':'C_SLOT_TEST_KEY','mesh_slots':capacity}]}})


def test_all_optional_accounts_missing_is_an_explicit_configuration_error(monkeypatch):
    monkeypatch.delenv('C_MISSING_OPTIONAL_KEY',raising=False)
    with pytest.raises(ValueError,match='No available Creator account'):
        configured_accounts({'creator_resources':{'accounts':[
            {'id':'a','key_env':'C_MISSING_OPTIONAL_KEY','optional':True}]}})
