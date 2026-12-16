from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import threading
import time

import pytest
from native3d.capacity import admission,summary
from native3d.creator_stage_queues import StageQueues
from native3d.local_mesh_runtime import LocalGPUQueue, MeshDeadline
from test_mathes_providers import sample


@pytest.mark.parametrize('size',[1,3,6,12,24,48,72])
def test_active_stage_reservations_and_shrink(sample,size):
    d,load=sample
    d['concurrency']['mesh']=size
    d['accounts']['generation_pool'][0]['mesh_slots']=size+1
    c=load()
    q=StageQueues(c)
    leases=[q.reserve('mesh',str(i)) for i in range(size)]
    assert len(q.snapshot('mesh')['active'])==size
    assert summary(c,installed=True)['mesh']['effective']==size
    assert c['creator_batch'].get('run_max_jobs',32)>=size
    with pytest.raises(TimeoutError):q.reserve('mesh','overflow',0)
    d['concurrency']['mesh']=1
    smaller=StageQueues(load())
    with pytest.raises(TimeoutError):smaller.reserve('mesh','after',0)
    assert len(smaller.snapshot('mesh')['active'])==size
    for item in leases:item.release()
    smaller.reserve('mesh','after',1).release()
    assert not smaller.snapshot('mesh')['active']


def test_uncapped_stage_obeys_account_groups(sample):
    d,load=sample
    rows=d['accounts']['generation_pool']
    rows[0]['quota_group']='same'
    rows.append(dict(rows[0],id='alias'))
    d['concurrency'].update(mesh=None,creator_llm=4)
    c=load()
    assert c['creator_batch']['mesh_stage_slots']==6
    assert summary(c,installed=True)['mesh']['effective']==6
    assert c['asset_verifier']['request_limits'][0][1]==4
    rows[-1]['quota_group']='other'
    with pytest.raises(ValueError,match='Same credential'):summary(load(),installed=True)


@pytest.mark.parametrize('lane',['perception_llm','creator_llm','verifier_llm'])
def test_independent_requests_share_admission_and_deadline(sample,lane):
    d,load=sample
    d['concurrency'][lane]=2
    cfg=load()
    api={'perception_llm':cfg['perception'],'creator_llm':cfg['creator_correction']['api'],
         'verifier_llm':cfg['verification']['api']}[lane]
    with ExitStack() as holders:
        holders.enter_context(admission(api,3))
        holders.enter_context(admission(api,3))
        with pytest.raises(TimeoutError):
            with admission(api,.04):raise AssertionError('Limit bypassed')
    with admission(api,1) as left:assert 0<left<=1


def test_gpu_slots_do_not_share_lease_identity(tmp_path):
    path=tmp_path/'gpu.lock'
    def slot(n):
        return LocalGPUQueue(path,capacity=2).slot(MeshDeadline(5),str(n))
    signal=threading.Event()
    def waiter():
        with slot(3) as third:
            third.update(stage='used')
            signal.set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with slot(1) as first:
            with slot(2) as second:
                assert first.lane!=second.lane
                first.update(stage='running')
                future=pool.submit(waiter)
                assert not signal.wait(.15)
            assert signal.wait(3)
            first.update(stage='complete')
            future.result()
    state=LocalGPUQueue(path).state()
    assert not state['active'] and not state['active_1'] and not state['waiting']
