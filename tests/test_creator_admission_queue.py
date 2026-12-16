"""Provider admission regressions, offline only; no credentials or paid APIs."""
import copy
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from native3d.creator_provider_pool import PooledGenerationProvider, PooledImageClient
from native3d.creator_resources import ResourcePool, resource_id
from native3d.creator_stage_queues import StageQueues, PROTOCOL, load_quota_recovery
from native3d.execution_limits import local_deadline
from native3d.storage import read, write
from native3d.waiting import cancel_event


def config(tmp_path, monkeypatch, count=1):
    rows=[]
    for i in range(count):
        monkeypatch.setenv('ADMISSION_KEY_'+str(i),'offline-key-'+str(i))
        rows.append({'id':'a'+str(i),'key_env':'ADMISSION_KEY_'+str(i),'quota_group':'q'+str(i),
                     'mesh_slots':3,'image_slots':3})
    return {'creator_resources':{'state_root':str(tmp_path/'resources'),'accounts':rows},
            'creator_batch':{'scheduling_protocol':PROTOCOL,'image_stage_slots':6,'mesh_stage_slots':6,
                'quota_retry_policy':'until_deadline','quota_max_retries':6,
                'quota_backoff_seconds':.002,'quota_backoff_max_seconds':.005}}


class Mesh:
    api_key='unused'
    def __init__(self,root,state):self.root=root;self.state=state
    def _asset_dir(self,asset):
        p=self.root/asset;p.mkdir(parents=True,exist_ok=True);return p
    def request_fingerprint(self,r):return r.asset_id
    def _load_pending_task(self,asset):return read(self._asset_dir(asset)/'pending_task.json')
    def load_cached(self,*a,**k):return None
    def _save_success(self,result):pass
    def generate(self,r):
        s=self.state;s.calls+=1
        if s.calls<=s.rejects:
            write(self._asset_dir(r.asset_id)/'pending_task.json',
                  {'status':'rejected','error_code':'RequestLimitExceeded.JobNumExceed'})
            error=RuntimeError('当前已达到3个任务上限');error.quota_exceeded=True;raise error
        write(self._asset_dir(r.asset_id)/'pending_task.json',{'status':'cloud_completed','task_id':'saved-'+r.asset_id})
        callback=getattr(self,'_native3d_cloud_complete',None)
        if callback:callback()
        return SimpleNamespace(metadata={},glb_path='offline.glb')


def test_mesh_survives_more_than_six_rejections_and_closes_wait_receipt(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch);state=SimpleNamespace(calls=0,rejects=8)
    p=PooledGenerationProvider(Mesh(tmp_path/'meshes',state),cfg)
    result=p.generate(SimpleNamespace(asset_id='windmill'))
    assert state.calls==9 and result.metadata['provider_account_id']=='a0'
    record=read(tmp_path/'meshes/windmill/quota_recovery.json')
    assert record['attempt']==8 and record['status']=='completed' and record['retry_policy']=='until_deadline'
    assert not p.stages.snapshot('mesh')['active']
    assert p.pool.snapshot()['groups'][0]['used']['mesh']==0


def test_admission_stops_at_owning_deadline_and_retains_original_reference(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch);state=SimpleNamespace(calls=0,rejects=10000)
    p=PooledGenerationProvider(Mesh(tmp_path/'meshes',state),cfg)
    original=tmp_path/'meshes/cart/reference.png';original.parent.mkdir(parents=True);original.write_bytes(b'reuse-me')
    # Exercise expiry after the first explicit rejection, even on slow filesystems.
    # Keep the real monotonic bound as an independent guard against blocked workers.
    began=time.time()
    started=time.monotonic()
    monkeypatch.setattr(time, 'time', lambda: began + (.131 if state.calls else 0))
    token=local_deadline.set(began+.13)
    try:
        with pytest.raises(TimeoutError):p.generate(SimpleNamespace(asset_id='cart'))
    finally:local_deadline.reset(token)
    assert time.monotonic()-started<2 and state.calls==1 and original.read_bytes()==b'reuse-me'
    assert read(tmp_path/'meshes/cart/quota_recovery.json')['status']=='deadline'
    assert not p.stages.snapshot('mesh')['active'] and not p.stages.snapshot('mesh')['waiting']
    assert p.pool.snapshot()['groups'][0]['used']['mesh']==0


def test_one_account_backpressure_does_not_reduce_the_other_account(tmp_path):
    pool=ResourcePool(tmp_path,[{'id':'a','quota_group':'a','limits':{'mesh':3,'image':3}},
                               {'id':'b','quota_group':'b','limits':{'mesh':3,'image':3}}])
    rejected=pool.reserve('mesh','rejected',preferred_account='a',timeout=0)
    pool.observe_quota(rejected,'当前已达到3个任务上限',cooldown_seconds=60)
    pool.release(rejected,outcome='rejected')
    healthy=[pool.reserve('mesh',str(i),timeout=0) for i in range(3)]
    assert {r.account_id for r in healthy}=={'b'}
    assert pool.reserve('image','independent-image',preferred_account='a',timeout=0).account_id=='a'
    with pytest.raises(TimeoutError):pool.reserve('mesh','fourth',timeout=.02)
    assert read(tmp_path/'waiting.json')=={}


def test_known_completion_wakes_account_cooldown_without_waiting_full_backoff(tmp_path):
    pool=ResourcePool(tmp_path,[{'id':'a','limits':{'mesh':3}}])
    working=pool.reserve('mesh','working',timeout=0)
    rejected=pool.reserve('mesh','rejected',timeout=0)
    pool.observe_quota(rejected,'当前已达到3个任务上限',cooldown_seconds=60)
    pool.release(rejected,outcome='rejected')
    with ThreadPoolExecutor(max_workers=1) as worker:
        future=worker.submit(pool.reserve,'mesh','next',timeout=3)
        time.sleep(.04);assert not future.done()
        pool.release(working,outcome='completed')
        assert future.result(timeout=1).operation_id=='next'


def test_six_meshes_really_overlap_on_two_accounts_after_old_global_cap(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch,2);q=StageQueues(cfg)
    path,guard=q._paths('mesh');write(path,{'active':{},'waiting':{},'effective_limit':3})
    barrier=threading.Barrier(6);guard=threading.Lock();active={};peak={}
    class Parallel(Mesh):
        def generate(self,r):
            with guard:
                active[self.api_key]=active.get(self.api_key,0)+1
                peak[self.api_key]=max(peak.get(self.api_key,0),active[self.api_key])
            barrier.wait(6)
            assert len(q.snapshot('mesh')['active'])==6
            # Keep all six leases until every peer observed the admission state.
            barrier.wait(6)
            with guard:active[self.api_key]-=1
            return SimpleNamespace(metadata={},glb_path='offline.glb')
    p=PooledGenerationProvider(Parallel(tmp_path/'meshes',None),cfg)
    with ThreadPoolExecutor(max_workers=6) as workers:
        results=list(workers.map(lambda i:p.generate(SimpleNamespace(asset_id='a'+str(i))),range(6)))
    assert set(peak.values())=={3} and len(peak)==2
    assert {r.metadata['provider_account_id'] for r in results}=={'a0','a1'}
    assert q.snapshot('mesh')['effective_limit']==6


def test_definitively_rejected_mesh_can_switch_account_but_never_rebuild_reference(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch,2);state=SimpleNamespace(calls=0,rejects=0,keys=[])
    class Switch(Mesh):
        def generate(self,r):
            state.keys.append(self.api_key)
            if len(state.keys)==1:
                write(self._asset_dir(r.asset_id)/'pending_task.json',{'status':'rejected','error_code':'RequestLimitExceeded.JobNumExceed'})
                e=RuntimeError('当前已达到3个任务上限');e.quota_exceeded=True;raise e
            return SimpleNamespace(metadata={},glb_path='offline.glb')
    # Keep rejected group cooled long enough to force healthy-account selection.
    cfg['creator_batch']['quota_backoff_seconds']=.001
    p=PooledGenerationProvider(Switch(tmp_path/'meshes',state),cfg)
    original=p.pool.observe_quota
    monkeypatch.setattr(p.pool,'observe_quota',lambda lease,msg,**kw:original(lease,msg,cooldown_seconds=60))
    p.generate(SimpleNamespace(asset_id='cart'))
    assert len(state.keys)==2 and state.keys[0]!=state.keys[1]


def test_images_also_queue_past_six_known_rejections(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch);state=SimpleNamespace(calls=0)
    class Images:
        api_key='unused'
        def generate(self,**kw):
            state.calls+=1;p=kw['output_path'];meta=p.with_suffix(p.suffix+'.metadata.json')
            if state.calls<=8:
                write(meta,{'status':'rejected','http_status':429});raise RuntimeError('rate limited')
            write(meta,{'status':'completed'});return str(p)
    p=PooledImageClient(Images(),cfg);image=tmp_path/'clean.png'
    assert p.generate(output_path=image,prompt='same')==str(image)
    assert state.calls==9 and read(tmp_path/'quota_recovery.json')['status']=='completed'
    assert not p.stages.snapshot('image')['active']


def test_quota_wait_is_cancellable_and_does_not_leak_generation_slots(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch);cfg['creator_batch']['quota_backoff_seconds']=5
    cfg['creator_batch']['quota_backoff_max_seconds']=5
    state=SimpleNamespace(calls=0,rejects=100);p=PooledGenerationProvider(Mesh(tmp_path/'meshes',state),cfg)
    event=threading.Event();token=cancel_event.set(event)
    def cancel_queued_request():
        until=time.time()+4
        while not read(tmp_path/'meshes/cart/quota_recovery.json',{}) and time.time()<until:
            time.sleep(.005)
        event.set()
    trigger=threading.Thread(target=cancel_queued_request);trigger.start()
    try:
        with pytest.raises(InterruptedError):p.generate(SimpleNamespace(asset_id='cart'))
    finally:cancel_event.reset(token);trigger.join()
    assert state.calls==1 and not p.stages.snapshot('mesh')['active']
    assert p.pool.snapshot()['groups'][0]['used']['mesh']==0
    assert read(tmp_path/'meshes/cart/quota_recovery.json')['status']=='interrupted'


def test_restart_keeps_retry_identity_and_multiview_children_have_separate_records(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch);state=SimpleNamespace(calls=0,rejects=1)
    base=Mesh(tmp_path/'meshes',state);folder=base._asset_dir('cart');op='mesh:'+resource_id(str(folder.resolve())+':cart')
    write(folder/'quota_recovery.json',{'stage':'mesh','operation':op,'attempt':12,'status':'waiting'})
    p=PooledGenerationProvider(base,cfg);p.generate(SimpleNamespace(asset_id='cart'))
    assert load_quota_recovery(folder,op)['attempt']==13
    # A different child's summary must not hide the original operation's state.
    write(folder/'quota_recovery.json',{'operation':'another-view','attempt':99})
    assert load_quota_recovery(folder,op)['attempt']==13


def test_fifo_account_waiter_is_not_bypassed_by_later_submission(tmp_path):
    pool=ResourcePool(tmp_path,[{'id':'a','limits':{'mesh':1}}]);first=pool.reserve('mesh','first',timeout=0)
    order=[]
    def run(name):
        lease=pool.reserve('mesh',name,timeout=4);order.append(name);pool.release(lease,outcome='completed')
    with ThreadPoolExecutor(max_workers=2) as workers:
        a=workers.submit(run,'older')
        until=time.time()+3
        while len(read(tmp_path/'waiting.json',{}))<1 and time.time()<until:time.sleep(.005)
        b=workers.submit(run,'newer');time.sleep(.03);pool.release(first,outcome='completed')
        a.result();b.result()
    assert order==['older','newer'] and read(tmp_path/'waiting.json')=={}


def test_standalone_image_cannot_steal_slots_from_multiview_group(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch);cfg['creator_batch']['image_stage_slots']=1
    class Images:
        api_key='unused'
        def generate(self,**kw):return str(kw['output_path'])
    client=PooledImageClient(Images(),cfg)
    with ThreadPoolExecutor(max_workers=1) as worker:
        with client.generation_group(tmp_path/'views'):
            other=worker.submit(client.generate,prompt='other',output_path=tmp_path/'other.png')
            until=time.time()+3
            while not client.stages.snapshot('image')['waiting'] and time.time()<until:time.sleep(.005)
            assert not other.done()
            assert client.pool.snapshot()['groups'][0]['used']['image']==0
            assert client.generate(prompt='view',output_path=tmp_path/'view.png').endswith('view.png')
        assert other.result(timeout=2).endswith('other.png')


def test_provider_queue_wakes_on_completion_instead_of_sleeping_thirty_seconds(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch);cfg['creator_batch'].update(quota_backoff_seconds=30,quota_backoff_max_seconds=30)
    state=SimpleNamespace(calls=0,rejects=1);p=PooledGenerationProvider(Mesh(tmp_path/'meshes',state),cfg)
    working=p.pool.reserve('mesh','existing',timeout=0)
    with ThreadPoolExecutor(max_workers=1) as worker:
        result=worker.submit(p.generate,SimpleNamespace(asset_id='cart'))
        until=time.time()+3
        while not read(tmp_path/'meshes/cart/quota_recovery.json',{}) and time.time()<until:time.sleep(.005)
        assert state.calls==1 and not result.done()
        p.pool.release(working,outcome='completed')
        assert result.result(timeout=2).glb_path=='offline.glb'
    assert state.calls==2


def test_two_keys_with_shared_cloud_limit_queue_instead_of_abandoning_assets(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch,2);guard=threading.Lock();rejected=threading.Event()
    state=SimpleNamespace(calls=0,active=0,peak=0)
    class SharedCloud(Mesh):
        def generate(self,r):
            with guard:
                state.calls+=1
                if state.active==3:
                    write(self._asset_dir(r.asset_id)/'pending_task.json',{'status':'rejected','error_code':'RequestLimitExceeded.JobNumExceed'})
                    rejected.set();e=RuntimeError('当前已达到3个任务上限');e.quota_exceeded=True;raise e
                state.active+=1;state.peak=max(state.peak,state.active)
            assert rejected.wait(4)
            time.sleep(.04)
            with guard:state.active-=1
            write(self._asset_dir(r.asset_id)/'pending_task.json',{'status':'cloud_completed','task_id':'saved-'+r.asset_id})
            self._native3d_cloud_complete()
            return SimpleNamespace(metadata={},glb_path='offline.glb')
    p=PooledGenerationProvider(SharedCloud(tmp_path/'meshes',state),cfg)
    with ThreadPoolExecutor(max_workers=6) as workers:
        results=list(workers.map(lambda i:p.generate(SimpleNamespace(asset_id=str(i))),range(6)))
    assert len(results)==6 and state.peak==3 and state.calls>6
    assert p.stages.snapshot('mesh')['effective_limit']==6
    assert all(g['used']['mesh']==0 for g in p.pool.snapshot()['groups'])


def test_restart_after_rejection_before_binding_update_can_use_healthy_account(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch,2);state=SimpleNamespace(calls=0,rejects=0)
    p=PooledGenerationProvider(Mesh(tmp_path/'meshes',state),cfg)
    folder=p.base._asset_dir('cart')
    write(folder/'account_binding.json',{'signature':'cart','account_id':'a0','status':'reserved'})
    write(folder/'pending_task.json',{'status':'rejected','error_code':'RequestLimitExceeded.JobNumExceed'})
    reject=p.pool.reserve('mesh','old',preferred_account='a0',timeout=0)
    p.pool.observe_quota(reject,'当前已达到3个任务上限',cooldown_seconds=60);p.pool.release(reject,outcome='rejected')
    assert p.generate(SimpleNamespace(asset_id='cart')).metadata['provider_account_id']=='a1'
