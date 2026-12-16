"""Offline stage scheduling; provider/VLM doubles never call external APIs."""
import copy
import json
import threading
import time
from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from native3d.storage import read, write
from native3d.creator_stage_queues import StageQueues, PROTOCOL
from native3d.creator_provider_pool import PooledGenerationProvider, PooledImageClient


@pytest.fixture
def cfg(tmp_path,monkeypatch):
    monkeypatch.setenv('STAGE_OFFLINE_KEY','offline-only')
    return {'creator_batch':{'scheduling_protocol':PROTOCOL,'max_concurrent_jobs':2,
            'image_stage_slots':2,'mesh_stage_slots':2,'quota_backoff_seconds':.01,'quota_max_retries':6},
            'creator_resources':{'state_root':str(tmp_path/'resources'),'accounts':[
                {'id':'one','key_env':'STAGE_OFFLINE_KEY','mesh_slots':8,'image_slots':8}]}}


class Mesh:
    api_key='offline-only'
    def __init__(self,root,tracker):self.root=root;self.tracker=tracker
    def _asset_dir(self,asset):
        p=self.root/asset;p.mkdir(parents=True,exist_ok=True);return p
    def request_fingerprint(self,r):return r.asset_id
    def _load_pending_task(self,asset):return read(self._asset_dir(asset)/'pending_task.json')
    def load_cached(self,*a,**k):return None
    def _save_success(self,result):pass
    def generate(self,r):
        t=self.tracker;p=self._asset_dir(r.asset_id)/'pending_task.json'
        with t.lock:
            t.calls+=1
            call_index=t.calls
            if t.active>=t.cap:
                if getattr(t,'quota_seen',None):t.quota_seen.set()
                write(p,{'status':'rejected','error_code':'RequestLimitExceeded.JobNumExceed'})
                error=RuntimeError('当前已达到3个任务上限');error.quota_exceeded=True
                raise error
            t.active+=1;t.peak=max(t.peak,t.active)
        write(p,{'status':'submitted','task_id':'offline-'+r.asset_id})
        if getattr(t,'quota_seen',None) and call_index<=t.cap:assert t.quota_seen.wait(6)
        time.sleep(.035)
        with t.lock:t.active-=1
        write(p,{'status':'cloud_completed','task_id':'offline-'+r.asset_id,'cloud_result':{}})
        callback=getattr(self,'_native3d_cloud_complete',None)
        if callback:callback()
        if getattr(t,'download_started',None):
            t.download_started.set();assert t.download_finish.wait(5)
        return SimpleNamespace(metadata={},glb_path='offline.glb')


def tracker(cap=99):return SimpleNamespace(lock=threading.Lock(),calls=0,active=0,peak=0,cap=cap)


def test_independent_fifo_stage_slots_and_unknown_reservations_survive_restart(cfg):
    q=StageQueues(cfg);a=q.reserve('image','a',timeout=0);b=q.reserve('image','b',timeout=0)
    mesh=q.reserve('mesh','m',timeout=0)
    with pytest.raises(TimeoutError):q.reserve('image','c',timeout=0)
    q2=StageQueues(cfg);again=q2.reserve('image','a',timeout=0)
    assert len(q2.snapshot('image')['active'])==2
    assert not q2.snapshot('image')['waiting']
    again.release();b.release();mesh.release()


def test_quota_rejects_requeue_saved_request_and_adapt_only_account_capacity(cfg,tmp_path):
    cfg['creator_batch']['mesh_stage_slots']=6
    t=tracker(3);t.quota_seen=threading.Event();p=PooledGenerationProvider(Mesh(tmp_path/'meshes',t),cfg)
    with ThreadPoolExecutor(max_workers=12) as pool:
        result=list(pool.map(lambda i:p.generate(SimpleNamespace(asset_id='a'+str(i))),range(12)))
    assert len(result)==12 and t.peak<=3 and t.calls>12
    state=p.stages.snapshot('mesh')
    assert state['effective_limit']==6 and not state['active'] and not state['waiting']
    assert p.pool.snapshot()['groups'][0]['admission']['mesh']['effective_limit']==3
    assert len(list((tmp_path/'meshes').glob('*/quota_recovery.json')))>=1


def test_cloud_completion_frees_mesh_slot_before_download(cfg,tmp_path):
    cfg['creator_batch']['mesh_stage_slots']=1
    t=tracker();t.download_started=threading.Event();t.download_finish=threading.Event()
    p=PooledGenerationProvider(Mesh(tmp_path/'meshes',t),cfg)
    with ThreadPoolExecutor(max_workers=2) as workers:
        a=workers.submit(p.generate,SimpleNamespace(asset_id='first'))
        assert t.download_started.wait(4)
        b=workers.submit(p.generate,SimpleNamespace(asset_id='second'))
        until=time.monotonic()+4
        while t.calls<2 and time.monotonic()<until:time.sleep(.01)
        assert t.calls==2 and not a.done()
        t.download_finish.set();a.result();b.result()


def test_enabled_local_fallback_does_not_bypass_cloud_quota_queue(cfg,tmp_path):
    from native3d.creator_mesh_fallback import MeshFallbackProvider
    cfg['creator_batch']['mesh_stage_slots']=6
    cfg['generation']={'mesh_fallback':{'enabled':True}}
    t=tracker(3);t.quota_seen=threading.Event()
    primary=PooledGenerationProvider(Mesh(tmp_path/'meshes',t),cfg)
    local=Mock()
    route=MeshFallbackProvider(primary,local,tmp_path/'fallback')
    with ThreadPoolExecutor(max_workers=14) as workers:
        results=list(workers.map(lambda i:route.generate(SimpleNamespace(asset_id='a'+str(i))),range(14)))
    assert len(results)==14 and t.calls>14 and t.peak==3
    local.generate.assert_not_called()
    assert primary.stages.snapshot('mesh')['effective_limit']==6
    assert not primary.stages.snapshot('mesh')['active']


def test_six_slots_refill_before_slowest_first_wave_finishes(cfg,tmp_path):
    cfg['creator_batch']['mesh_stage_slots']=6
    cfg['creator_resources']['accounts'][0]['mesh_slots']=6
    initial=threading.Barrier(6,timeout=6);refilled=threading.Event();lock=threading.Lock()
    t=tracker()
    class RollingMesh(Mesh):
        def generate(self,r):
            with lock:
                t.calls+=1;t.active+=1;t.peak=max(t.peak,t.active)
                index=t.calls
            if index<=6:initial.wait()
            if r.asset_id=='a0':assert refilled.wait(6),'Batch barrier prevented continuous refill'
            elif index>6:refilled.set()
            time.sleep(.02)
            with lock:t.active-=1
            return SimpleNamespace(metadata={},glb_path='offline')
    provider=PooledGenerationProvider(RollingMesh(tmp_path/'meshes',t),cfg)
    with ThreadPoolExecutor(max_workers=14) as workers:
        jobs=[workers.submit(provider.generate,SimpleNamespace(asset_id='a'+str(i))) for i in range(14)]
        results=[f.result(timeout=10) for f in jobs]
    assert len(results)==14 and t.peak==6 and t.calls==14 and refilled.is_set()
    assert not provider.stages.snapshot('mesh')['active']


def test_unknown_mesh_outcome_never_retries_or_releases_cloud_reservation(cfg,tmp_path):
    class Unknown(Mesh):
        def generate(self,r):
            self.tracker.calls+=1
            write(self._asset_dir(r.asset_id)/'pending_task.json',{'status':'unknown'})
            raise TimeoutError('Remote outcome unknown')
    t=tracker();p=PooledGenerationProvider(Unknown(tmp_path/'meshes',t),cfg)
    with pytest.raises(TimeoutError):p.generate(SimpleNamespace(asset_id='one'))
    assert t.calls==1 and len(p.stages.snapshot('mesh')['active'])==1
    assert p.pool.snapshot()['groups'][0]['used']['mesh']==1


def test_multiview_fanout_counts_one_asset_stage(cfg,tmp_path):
    cfg['creator_batch']['image_stage_slots']=1
    barrier=threading.Barrier(2)
    class Images:
        api_key='offline-only'
        def generate(self,**kwargs):
            barrier.wait(4)
            assert len(client.stages.snapshot('image')['active'])==1
            return str(kwargs['output_path'])
    client=PooledImageClient(Images(),cfg)
    with client.generation_group(tmp_path/'views'):
        with ThreadPoolExecutor(max_workers=2) as workers:
            futures=[workers.submit(copy_context().run,client.generate,prompt='same asset',output_path=tmp_path/f'{i}.png') for i in range(2)]
            for f in futures:f.result()
    assert not client.stages.snapshot('image')['active']


def test_actual_dispatcher_admits_next_images_while_all_reviews_overlap(cfg,tmp_path,monkeypatch):
    from native3d.specialists import Specialists
    cfg['creator_batch']['run_max_jobs']=8
    specialist=Specialists(cfg);q=StageQueues(cfg)
    jobs=[SimpleNamespace(job_id=str(i),status='QUEUED',priority=0,created_at=i) for i in range(8)]
    service=SimpleNamespace(scheduler=SimpleNamespace(config=SimpleNamespace(run_max_jobs=8),reset_worker_resources=Mock()),
        recover_interrupted_jobs=Mock(),store=SimpleNamespace(list_jobs=lambda:jobs))
    monkeypatch.setattr(specialist,'creator',lambda *a,**k:service)
    review_barrier=threading.Barrier(8);done=threading.Event();completed=[]
    def process(paths,svc,engine,jid,slot):
        job=jobs[int(jid)];job.status='RUNNING'
        lease=q.reserve('image',jid);time.sleep(.01);lease.release()
        lease=q.reserve('mesh',jid);time.sleep(.01);lease.release()
        # Old whole-job concurrency2 could never reach this8-review barrier.
        review_barrier.wait(6);job.status='REVIEW_READY';completed.append(jid)
        if len(completed)==8:done.set()
    monkeypatch.setattr(specialist,'_process_creator_job',process)
    paths=SimpleNamespace(root=tmp_path/'run')
    specialist._pump(paths,service)
    try:assert done.wait(8)
    finally:
        specialist._stop_workers=True
        for thread in specialist._workers.values():thread.join(8)
    assert len(completed)==8 and not q.snapshot('mesh')['active']


def test_unbounded_vlm_client_has_private_requests_and_no_three_lane_gate(tmp_path,monkeypatch):
    from native3d.inference import complete
    barrier=threading.Barrier(8)
    def create(**kw):barrier.wait(5);return SimpleNamespace(model='offline',usage=None)
    client=SimpleNamespace(base_url='http://127.0.0.1:8791/v1',_native3d_gateway_slots=None,
        _native3d_inference_unbounded=True,_native3d_gateway_state=str(tmp_path),
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with ThreadPoolExecutor(max_workers=8) as workers:
        assert len(list(workers.map(lambda i:complete(client,{'model':'offline','messages':[]}),range(8))))==8
    assert len(list((tmp_path/'requests').glob('*/inference.lock')))==8
    assert not list(tmp_path.rglob('pending.json'))


def test_batch_finalizer_waits_all_reviews_and_publishes_without_await(tmp_path,monkeypatch):
    from native3d.creator_batch_publication import request
    from native3d import asset_package
    rows=[{'asset_id':'a','job_id':'a','status':'REVIEW_READY','candidate_revision':1,'delivery_policy':'binary_v1','delivery_decision':'keep'},
          {'asset_id':'b','job_id':'b','status':'RUNNING','candidate_revision':1,'delivery_policy':'binary_v1','delivery_decision':'keep'}]
    record={'batch_id':'B'+'1'*24,'scheduling_protocol':PROTOCOL,'submission_complete':True,
            'items':[{'job_id':'a'},{'job_id':'b'}],'specs':[{},{}]}
    write(tmp_path/'batch.json',record);calls=[]
    def manage(paths,action,jid,engine,**kw):
        calls.append(jid);row=rows[0 if jid=='a' else 1];row.update(status='PUBLISHED',published={'version_id':1});return {'ok':True}
    service=SimpleNamespace(paths=lambda rid:SimpleNamespace(root=tmp_path),engine=None,specialists=SimpleNamespace(manage=manage))
    batches=SimpleNamespace(service=service,folder=lambda *a:tmp_path,
        _item=lambda paths,item:copy.deepcopy(rows[0 if item['job_id']=='a' else 1]),
        get=lambda *a,**k:{'manifest_path':str(tmp_path/'result.json')})
    monkeypatch.setattr(asset_package,'deliver_batch',lambda *a:{'asset_package':{'ready_count':2,'blocked_count':0}})
    request(batches,'run',record,rows);time.sleep(.05);assert not calls
    rows[1]['status']='REVIEW_READY'
    request(batches,'run',record,rows)
    until=time.monotonic()+5
    while read(tmp_path/'batch_publication.json',{}).get('status')!='completed' and time.monotonic()<until:time.sleep(.02)
    assert read(tmp_path/'batch_publication.json')['status']=='completed' and calls==['a','b']
    request(batches,'run',record,rows);time.sleep(.05);assert calls==['a','b']


def test_real_mesh_download_resume_does_not_repost_or_hold_generation_slots(cfg,tmp_path,monkeypatch):
    from test_creator_provider_pool import request as generation_request
    from providers.hunyuan3d import Hunyuan3DGenerationProvider
    calls={'submit':0,'poll':0,'download':0}
    class Client:
        def submit_image(self,*a,**k):calls['submit']+=1;return 'original-task'
        def poll(self,*a,**k):calls['poll']+=1;return {'status':'completed','id':'original-task'}
        def download_outputs(self,data,folder):
            calls['download']+=1
            if calls['download']==1:raise OSError('Local download interrupted')
            p=Path(folder)/'result.glb';p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'valid mock glb'+b'x'*80)
            return {'result.glb':str(p)}
    monkeypatch.setattr(Hunyuan3DGenerationProvider,'_client',lambda self:Client())
    base=Hunyuan3DGenerationProvider(api_key='unused',output_dir=tmp_path/'meshes')
    p=PooledGenerationProvider(base,cfg);r=generation_request(tmp_path)
    with pytest.raises(OSError):p.generate(r)
    assert p._load_pending_task(r.asset_id)['status']=='cloud_completed'
    assert not p.stages.snapshot('mesh')['active']
    assert p.pool.snapshot()['groups'][0]['used']['mesh']==0
    assert Path(p.generate(r).glb_path).is_file()
    assert calls=={'submit':1,'poll':1,'download':2}


@pytest.mark.parametrize('clean_gate', [False, True])
def test_saved_candidate_wiring_removes_whole_job_and_vlm_caps_without_network(tmp_path,monkeypatch,clean_gate):
    from native3d.specialists import Specialists
    from native3d.storage import RunPaths
    import requests
    root=Path(__file__).resolve().parents[1]
    config=json.loads((root/'configs/deployed_codex_compact.json').read_text(encoding='utf-8'))
    assert config['clean_view_gate']['enabled'] is False
    assert config['asset_subagent']['joint_quality_front'] is True
    config['clean_view_gate']['enabled']=clean_gate
    monkeypatch.setattr('native3d.deployment.check_creator_endpoint',lambda *a:None)
    monkeypatch.setattr(requests.sessions.Session,'request',Mock(side_effect=AssertionError('No external requests')))
    monkeypatch.setenv('NATIVE3D_API_KEY','offline-model-key');monkeypatch.setenv('NATIVE3D_MODEL','gpt-6.1-sol')
    monkeypatch.setattr('native3d.azure_api.credential',lambda *_:'offline-model-key')
    for i,a in enumerate(config['creator_resources']['accounts']):
        monkeypatch.setenv(a['key_env'],'offline-key-'+str(i))
    config['creator_resources'].update(state_root=str(tmp_path/'resources'),local_state_root=str(tmp_path/'local'))
    paths=RunPaths(tmp_path/'run');paths.ensure()
    def initialize(source,target):target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b'offline')
    svc=Specialists(config).creator(paths,SimpleNamespace(executable='not-executed',initialize=initialize))
    sub=svc.worker.llm_runner.__self__
    assert svc.scheduler.config.max_concurrent_jobs==svc.scheduler.config.run_max_jobs
    assert sub.verifier.backend.client._native3d_gateway_slots is None
    assert sub.verifier.backend.client._native3d_inference_unbounded
    if clean_gate:
        assert sub.clean_view_verifier.backend.client._native3d_gateway_slots is None
        assert sub.clean_view_verifier.backend.client._native3d_inference_unbounded
    else:
        assert sub.clean_view_verifier is None
    assert sub.image_gen_client.stages.limits=={'image':6,'mesh':6}
    assert not (tmp_path/'resources').exists()


def test_real_batch_refresh_finalizes_before_first_await_and_pickup_never_publishes(tmp_path,monkeypatch):
    from native3d.asset_batches import AssetBatches
    from native3d.creator_batch_publication import attach_package
    from native3d import asset_package
    bid='B'+'2'*24;folder=tmp_path/'assets/batches'/bid
    paths=SimpleNamespace(root=tmp_path,state=tmp_path/'state/run.json')
    write(paths.state,{'manifest':{},'version':0})
    record={'batch_id':bid,'scheduling_protocol':PROTOCOL,'submission_complete':True,
            'items':[{'job_id':'a'}],'specs':[{'asset_id':'a'}], 'deadline_epoch':time.time()+600,
            'based_on_scene_version':0,'graph_version':0,'created_at':time.time(),'contact_sheet_paths':[]}
    write(folder/'batch.json',record)
    row={'asset_id':'a','job_id':'a','status':'REVIEW_READY','generation_status':'review_ready',
         'candidate_revision':1,'delivery_policy':'binary_v1','delivery_decision':'keep','visual_verdict':'pass'}
    calls=[]
    def manage(*a,**k):
        calls.append('publish');row.update(status='PUBLISHED',published={'version_id':1});return {'ok':True}
    service=SimpleNamespace(paths=lambda rid:paths,engine=None,
        specialists=SimpleNamespace(config={'creator_batch':{'scheduling_protocol':PROTOCOL}},creator=lambda *a:None,_pump=lambda *a:None,manage=manage))
    batches=AssetBatches(service)
    monkeypatch.setattr(batches,'_item',lambda *a:copy.deepcopy(row))
    monkeypatch.setattr(asset_package,'deliver_batch',lambda *a:{'asset_package':{'ready_count':1,'blocked_count':0,'index_path':'offline-index'}})
    batches.refresh('run')  # Real completion event path, no await call yet.
    until=time.monotonic()+5
    while read(folder/'batch_publication.json',{}).get('status')!='completed' and time.monotonic()<until:time.sleep(.01)
    assert read(folder/'batch_publication.json')['status']=='completed' and calls==['publish']
    result=batches.await_result('run',bid,0,False)
    assert result['generation_status']=='completed'
    assert attach_package(folder,result)['asset_package']['ready_count']==1
    assert calls==['publish']


def test_new_profile_does_not_resume_or_rewrite_old_scheduler_run(tmp_path):
    from test_service import Engine,Verifier
    from native3d.service import SceneService
    from native3d.storage import digest
    old=Verifier();old.config={'harness_protocol':'native_assisted_build_v1'}
    s=SceneService(tmp_path,Engine(),old);s.initialize('old')
    before=digest(s.paths('old').state)
    old.config['creator_batch']={'scheduling_protocol':PROTOCOL,'image_stage_slots':6,'mesh_stage_slots':6}
    with pytest.raises(ValueError,match='SCHEDULER_MISMATCH'):s.initialize('old')
    assert digest(s.paths('old').state)==before


def test_exhausted_image_quota_remains_typed_technical_block(cfg,tmp_path):
    cfg['creator_batch']['quota_retry_policy']='attempts'
    cfg['creator_batch']['quota_max_retries']=0
    class Images:
        api_key='offline-only'
        def generate(self,**kw):
            p=Path(kw['output_path']);write(p.with_suffix(p.suffix+'.metadata.json'),{'status':'rejected','http_status':429})
            raise RuntimeError('Provider quota')
    client=PooledImageClient(Images(),cfg)
    with pytest.raises(RuntimeError) as error:client.generate(prompt='original',output_path=tmp_path/'one.png')
    assert error.value.native3d_error_code=='E_PROVIDER_QUOTA'
    assert not client.stages.snapshot('image')['active']


def test_unknown_multiview_child_retains_parent_stage_reservation(cfg,tmp_path):
    class Images:
        api_key='offline-only'
        def generate(self,**kw):
            p=Path(kw['output_path']);write(p.with_suffix(p.suffix+'.metadata.json'),{'status':'unknown'})
            raise RuntimeError('Image outcome unknown')
    client=PooledImageClient(Images(),cfg)
    with pytest.raises(RuntimeError):
        with client.generation_group(tmp_path/'group'):client.generate(prompt='original',output_path=tmp_path/'view.png')
    assert len(client.stages.snapshot('image')['active'])==1
    assert client.pool.snapshot()['groups'][0]['used']['image']==1
