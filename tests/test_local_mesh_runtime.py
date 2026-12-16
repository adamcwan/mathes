"""Real OS pipes/processes/locks, synthetic mesh worker; no APIs or agents."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from native3d.local_mesh_runtime import LocalGPUQueue, MeshDeadline, LocalMeshFailure, LOCAL_MESH_ERRORS
from native3d.creator_mesh_fallback import MeshFallbackProvider
from native3d.execution_limits import local_deadline
from native3d.storage import read, locked
from native3d.waiting import cancel_event
from native3d.specialists import legacy_imports

legacy_imports()
from providers.local_image_mesh import LocalImageMeshProvider
from providers.contracts import GenerationRequest
from agents.asset_subagent import AssetSubagent, AssetSubagentConfig, _LoopState
from assets.contracts import AssetJob
from state.tool_result import ToolError, ToolResult, ToolFailure


WORKER = '''import argparse,json,time,os,sys,subprocess
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('--request');a=ap.parse_args()
r=json.loads(Path(a.request).read_text());cfg=r['settings'];p=Path(r['output']);entry=time.time()
(p.parent/'entered.json').write_text(json.dumps({'pid':os.getpid(),'epoch':entry}))
if cfg.get('spawn_child'):
 child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],stdin=subprocess.DEVNULL)
 (p.parent/'descendant.json').write_text(json.dumps({'pid':child.pid}))
if cfg.get('partial'):
 p.write_bytes(b'partial');(p.parent/'result.json').write_text('{}')
time.sleep(cfg.get('fake_delay',.05))
if cfg.get('fail'):sys.exit(3)
p.write_bytes(b'offline process fixture')
(p.parent/'result.json').write_text(json.dumps({'worker_started_epoch':entry,'worker_total_seconds':time.time()-entry}))
'''


class ScriptProvider(LocalImageMeshProvider):
    def capabilities(self):
        return [SimpleNamespace(available=True)]

    def _worker_command(self, spec):
        return [self.python, str(self.config['test_worker']), '--request', str(spec)]


def provider(tmp_path, **settings):
    worker=tmp_path/'worker.py';worker.parent.mkdir(parents=True,exist_ok=True);worker.write_text(WORKER)
    return ScriptProvider('trellis',tmp_path/'meshes',{
        'python':sys.executable,'test_worker':str(worker),
        'gpu_lock_path':str(tmp_path/'gpu.lock'),'timeout_seconds':5,**settings})


def request(tmp_path, name='a'):
    image=tmp_path/'image.png';image.write_bytes(b'offline image fixture')
    return GenerationRequest(asset_id=name,display_name=name,reference_type='image',reference_image_uri=str(image))


def route(tmp_path, local):
    primary=Mock();primary.request_fingerprint.return_value='retained-image-v1';primary.load_cached.return_value=None
    primary._load_pending_task.return_value={'status':'failed','task_id':'confirmed-failed-cloud-id'}
    exc=RuntimeError('FailedOperation.InnerError');exc.response_status='failed'
    primary.generate.side_effect=exc
    return MeshFallbackProvider(primary,local,tmp_path/'fallback'),primary


def until(predicate, seconds=5):
    end=time.monotonic()+seconds
    while not predicate():
        assert time.monotonic()<end, 'Bounded test condition timed out'
        time.sleep(.01)


def test_eleven_concurrent_fallbacks_are_fifo_and_only_one_gpu_worker(tmp_path):
    local=provider(tmp_path,fake_delay=.12);fallback,primary=route(tmp_path,local)
    queue=LocalGPUQueue(tmp_path/'gpu.lock');order=[]
    with ThreadPoolExecutor(max_workers=11) as pool:
        with queue.slot(MeshDeadline(5),'hold'):
            jobs=[]
            for i in range(11):
                jobs.append(pool.submit(fallback.generate,request(tmp_path,str(i))))
                until(lambda:len(read(queue.path)['waiting'])==i+1)
        results=[f.result(timeout=15) for f in jobs]
    for g in results:
        folder=Path(g.glb_path).parent
        started=read(folder/'entered.json')['epoch'];ended=read(folder/'host_runtime.json')['host_total_seconds']
        assert g.provider=='trellis' and g.metadata['host_status']=='completed'
        order.append((started,g.asset_id))
    assert [x[1] for x in sorted(order)]==[str(i) for i in range(11)]
    for a,b in zip(results,results[1:]):
        fa,fb=Path(a.glb_path).parent,Path(b.glb_path).parent
        # Last result write precedes the next child's entry: no GPU overlap.
        assert (fa/'result.json').stat().st_mtime<=read(fb/'entered.json')['epoch']
    assert primary.generate.call_count==11
    assert read(queue.path)['active'] is None and read(queue.path)['waiting']==[]


def test_fifo_is_shared_between_processes(tmp_path):
    queue=LocalGPUQueue(tmp_path/'gpu.lock');children=[];files=[]
    code='''import sys,json,time
from pathlib import Path
from native3d.local_mesh_runtime import LocalGPUQueue,MeshDeadline
with LocalGPUQueue(sys.argv[1]).slot(MeshDeadline(8),sys.argv[2]):
 Path(sys.argv[3]).write_text(json.dumps({'entered':time.time()}));time.sleep(.08)
'''
    with queue.slot(MeshDeadline(10),'hold'):
        for i in range(3):
            output=tmp_path/f'process{i}.json';files.append(output)
            children.append(subprocess.Popen([sys.executable,'-c',code,str(queue.lock_path),str(i),str(output)],
                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE))
            until(lambda:len(read(queue.path)['waiting'])==i+1)
    try:
        for child in children:
            _,err=child.communicate(timeout=10);assert child.returncode==0,err
        assert [read(f)['entered'] for f in files]==sorted(read(f)['entered'] for f in files)
        assert read(queue.path)['active'] is None
    finally:
        for child in children:
            if child.poll() is None:child.kill();child.wait()


def test_queue_timeout_is_local_and_resume_never_resubmits_cloud(tmp_path):
    local=provider(tmp_path,timeout_seconds=.2);fallback,primary=route(tmp_path,local);r=request(tmp_path)
    with locked(tmp_path/'gpu.lock'):
        with pytest.raises(LocalMeshFailure) as e:fallback.generate(r)
    assert e.value.native3d_error_code=='E_LOCAL_MESH_QUEUE_TIMEOUT'
    folder=local._folder('a',local.request_fingerprint(r))
    assert not (folder/'stdout.log').exists()
    assert read(next((tmp_path/'fallback').rglob('fallback.json')))['fallback_error_code']=='E_LOCAL_MESH_QUEUE_TIMEOUT'
    local.config['timeout_seconds']=3
    assert fallback.generate(r).metadata['host_status']=='completed'
    primary.generate.assert_called_once()
    assert read(tmp_path/'gpu.lock.queue.json')['waiting']==[]


def test_queue_and_execution_share_one_deadline_and_kill_tree(tmp_path):
    local=provider(tmp_path,timeout_seconds=.8,fake_delay=30,spawn_child=True)
    r=request(tmp_path);queue=LocalGPUQueue(tmp_path/'gpu.lock')
    with ThreadPoolExecutor(max_workers=1) as pool:
        with queue.slot(MeshDeadline(3),'hold'):
            start=time.monotonic();future=pool.submit(local.generate,r)
            until(lambda:len(read(queue.path)['waiting'])==1);time.sleep(.3)
        with pytest.raises(LocalMeshFailure) as e:future.result(timeout=4)
    assert e.value.native3d_error_code=='E_LOCAL_MESH_TIMEOUT'
    assert .75 <= e.value.elapsed_at_failure < 1.0  # Queue + execution share .8s.
    assert time.monotonic()-start<3  # Windows tree teardown is outside inference budget.
    folder=local._folder('a',local.request_fingerprint(r))
    from native3d.creator_local import process_identity
    assert process_identity(read(folder/'descendant.json')['pid']) is False
    assert read(queue.path)['active'] is None
    local.config.update(fake_delay=.02,spawn_child=False,timeout_seconds=3)
    assert local.generate(r).metadata['host_status']=='completed'


def test_outer_deadline_shortens_queue_budget(tmp_path):
    local=provider(tmp_path,timeout_seconds=10);r=request(tmp_path)
    token=local_deadline.set(time.time()+.15)
    try:
        start=time.monotonic()
        with locked(tmp_path/'gpu.lock'):
            with pytest.raises(LocalMeshFailure,match='E_LOCAL_MESH_QUEUE_TIMEOUT'):local.generate(r)
        assert time.monotonic()-start<.6
    finally:local_deadline.reset(token)


def test_already_expired_deadline_is_still_a_typed_local_failure():
    token=local_deadline.set(time.time()-1)
    try:
        with pytest.raises(LocalMeshFailure,match='E_LOCAL_MESH_QUEUE_TIMEOUT'):MeshDeadline(900)
    finally:local_deadline.reset(token)


def test_cancelled_waiter_removed_without_affecting_following_job(tmp_path):
    q=LocalGPUQueue(tmp_path/'gpu.lock');event=threading.Event()
    def work():
        token=cancel_event.set(event)
        try:
            with q.slot(MeshDeadline(5),'cancelled'):raise AssertionError('Must not enter')
        finally:cancel_event.reset(token)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with q.slot(MeshDeadline(5),'hold'):
            future=pool.submit(work);until(lambda:len(read(q.path)['waiting'])==1);event.set()
            with pytest.raises(LocalMeshFailure,match='E_LOCAL_MESH_CANCELLED'):future.result(timeout=2)
        with q.slot(MeshDeadline(1),'next'):pass
    assert read(q.path)['waiting']==[] and read(q.path)['active'] is None


def test_failed_process_and_partial_results_cannot_poison_cache(tmp_path):
    local=provider(tmp_path,fail=True,partial=True);r=request(tmp_path)
    with pytest.raises(LocalMeshFailure,match='E_LOCAL_MESH_FAILED'):local.generate(r)
    assert local.load_cached('a',local.request_fingerprint(r)) is None
    assert read(tmp_path/'gpu.lock.queue.json')['active'] is None


def test_pending_parent_stdin_does_not_block_actual_provider_child(tmp_path):
    local=provider(tmp_path);request(tmp_path)
    # An actual pending read on the parent's stdin recreates the MCP condition.
    helper=tmp_path/'parent.py'
    helper.write_text('''import sys,os,time,threading,json
from pathlib import Path
sys.path.insert(0,sys.argv[1]);sys.path.insert(0,sys.argv[2])
from test_local_mesh_runtime import ScriptProvider
from providers.contracts import GenerationRequest
threading.Thread(target=lambda:os.read(0,1),daemon=True).start();time.sleep(.1)
p=ScriptProvider('trellis',Path(sys.argv[3])/'meshes',json.loads(sys.argv[4]))
t=time.monotonic();p.generate(GenerationRequest(asset_id='stdin',display_name='stdin',reference_type='image',reference_image_uri=sys.argv[5]))
print(json.dumps({'seconds':time.monotonic()-t}),flush=True)
''')
    root=Path(__file__).resolve().parents[1]
    child=subprocess.Popen([sys.executable,str(helper),str(root),str(root/'tests'),str(tmp_path),
        json.dumps(local.config),str(tmp_path/'image.png')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        # Do not communicate(), which would close stdin and hide the original bug.
        child.wait(timeout=5)
        assert child.returncode==0,child.stderr.read().decode()
        assert json.loads(child.stdout.read())['seconds']<2
    finally:
        if child.poll() is None:child.kill();child.wait()
        child.stdin.close();child.stdout.close();child.stderr.close()


@pytest.mark.parametrize('code',sorted(LOCAL_MESH_ERRORS))
def test_local_failures_survive_real_generation_and_fast_recovery(tmp_path,code):
    sub=object.__new__(AssetSubagent);sub.config=AssetSubagentConfig(sub_creator_fast=True)
    sub.replay_glb_path=None;sub._fixture_forbidden_for_3d_gen=lambda *a:False
    sub._candidates_root=lambda _:tmp_path;sub._load_provider_cache=lambda *a:None
    sub.scheduler=SimpleNamespace(acquire_provider=Mock(),release_provider=Mock(),record_usage=Mock())
    sub.store=SimpleNamespace(append_event=Mock(),save=Mock(),job_dir=lambda *_:tmp_path)
    remote=Mock();remote.capabilities.return_value=[SimpleNamespace(name='image_to_3d',available=True)]
    remote.generate_with_budget.side_effect=LocalMeshFailure(code,'known local failure','execution')
    remote._load_pending_task.return_value={'status':'rejected','task_id':None}
    sub._resolve_generation_provider=lambda _:remote
    j=AssetJob(job_id='job_a',request_id='r',idempotency_key='i',parent_run_id='run',asset_id='a',display_name='a')
    loop=_LoopState(workspace=SimpleNamespace())
    with pytest.raises(ToolFailure) as exc:
        sub._run_mesh_generation(j,loop,{'mode':'image_to_3d','provider':'hunyuan3d','reference_image_uri':'retained.png'},
                                 tool_name='reference_to_mesh',round_idx=0,require_plan=False)
    assert exc.value.error.code==code and exc.value.error.retryable
    result=sub._fast_after_generation(j,loop,ToolResult(ok=False,tool='reference_to_mesh',
        summary=str(exc.value),error=exc.value.error),round_idx=0)
    assert j.status=='FAILED_RETRYABLE' and j.error_code==code
    assert j.next_allowed_actions()==['status','resume','cancel']
    assert result.data['fast_do_not_count'] and not result.data['fast_fallback_allowed']
    assert loop.finished and loop.fast_gen.image_failures==0
    remote._load_pending_task.assert_not_called()  # No misleading cloud-state lookup.


def test_explicit_rejection_with_no_task_is_never_unknown():
    sub=object.__new__(AssetSubagent);sub.config=AssetSubagentConfig(sub_creator_fast=True)
    sub.native_text_fallback=False;sub._mark_fast_failed=Mock()
    sub._resolve_generation_provider=lambda _:SimpleNamespace(_load_pending_task=lambda _: {'status':'rejected','task_id':None})
    j=SimpleNamespace(asset_id='a');loop=SimpleNamespace()
    result=sub._fast_after_generation(j,loop,ToolResult(ok=False,tool='reference_to_mesh',summary='known failure',
        error=ToolError.of('E_PROVIDER_FAILED','known failure')),round_idx=0)
    assert result.error.code!='E_PROVIDER_PENDING'


def test_local_resume_preserves_description_budget_and_never_calls_agent(tmp_path,monkeypatch):
    from native3d.specialists import Specialists
    from native3d.storage import RunPaths
    from assets.task_store import AssetTaskStore
    paths=RunPaths(tmp_path);paths.ensure();store=AssetTaskStore(paths.root/'asset_jobs')
    j=AssetJob(job_id='job_a',request_id='r',idempotency_key='i',parent_run_id='run',asset_id='a',
               display_name='a',description='original frozen specification',status='FAILED_RETRYABLE',
               error_code='E_LOCAL_MESH_QUEUE_TIMEOUT')
    store.save(j);before=j.model_dump()
    service=SimpleNamespace(store=store,_result_from_job=lambda **kw:ToolResult(ok=True,tool='manage_asset',summary='queued',data=kw['job'].compact_summary()))
    specialists=Specialists();monkeypatch.setattr(specialists,'creator',lambda *a:service)
    monkeypatch.setattr(specialists,'_creator_batch_owner',lambda *a:None)
    monkeypatch.setattr(specialists,'_pump',Mock())
    result=specialists.manage(paths,'resume','job_a',None)
    after=store.load('job_a')
    assert after.status=='QUEUED' and after.error_code is None
    assert after.description==before['description'] and after.budget.model_dump()==before['budget']
    assert after.usage.model_dump()==before['usage']
    assert result['data']['status']=='QUEUED'


def test_dead_waiter_reclaimed_but_live_orphan_worker_not_admitted_over(tmp_path):
    from native3d.creator_local import process_identity
    from native3d.storage import write
    q=LocalGPUQueue(tmp_path/'gpu.lock')
    dead={'pid':999999999,'birth':'unknown'}
    write(q.path,{'sequence':1,'waiting':[{'id':'dead','sequence':1,'owner':dead}], 'active':None})
    with q.slot(MeshDeadline(1),'next'):pass
    assert read(q.path)['waiting']==[]
    write(q.path,{'sequence':1,'waiting':[], 'active':{'id':'orphan','owner':dead,'spawn_pending':False,
          'child':{'pid':os.getpid(),'birth':process_identity(os.getpid())}}})
    with pytest.raises(LocalMeshFailure,match='E_LOCAL_MESH_QUEUE_TIMEOUT'):
        with q.slot(MeshDeadline(.15),'blocked'):raise AssertionError('Live child still owns compute')
    assert read(q.path)['active']['id']=='orphan'
