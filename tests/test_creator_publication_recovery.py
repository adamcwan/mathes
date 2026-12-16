"""Retained/mock revisions and real local processes; no paid/API requests."""
import os
import re
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from native3d.creator_local import LocalComputePool, managed_run, process_identity
from native3d.creator_publication import PublicationOperation, PublicationBlocked, publication_state
from native3d.creator_finish_cache import write_canonical_receipt
from native3d.storage import read, write, digest
from test_creator_publication_cache import fixture
from test_creator_efficiency import batch_service
from test_planned_handoff import AssemblyEngine, graph, plan
from assets.contracts import AssetRevision, ValidationReport, VisualVerificationReport
from assets import canonicalize
from state.tool_result import ToolFailure

# Windows venv launchers have a different PID from their actual interpreter.
# Kill/observe the real owner, not a launcher that can leave it running.
REAL_PYTHON=getattr(sys,'_base_executable',sys.executable)


def test_live_os_lock_not_an_old_state_file_proves_publication_running(tmp_path):
    started=threading.Event();release=threading.Event()
    def work():
        with PublicationOperation(tmp_path,1).hold():
            started.set();assert release.wait(5)
    thread=threading.Thread(target=work);thread.start()
    try:
        assert started.wait(3)
        assert publication_state(tmp_path,1)['state']=='running'
    finally:
        release.set();thread.join(5)
    assert publication_state(tmp_path,1)['state']=='recoverable'


def test_stopped_publication_recovers_once_then_returns_explicit_block(tmp_path,monkeypatch):
    service,job,candidate,validation=fixture(tmp_path)
    write_canonical_receipt(candidate,job,validation);before=digest(candidate);calls=[]
    def fail(**kwargs):
        calls.append(kwargs['candidate_blend']);raise OSError('Controlled local disk failure')
    monkeypatch.setattr(service.library,'publish',fail)
    for attempt in (1,2):
        with pytest.raises(OSError):service.manage(action='accept',job_id=job.job_id)
        row=read(service.store.job_dir(job.job_id)/'publication.json')
        assert row['attempts']==attempt and row['status']=='failed'
        assert digest(candidate)==before and service.store.load(job.job_id).status=='PUBLISHING'
    with pytest.raises(ToolFailure) as error:service.manage(action='accept',job_id=job.job_id)
    assert error.value.error.code=='E_PUBLICATION_RETRY_EXHAUSTED' and len(calls)==2


def test_second_attempt_success_has_unlimited_read_only_idempotent_pickup(tmp_path,monkeypatch):
    service,job,candidate,validation=fixture(tmp_path)
    write_canonical_receipt(candidate,job,validation);original=service.library.publish;calls=[]
    def publish(**kwargs):
        calls.append(1)
        if len(calls)==1:raise OSError('Controlled interruption')
        return original(**kwargs)
    monkeypatch.setattr(service.library,'publish',publish)
    with pytest.raises(OSError):service.manage(action='accept',job_id=job.job_id)
    assert service.manage(action='accept',job_id=job.job_id).ok
    for _ in range(3):assert service.manage(action='accept',job_id=job.job_id).ok
    assert len(calls)==2 and len(service.library.compact_index())==1
    row=read(service.store.job_dir(job.job_id)/'publication.json')
    assert row['attempts']==2 and row['history'][0]['status']=='failed'


def test_concurrent_accept_cannot_publish_or_transform_the_same_revision_twice(tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    service,job,candidate,validation=fixture(tmp_path)
    write_canonical_receipt(candidate,job,validation)
    started=threading.Event();release=threading.Event();calls=[];original=service.library.publish
    def publish(**kwargs):
        calls.append(1);started.set();assert release.wait(5)
        return original(**kwargs)
    monkeypatch.setattr(service.library,'publish',publish)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first=pool.submit(service.manage,action='accept',job_id=job.job_id)
        try:
            assert started.wait(3)
            with pytest.raises(ToolFailure) as error:service.manage(action='accept',job_id=job.job_id)
            assert error.value.error.code=='E_PUBLICATION_RUNNING'
        finally:release.set()
        assert first.result(timeout=5).ok
    assert len(calls)==1 and len(service.library.compact_index())==1


@pytest.mark.parametrize('problem',['legacy','spawn','unknown-child','revision','corrupt-child','corrupt-spawn'])
def test_uncertain_publication_never_expires_into_recovery(tmp_path,problem):
    if problem!='legacy':
        row={'schema_version':1,'attempts':1,'revision':1,'children':[],
             'spawn_pending':False,'status':'processing','updated_at':0}
        if problem=='spawn':row['spawn_pending']=True
        elif problem=='unknown-child':row['children']=[{'pid':os.getpid(),'birth':None,'completed':False}]
        elif problem=='revision':row['revision']=2
        elif problem=='corrupt-child':row['children']=[{'pid':os.getpid(),'birth':None,'completed':'false'}]
        elif problem=='corrupt-spawn':row['spawn_pending']='false'
        write(tmp_path/'publication.json',row)
    assert publication_state(tmp_path,1)['state']=='blocked'
    with pytest.raises(PublicationBlocked):
        with PublicationOperation(tmp_path,1).hold(publishing=True):
            pytest.fail('Ambiguity is not permission to reprocess a candidate')


def test_failed_validation_does_not_spend_processing_retries(tmp_path):
    service,job,candidate,validation=fixture(tmp_path)
    job.revisions[0].validation.ok=False;service.store.save(job)
    with pytest.raises(ToolFailure):service.manage(action='accept',job_id=job.job_id)
    row=read(service.store.job_dir(job.job_id)/'publication.json')
    assert row['attempts']==0 and service.store.load(job.job_id).status=='REVIEW_READY'
    assert not service.library.compact_index()


def test_publication_subprocess_uses_shared_local_pool_and_private_child_journal(tmp_path,monkeypatch):
    service,job,candidate,validation=fixture(tmp_path)
    service.scheduler.local_compute_pool=LocalComputePool(tmp_path/'shared',1)
    directory=service.store.job_dir(job.job_id);observed=[]
    def canonical(*args,**kwargs):
        code=('import time,os,json\nfrom pathlib import Path\n'
              'p=Path('+repr(str(directory/'publication.json'))+')\n'
              'deadline=time.monotonic()+3\n'
              'while time.monotonic()<deadline:\n'
              ' row=json.loads(p.read_text())\n'
              ' if any(c["pid"]==os.getpid() for c in row["children"]): break\n'
              ' time.sleep(.01)\n'
              'else: raise RuntimeError("Child was not durably tracked")\n'
              'print("tracked")\n')
        result=managed_run([REAL_PYTHON,'-c',code],capture_output=True,text=True,timeout=5)
        assert result.returncode==0,result.stderr
        observed.append(read(tmp_path/'shared/local.json'))
        return SimpleNamespace(ok=True)
    monkeypatch.setattr(canonicalize,'canonicalize_blend_in_place',canonical)
    assert service.manage(action='accept',job_id=job.job_id).ok
    assert observed and read(tmp_path/'shared/local.json')['leases']=={}
    row=read(directory/'publication.json')
    assert row['status']=='succeeded' and len(row['children'])==1 and row['children'][0]['completed']


def test_killed_publisher_does_not_retry_while_its_actual_child_is_live(tmp_path):
    marker=tmp_path/'child.txt'
    child_code=('from pathlib import Path; import time; Path('+repr(str(marker))+').write_text("live"); time.sleep(2)')
    code=('from native3d.creator_publication import PublicationOperation\n'
          'from native3d.creator_local import managed_run\nimport sys\n'
          'with PublicationOperation('+repr(str(tmp_path))+',1).hold() as operation:\n'
          ' operation.processing()\n'
          ' managed_run([sys.executable,"-c",'+repr(child_code)+'],capture_output=True)\n')
    owner=subprocess.Popen([REAL_PYTHON,'-c',code],cwd=Path(__file__).resolve().parents[1],
        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    child=None
    try:
        until=time.monotonic()+5
        while time.monotonic()<until:
            row=read(tmp_path/'publication.json',{})
            if marker.exists() and row.get('children'):
                child=row['children'][0];break
            assert owner.poll() is None,'Publisher fixture stopped before creating its child'
            time.sleep(.02)
        assert child and process_identity(child['pid'])==child['birth']
        owner.kill();owner.wait(timeout=3)
        assert publication_state(tmp_path,1)['state']=='running'
        with pytest.raises(PublicationBlocked):
            with PublicationOperation(tmp_path,1).hold(publishing=True):pass
        until=time.monotonic()+5
        while process_identity(child['pid'])==child['birth'] and time.monotonic()<until:time.sleep(.04)
        assert process_identity(child['pid']) is False
        assert publication_state(tmp_path,1)['state']=='recoverable'
        with PublicationOperation(tmp_path,1).hold(publishing=True) as operation:operation.processing()
        assert read(tmp_path/'publication.json')['attempts']==2
    finally:
        if owner.poll() is None:owner.kill()
        owner.wait(timeout=3)
        if child and process_identity(child['pid'])==child['birth']:os.kill(child['pid'],15)


def make_planned_candidate(batch_service,monkeypatch):
    class PublicationEngine(AssemblyEngine):
        def execute(self,source,target,code,timeout=300):
            manifest=super().execute(source,target,code,timeout)
            tagged=re.search(r"\['native3d_creator_job_id'\]='([^']+)'",code)
            if tagged:
                for row in manifest['objects'].values():
                    if row.get('instance_id'):row['creator_job_id']=tagged.group(1)
                write(target,manifest)
            return manifest
    s,_,specialists=batch_service;s.engine=PublicationEngine();s.engine.executable='unused'
    p=s.paths('r');state=read(p.state);state.update(target_graph=graph(),graph_version=1);s._save(p,state)
    pid=s.set_build_plan('r',1,'plan',plan=plan())['build_plan']['plan_id']
    receipt=s.create_asset_batch('r',idempotency_key='batch',plan_id=pid)
    batch=read(Path(receipt['batch']['manifest_path']));jid=batch['items'][0]['job_id']
    creator=specialists.creator(p,s.engine);creator.trusted_canonical_receipts=True
    job=creator.store.load(jid);candidate=creator.store.job_dir(jid)/'candidate.blend';candidate.write_bytes(b'mock-retained-revision')
    validation=ValidationReport(ok=True,part_ids=['whole_asset'],bbox_m=[2,1,1],poly_count=12)
    job.status='REVIEW_READY';job.revision=1;job.usage.provider_cache_hits=1
    job.revisions=[AssetRevision(revision=1,strategy_used='3d_gen',candidate_blend=str(candidate),
        candidate_sha256=digest(candidate),validation=validation,
        visual_verification=VisualVerificationReport(verdict='pass',confidence=.9))]
    creator.store.save(job);write_canonical_receipt(candidate,job,validation)
    monkeypatch.setattr(specialists,'import_code',lambda *a,**kw:'# mock retained mesh import')
    return s,creator,job,candidate,batch['batch_id']


def test_native_planned_await_recovers_same_candidate_and_imports_one_version(batch_service,monkeypatch):
    s,creator,job,candidate,bid=make_planned_candidate(batch_service,monkeypatch)
    original=creator.library.publish;calls=[];before=digest(candidate)
    def publish(**kwargs):
        calls.append(1)
        if len(calls)==1:raise OSError('Local metadata write interrupted')
        return original(**kwargs)
    monkeypatch.setattr(creator.library,'publish',publish)
    with pytest.raises(OSError):creator.manage(action='accept',job_id=job.job_id)
    card=s.get_asset_batch('r',bid)['batch']
    assert card['generation_status']=='completed' and card['counts']['pending']==0
    assert card['items'][0]['publication_recovery_pending'] and read(s.paths('r').state)['version']==0
    result=s.await_asset_batch('r',bid,0,False)['batch']
    assert result['handoff_status']=='imported' and result['scene_imported']
    assert result['wait']['status']=='settled' and not result['contact_sheet_paths']
    assert result['counts']['published']==1 and result['counts']['imported']==1
    assert not result['items'][0]['publication_recovery_pending'] and result['items'][0]['status']=='PUBLISHED'
    assert len(calls)==2 and len(creator.store.list_jobs())==1 and digest(candidate)==before
    assert read(s.paths('r').state)['version']==1 and s.engine.calls==1
    result=s.await_asset_batch('r',bid,0,False)['batch']
    assert result['import_result']['replayed'] and len(calls)==2 and s.engine.calls==1
    usage=creator.store.load(job.job_id).usage
    assert usage.provider_calls==0 and usage.llm_tokens==0 and usage.verifier_calls==0


def test_native_failed_recovery_becomes_blocked_instead_of_waiting_or_regenerating(batch_service,monkeypatch):
    s,creator,job,candidate,bid=make_planned_candidate(batch_service,monkeypatch);calls=[]
    def fail(**kwargs):calls.append(1);raise OSError('Still out of disk space')
    monkeypatch.setattr(creator.library,'publish',fail)
    with pytest.raises(OSError):creator.manage(action='accept',job_id=job.job_id)
    first=s.await_asset_batch('r',bid,0,False)['batch']
    assert first['handoff_status']=='decision_required'
    assert first['generation_status']=='blocked' and first['items'][0]['error_code']=='E_PUBLICATION_RETRY_EXHAUSTED'
    again=s.await_asset_batch('r',bid,0,False)['batch']
    assert again['generation_status']=='blocked' and again['counts']['pending']==0
    assert again['items'][0]['error_code']=='E_PUBLICATION_RETRY_EXHAUSTED'
    assert len(calls)==2 and len(creator.store.list_jobs())==1 and candidate.is_file()
    assert s.engine.calls==0 and read(s.paths('r').state)['version']==0


def test_native_legacy_publishing_without_operation_evidence_returns_blocked(batch_service,monkeypatch):
    s,creator,job,candidate,bid=make_planned_candidate(batch_service,monkeypatch)
    job.status='PUBLISHING';creator.store.save(job)
    card=s.await_asset_batch('r',bid,0,False)['batch']
    assert card['generation_status']=='blocked' and card['counts']['pending']==0
    assert card['items'][0]['error_code']=='E_PUBLICATION_STATE_UNKNOWN'
    assert not creator.library.compact_index() and candidate.is_file()


def test_recovery_does_not_silently_mix_old_and_candidate_profiles(batch_service,monkeypatch):
    s,creator,job,candidate,bid=make_planned_candidate(batch_service,monkeypatch)
    monkeypatch.setattr(creator.library,'publish',lambda **kw:(_ for _ in ()).throw(OSError('Local interruption')))
    with pytest.raises(OSError):creator.manage(action='accept',job_id=job.job_id)
    creator.trusted_canonical_receipts=False
    row=s.get_asset_batch('r',bid)['batch']['items'][0]
    assert row['generation_status']=='blocked' and row['error_code']=='E_PUBLICATION_PROFILE_CHANGED'
    with pytest.raises(ValueError,match='PROFILE_CHANGED'):
        s.specialists.manage(s.paths('r'),'accept',job.job_id,s.engine)
    assert read(creator.store.job_dir(job.job_id)/'publication.json')['attempts']==1
