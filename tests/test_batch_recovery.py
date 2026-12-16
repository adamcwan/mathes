"""Deadline handoff and retained-result recovery; no live provider calls."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import time
import pytest
from native3d.specialists import Specialists,legacy_imports
from native3d.storage import RunPaths,read,write,digest
from native3d.execution_limits import local_deadline
from native3d.inference import request_deadline
from test_creator_efficiency import batch_service,specs,job
legacy_imports()
from agents.asset_subagent import AssetSubagent,AssetSubagentConfig,_LoopState
from assets.task_store import AssetTaskStore
from assets.contracts import VisualVerificationReport
from state.tool_result import ToolResult


def envelope(paths,bid,j,created,deadline,complete=True):
    b={'batch_id':bid,'created_at':created,'deadline_epoch':deadline,
       'submission_complete':complete,'items':[{'job_id':j.job_id}] if complete else [],
       'specs':[{'idempotency_key':j.idempotency_key}]}
    write(paths.root/'assets/batches'/bid/'batch.json',b)
    return b


def test_newest_handoff_owns_deadline_and_both_contexts(tmp_path,monkeypatch):
    paths=RunPaths(tmp_path);paths.ensure();store=AssetTaskStore(tmp_path/'asset_jobs')
    j=job();j.status='REVISION_QUEUED';store.save(j);now=time.time()
    old=envelope(paths,'B'+'a'*24,j,now-100,now-1)
    new=envelope(paths,'B'+'b'*24,j,now,now+100)
    old_hash=digest(paths.root/'assets/batches'/old['batch_id']/'batch.json')
    sp=Specialists();seen=[]
    def run(*args):
        seen.append((local_deadline.get(),request_deadline.get()))
        return store.load(j.job_id)
    monkeypatch.setattr(sp,'_run_creator_pipeline',run)
    result=sp._process_creator_job(paths,SimpleNamespace(store=store),None,j.job_id,0)
    assert result.error_code is None and seen==[(new['deadline_epoch'],new['deadline_epoch'])]
    assert local_deadline.get() is None and request_deadline.get() is None
    assert read(store.job_dir(j.job_id)/'execution_context.json')['batch_id']==new['batch_id']
    assert digest(paths.root/'assets/batches'/old['batch_id']/'batch.json')==old_hash
    # Looking at the old envelope cannot take scheduling ownership back.
    assert sp._creator_batch_owner(paths,j)==new


def test_newer_expired_owner_cannot_fall_back_to_older_future_envelope(tmp_path,monkeypatch):
    paths=RunPaths(tmp_path);paths.ensure();store=AssetTaskStore(tmp_path/'asset_jobs')
    j=job();j.status='QUEUED';store.save(j);now=time.time()
    envelope(paths,'B'+'a'*24,j,now-100,now+1000)
    envelope(paths,'B'+'b'*24,j,now,now-1)
    sp=Specialists();run=Mock();monkeypatch.setattr(sp,'_run_creator_pipeline',run)
    result=sp._process_creator_job(paths,SimpleNamespace(store=store),None,j.job_id,0)
    assert result.status=='FAILED_RETRYABLE' and result.error_code=='E_BATCH_DEADLINE'
    run.assert_not_called()


def test_submission_specs_bind_deadline_before_job_ids_are_saved(tmp_path):
    paths=RunPaths(tmp_path);j=job();now=time.time()
    b=envelope(paths,'B'+'c'*24,j,now,now+100,False)
    assert Specialists._creator_batch_owner(paths,j)==b
    other=job('other')
    assert Specialists._creator_batch_owner(paths,other) is None


@pytest.mark.parametrize('action',['resume','revise'])
def test_deadline_recovery_keeps_identity_budgets_and_revision_allowance(batch_service,action):
    s,e,sp=batch_service;r=s.create_asset_batch('r',specs(1),'recovery')
    creator=sp.creator(s.paths('r'),e);b=read(Path(r['batch']['manifest_path']))
    j=creator.store.load(b['items'][0]['job_id']);j.status='FAILED_RETRYABLE';j.error_code='E_BATCH_DEADLINE'
    creator.store.save(j);before=j.model_dump()
    result=sp.manage(s.paths('r'),action,j.job_id,e,'infrastructure recovery')
    after=creator.store.load(j.job_id).model_dump()
    assert result['ok'] and after['status']=='QUEUED' and after['error_code'] is None
    for key in ('job_id','request_id','idempotency_key','description','budget','usage','revision','revisions'):
        assert after[key]==before[key]
    assert creator._revise_count(j.job_id)==0


def test_resume_expired_batch_rejects_before_clearing_failure(batch_service):
    s,e,sp=batch_service;r=s.create_asset_batch('r',specs(1),'expired')
    path=Path(r['batch']['manifest_path']);b=read(path);b['deadline_epoch']=time.time()-1;write(path,b)
    creator=sp.creator(s.paths('r'),e);j=creator.store.load(b['items'][0]['job_id'])
    j.status='FAILED_RETRYABLE';j.error_code='E_BATCH_DEADLINE';creator.store.save(j)
    before=digest(creator.store.job_dir(j.job_id)/'job.json')
    with pytest.raises(ValueError,match='new handoff batch'):sp.manage(s.paths('r'),'resume',j.job_id,e)
    assert digest(creator.store.job_dir(j.job_id)/'job.json')==before


@pytest.mark.parametrize('normalized',[True,False])
@pytest.mark.parametrize('verdict',['pass','revise','fail'])
def test_retained_mesh_precedes_model_or_provider_and_runs_quality_gates(tmp_path,monkeypatch,normalized,verdict):
    import assets.strategy
    sub=object.__new__(AssetSubagent);sub.config=AssetSubagentConfig(sub_creator_fast=True)
    sub.store=AssetTaskStore(tmp_path/'asset_jobs');j=job();j.status='RUNNING';sub.store.save(j)
    sub.generator_dir=lambda _:tmp_path/'generator';sub._candidates_root=lambda _:tmp_path/'generator/candidates'
    sub.front_yaw_picker=None;sub.blender_command=Path('unused');sub.empty_scene=Path('unused');sub.footprint_axis_snap=None
    sub.scheduler=SimpleNamespace(acquire_blender=Mock(),release_blender=Mock())
    sub.backend=SimpleNamespace(decide=Mock(side_effect=AssertionError('No generator decision')))
    sub._resolve_generation_provider=Mock(side_effect=AssertionError('No provider resolution'))
    folder=sub._candidates_root(j)/'cand_001_image_to_3d';folder.mkdir(parents=True)
    raw=folder/'result.glb';raw.write_bytes(b'original mesh with atlas')
    gen={'candidate_id':folder.name,'tool':'image2mesh','mode':'image_to_3d',
         'generated':{'provider':'saved','glb_path':str(tmp_path/'mutable/result.glb'),'metadata':{'task_id':'original-upstream'}}}
    write(folder/'generation.json',gen)
    if normalized:
        (folder/'normalize').mkdir();(folder/'normalize/candidate.blend').write_bytes(b'original normalized blend')
    original={str(p):digest(p) for p in folder.rglob('*') if p.is_file()}
    historical=sub.generator_dir(j.job_id)/'renders/vfy_00/evidence.json'
    write(historical,{'verdict':'revise','immutable':True});historical_hash=digest(historical)
    def normalize(**kw):
        assert kw['generated_glb']==raw
        target=kw['work_dir']/'candidate.blend';target.parent.mkdir(parents=True);target.write_bytes(b'normalized retained raw')
        return SimpleNamespace(ok=True,candidate_blend=target)
    normalizer=Mock(side_effect=normalize);monkeypatch.setattr(assets.strategy,'normalize_generated_glb',normalizer)
    sub._sync_workspace_manifest=Mock()
    loop=_LoopState(workspace=SimpleNamespace())
    def verify(*args,**kwargs):
        assert kwargs['round_idx']==1
        loop.latest_visual=VisualVerificationReport(verdict=verdict)
        return ToolResult(ok=True,tool='verify_asset',summary='normal quality gate',data={'checks':[]})
    sub._verify_v2=Mock(side_effect=verify)
    def finish(j,l,args,**kwargs):
        assert kwargs['require_visual_pass']==(verdict=='pass')
        j.status='REVIEW_READY';return ToolResult(ok=True,tool='finish_asset',summary=verdict)
    sub._finish=Mock(side_effect=finish)
    def failed(j,l,**kwargs):j.status='FAILED_FINAL'
    sub._mark_fast_failed=Mock(side_effect=failed)
    assert sub._resume_retained_candidate(j,loop)
    assert loop.finished and j.usage.provider_calls==0 and j.usage.rounds==0
    assert normalizer.call_count==int(not normalized)
    sub._verify_v2.assert_called_once()
    assert sub._finish.call_count==int(verdict!='fail')
    assert j.status==('FAILED_FINAL' if verdict=='fail' else 'REVIEW_READY')
    assert original=={str(p):digest(p) for p in folder.rglob('*') if p.is_file()}
    assert digest(historical)==historical_hash
    sub.backend.decide.assert_not_called();sub._resolve_generation_provider.assert_not_called()
    receipt=read(sub.generator_dir(j.job_id)/'recovery'/folder.name/'result.json')
    assert receipt['data']['new_generation_requests']==0


def test_not_started_original_job_still_uses_normal_generation_path(tmp_path):
    sub=object.__new__(AssetSubagent);sub.config=AssetSubagentConfig(sub_creator_fast=True)
    sub._candidates_root=lambda _:tmp_path/'no-candidates'
    assert not sub._resume_retained_candidate(job(),_LoopState(workspace=SimpleNamespace()))


def test_batch_card_offers_deadline_resume(batch_service):
    s,e,sp=batch_service;r=s.create_asset_batch('r',specs(1),'actions')
    b=read(Path(r['batch']['manifest_path']));creator=sp.creator(s.paths('r'),e)
    j=creator.store.load(b['items'][0]['job_id']);j.status='FAILED_RETRYABLE';j.error_code='E_BATCH_DEADLINE';creator.store.save(j)
    row=s.get_asset_batch('r',b['batch_id'])['batch']['items'][0]
    assert row['next_allowed_actions']==['status','resume','cancel']


def test_resume_then_real_dispatch_and_await_cannot_revert_to_historical_deadline(batch_service,monkeypatch):
    s,e,sp=batch_service;first=s.create_asset_batch('r',specs(1),'old')
    old_path=Path(first['batch']['manifest_path']);old=read(old_path)
    old['deadline_epoch']=time.time()-1;write(old_path,old)
    creator=sp.creator(s.paths('r'),e);jid=old['items'][0]['job_id']
    j=creator.store.load(jid);j.status='FAILED_RETRYABLE';j.error_code='E_BATCH_DEADLINE';creator.store.save(j)
    new=s.create_asset_batch('r',specs(1),'new');new_record=read(Path(new['batch']['manifest_path']))
    assert new_record['items'][0]['job_id']==jid and len(creator.store.list_jobs())==1
    calls=[]
    def complete(paths,service,engine,jid,slot):
        calls.append(jid);time.sleep(.1)
        j=service.store.load(jid);j.status='REVIEW_READY';service.store.save(j);return j
    monkeypatch.setattr(sp,'_run_creator_pipeline',complete)
    monkeypatch.setattr(sp,'_pump',Specialists._pump.__get__(sp))
    try:
        assert sp.manage(s.paths('r'),'resume',jid,e)['ok']
        result=s.await_asset_batch('r',new_record['batch_id'],3,False)['batch']
        assert result['counts']['blocked']==0 and result['counts']['review_ready']==1
        assert result['wait']['new_generation_jobs_submitted']==0 and calls==[jid]
        s.get_asset_batch('r',old['batch_id'])
        assert creator.store.load(jid).error_code is None
        assert read(creator.store.job_dir(jid)/'execution_context.json')['batch_id']==new_record['batch_id']
    finally:
        sp._stop_workers=True
        for worker in sp._workers.values():worker.join(timeout=2)
