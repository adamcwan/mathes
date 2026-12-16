"""Offline timeout/recovery checks: no image, mesh or upstream model requests."""
import json
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from native3d.storage import read,write
from native3d.inference import complete,last_request_receipt
from native3d.creator_review_recovery import record_failure,recovery_card,request_resume
from native3d.specialists import legacy_imports

legacy_imports()
from assets.contracts import AssetJob

ROOT=Path(__file__).resolve().parents[1]


def job_fixture(tmp_path):
    ref=tmp_path/'ref.png';ref.write_bytes(b'reference')
    source=tmp_path/'generator/candidate.blend';source.parent.mkdir();source.write_bytes(b'mesh')
    job=AssetJob(job_id='j',request_id='r',idempotency_key='k',parent_run_id='run',
        asset_id='cabinet',display_name='cabinet',description='cabinet and contents',
        strategy_requested='3d_gen',reference_images=[{'uri':str(ref)}])
    job.status='FAILED_RETRYABLE';job.error_code='E_FAST_VERIFY'
    return job,source


def test_retained_review_retry_once_and_no_generation(tmp_path):
    job,source=job_fixture(tmp_path)
    record_failure(tmp_path,job,source,{'request_id':'r1','terminal_upstream_timeout':True,'unknown_outcome':False})
    assert recovery_card(tmp_path,job)['allowed']
    assert request_resume(tmp_path,job)['new_generation_requests']==0
    assert not recovery_card(tmp_path,job)['allowed']
    with pytest.raises(ValueError,match='review_resume_budget_exhausted'):request_resume(tmp_path,job)
    assert source.read_bytes()==b'mesh'


def test_manage_resumes_same_failed_job_without_new_submission(tmp_path):
    from unittest.mock import Mock
    from native3d.specialists import Specialists
    from native3d.storage import RunPaths
    paths=RunPaths(tmp_path/'run');paths.ensure()
    folder=paths.root/'asset_jobs/j';folder.mkdir(parents=True)
    job,source=job_fixture(folder)
    record_failure(folder,job,source,{'request_id':'r1','terminal_upstream_timeout':True,'unknown_outcome':False})
    store=SimpleNamespace(load=lambda _:job,job_dir=lambda _:folder,append_event=Mock())
    service=SimpleNamespace(store=store,manage=Mock(side_effect=AssertionError('No new submission or revision')),
        _result_from_job=lambda **kw:SimpleNamespace(model_dump=lambda **kw2:{'ok':True,'data':{'status':job.status}}))
    sp=Specialists({});sp.creator=lambda *a:service;sp._creator_batch_owner=lambda *a:None
    sp._pump=Mock()
    result=sp.manage(paths,'resume','j',SimpleNamespace())
    assert job.status=='QUEUED' and job.error_code is None
    assert result['data']['review_recovery']['action']=='wait'
    assert read(folder/'generator/review_resume.json')['attempts']==1
    sp._pump.assert_called_once()
    with pytest.raises(ValueError):sp.manage(paths,'resume','j',SimpleNamespace())
    service.manage.assert_not_called()


@pytest.mark.parametrize('change',['unknown','mesh','spec','outside'])
def test_uncertain_or_changed_evidence_cannot_retry(tmp_path,change):
    job,source=job_fixture(tmp_path)
    receipt={'request_id':'r1','terminal_upstream_timeout':True,'unknown_outcome':False}
    if change=='unknown':receipt['unknown_outcome']=True
    record_failure(tmp_path,job,source,receipt)
    if change=='mesh':source.write_bytes(b'changed')
    if change=='spec':job.description='different task'
    if change=='outside':
        saved=read(tmp_path/'generator/review_failure.json');saved['source_path']=str(tmp_path.parent/'not-owned.blend')
        write(tmp_path/'generator/review_failure.json',saved)
    assert not recovery_card(tmp_path,job)['allowed']
    with pytest.raises(ValueError):request_resume(tmp_path,job)


def test_parallel_receipts_cannot_cross_asset_tasks(tmp_path):
    class Terminal(Exception):
        status_code=504;body={'error':{'code':'upstream_timeout'}}
    barrier=threading.Barrier(2)
    def create(**kw):
        barrier.wait(5)
        if kw['model']=='terminal':raise Terminal()
        return SimpleNamespace(model='good',usage=None)
    client=SimpleNamespace(base_url='http://127.0.0.1:8791/v1',_native3d_gateway_slots=2,
        _native3d_gateway_state=str(tmp_path),_native3d_gateway_transport_seconds=105,
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    def run(model):
        try:complete(client,{'model':model,'messages':[]})
        except Terminal:pass
        barrier.wait(5)
        return model,last_request_receipt(client)
    with ThreadPoolExecutor(max_workers=2) as pool:rows=dict(pool.map(run,['terminal','good']))
    assert rows['terminal']['terminal_upstream_timeout']
    assert not rows['terminal']['unknown_outcome']
    assert rows['good']['status']=='completed'
    assert not list(tmp_path.rglob('pending.json'))


def test_unknown_transport_has_no_terminal_recovery(tmp_path):
    class APITimeoutError(Exception):pass
    def create(**kw):raise APITimeoutError()
    c=SimpleNamespace(base_url='http://127.0.0.1:8791/v1',_native3d_gateway_slots=1,
        _native3d_gateway_state=str(tmp_path),_native3d_gateway_transport_seconds=105,
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(APITimeoutError):complete(c,{'model':'test','messages':[]})
    assert last_request_receipt(c)['unknown_outcome']
    assert list(tmp_path.rglob('pending.json'))


def test_compact_review_policy_is_bounded_without_model_downgrade():
    cfg=json.loads((ROOT/'configs/deployed_codex_compact.json').read_text(encoding='utf-8'))
    assert not cfg['creator_resources'].get('managed_gateway')
    assert cfg['creator_resources']['inference_queue_timeout_seconds']==0
    for key in ('asset_generator','asset_verifier','clean_view_gate'):
        assert cfg[key]['timeout_seconds']==150 and cfg[key]['max_retries']==0
        assert (cfg[key]['model'],cfg[key]['reasoning_effort'])==('gpt-6.1-sol','high')


def test_review_only_missing_candidate_cannot_fall_through(tmp_path,monkeypatch):
    from unittest.mock import Mock
    from agents.asset_subagent import AssetSubagent
    from state.tool_result import ToolFailure
    import agents.asset_subagent as module
    sub=object.__new__(AssetSubagent)
    sub._check_task_deadline=Mock()
    sub.job_workspace_root=lambda _:tmp_path/'workspace'
    sub.blender_command='offline';sub.empty_scene=tmp_path/'empty.blend'
    sub._ensure_3d_gen_contract=Mock()
    sub._restore_loop_from_prior_rounds=Mock()
    sub._resume_retained_candidate=Mock(return_value=False)
    sub._resume_reference_operation=Mock(side_effect=AssertionError('No generation path'))
    sub.generator_dir=lambda _:tmp_path/'generator'
    monkeypatch.setattr(module,'AssetWorkspace',lambda *a,**kw:SimpleNamespace())
    job,_=job_fixture(tmp_path)
    write(tmp_path/'generator/review_resume.json',{'attempts':1,'review_only':True})
    with pytest.raises(ToolFailure) as exc:sub._run_llm_loop(job)
    assert exc.value.error.code=='E_CREATOR_REVIEW_RECOVERY_BLOCKED'
    sub._resume_reference_operation.assert_not_called()
