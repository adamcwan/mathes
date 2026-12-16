import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from native3d.specialists import Specialists, legacy_imports
from native3d.storage import RunPaths, read

legacy_imports()
from agents.asset_subagent import AssetSubagent, AssetSubagentConfig, _LoopState
from assets.contracts import AssetJob
from assets.task_store import AssetTaskStore
from state.tool_result import ToolResult, ToolError


def fixture(tmp_path):
    sub=object.__new__(AssetSubagent)
    sub.config=AssetSubagentConfig(sub_creator_fast=True,deterministic_fast_path=True)
    sub.store=AssetTaskStore(tmp_path/'asset_jobs')
    sub.scheduler=SimpleNamespace(check_run_budget=Mock())
    sub.backend=SimpleNamespace(decide=Mock(side_effect=AssertionError('No scheduling LLM on ordinary success')))
    sub.generator_dir=lambda jid:tmp_path/'asset_jobs'/jid/'generator'
    job=AssetJob(job_id='job_a',request_id='r',idempotency_key='k',parent_run_id='run',
        asset_id='a',display_name='cabinet with contents',description='wooden cabinet with two bottles',
        strategy_requested='3d_gen',status='RUNNING')
    sub.store.save(job)
    return sub,job,_LoopState(workspace=SimpleNamespace())


@pytest.mark.parametrize('verdict',['pass','revise'])
def test_fixed_primary_keeps_existing_generation_and_quality_gate_without_planner(tmp_path,verdict):
    sub,job,loop=fixture(tmp_path)
    sub._reference_to_mesh=Mock(return_value=ToolResult(ok=True,tool='reference_to_mesh',summary='mesh'))
    def quality(j,l,result,**kwargs):
        assert result.ok
        l.finished=True;j.status='REVIEW_READY'
        result.data={'fast_mesh_generated':True,'fast_verify_verdict':verdict}
        return result
    sub._fast_after_generation=Mock(side_effect=quality)
    assert sub._fixed_fast_initial(job,loop).status=='REVIEW_READY'
    sub._reference_to_mesh.assert_called_once()
    sub._fast_after_generation.assert_called_once()
    sub.backend.decide.assert_not_called()
    saved=read(sub.generator_dir(job.job_id)/'fixed_fast/operation.json')
    assert saved['generator_model_calls']==0 and saved['result']['data']['fast_verify_verdict']==verdict
    assert saved['arguments']['target_description']==job.description


def test_actual_fail_preserves_bounded_expert_fallback_and_does_not_rerun_primary(tmp_path):
    sub,job,loop=fixture(tmp_path)
    sub._reference_to_mesh=Mock(return_value=ToolResult(ok=False,tool='reference_to_mesh',summary='wrong mesh',
        data={'fast_fallback_allowed':True}))
    sub._fast_after_generation=lambda j,l,result,**kw:result
    assert sub._fixed_fast_initial(job,loop) is None
    assert loop.fast_gen.image_failures==1
    another=_LoopState(workspace=SimpleNamespace())
    assert sub._fixed_fast_initial(job,another) is None
    assert another.fast_gen.image_failures==1
    sub._reference_to_mesh.assert_called_once()


@pytest.mark.parametrize('code',['E_PROVIDER_QUOTA','E_CREATOR_RESOURCE_WAIT','E_IMAGE_OUTCOME_UNKNOWN',
    'E_LOCAL_MESH_QUEUE_TIMEOUT','E_LOCAL_MESH_TIMEOUT','E_LOCAL_MESH_FAILED','E_LOCAL_MESH_CANCELLED'])
def test_technical_issue_stops_without_spending_generation_attempt_or_text_fallback(tmp_path,code):
    sub,job,loop=fixture(tmp_path)
    result=ToolResult(ok=False,tool='reference_to_mesh',summary='retained operation',
        error=ToolError.of(code,'retained operation'),data={'fast_do_not_count':True,'fast_fallback_allowed':False})
    sub._reference_to_mesh=Mock(return_value=result)
    sub._fast_after_generation=lambda j,l,result,**kw:result
    stopped=sub._fixed_fast_initial(job,loop)
    assert stopped.status=='FAILED_RETRYABLE' and stopped.error_code==code
    assert loop.fast_gen.image_failures==0 and loop.fast_gen.text_attempts==0


@pytest.mark.parametrize('count', [6, 12])
def test_actual_dispatcher_supports_configured_workers_not_hard_clamped_three(tmp_path,monkeypatch,count):
    paths=RunPaths(tmp_path);paths.ensure();store=AssetTaskStore(tmp_path/'asset_jobs')
    for i in range(count):
        store.save(AssetJob(job_id='job_'+str(i),request_id=str(i),idempotency_key=str(i),
            parent_run_id='r',asset_id=str(i),display_name=str(i),strategy_requested='3d_gen',status='QUEUED'))
    barrier=threading.Barrier(count);done=threading.Event();guard=threading.Lock();finished=[]
    def process(jid):
        barrier.wait(8)
        j=store.load(jid);j.status='REVIEW_READY';store.save(j)
        with guard:
            finished.append(jid)
            if len(finished)==count:done.set()
        return j
    service=SimpleNamespace(store=store,recover_interrupted_jobs=Mock(),worker=SimpleNamespace(process_job=process))
    specialists=Specialists({'creator_batch':{'max_concurrent_jobs':count}})
    monkeypatch.setattr(specialists,'creator',lambda *a,**k:service)
    specialists._pump(paths,service,SimpleNamespace())
    try:
        assert done.wait(12),'Configured ordinary workers could not overlap'
        assert len(set(finished))==count
    finally:
        specialists._stop_workers=True
        for worker in specialists._workers.values():worker.join(timeout=3)
