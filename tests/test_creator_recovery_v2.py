from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from native3d.specialists import legacy_imports

legacy_imports()
from agents.asset_subagent import AssetSubagent,AssetSubagentConfig,_LoopState
from assets.contracts import AssetJob
from state.tool_result import ToolResult,ToolFailure
from test_creator_fixed_fast import fixture


@pytest.mark.parametrize('code',['E_CREATOR_RESOURCE_WAIT','E_LOCAL_MESH_QUEUE_TIMEOUT'])
def test_resume_mesh_checkpoint_does_not_repeat_image_generation_or_anchor_review(tmp_path,code):
    sub=object.__new__(AssetSubagent);sub.replay_glb_path=None
    sub.generator_dir=lambda _:tmp_path
    job=AssetJob(job_id='a',request_id='r',idempotency_key='k',parent_run_id='run',
                 asset_id='a',display_name='cabinet',strategy_requested='3d_gen')
    loop=_LoopState(workspace=SimpleNamespace())
    sub._generate_clean_view=Mock(return_value=ToolResult(ok=True,tool='generate_clean_view',
        summary='checked',data={'mask_id':'immutable-views'}))
    sub._image2mesh=Mock(side_effect=ToolFailure.of(code,'busy'))
    args={'target_description':'cabinet','view_strategy':'front_lr'}
    first=sub._reference_to_mesh(job,loop,args,round_idx=0)
    assert not first.ok
    sub._image2mesh=Mock(return_value=ToolResult(ok=True,tool='image2mesh',summary='same task resumed'))
    second=sub._reference_to_mesh(job,loop,args,round_idx=0)
    assert second.ok
    sub._generate_clean_view.assert_called_once()
    assert sub._image2mesh.call_args.args[2]['mask_id']=='immutable-views'


def test_fixed_path_technical_result_can_resume_instead_of_becoming_permanently_cached(tmp_path):
    sub,job,loop=fixture(tmp_path)
    results=[ToolResult(ok=False,tool='reference_to_mesh',summary='quota occupied',
        data={'fast_do_not_count':True,'fast_fallback_allowed':False}),
        ToolResult(ok=True,tool='reference_to_mesh',summary='retained task completed')]
    sub._reference_to_mesh=Mock(side_effect=results)
    def quality(j,l,result,**kwargs):
        if result.ok:j.status='REVIEW_READY';l.finished=True
        return result
    sub._fast_after_generation=quality
    assert sub._fixed_fast_initial(job,loop).status=='FAILED_RETRYABLE'
    job.status='RUNNING'
    assert sub._fixed_fast_initial(job,_LoopState(workspace=SimpleNamespace())).status=='REVIEW_READY'
    assert sub._reference_to_mesh.call_count==2
    sub.backend.decide.assert_not_called()


@pytest.mark.parametrize('failure',['render','publish','unavailable'])
def test_processing_failure_never_turns_a_retained_mesh_into_text_fallback(failure):
    sub=object.__new__(AssetSubagent);sub.config=AssetSubagentConfig(sub_creator_fast=True)
    sub.store=SimpleNamespace(append_event=Mock(),save=Mock())
    sub._mark_fast_failed=Mock()
    job=SimpleNamespace(status='RUNNING',latest_verifier_feedback='')
    loop=SimpleNamespace(finished=False,latest_visual=SimpleNamespace(verdict='pass') if failure!='unavailable' else None)
    if failure=='render':
        sub._verify_v2=Mock(return_value=ToolResult(ok=False,tool='verify_asset',summary='render failed',
            data={'technical_status':'error','checks':[]}))
    else:
        sub._verify_v2=Mock(return_value=ToolResult(ok=True,tool='verify_asset',summary='evidence',data={'checks':[]}))
    sub._finish=Mock(side_effect=ToolFailure.of('E_BLENDER_EXEC','publish process stopped'))
    result=sub._fast_after_generation(job,loop,ToolResult(ok=True,tool='reference_to_mesh',summary='mesh'),round_idx=0)
    assert not result.ok and not result.data['fast_fallback_allowed']
    assert result.data['fast_do_not_count'] and job.status=='FAILED_RETRYABLE'
    assert loop.finished
    sub._mark_fast_failed.assert_not_called()
    if failure=='publish':assert result.data['fast_verify_verdict']=='pass'
