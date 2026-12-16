from types import SimpleNamespace
from unittest.mock import Mock
from pathlib import Path
import json
import pytest
from PIL import Image
from native3d.specialists import legacy_imports

legacy_imports()
from agents.asset_fast_generation import FastGenCounts, record_fast_generation, fast_generation_should_stop, fast_generation_block_reason
from agents.asset_subagent import AssetSubagent
from state.tool_result import ToolResult
from tools.asset.generate_clean_view import run_generate_clean_view_set


@pytest.mark.parametrize('classifications,scores,views,selected',[
    (['hard_fail','pass'],[19,18],3,2),
    (['hard_fail','hard_fail'],[19,18],1,1),
    (['borderline','hard_fail'],[15,17],1,2),
    (['pass'],[20],3,1),
])
def test_anchor_retry_fanout_uses_pass_or_best_failed_image(tmp_path,classifications,scores,views,selected):
    reference=tmp_path/'reference.png';Image.new('RGB',(8,8)).save(reference)
    generated=[];gates=iter(zip(classifications,scores))
    def generate(**kwargs):
        path=kwargs['output_path'];path.parent.mkdir(parents=True,exist_ok=True)
        Image.new('RGB',(8,8),(len(generated),0,0)).save(path)
        generated.append(str(path));return str(path)
    def gate(**kwargs):
        classification,score=next(gates)
        return {'classification':classification,'score_total':score,'correction_prompt':'fix'}
    result=run_generate_clean_view_set(masks_dir=tmp_path/'masks',target_description='silver can',
        image_client=SimpleNamespace(generate=generate),view_strategy='front_lr',prompt='preserve can',
        reference_image_uri=str(reference),anchor_gate=gate)
    manifest=json.loads(Path(result.manifest_path).read_text(encoding='utf-8'))
    assert len(result.view_paths)==views
    assert manifest['anchor_gate']['selected_attempt']==selected
    assert manifest['anchor_gate']['fanout_generated']==(views==3)
    assert manifest['anchor_gate']['status']==('pass' if views==3 else 'best_effort_single')


@pytest.mark.parametrize('image_generated',[False,True])
@pytest.mark.parametrize('text_generated',[False,True])
def test_fallback_state_allows_exactly_one_text_attempt(image_generated,text_generated):
    counts=FastGenCounts()
    assert fast_generation_block_reason('text2mesh',counts)
    record_fast_generation(counts,'reference_to_mesh',ok=image_generated,fallback_allowed=image_generated)
    assert not fast_generation_should_stop(counts)
    assert fast_generation_block_reason('reference_to_mesh',counts)
    assert fast_generation_block_reason('text2mesh',counts) is None
    record_fast_generation(counts,'text2mesh',ok=text_generated)
    assert fast_generation_should_stop(counts)
    assert fast_generation_block_reason('text2mesh',counts)


@pytest.mark.parametrize('tool',['reference_to_mesh','text2mesh'])
@pytest.mark.parametrize('verdict',['pass','revise','fail'])
def test_quality_branch_returns_review_or_single_fallback(tool,verdict):
    sub=object.__new__(AssetSubagent)
    sub.config=SimpleNamespace(sub_creator_fast=True)
    sub.store=SimpleNamespace(append_event=Mock(),save=Mock())
    visual=SimpleNamespace(verdict=verdict)
    loop=SimpleNamespace(latest_visual=visual,finished=False)
    job=SimpleNamespace(status='RUNNING',latest_verifier_feedback='rail needs review')
    sub._verify_v2=Mock(return_value=ToolResult(ok=True,tool='verify_asset',summary='checked',
        data={'checks':[],'evidence_ids':['view0']}))
    def finish(job,loop,args,**kwargs):
        job.status='REVIEW_READY';loop.finished=True
        assert kwargs['require_visual_pass']==(verdict=='pass')
        assert args['review_feedback']['evidence_ids']==['view0']
        return ToolResult(ok=True,tool='finish_asset',summary='review',data={'visual_verdict':verdict})
    sub._finish=Mock(side_effect=finish)
    def failed(job,loop,**kwargs):job.status='FAILED_FINAL';loop.finished=True
    sub._mark_fast_failed=Mock(side_effect=failed)
    result=sub._fast_after_generation(job,loop,ToolResult(ok=True,tool=tool,summary='mesh'),round_idx=0)
    if verdict in ('pass','revise'):
        assert result.ok and job.status=='REVIEW_READY'
        assert result.data['visual_verdict']==verdict
        assert result.data['fast_next']=='main_agent_review'
    elif tool=='reference_to_mesh':
        assert not result.ok and not loop.finished and job.status=='RUNNING'
        assert result.data['fast_fallback_allowed']
        assert result.data['fast_next']=='text2mesh_once'
    else:
        assert not result.ok and loop.finished and job.status=='FAILED_FINAL'
        assert not result.data['fast_fallback_allowed']


def test_uncertain_provider_task_cannot_fall_back():
    sub=object.__new__(AssetSubagent);sub.config=SimpleNamespace(sub_creator_fast=True)
    sub._resolve_generation_provider=Mock(return_value=SimpleNamespace(_load_pending_task=lambda _: {'task_id':'pending','status':'polling'}))
    sub._mark_fast_failed=Mock()
    result=sub._fast_after_generation(SimpleNamespace(asset_id='can'),SimpleNamespace(),
        ToolResult(ok=False,tool='reference_to_mesh',summary='timeout'),round_idx=0)
    assert result.data['fast_next']=='inspect_pending_task'
    assert result.data['fast_fallback_allowed'] is False
    assert result.data['fast_do_not_count'] is True
    assert sub._mark_fast_failed.call_args.kwargs['code']=='E_PROVIDER_PENDING'


def test_image_download_pending_retains_retryable_state_without_fallback():
    sub=object.__new__(AssetSubagent);sub.config=SimpleNamespace(sub_creator_fast=True)
    sub.store=SimpleNamespace(append_event=Mock(),save=Mock())
    job=SimpleNamespace(status='RUNNING');loop=SimpleNamespace(finished=False)
    result=sub._fast_after_generation(job,loop,ToolResult(ok=False,tool='reference_to_mesh',
        summary='E_IMAGE_DOWNLOAD_PENDING: resume known URL'),round_idx=0)
    assert job.status=='FAILED_RETRYABLE' and loop.finished
    assert result.data['fast_do_not_count'] and not result.data['fast_fallback_allowed']
    assert result.data['fast_next']=='resume_image_download'


def test_native_surface_is_fast_only_and_front_picker_enabled(tmp_path,monkeypatch):
    from native3d.server import AssetItem
    from native3d.storage import RunPaths
    from native3d.specialists import Specialists
    from test_service import Engine
    monkeypatch.setenv('NATIVE3D_MODEL','offline')
    monkeypatch.setenv('NATIVE3D_API_KEY','offline-key')
    paths=RunPaths(tmp_path);paths.ensure();engine=Engine();engine.executable='unused'
    creator=Specialists({'clean_view_gate':{'enabled':False}}).creator(paths,engine)
    assert creator.worker.llm_runner.__self__.front_yaw_picker is not None
    item=AssetItem(asset_id='can',description='silver',size_wdh=[.5,.5,.7],idempotency_key='a')
    assert item.strategy=='3d_gen'
    with pytest.raises(ValueError):AssetItem(**{**item.model_dump(),'strategy':'procedural'})


def test_revise_revision_preserves_all_evidence_without_becoming_pass(tmp_path,monkeypatch):
    from agents.asset_subagent import _LoopState,AssetSubagentConfig
    from assets.contracts import AssetJob,AssetPlan,AssetPlanPart,VisualVerificationReport,ValidationReport
    import assets.canonicalize
    monkeypatch.setattr(assets.canonicalize,'canonicalize_blend_in_place',lambda *a:SimpleNamespace(ok=True))
    candidate=tmp_path/'source.blend';candidate.write_bytes(b'offline-candidate')
    previews=[]
    for i in range(4):
        p=tmp_path/f'v{i}'/'beauty.png';p.parent.mkdir();p.write_bytes(bytes([i]));previews.append(str(p))
    revision=tmp_path/'revision';revision.mkdir()
    sub=object.__new__(AssetSubagent);sub.config=AssetSubagentConfig();sub.blender_command=Path('unused')
    sub.orientation_verifier=None
    sub.store=SimpleNamespace(job_dir=lambda _:tmp_path,revision_dir=lambda *a:revision,append_event=Mock())
    sub.validator=SimpleNamespace(validate_blend=lambda *a,**k:ValidationReport(ok=True))
    job=AssetJob(job_id='job',request_id='request',idempotency_key='key',parent_run_id='r',asset_id='can',display_name='can',
        strategy_requested='3d_gen',internal_plan=AssetPlan(parts=[AssetPlanPart(part_id='whole_asset')]))
    loop=_LoopState(workspace=SimpleNamespace(current_candidate_path=lambda:candidate),
        latest_visual=VisualVerificationReport(verdict='revise',blocking_findings=['finish too clean']),
        latest_render_paths=previews,last_geometry_action_id=1,last_verified_action_id=1,active_candidate_id='candidate')
    result=sub._finish(job,loop,{'review_feedback':{'evidence_ids':['v0','v1','v2','v3']}},require_visual_pass=False)
    assert result.ok and result.data['review_required']
    assert result.data['visual_verdict']=='revise'
    assert len(set(result.data['preview_paths']))==4
    assert [Path(p).read_bytes() for p in result.data['preview_paths']]==[bytes([i]) for i in range(4)]
    assert json.loads(result.data['review_feedback'])['evidence_ids']==['v0','v1','v2','v3']


def test_fast_revision_request_does_not_destroy_candidate():
    from assets.service import AssetTaskService
    from assets.contracts import AssetJob,AssetRevision,VisualVerificationReport
    service=object.__new__(AssetTaskService);service.fast_generation_single_attempt=True
    service.recover_interrupted_jobs=Mock()
    job=AssetJob(job_id='job',request_id='req',idempotency_key='key',parent_run_id='r',asset_id='statue',display_name='statue',
        status='REVIEW_READY',strategy_requested='3d_gen',revisions=[AssetRevision(revision=1,candidate_blend='retained.blend',
        visual_verification=VisualVerificationReport(verdict='revise'))])
    service.store=SimpleNamespace(load=lambda _:job,exists=lambda _:True,save=Mock(),append_event=Mock())
    result=service.manage(action='revise',job_id='job',instructions='Improve pose')
    assert not result.ok and not result.data['revision_available']
    assert result.data['candidate_blend']=='retained.blend' and job.status=='REVIEW_READY'
    assert 'revise' not in result.data['next_allowed_actions']
    service.store.save.assert_not_called()


def test_pending_recovery_does_not_count_blocked_fast_call(tmp_path):
    from agents.asset_subagent import _LoopState,AssetSubagentConfig
    from assets.contracts import AssetJob
    sub=object.__new__(AssetSubagent);sub.config=AssetSubagentConfig(sub_creator_fast=True)
    sub.store=SimpleNamespace(job_dir=lambda _:tmp_path/'job')
    job=AssetJob(job_id='job',request_id='req',idempotency_key='key',parent_run_id='r',asset_id='statue',display_name='statue',strategy_requested='3d_gen')
    job.usage.rounds=2
    for idx,payload in enumerate([
        ToolResult(ok=False,tool='reference_to_mesh',summary='E_IMAGE_DOWNLOAD_PENDING: resume',data={'fast_do_not_count':True}),
        ToolResult(ok=False,tool='reference_to_mesh',summary='blocked',error={'code':'E_INVALID_ARGUMENT','message':'blocked'}),
    ]):
        folder=tmp_path/f'round_{idx:02d}';folder.mkdir()
        (folder/'tool_result.json').write_text(payload.model_dump_json(),encoding='utf-8')
    loop=_LoopState(workspace=SimpleNamespace())
    sub._restore_loop_from_prior_rounds(job,loop,prompts_root=tmp_path)
    assert loop.fast_gen.image_failures==0 and loop.fast_gen.text_attempts==0
