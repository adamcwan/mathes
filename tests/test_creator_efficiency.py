"""Offline regression of the actual failure chain, queue and scene transactions."""
import copy
import asyncio
import os
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from PIL import Image
from native3d.specialists import Specialists,legacy_imports
from native3d.storage import read,write,RunPaths
from native3d.service import SceneService
from native3d.server import content
from test_service import Engine

legacy_imports()
from agents.asset_subagent import AssetSubagent,AssetSubagentConfig,_LoopState
from assets.contracts import AssetJob,AssetRevision,VisualVerificationReport
from assets.task_store import AssetTaskStore
from state.tool_result import ToolResult,ToolFailure,ToolError


def job(i='a'):
    return AssetJob(job_id='job_'+i,request_id=i,idempotency_key=i,parent_run_id='r',
        asset_id=i,display_name=i,strategy_requested='3d_gen')


@pytest.mark.parametrize('code',['E_IMAGE_DOWNLOAD_PENDING','E_MESH_DOWNLOAD_PENDING','E_PROVIDER_PENDING','E_IMAGE_OUTCOME_UNKNOWN','E_INVALID_ARGUMENT','E_BUDGET_EXCEEDED','E_PROMPT_TOO_LONG','E_LOCK_TIMEOUT'])
def test_structured_recovery_error_never_opens_text_fallback(code):
    sub=object.__new__(AssetSubagent);sub.config=AssetSubagentConfig(sub_creator_fast=True)
    sub.store=SimpleNamespace(append_event=Mock(),save=Mock());sub._mark_fast_failed=Mock()
    sub._resolve_generation_provider=Mock(side_effect=AssertionError('Should classify before provider lookup'))
    j=job();loop=_LoopState(workspace=SimpleNamespace())
    result=sub._fast_after_generation(j,loop,ToolResult(ok=False,tool='reference_to_mesh',
        summary='Message WITHOUT a code prefix',error=ToolError.of(code,'original typed error')),round_idx=0)
    assert result.data['fast_do_not_count'] and result.data['fast_fallback_allowed'] is False
    assert result.error.code==code
    assert loop.fast_gen.image_failures==0


def test_resume_freezes_args_and_never_requests_new_model_decision(tmp_path):
    sub=object.__new__(AssetSubagent);sub.replay_glb_path=None
    sub.generator_dir=lambda _:tmp_path;sub._masks_dir=lambda _:tmp_path/'masks'
    sub.store=SimpleNamespace(append_event=Mock(),save=Mock())
    sub.backend=SimpleNamespace(decide=Mock(side_effect=AssertionError('resume must not call a model')))
    args={'target_description':'cabinet with bowls','prompt':'original','view_strategy':'front_lr'}
    sub._generate_clean_view=Mock(side_effect=ToolFailure.of('E_IMAGE_DOWNLOAD_PENDING','Pending without code prefix'))
    j=job();j.usage.rounds=1;loop=_LoopState(workspace=SimpleNamespace())
    first=sub._reference_to_mesh(j,loop,args,round_idx=0)
    assert first.error.code=='E_IMAGE_DOWNLOAD_PENDING'
    blocked=sub._reference_to_mesh(j,loop,{**args,'prompt':'rewritten'},round_idx=1)
    assert blocked.error.code=='E_IMAGE_OUTCOME_UNKNOWN'
    assert read(tmp_path/'reference_operation.json')['arguments']==args
    sub._generate_clean_view=Mock(return_value=ToolResult(ok=True,tool='generate_clean_view',summary='checked',data={'mask_id':'same'}))
    sub._image2mesh=Mock(return_value=ToolResult(ok=True,tool='image2mesh',summary='mesh',data={'fast_mesh_generated':True}))
    sub._fast_after_generation=lambda j,l,r,**k:r
    assert sub._resume_reference_operation(j,loop,tmp_path/'prompts')
    sub._generate_clean_view.assert_called_once_with(j,loop,args)
    sub._image2mesh.assert_called_once()
    sub.backend.decide.assert_not_called()
    assert j.usage.rounds==1 and loop.fast_gen.successes==1
    assert read(tmp_path/'reference_operation.json')['status']=='completed'


def test_real_dispatcher_overlaps_three_and_drains_more_than_three_without_polling(tmp_path,monkeypatch):
    paths=RunPaths(tmp_path);paths.ensure();store=AssetTaskStore(tmp_path/'asset_jobs')
    for i in range(7):
        j=job(str(i));j.status='QUEUED';store.save(j)
    guard=threading.Lock();active=[0];peak=[0];started=threading.Barrier(3);completed=threading.Event();done=[]
    def process(jid):
        j=store.load(jid);j.status='RUNNING';store.save(j)
        with guard:active[0]+=1;peak[0]=max(peak[0],active[0])
        if len(done)==0:
            try:started.wait(timeout=2)
            except threading.BrokenBarrierError:pass
        time.sleep(.04)
        j.status='REVIEW_READY';store.save(j)
        with guard:
            active[0]-=1;done.append(jid)
            if len(done)==7:completed.set()
        return j
    service=SimpleNamespace(store=store,recover_interrupted_jobs=Mock(),worker=SimpleNamespace(process_job=process))
    specialists=Specialists();monkeypatch.setattr(specialists,'creator',lambda *a,**k:service)
    specialists._pump(paths,service,SimpleNamespace())
    specialists._pump(paths,service,SimpleNamespace())
    try:
        assert completed.wait(6),'Queue did not drain without status queries'
        assert peak[0]==3 and len(set(done))==7
        service.recover_interrupted_jobs.assert_called_once()
    finally:
        specialists._stop_workers=True
        for worker in specialists._workers.values():worker.join(timeout=2)


@pytest.fixture
def batch_service(tmp_path,monkeypatch):
    monkeypatch.setenv('NATIVE3D_MODEL','offline');monkeypatch.setenv('NATIVE3D_API_KEY','offline')
    e=Engine();e.executable='unused'
    specialists=Specialists({'clean_view_gate':{'enabled':False},'front_yaw_picker':{'enabled':False}})
    monkeypatch.setattr(specialists,'_pump',lambda *a:None)
    service=SceneService(tmp_path,e,specialists);service.initialize('r')
    return service,e,specialists


def specs(n=6):
    return [{'asset_id':f'a{i}','description':f'asset {i}','size_wdh':[1,1,1],'idempotency_key':f'key{i}'} for i in range(n)]


def settle(service,receipt):
    p=service.paths('r');creator=service.specialists.creator(p,service.engine)
    record=read(Path(receipt['batch']['manifest_path']))
    for i,item in enumerate(record['items']):
        j=creator.store.load(item['job_id'])
        if i>=4:j.status='FAILED_FINAL';j.error_code='E_OFFLINE_FAILURE'
        else:
            path=p.root/'asset_jobs'/j.job_id/'candidate.blend';path.write_bytes(b'mock-candidate')
            preview=path.with_suffix('.png');Image.new('RGB',(40,40),(i*40,30,30)).save(preview)
            j.status='REVIEW_READY';j.revision=1
            j.revisions=[AssetRevision(revision=1,candidate_blend=str(path),preview_paths=[str(preview)],
                visual_verification=VisualVerificationReport(verdict='revise' if i==3 else 'pass'))]
            folder=p.root/'asset_jobs'/j.job_id/'generator/candidates/cand_001_image_to_3d'
            write(folder/'generation.json',{'candidate_id':'cand_001','mode':'image_to_3d','generated':{'provider':'offline'}})
        creator.store.save(j)
    return creator,record


def test_batch_all_items_idempotency_real_modes_images_and_partial_failure(batch_service):
    s,e,_=batch_service
    receipt=s.create_asset_batch('r',specs(),'batch')
    assert receipt['batch']['accepted_prototype_count']==6
    assert s.create_asset_batch('r',specs(),'batch')['batch']['batch_id']==receipt['batch']['batch_id']
    with pytest.raises(ValueError,match='different specification'):s.create_asset_batch('r',specs(5),'batch')
    creator,record=settle(s,receipt);bid=record['batch_id']
    result=s.await_asset_batch('r',bid,timeout_seconds=1)
    batch=result['batch']
    assert batch['generation_status']=='completed' and batch['counts']['failed']==2
    assert batch['counts']['visual_pass']==3 and batch['counts']['visual_revise']==1
    assert len(batch['items'])==6 and batch['items'][0]['actual_generation_mode']=='image_to_3d'
    assert batch['items'][3]['review_required'] and 'revise' not in batch['items'][3]['next_allowed_actions']
    assert sum(b.type=='image' for b in content(result))==1  # sheet only, not every preview
    assert batch['items'][0]['candidate_artifact_id']
    assert batch['items'][0]['evidence_artifact_ids']
    failed_review=s.review_asset_batch('r',bid,[{'job_id':record['items'][4]['job_id'],'action':'accept'}])
    assert not failed_review['ok'] and not failed_review['decisions'][0]['ok']
    assert Path(batch['manifest_path']).is_file()
    assert read(s.paths('r').state)['version']==0 and e.calls==0
    assert len([ev for ev in read(s.paths('r').state)['events'] if ev['kind']=='create_asset_batch'])==1


def test_wait_deadline_and_resume_preserve_pending_jobs(batch_service):
    s,_,_=batch_service;r=s.create_asset_batch('r',specs(1),'pending')
    path=Path(r['batch']['manifest_path']);record=read(path);record['deadline_epoch']=time.time()-1;write(path,record)
    result=s.await_asset_batch('r',record['batch_id'],timeout_seconds=0,include_previews=False)['batch']
    assert result['generation_status']=='partial' and result['counts']['pending']==1
    creator=s.specialists.creator(s.paths('r'),s.engine)
    assert creator.store.load(record['items'][0]['job_id']).status=='QUEUED'
    assert not result['scene_imported']


def test_batch_dimensions_return_public_wdh_not_internal_whd(batch_service):
    s,_,_=batch_service;items=specs(1);items[0]['size_wdh']=[.8,.4,1.6]
    r=s.create_asset_batch('r',items,'dimensions')
    result=s.get_asset_batch('r',r['batch']['batch_id'])['batch']['items'][0]
    assert result['size_wdh_m']==[.8,.4,1.6]
    assert result['size_source']=='requested_target_not_measurement'


@pytest.mark.parametrize('count',[4,7,12])
def test_completion_receipt_is_persisted_without_any_status_queries(batch_service,monkeypatch,count):
    s,_,sp=batch_service
    monkeypatch.setattr(sp,'_pump',Specialists._pump.__get__(sp))
    def process(paths,service,engine,jid,slot):
        j=service.store.load(jid);j.status='RUNNING';service.store.save(j)
        time.sleep(.12);j.status='REVIEW_READY';service.store.save(j);return j
    monkeypatch.setattr(sp,'_process_creator_job',process)
    r=s.create_asset_batch('r',specs(count),'background')
    completion=Path(r['batch']['manifest_path']).parent/'completion.json'
    try:
        until=time.monotonic()+10
        while not completion.is_file() and time.monotonic()<until:time.sleep(.02)
        assert completion.is_file()
        saved=read(completion)
        assert saved['status']=='completed' and saved['counts']['review_ready']==count and saved['counts']['pending']==0
    finally:
        sp._stop_workers=True
        for worker in sp._workers.values():worker.join(timeout=2)


def test_batch_import_one_version_idempotent_and_failure_atomic(batch_service,monkeypatch):
    s,e,specialists=batch_service
    monkeypatch.setattr(specialists,'import_code',lambda p,j,placement,engine:'import '+j)
    rows=[{'job_id':'one','placement':{'location':[0,0,0]}},{'job_id':'two','placement':{'location':[2,0,0]}}]
    result=s.import_asset_batch('r',rows,0,'import',addresses_issue_ids=['Irepair'])
    assert result['context']['current_version']==1 and e.calls==1
    assert s.import_asset_batch('r',rows,0,'import',addresses_issue_ids=['Irepair'])==result and e.calls==1
    assert read(s.paths('r').state)['events'][-1]['addresses_issue_ids']==['Irepair']
    with pytest.raises(ValueError,match='STALE'):s.import_asset_batch('r',rows,0,'new')
    monkeypatch.setattr(specialists,'import_code',lambda *a:'fail')
    before=s.paths('r').scene.read_bytes()
    failed=s.import_asset_batch('r',[{'job_id':'bad'}],1,'bad')
    assert not failed['ok'] and failed['scene_unchanged']
    assert s.paths('r').scene.read_bytes()==before and read(s.paths('r').state)['version']==1


def test_distinct_creator_backends_share_resource_scheduler(batch_service):
    s,_,sp=batch_service;p=s.paths('r')
    base=sp.creator(p,s.engine)
    slots=[sp.creator(p,s.engine,slot=i) for i in range(3)]
    assert len({id(x.worker.llm_runner.__self__.backend) for x in slots})==3
    assert all(x.scheduler is base.scheduler for x in slots)
    assert base.scheduler.config.max_concurrent_jobs==3


def test_persisted_run_usage_is_restored_and_checked():
    from assets.scheduler import AssetScheduler,SchedulerConfig
    scheduler=AssetScheduler(SchedulerConfig(run_max_llm_tokens=100))
    j=job();j.usage.llm_tokens=120
    scheduler.restore_run_usage([j])
    with pytest.raises(ToolFailure,match='run llm token budget'):scheduler.check_run_budget(j)


def test_mutation_receipt_does_not_inject_history_but_recovery_packet_preserves_it(batch_service):
    s,_,_=batch_service
    r=s.execute_code('r','chair','create',0,'one')
    assert 'builder_history' not in r['context']
    packet=read(Path(r['resume_packet_path']))
    assert packet['current_version']==1 and packet['paths']['builder_memory']
    assert s.get_context('r')['context']['builder_history']


def test_compiled_text_prompt_rejected_before_provider_call(tmp_path):
    sub=object.__new__(AssetSubagent);sub.replay_glb_path=None
    provider=SimpleNamespace(capabilities=lambda:[SimpleNamespace(name='text_to_3d',available=True)],generate=Mock())
    sub._fixture_forbidden_for_3d_gen=lambda *a:False
    sub._resolve_generation_provider=lambda *a:provider
    sub._candidates_root=lambda *a:tmp_path
    j=job();loop=_LoopState(workspace=SimpleNamespace())
    with pytest.raises(ToolFailure) as failure:
        sub._run_mesh_generation(j,loop,{'mode':'text_to_3d','provider':'hunyuan3d','prompt':'x'*1103},
            tool_name='text2mesh',round_idx=0,require_plan=False)
    assert failure.value.error.code=='E_PROMPT_TOO_LONG'
    assert j.usage.provider_calls==0
    provider.generate.assert_not_called()


def test_31_unknown_submission_never_reposts_or_switches_spec(tmp_path,monkeypatch):
    import requests
    from providers.hunyuan3d import Hunyuan3DGenerationProvider
    from providers.contracts import GenerationRequest
    provider=Hunyuan3DGenerationProvider(api_key='offline',output_dir=tmp_path)
    submit=Mock(side_effect=requests.Timeout('response missing'))
    monkeypatch.setattr(provider,'_client',lambda:SimpleNamespace(submit_text=submit))
    request=GenerationRequest(asset_id='a',display_name='a',description='a box',reference_type='text')
    with pytest.raises(requests.Timeout):provider.generate(request)
    assert provider._load_pending_task('a')['status']=='unknown'
    with pytest.raises(RuntimeError,match='E_PROVIDER_OUTCOME_UNKNOWN'):provider.generate(request)
    with pytest.raises(RuntimeError,match='E_PROVIDER_PENDING'):
        provider.generate(request.model_copy(update={'description':'changed description'}))
    submit.assert_called_once()


def test_unknown_mesh_result_is_not_an_image_failure():
    sub=object.__new__(AssetSubagent);sub.config=AssetSubagentConfig(sub_creator_fast=True)
    sub.store=SimpleNamespace(append_event=Mock(),save=Mock());sub._mark_fast_failed=Mock()
    sub._resolve_generation_provider=lambda _:SimpleNamespace(_load_pending_task=lambda _:{'status':'unknown'})
    result=sub._fast_after_generation(job(),_LoopState(workspace=SimpleNamespace()),
        ToolResult(ok=False,tool='reference_to_mesh',summary='submit timed out',error=ToolError.of('E_PROVIDER_FAILED','timeout')),round_idx=0)
    assert result.error.code=='E_PROVIDER_PENDING'
    assert result.data['fast_do_not_count'] and result.data['fast_fallback_allowed'] is False


def test_expired_creator_deadline_makes_no_image_post(tmp_path,monkeypatch):
    import requests
    from providers.tokenhub_image import TokenHubImageClient
    from native3d.execution_limits import local_deadline
    post=Mock(side_effect=AssertionError('No request after deadline'))
    monkeypatch.setattr(requests,'post',post)
    token=local_deadline.set(time.time()-1)
    try:
        with pytest.raises(TimeoutError):TokenHubImageClient('offline').generate(prompt='x',output_path=tmp_path/'image.png')
    finally:local_deadline.reset(token)
    post.assert_not_called()
    assert not (tmp_path/'image.png.metadata.json').exists()


def test_mcp_remains_responsive_during_batch_wait(batch_service,monkeypatch):
    from native3d.server import build_server
    s,_,_=batch_service;started=threading.Event();release=threading.Event()
    def slow(*a,**k):
        started.set();release.wait(2);return {'ok':True,'batch':{'generation_status':'completed'}}
    monkeypatch.setattr(s,'await_asset_batch',slow)
    async def run():
        server=build_server(s)
        pending=asyncio.create_task(server.call_tool('await_asset_batch',{'run_id':'r','batch_id':'unused'}))
        try:
            await asyncio.to_thread(started.wait,1)
            assert started.is_set()
            result=await asyncio.wait_for(server.call_tool('get_context',{'run_id':'r'}),timeout=1)
            assert result and not pending.done()
        finally:release.set();await pending
    asyncio.run(run())


@pytest.mark.skipif(not os.environ.get('NATIVE3D_TEST_BLENDER'),reason='Local Blender opt-in; no model/provider calls')
def test_real_blender_batch_import_bindings_and_atomic_failure(tmp_path,monkeypatch):
    from native3d.blender import BlenderEngine
    from native3d.storage import digest
    from assets.contracts import PublishRecord
    from assets.importer import build_import_bpy
    engine=BlenderEngine(os.environ['NATIVE3D_TEST_BLENDER'])
    empty=tmp_path/'empty.blend';engine.initialize(None,empty)
    source=tmp_path/'published.blend'
    engine.execute(empty,source,'''import bpy
for key in ('a','b'):
    col=bpy.data.collections.new('ASSET__'+key);bpy.context.scene.collection.children.link(col)
    bpy.ops.mesh.primitive_cube_add(size=1)
    obj=bpy.context.object;obj.name='mesh_'+key
    for old in list(obj.users_collection):old.objects.unlink(obj)
    col.objects.link(obj)
''')
    published={key:PublishRecord(asset_key=key,version_id='v1',blend_path=str(source),
        manifest_path='offline',provenance_path='offline',validation_path='offline',sha256=digest(source)) for key in ('a','b','bad')}
    def import_published(job_id,placement_hint,**fit):
        rec=published[job_id]
        code='raise RuntimeError("offline failure")' if job_id=='bad' else build_import_bpy(publish=rec,placement_hint=placement_hint,**fit)
        return code,rec
    specialist=Specialists();fake=SimpleNamespace(import_published=import_published,store=SimpleNamespace(job_dir=lambda jid:tmp_path/'jobs'/jid))
    monkeypatch.setattr(specialist,'creator',lambda *a,**k:fake)
    service=SceneService(tmp_path/'runs',engine,specialist);service.initialize('r')
    service.set_target_graph('r',{'inventory':[{'instance_id':key,'label':key,'category':'box'} for key in ('a','b')],'relations':[]})
    items=[{'job_id':key,'placement':{'location':[i*3,0,0]}} for i,key in enumerate(('a','b'))]
    bindings=[{'instance_id':key,'objects':[key,'mesh_'+key]} for key in ('a','b')]
    result=service.import_asset_batch('r',items,0,'batch',bindings)
    assert result['ok'],result
    state=read(service.paths('r').state)
    assert state['version']==1 and len(state['asset_bindings'])==2
    assert state['manifest']['objects']['a']['creator_job_id']=='a'
    assert state['manifest']['objects']['mesh_b']['creator_job_id']=='b'
    assert state['manifest']['objects']['b']['location'][0]==pytest.approx(3)
    before=digest(service.paths('r').scene)
    failed=service.import_asset_batch('r',[items[0],{'job_id':'bad','placement':{'location':[0,0,0]}}],1,'bad')
    assert not failed['ok'] and failed['scene_unchanged']
    assert digest(service.paths('r').scene)==before and read(service.paths('r').state)['version']==1
