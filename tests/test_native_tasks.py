import asyncio
import copy
import json
import time
from types import SimpleNamespace
import pytest
from PIL import Image
from native3d.native_tasks import NativeTasks,VISUAL_DIMENSIONS
from native3d.service import SceneService
from native3d.storage import read,write,digest
from native3d.server import build_server
from native3d.issue_protocol import merge_candidates
from native3d.verification import adjudication_schema
from native3d.specialists import Assessment
from test_service import Engine
from test_perception_contract import scene

@pytest.fixture
def native(tmp_path):
    ref=tmp_path/'reference.png';Image.new('RGB',(40,30),'white').save(ref)
    cfg={'specialist_execution':'host_native','verification':{'mode':'four_way'}}
    specialists=SimpleNamespace(config=cfg,verify=lambda *a:pytest.fail('API loop must never run'),perceive=lambda *a:pytest.fail('API loop must never run'))
    service=SceneService(tmp_path/'runs',Engine(),specialists)
    service.initialize('case','test',str(ref))
    p=service.paths('case');s=read(p.state)
    s.update(target_graph=scene(),graph_version=1,asset_bindings=[{'instance_id':'table','objects':[]},{'instance_id':'book','objects':[]}])
    s['calibration']={'accepted_camera':s['manifest']['cameras']['Camera'],'reference_sha256':digest(Path(s['reference_image'])),
                      'graph_version':1,'anchor_records':{},'fitted_instances':[]}
    service._save(p,s)
    tasks=NativeTasks(service)
    yield service,tasks
    tasks.pool.shutdown(wait=True)

from pathlib import Path


def test_selected_evidence_jobs_wait_without_submitting_expert(native):
    s,t=native;tid=t.begin_perception('case')['task_id']
    ids=[t.inspect_reference('case',tid,bbox)['job_id'] for bbox in (None,[0,0,.5,.5])]
    card=t.await_specialist_jobs('case',tid,ids,timeout_seconds=5)
    assert card['jobs_settled'] and card['status']=='active'
    assert len(card['jobs'])==2 and all(j['status']=='completed' for j in card['jobs'])
    assert t.get_specialist_task('case',tid,ids[0])['full_result_path']
    with pytest.raises(ValueError,match='Unknown evidence'):t.await_specialist_jobs('case',tid,['unknown'],0)

def wait(tasks,tid,job):
    result=tasks.get_specialist_task('case',tid,job,wait_seconds=5)
    assert result['jobs'][0]['status']=='completed',result
    return result

def coverage():
    return {k:{'status':'checked','reference_observation':'Viewed reference','current_observation':'Viewed current'} for k in VISUAL_DIMENSIONS}

def rendered(tasks,tid):
    ref=tasks.inspect_reference('case',tid);ref=wait(tasks,tid,ref['job_id'])
    current=tasks.render_verification_view('case',tid);current=wait(tasks,tid,current['job_id'])
    return ref,current

def submit_empty(tasks,tid):
    brief=tasks.inspect_verification_evidence('case',tid)
    return tasks.submit_verification('case',tid,brief['candidate_revision'],result={'status':'completed','summary':'checked','issues':[],
        'candidate_decisions':[{'issue_id':i,'decision':'reject','reason':'reviewed synthetic fixture'} for i in brief['candidate_ids']]})

def test_perception_independent_order_skip_refine_compatibility(native):
    s,t=native;task=t.begin_perception('case');tid=task['task_id']
    assert 'target_graph' not in task and 'result' not in task
    wait(t,tid,t.preview_layout('case',tid,scene())['job_id'])
    wait(t,tid,t.inspect_reference('case',tid,[0,0,.5,1])['job_id'])
    assert not s.finish('case','premature')['ok']
    result=t.submit_perception('case',tid,result=scene())
    assert result['result']['refinement_status']=='not_requested' and result['result']['layout_review']['status']=='ready'
    assert result['result']['usage']['model_calls'] is None
    assert t.submit_perception('case',tid,result=scene())==result
    assert len(read(s.paths('case').state)['perception_reports'])==1


def test_expired_interrupted_job_allows_partial_submission(native):
    s,t=native;tid=t.begin_perception('case')['task_id']
    folder,task=t._task('case',tid)
    task['deadline_epoch']=time.time()-1
    task['jobs']['orphan']={'job_id':'orphan','action':'reference','args':{},'status':'running'}
    write(folder/'session.json',task)
    data=scene();data['status']='partial'
    result=t.submit_perception('case',tid,result=data)
    assert result['result']['status']=='partial'
    assert result['submission_accepted'] and result['task_status']=='submitted' and not result['ok']
    assert read(folder/'session.json')['jobs']['orphan']['status']=='failed'


def test_explicit_sam_boxes_preserve_reference_identity(native,monkeypatch):
    s,t=native;tid=t.begin_perception('case')['task_id'];seen=[]
    def fake(mode,req,config):
        seen.append(req)
        return {'status':'completed','detections':[]}
    monkeypatch.setattr('native3d.reference.run_model',fake)
    wait(t,tid,t.segment_reference_objects('case',tid,boxes=[{'instance_id':'book','label':'book','bbox_xyxy':[0,0,.5,1]}])['job_id'])
    box=seen[0]['boxes'][0]
    assert box['target_instance_id']=='book' and box['bbox_xyxy']==[0,0,20,30] and box['score']>.5


def test_failed_local_job_retry_is_explicit_bounded_and_archived(native,monkeypatch):
    s,t=native;tid=t.begin_perception('case')['task_id'];original=t._compute;calls=[]
    def once(*args):
        calls.append(1)
        if len(calls)==1:raise OSError('temporary local failure')
        return original(*args)
    monkeypatch.setattr(t,'_compute',once)
    job=t.inspect_reference('case',tid)['job_id']
    first=t.get_specialist_task('case',tid,job,wait_seconds=5)
    assert first['jobs'][0]['status']=='failed'
    assert t.inspect_reference('case',tid)['job_id']==job and len(calls)==1
    t.get_specialist_task('case',tid,job,retry_failed=True)
    assert wait(t,tid,job)['jobs'][0]['attempts']==2
    folder,task=t._task('case',tid)
    archive=Path(task['jobs'][job]['attempt_history'][0]['result_path'])
    assert read(archive)['error']=='temporary local failure'
    old_receipt=task['evidence'][first['evidence_id']]
    assert any(task['artifacts'][a]['path']==str(archive) for a in old_receipt['artifact_ids'])
    with pytest.raises(ValueError,match='Only failed'):t.get_specialist_task('case',tid,job,retry_failed=True)


def test_recover_committed_perception_without_duplicate_record(native):
    s,t=native;tid=t.begin_perception('case')['task_id']
    t.submit_perception('case',tid,result=scene())
    folder,task=t._task('case',tid);task['status']='active';task.pop('submission_result');write(folder/'session.json',task)
    assert t.submit_perception('case',tid,result={})['ok']
    assert len(read(s.paths('case').state)['perception_reports'])==1


def test_recover_committed_verification_without_duplicate_observation(native,monkeypatch):
    s,t=native;tid=t.begin_verification('case',0)['task_id']
    task=t._task('case',tid)[1];task['branches']={b:{'status':'completed','issues':[]} for b in ('geometry3d','physics','semantic','visual')}
    folder=t._path('case',tid);write(folder/'session.json',task)
    submit_empty(t,tid)
    task=read(folder/'session.json');task['status']='active';task.pop('submission_result');write(folder/'session.json',task)
    result=t.submit_verification('case',tid,'ignored-after-commit',result={})
    assert result['report']['status']=='completed'
    assert len(read(s.paths('case').state)['reports'])==1


def test_atomic_metadata_under_long_windows_directory(tmp_path):
    base=tmp_path
    while len(str(base.resolve()))<205:base=base/('directory_'+str(len(str(base))))
    target=base/'request.json'
    write(target,{'long_path':True})
    assert read(target)=={'long_path':True}


def test_diagnostic_budget_counts_cameras_not_resolutions(native,monkeypatch):
    s,t=native;tid=t.begin_verification('case',0,max_views=1)['task_id']
    monkeypatch.setattr(t,'_start_job',lambda *a:None)
    view={'mode':'existing','camera_id':'Camera'}
    t.render_verification_view('case',tid,view,resolution=512)
    t.render_verification_view('case',tid,view,resolution=1024)
    with pytest.raises(ValueError,match='budget exhausted'):
        t.render_verification_view('case',tid,{'mode':'exact','position':[0,-2,1],'look_at':[0,0,0]})


def test_local_gpu_wait_and_inference_share_task_deadline(tmp_path,monkeypatch):
    import contextlib,sys
    from native3d.reference import run_model
    from native3d.execution_limits import local_deadline
    monkeypatch.setenv('NATIVE3D_RUNS_ROOT',str(tmp_path/'runs'))
    clock=[100.];timeouts={}
    monkeypatch.setattr('native3d.execution_limits.time.time',lambda:clock[0])
    @contextlib.contextmanager
    def resource(path,timeout):
        timeouts['lock']=timeout;clock[0]+=3;yield
    def compute(*args,**kwargs):
        timeouts['inference']=kwargs['timeout'];write(tmp_path/'result.json',{'status':'completed'})
        return SimpleNamespace(stdout='',stderr='')
    monkeypatch.setattr('native3d.reference.locked',resource)
    monkeypatch.setattr('native3d.reference.subprocess.run',compute)
    token=local_deadline.set(110.)
    try:
        run_model('vggt',{'out':str(tmp_path),'image':'unused'}, {'local_models':{'vggt_python':sys.executable}})
    finally:local_deadline.reset(token)
    assert timeouts=={'lock':10.,'inference':7.}

def test_no_submission_and_refinement_claim_cannot_finish(native):
    s,t=native;tid=t.begin_perception('case')['task_id'];raw=scene()
    raw['estimated_layout'][0]['source']='vlm_refined'
    with pytest.raises(ValueError,match='no actual tool evidence'):t.submit_perception('case',tid,result=raw)
    assert t.get_specialist_task('case',tid)['status']=='active'
    assert not s.finish('case','finished in prose')['ok']

def test_verifier_empty_candidates_full_and_no_infinite_api(native,monkeypatch):
    s,t=native;tid=t.begin_verification('case',0)['task_id']
    def checks(*args):return {'status':'completed','branches':{k:{'status':'completed','issues':[]} for k in args[-1]}}
    monkeypatch.setattr(t,'_checks',checks)
    # Native agent chooses numeric checks before looking at images.
    wait(t,tid,t._queue('case',tid,'checks',{'checks':['semantic','physics','geometry3d']})['job_id'])
    ref,current=rendered(t,tid)
    t.record_visual_findings('case',tid,[],coverage(),[ref['evidence_id'],current['evidence_id']])
    result=submit_empty(t,tid)
    assert result['report']['status']=='completed' and not result['report']['stale']
    assert s.finish('case','explicitly checked')['ok']
    assert result['report']['usage']['model_calls'] is None

def test_visual_scope_camera_and_incomplete_guards(native):
    s,t=native;tid=t.begin_verification('case',0,view_policy='requested_only',max_views=0)['task_id']
    with pytest.raises(ValueError,match='Additional'):t.render_verification_view('case',tid,{'mode':'existing','camera_id':'Camera'})
    ref,current=rendered(t,tid)
    with pytest.raises(ValueError,match='reference AND current'):t.record_visual_findings('case',tid,[],coverage(),[ref['evidence_id']])
    t.record_visual_findings('case',tid,[],coverage(),[ref['evidence_id'],current['evidence_id']])
    assert submit_empty(t,tid)['report']['status']=='partial'
    assert not s.finish('case','not full')['ok']

def test_stale_snapshot_never_closes_or_marks_current(native,monkeypatch):
    s,t=native;tid=t.begin_verification('case',0)['task_id']
    monkeypatch.setattr(t,'_checks',lambda *a:{'status':'completed','branches':{k:{'status':'completed','issues':[]} for k in a[-1]}})
    ref,current=rendered(t,tid)
    t.record_visual_findings('case',tid,[],coverage(),[ref['evidence_id'],current['evidence_id']])
    wait(t,tid,t._queue('case',tid,'checks',{'checks':['physics','semantic','geometry3d']})['job_id'])
    s.execute_code('case','table','parallel edit',0,'parallel')
    result=submit_empty(t,tid)
    assert result['report']['stale'] and read(s.paths('case').state)['latest_full_verified'] is None

def test_resume_jobs_and_submission_path_boundaries(native):
    s,t=native;tid=t.begin_perception('case')['task_id']
    folder=t._path('case',tid);task=read(folder/'session.json')
    task['jobs']['lost']={'job_id':'lost','action':'reference','args':{'bbox_xyxy':None},'status':'running'};write(folder/'session.json',task)
    assert wait(t,tid,'lost')['result']['status']=='completed'
    outside=folder.parent/'outside.json';write(outside,scene())
    with pytest.raises(ValueError):t.submit_perception('case',tid,result_path=str(outside))
    write(folder/'submission.json',scene())
    assert t.submit_perception('case',tid,result_path=str(folder/'submission.json'))['ok']

def test_duplicate_historical_identity_schema_is_satisfiable():
    history=[{'issue_id':'old','kind':'visual','objects':['floor'],'measurement':{'predicate':'appearance'}}]
    rows=[{'issue_id':'old','kind':'visual','objects':['floor'],'measurement':{'predicate':'appearance'}},
          {'issue_id':'old','kind':'visual','objects':['floor','wall'],'measurement':{'predicate':'appearance'}}]
    candidates,_=merge_candidates(rows,history)
    assert len(candidates)==1 and set(candidates[0]['objects'])=={'floor','wall'}
    schema=adjudication_schema(Assessment,['old','old'])
    assert schema['properties']['candidate_decisions']['minItems']==1

def test_async_mcp_tools_do_not_block_connection(native,monkeypatch):
    s,t=native;mcp=build_server(s)
    original=s.get_context
    def slow(*a,**kw):time.sleep(.3);return original(*a,**kw)
    monkeypatch.setattr(s,'get_context',slow)
    async def check():
        names={x.name for x in await mcp.list_tools()}
        assert 'begin_perception' in names and 'verify_scene' not in names and 'perceive_scene' not in names
        call=asyncio.create_task(mcp.call_tool('get_context',{'run_id':'case'}))
        start=time.monotonic();await asyncio.sleep(.04)
        assert time.monotonic()-start<.2 and not call.done()
        await call
    asyncio.run(check())
