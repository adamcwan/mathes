"""No external model calls: staged orchestration and evidence correctness."""
import copy
import asyncio
import time
from pathlib import Path
import numpy as np
import pytest
from native3d.storage import read,write,digest
from native3d.server import build_server
from native3d.staged_tasks import PROTOCOL
from native3d.perception_contract import ScenePerception
from test_native_tasks import native,coverage
from test_perception_contract import scene


@pytest.fixture
def staged(native,monkeypatch):
    service,tasks=native;tasks.config['specialist_workflow']=PROTOCOL
    def unavailable(*args):return {'status':'partial','objects':[],'limitations':['Mock unavailable geometry; no inference.']}
    monkeypatch.setattr(tasks,'_reference_pipeline',unavailable)
    return service,tasks


def stages(t):
    data=scene();c=t.begin_perception('case');tid=c['task_id']
    assert any(a['kind']=='reference_image' for a in c['artifacts'])
    c=t.submit_perception_stage('case',tid,'inventory',0,result={'inventory':data['inventory']})
    assert c['workflow']['stage']=='graph'
    c=t.submit_perception_stage('case',tid,'graph',1,result={'relations':data['relations'],'layout_groups':[]})
    c=t.await_specialist_result('case',tid,5)
    assert c['workflow']['stage']=='layout' and c['geometry']['status']=='partial'
    c=t.submit_perception_stage('case',tid,'layout',2,result=data)
    c=t.await_specialist_result('case',tid,5)
    assert c['workflow']['stage']=='review' and c['job_status']=='completed'
    data['geometry_review']={'reason':'Mock geometry unavailable; use visual estimate.'}
    data['refinement_review']={'selection':'original','reason':'Keep visual estimate','refine_job_id':c['refinement']['job_id'],'inspected_bev':True}
    return tid,data,c


def test_staged_perception_order_idempotence_unknown_geometry_and_compat(staged):
    service,t=staged;tid,data,c=stages(t)
    assert len(c['artifacts'])==2
    assert all(Path(a['path']).exists() for a in c['artifacts'])
    folder,task=t._task('case',tid)
    assert len(task['refinements'])==1
    result=t.submit_perception('case',tid,result=data,result_detail='full')
    assert result['submission_accepted'] and result['result']['refinement_status']=='rejected'
    ScenePerception.model_validate({k:v for k,v in result['result'].items() if k in ScenePerception.model_fields})
    assert t.submit_perception('case',tid,result=data)['submission_accepted']


def test_stage_rejects_wrong_order_duplicate_ids_bad_graph_and_revision(staged):
    s,t=staged;tid=t.begin_perception('case')['task_id'];data=scene()
    with pytest.raises(ValueError,match='E_STAGE_ORDER'):t.submit_perception_stage('case',tid,'layout',0,result=data)
    with pytest.raises(ValueError):t.submit_perception_stage('case',tid,'inventory',0,result={'inventory':data['inventory']*2})
    c=t.submit_perception_stage('case',tid,'inventory',0,result={'inventory':data['inventory']})
    assert t.submit_perception_stage('case',tid,'inventory',0,result={'inventory':data['inventory']})['workflow']==c['workflow']
    with pytest.raises(ValueError,match='E_STAGE_REVISION'):t.submit_perception_stage('case',tid,'graph',0,result={'relations':[]})
    with pytest.raises(ValueError,match='E_GRAPH'):t.submit_perception_stage('case',tid,'graph',1,result={'relations':[{'subject':'book','target':'unknown','relation':'on','confidence':1}]})
    with pytest.raises(ValueError,match='E_STAGE_ORDER'):t.submit_perception('case',tid,result=data)


def test_restart_recovers_stage_job_link_window(staged,monkeypatch):
    s,t=staged;tid=t.begin_perception('case')['task_id'];d=scene()
    t.submit_perception_stage('case',tid,'inventory',0,result={'inventory':d['inventory']})
    original=t._queue
    def crash(*args,**kwargs):raise RuntimeError('simulated crash after stage commit')
    monkeypatch.setattr(t,'_queue',crash)
    with pytest.raises(RuntimeError):t.submit_perception_stage('case',tid,'graph',1,result={'relations':d['relations']})
    monkeypatch.setattr(t,'_queue',original)
    card=t.await_specialist_result('case',tid,5)
    assert card['workflow']['stage']=='layout'
    assert len([j for j in t._task('case',tid)[1]['jobs'].values() if j['action']=='workflow_reference'])==1


def test_unknown_host_contact_is_frozen_and_groups_forwarded(staged,monkeypatch):
    s,t=staged;seen={}
    from native3d import refinement
    original=refinement.refine
    def capture(**args):seen.update(args);return original(**args)
    monkeypatch.setattr(refinement,'refine',capture)
    tid,d,c=stages(t)
    r=read(Path(c['result_path']))
    book=next(x for x in r['refined_estimates'] if x['instance_id']=='book')
    assert book['position_xyz']==[0,0,.75]
    assert any(e['subject']=='book' and e['relation']=='supported_by' for e in seen['edges'])
    assert seen['parents']['book']=='table' and not seen.get('fixed_ids')
    assert 'groups' in seen
    from native3d.refinement import request_from_graph
    graph=scene();graph['layout_groups']=[{'type':'row','members':['table','book']}]
    assert request_from_graph(graph)[0]['groups']==graph['layout_groups']


def test_staged_verification_one_submit_no_visual_record_handoff(staged,monkeypatch):
    s,t=staged
    def checks(folder,task,out,selected):return {'status':'completed','branches':{b:{'status':'completed','issues':[]} for b in selected}}
    monkeypatch.setattr(t,'_checks',checks)
    tid=t.begin_verification('case',0)['task_id']
    initial=t.await_specialist_result('case',tid,5)
    assert len(initial['artifacts'])==2
    t.prepare_verification('case',tid,regions=[{'reference_bbox':[0,0,.5,1]}])
    card=t.await_specialist_result('case',tid,5)
    assert card['workflow']['stage']=='adjudicate'
    assert card['branches']['physics']['status']=='completed'
    crop=t.crop_verification_pairs('case',tid,[{'reference_bbox':[0,0,1,1]}])
    result=t.submit_verification('case',tid,card['candidate_revision'],result={'status':'completed','summary':'Synthetic checked',
        'issues':[],'candidate_decisions':[],
        'visual_observation':{'findings':[{'description':'Synthetic shape mismatch','objects':['book'],'kind':'visual_shape','severity':'major','confidence':.8,
            'evidence_ids':crop['evidence_ids'],'measurement':{'predicate':'major_shape'}}],
            'coverage':coverage(),'evidence_ids':crop['evidence_ids']}})
    assert result['submission_accepted'] and result['report']['status']=='completed'
    assert result['report']['issue_count']==1
    assert len(read(s.paths('case').state)['reports'])==1


def test_verifier_brief_has_logical_id_index(staged):
    s,t=staged;card=t.begin_verification('case',0)
    assert {i['instance_id'] for i in card['asset_index']}=={'book','table'}
    t.await_specialist_result('case',card['task_id'],5)


def test_invalid_cameras_fail_before_work_and_requested_only_is_enforced(staged):
    s,t=staged;tid=t.begin_verification('case',0,view_policy='requested_only')['task_id']
    t.await_specialist_result('case',tid,5)
    with pytest.raises(ValueError,match='Additional views'):t.prepare_verification('case',tid,views=[{'mode':'existing','camera_id':'Camera'}])
    with pytest.raises(ValueError):t.prepare_verification('case',tid,regions=[{'reference_bbox':[.8,0,.2,1]}])


def test_missing_numeric_branch_is_partial(staged,monkeypatch):
    s,t=staged
    monkeypatch.setattr(t,'_checks',lambda folder,task,out,checks:{'status':'completed','branches':{b:{'status':'failed' if b=='geometry3d' else 'completed','issues':[]} for b in checks}})
    tid=t.begin_verification('case',0)['task_id'];t.await_specialist_result('case',tid,5);t.prepare_verification('case',tid)
    card=t.await_specialist_result('case',tid,5)
    final=t.submit_verification('case',tid,card['candidate_revision'],result={'status':'completed','summary':'partial evidence','issues':[],'candidate_decisions':[],
        'visual_observation':{'findings':[],'coverage':coverage(),'evidence_ids':card['paired_evidence_ids']}})
    assert final['report']['status']=='partial'


def test_default_staged_tool_discovery_hides_low_level_calls(staged):
    s,t=staged
    async def names():return {x.name for x in await build_server(s).list_tools()}
    discovered=asyncio.run(names())
    assert {'submit_perception_stage','prepare_verification','await_specialist_result','crop_verification_pairs'}.issubset(discovered)
    assert not {'detect_reference_objects','segment_reference_objects','estimate_reference_geometry','refine_layout','run_scene_checks','get_specialist_task'}.intersection(discovered)


def test_reference_geometry_never_claims_metric_scale(tmp_path):
    from PIL import Image
    from native3d.reference_geometry import interpret_reference
    yy,xx=np.mgrid[:30,:30];points=np.stack([xx/30,np.ones_like(xx),yy/30+1],axis=-1).astype(float)
    np.savez(tmp_path/'g.npz',points_camera=points,confidence=np.ones((30,30)))
    Image.new('L',(30,30),255).save(tmp_path/'m.png')
    g={'inventory':[{'instance_id':'floor','category':'floor','role':'shell'}]}
    out=interpret_reference(g,{'status':'completed','geometry_path':str(tmp_path/'g.npz')},{'detections':[{'instance_id':'floor','mask_path':str(tmp_path/'m.png')}]})
    assert out['scale_status']=='unknown_single_view'
    assert 'metres' not in out['coordinate_frame']


def test_graph_contradiction_and_invalid_view_are_rejected(staged):
    s,t=staged;tid=t.begin_perception('case')['task_id'];d=scene()
    t.submit_perception_stage('case',tid,'inventory',0,result={'inventory':d['inventory']})
    with pytest.raises(ValueError,match='CONTRADICTION'):
        t.submit_perception_stage('case',tid,'graph',1,result={'relations':[{'subject':'book','target':'table','relation':r,'confidence':.9} for r in ['above','below']]})
    vid=t.begin_verification('case',0)['task_id'];t.await_specialist_result('case',vid,5)
    with pytest.raises(ValueError,match='Unknown camera'):t.prepare_verification('case',vid,views=[{'mode':'existing','camera_id':'missing'}])


def test_final_layout_patch_gets_diagnostics_without_second_refine(staged):
    s,t=staged;tid,d,c=stages(t);d['estimated_layout'][1]['position_xyz'][0]+=.01
    result=t.submit_perception('case',tid,result=d,result_detail='full')
    assert 'book' in result['result']['layout_diagnostics']['checked_changed_instances']
    assert len(t._task('case',tid)[1]['refinements'])==1


def test_staged_stale_snapshot_cannot_verify_current(staged,monkeypatch):
    s,t=staged
    monkeypatch.setattr(t,'_checks',lambda folder,task,out,checks:{'status':'completed','branches':{b:{'status':'completed','issues':[]} for b in checks}})
    tid=t.begin_verification('case',0)['task_id'];t.await_specialist_result('case',tid,5);t.prepare_verification('case',tid)
    c=t.await_specialist_result('case',tid,5)
    s.execute_code('case','table','parallel edit',0,'staged-parallel')
    r=t.submit_verification('case',tid,c['candidate_revision'],result={'status':'completed','summary':'old snapshot','issues':[],'candidate_decisions':[],
        'visual_observation':{'findings':[],'coverage':coverage(),'evidence_ids':c['paired_evidence_ids']}})
    assert r['report']['stale'] and read(s.paths('case').state)['latest_full_verified'] is None


def test_final_submission_reports_duplicate_decisions(staged,monkeypatch):
    s,t=staged;tid=t.begin_verification('case',0)['task_id'];t.await_specialist_result('case',tid,5)
    folder,task=t._task('case',tid);task['workflow']['stage']='adjudicate';write(folder/'session.json',task)
    revision=t._candidates(task)[2]
    with pytest.raises(ValueError,match='Duplicate candidate'):
        t.submit_verification('case',tid,revision,result={'candidate_decisions':[{'issue_id':'duplicate'}]*2})


def test_numeric_keep_without_explicit_repair_stays_review():
    from native3d.verification import enforce_candidate_review
    candidate={'issue_id':'a','kind':'physics_penetration','description':'Measured contact','objects':['table'],'severity':'major','status':'open','actionability':'repair','measurement':{},'evidence_ids':[]}
    raw={'status':'completed','issues':[{**candidate,'status':'needs_review','actionability':'review'}],
         'candidate_decisions':[{'issue_id':'a','decision':'keep','reason':'Keep as contact review'}]}
    out=enforce_candidate_review(raw,[candidate],{})
    assert out['issues'][0]['actionability']=='review' and out['issues'][0]['status']=='needs_review'
    raw['issues'][0]['actionability']='repair';candidate['actionability']='diagnostic'
    assert enforce_candidate_review(raw,[candidate],{})['issues'][0]['actionability']=='diagnostic'


def test_unified_submission_retains_numeric_contact_as_review(staged,monkeypatch):
    from native3d.scene_contract import finding
    s,t=staged
    candidate=finding('physics_penetration',['table','book'],'Contact needs interpretation',['physics'],.9,identity='penetration')
    monkeypatch.setattr(t,'_checks',lambda folder,task,out,checks:{'status':'completed','branches':{b:{'status':'completed','issues':[candidate] if b=='physics' else []} for b in checks}})
    tid=t.begin_verification('case',0)['task_id'];t.await_specialist_result('case',tid,5);t.prepare_verification('case',tid)
    c=t.await_specialist_result('case',tid,5)
    result=t.submit_verification('case',tid,c['candidate_revision'],result={'status':'completed','summary':'Review measured contact','issues':[],
        'candidate_decisions':[{'issue_id':c['candidate_ids'][0],'decision':'keep','reason':'Contact may be intended; review.'}],
        'visual_observation':{'findings':[],'coverage':coverage(),'evidence_ids':c['paired_evidence_ids']}})
    report=read(Path(result['report']['full_report_path']))
    assert report['issues'][0]['actionability']=='review' and report['issues'][0]['status']=='needs_review'


def test_repeat_group_crop_review_and_inventory_additions_precede_graph(staged):
    s,t=staged;items=[scene()['inventory'][0]]
    for i in range(3):items.append({'instance_id':f'book{i}','label':f'book {i}','category':'book','role':'child','parent_id':'table','reference_bbox_xyxy':[i*.2,0,i*.2+.1,.5]})
    tid=t.begin_perception('case')['task_id']
    c=t.submit_perception_stage('case',tid,'inventory',0,result={'inventory':items})
    assert len(c['inventory_review_regions'])==1 and len(c['artifacts'])==1
    with pytest.raises(ValueError,match='E_INVENTORY_REVIEW'):t.submit_perception_stage('case',tid,'graph',1,result={'relations':[]})
    review=c['inventory_review_regions'][0]
    data={'relations':[],'inventory_review':[{'review_id':review['review_id'],'status':'checked','observed_count':4,'reason':'Synthetic extra book observed'}],
          'inventory_additions':[{'instance_id':'book3','label':'fourth book','category':'book','role':'child','parent_id':'table'}]}
    t.submit_perception_stage('case',tid,'graph',1,result=data);t.await_specialist_result('case',tid,5)
    accepted=read(t._path('case',tid)/'stages/graph.json')
    assert len(accepted['inventory'])==5 and accepted['inventory_review'][0]['observed_count']==4
    assert accepted['count_constraints'][0]['expected_count']==4


def test_failed_official_render_cannot_create_current_image_evidence(staged,monkeypatch):
    s,t=staged
    monkeypatch.setattr(s.engine,'render',lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('render failed')))
    tid=t.begin_verification('case',0)['task_id'];card=t.await_specialist_result('case',tid,5)
    assert len(card['artifacts'])==1
    task=t._task('case',tid)[1]
    assert all('current' not in e.get('roles',[]) for e in task['evidence'].values())
    with pytest.raises(ValueError,match='reference AND current'):
        t.record_visual_findings('case',tid,[],coverage(),list(task['evidence']))
