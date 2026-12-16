"""Regressions for incorrect predicates, adjudication loss and cross-round evidence."""
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
from native3d import memory
from native3d.geometry import semantic_checks,physics_checks
from native3d.geometry_verifier import wall_angle_findings
from native3d.issue_protocol import merge_candidates,compact_graph
from native3d.verification import enforce_candidate_review,verify_four_way
from native3d.scene_contract import finding,validate_bindings,current_front
from native3d.specialists import Specialists
from native3d.execution_limits import local_deadline,remaining_timeout
from test_service import Engine,Verifier,MANIFEST
from native3d.service import SceneService
from native3d.storage import read,write

CAM={'position':[0,-10,10],'look_at':[0,0,0],'up':[0,0,1],'lens_mm':50}


def support(kind='physics_support_gap',gap=.06):
    return finding(kind,['tray','table'],'contact mismatch',['physics' if kind.startswith('physics') else 'semantic'],
                   identity='on',measurement={'gap_m':gap,'relation':'on'})


def report(issues,verification_id='V1',**kwargs):
    return dict(status='completed',verified_version=1,verification_id=verification_id,scope='scene',issues=issues,**kwargs)


def test_cross_branch_dedup_preserves_old_id_and_repair_attempts():
    p=support();s=support('semantic_relation')
    candidates,aliases=merge_candidates([p,s],[p]);merged=candidates[0]
    assert len(candidates)==1 and merged['issue_id']==p['issue_id'] and set(merged['evidence_ids'])=={'physics','semantic'}
    assert len(merged['source_findings'])==2 and aliases[s['issue_id']]==p['issue_id']
    state={'version':1,'events':[{'addresses_issue_ids':[s['issue_id']]}],'issues':{}}
    memory.apply_report(state,report([merged,merged]));memory.apply_report(state,report([merged]))
    row=memory.context(state)['recommendations'][0]
    assert len(state['issues'][p['issue_id']]['observations'])==1
    assert row['ranking_reasons']['repair_attempts']==1


def test_duplicate_legacy_issues_migrate_without_double_counting_observations():
    p=support();s=support('semantic_relation');state={'version':1,'events':[],'issues':{}}
    # Simulate the pre-migration state containing two issues from one observation.
    state['issues']={i['issue_id']:{**i,'observations':[{'version':1,'verification_id':'V0','status':'open'}]} for i in [p,s]}
    merged,_=merge_candidates([p,s],list(state['issues'].values()))
    memory.apply_report(state,report(merged))
    assert len(state['issues'])==1
    assert len(next(iter(state['issues'].values()))['observations'])==2


def test_support_identity_is_directional_and_not_all_errors_on_same_object():
    p=support();r=copy.deepcopy(p);r.update(issue_id='reverse',objects=['table','tray'])
    q=finding('physics_penetration',['tray','table'],'penetration',['physics'],identity='penetration')
    assert len(merge_candidates([p,r,q])[0])==3


@pytest.mark.parametrize('decision',[None,{'decision':'keep','reason':''},{'decision':'banana','reason':'x'}])
def test_completed_submission_cannot_drop_unreviewed_candidate(decision):
    p=support();result={'status':'completed','issues':[]}
    if decision:result['candidate_decisions']=[dict(issue_id=p['issue_id'],**decision)]
    result=enforce_candidate_review(result,[p],{})
    assert result['status']=='partial' and result['issues'][0]['status']=='needs_review'
    assert result['unreviewed_candidate_ids']==[p['issue_id']]


def test_explicit_rejection_requires_reason_and_kept_rejection_conflicts():
    p=support();decision={'issue_id':p['issue_id'],'decision':'reject','reason':'Support was misidentified in the reference.'}
    result=enforce_candidate_review({'status':'completed','issues':[],'candidate_decisions':[decision]},[p],{})
    assert result['status']=='completed' and not result['issues']
    conflict=enforce_candidate_review({'status':'completed','issues':[p],'candidate_decisions':[decision]},[p],{})
    assert conflict['status']=='partial'


def test_model_cannot_promote_unreliable_metric_candidate_to_executable_repair():
    p={**support(),'actionability':'diagnostic','measurement':{'registration_status':'unreliable'}}
    result=enforce_candidate_review({'status':'completed','issues':[{**p,'actionability':'repair'}],
        'candidate_decisions':[{'issue_id':p['issue_id'],'decision':'keep','reason':'Anomaly region worth checking.'}]},[p],{})
    assert result['issues'][0]['actionability']=='diagnostic'


def test_absent_or_wrong_positive_measurement_cannot_resolve_but_contact_can():
    p=support();state={'version':1,'issues':{p['issue_id']:p},'events':[]}
    close={**p,'status':'resolved'}
    for contacts in [[],[{'subject':'other','target':'table','relation':'on','gap_m':.001}],
                     [{'subject':'tray','target':'table','relation':'on','gap_m':.06}]]:
        memory.apply_report(state,report([close],branches={'physics':{'supports':contacts}}))
        assert state['issues'][p['issue_id']]['status']=='open'
    memory.apply_report(state,report([close],branches={'physics':{'supports':[{'subject':'tray','target':'table','relation':'on','gap_m':.0038,'support_contact_valid':True}]}}))
    assert state['issues'][p['issue_id']]['status']=='resolved'
    assert state['issues'][p['issue_id']]['resolution_evidence']['measurement']['gap_m']==.0038
    # Re-delivering the old observation from that same verification is idempotent.
    memory.apply_report(state,report([p]))
    assert state['issues'][p['issue_id']]['status']=='resolved'


def test_graph_change_is_not_repair_success_and_partial_cannot_close():
    p={**support(),'graph_version':1};state={'version':1,'issues':{p['issue_id']:p},'events':[]}
    branches={'physics':{'supports':[{'subject':'tray','target':'table','relation':'on','gap_m':.001}]}}
    memory.apply_report(state,report([{**p,'status':'resolved'}],branches=branches,snapshot={'graph_version':2}))
    assert state['issues'][p['issue_id']]['status']=='open'


def test_diagnostics_do_not_take_three_repair_slots_but_remain_queryable():
    diagnostic={**support(),'actionability':'diagnostic','confidence':1}
    visual=finding('visual',['chair'],'visible difference',['visual'],confidence=.7)
    state={'version':1,'events':[],'issues':{}}
    memory.apply_report(state,report([diagnostic,visual]))
    c=memory.context(state,limit=1)
    assert c['recommendations'][0]['issue_id']==visual['issue_id'] and c['diagnostic_count']==1
    assert len(memory.context(state,limit=None)['recommendations'])==2


def test_front_back_does_not_confuse_height_with_ground_position():
    assets={'chair':{'center':[0,-1,.3],'dimensions':[1,1,.6]},'machine':{'center':[0,0,2],'dimensions':[1,1,4]}}
    edge={'subject':'chair','target':'machine','relation':'in_front_of','confidence':.9}
    graph={'inventory':[],'relations':[edge]};probe={'assets':assets}
    unknown=semantic_checks(graph,probe,CAM)
    assert not unknown['issues'] and 'ambiguous' in unknown['unverified_relations'][0]['reason']
    edge['frame']='camera_depth';assert semantic_checks(graph,probe,CAM)['issues']
    edge['frame']='horizontal_camera';assert semantic_checks(graph,probe,CAM)['evaluated_relations'][0]['satisfied']


def test_open_rack_does_not_imply_full_bottle_containment():
    assets={'bottle':{'center':[0,0,1],'bbox_min':[-.2,-.2,.4],'bbox_max':[.2,.2,1.6]},
            'rack':{'center':[0,0,1],'bbox_min':[-1,-1,.5],'bbox_max':[1,1,1.5]}}
    graph={'inventory':[],'relations':[{'subject':'bottle','target':'rack','relation':'inside','confidence':.9}]}
    result=semantic_checks(graph,{'assets':assets},CAM)
    assert not result['issues'] and result['unverified_relations']
    graph['relations'][0]['containment']='center'
    assert semantic_checks(graph,{'assets':assets},CAM)['evaluated_relations'][0]['satisfied']


def test_extra_chair_requires_explicit_scope_and_count_evidence():
    probe={'assets':{x:{} for x in ('a','b','extra')}};graph={'inventory':[],'relations':[]}
    assert not semantic_checks(graph,probe,CAM)['issues']
    graph['count_constraints']=[{'constraint_id':'chairs','instance_ids':['a','b','extra'],'expected_count':2,'mode':'exact','evidence':'User-confirmed complete count.'}]
    assert semantic_checks(graph,probe,CAM)['issues'][0]['measurement']['current_count']==3
    graph['count_constraints'][0]['mode']='visible'
    assert not semantic_checks(graph,probe,CAM)['issues']


def test_wall_relative_angle_survives_common_rotation_and_normal_signs():
    planes={'a':{'normal':[1,0,0],'angular_stability_deg':1,'inlier_fraction':.9},
            'b':{'normal':[0,1,0],'angular_stability_deg':1,'inlier_fraction':.9}}
    assets={'a':{'structural_role':'wall','plane':{'normal':[1,0,0]}},
            'b':{'structural_role':'wall','plane':{'normal':[.7,.7,0]}}}
    assets['b']['plane']['normal']=(np.array([.7,.7,0])/np.linalg.norm([.7,.7,0])).tolist()
    before=wall_angle_findings(planes,assets)[0][0]
    q,_=np.linalg.qr(np.random.default_rng(2).normal(size=(3,3)))
    for i in planes:planes[i]['normal']=(-q@planes[i]['normal']).tolist()
    after=wall_angle_findings(planes,assets)[0][0]
    assert before['measurement']['difference_deg']==pytest.approx(after['measurement']['difference_deg'])


def test_sample_distance_is_not_proof_of_global_support_gap():
    s={'subject':'tray','target':'table','relation':'on','gap_m':.2}
    uncertain=physics_checks({'supports':[s]})['issues'][0]
    assert uncertain['status']=='needs_review'
    confirmed=physics_checks({'supports':[{**s,'gap_lower_bound_m':.1}]})['issues'][0]
    assert confirmed['status']=='open'


def test_semantic_front_tracks_anchor_rotation():
    matrix=np.eye(4);manifest={'objects':{'seat':{'matrix_world':matrix.tolist()}}}
    rows=validate_bindings([{'instance_id':'chair','objects':['seat'],'front_world':[0,1,0],'front_evidence':'Functional front inspected.'}],manifest,{})
    assert rows[0]['front_object']=='seat'
    matrix[:2,:2]=[[-1,0],[0,-1]];manifest['objects']['seat']['matrix_world']=matrix.tolist()
    assert current_front(rows[0],manifest)==pytest.approx([0,-1,0])


def test_compact_context_omits_duplicate_layout_history_and_filters_neighbors():
    graph={'inventory':[{'instance_id':i} for i in 'abc'],'relations':[{'subject':'a','target':'b','relation':'near'}],
           'estimated_layout':[{'instance_id':i} for i in 'abc'],'estimates':['duplicate'], 'refinement_history':['x'*100000]}
    result=compact_graph(graph,['a'])
    assert [i['instance_id'] for i in result['inventory']]==['a','b']
    assert len(json.dumps(result))<1000 and 'estimates' not in result and result['omitted_history']


@pytest.mark.parametrize('dimension',['camera','registry','reference'])
def test_snapshot_rejects_concurrent_nonversion_changes(tmp_path,dimension):
    engine=Engine();verifier=Verifier();service=SceneService(tmp_path,engine,verifier)
    reference=tmp_path/'ref.png';Image.new('RGB',(8,8)).save(reference)
    service.initialize('run','test',reference_image=str(reference));path=service.paths('run')
    def mutate():
        state=read(path.state)
        if dimension=='camera':state['manifest']['cameras']['Camera']['lens_mm']=99
        elif dimension=='registry':state['asset_bindings']=[{'instance_id':'ghost','objects':[]}]
        else:Path(state['reference_image']).write_bytes(b'changed input')
        write(path.state,state)
    verifier.callback=mutate;result=service.verify_scene('run',0)
    assert result['report']['stale'] and result['report']['stale_dimensions']
    assert not read(path.state)['issues']


def test_shared_deadline_limits_local_subprocess_timeout():
    token=local_deadline.set(time.time()+.25)
    try:
        assert 0<remaining_timeout(600)<=.25
    finally:local_deadline.reset(token)
    token=local_deadline.set(time.time()-1)
    try:
        with pytest.raises(TimeoutError):remaining_timeout(600)
    finally:local_deadline.reset(token)


def test_positive_recheck_cannot_close_a_different_semantic_predicate():
    old=finding('semantic_relation',['chair','machine'],'Faces away',['semantic'],identity='faces',measurement={'facing_angle_deg':170})
    wrong={'subject':'chair','target':'machine','relation':'in_front_of','satisfied':True,'measurement':{'relation':'in_front_of'}}
    assert not memory.positive_resolution(old,{**old,'status':'resolved'},{'semantic':{'evaluated_relations':[wrong]}})


def test_visual_recheck_uses_direct_paired_crop_evidence():
    old=finding('visual_count',['chair'],'Extra chair',['visual_a'])
    branches={'visual':{'positive_rechecks':[{'issue_id':old['issue_id'],'satisfied':True,'evidence_ids':['visual_a'],
        'explanation':'Both corresponding crops now visibly contain two chairs; no occluded third instance is inferred.'}]}}
    assert memory.positive_resolution(old,{**old,'status':'resolved'},branches)


def test_large_final_digest_keeps_positive_contact_evidence(tmp_path,monkeypatch):
    import native3d.verification as v
    candidates=[finding('3d_position',[f'object_{i}'],'x'*3000,['geometry3d'],identity='translation',
        recommendation='Review registration; '+('y'*600)) for i in range(100)]
    contact={'subject':'tray','target':'table','relation':'on','gap_m':.0038}
    captured=[]
    class Backend:
        def decide(self,**kwargs):
            payload=json.loads(kwargs['messages'][1]['content'][0]['text']);captured.append(payload)
            assert payload['branches']['physics']['contact_measurements']==[contact]
            assert payload['omitted_candidate_details']==0
            assert len(payload['candidate_table']['rows'])==100
            assert len(json.dumps(payload,ensure_ascii=False))<40000
            return SimpleNamespace(tool='submit',arguments={'status':'completed','summary':'Explicit review',
                'candidate_decisions':[{'issue_id':i['issue_id'],'decision':'reject','reason':'Synthetic fixture is not independent defect evidence.'} for i in candidates]})
    monkeypatch.setattr(v,'probe',lambda *a,**k:{'status':'completed','assets':{},'pairs':[],'supports':[contact]})
    monkeypatch.setattr(v,'check_geometry',lambda *a,**k:{'status':'completed','issues':candidates})
    ref=tmp_path/'ref.png';Image.new('RGB',(8,8)).save(ref)
    task={'folder':str(tmp_path),'manifest':MANIFEST,'target':'frozen.blend','reference_image':str(ref),
        'baseline':None,'views':[],'calibration':{},'asset_bindings':[],'target_graph':{},'scope':'local','goal':'Test',
        'targets':[f'object_{i}' for i in range(100)]+['tray'],'context':{},'view_policy':'requested_only','max_views':0,
        'checks':['geometry3d','physics']}
    result=verify_four_way(Specialists(backend_factory=lambda *a:Backend()),task,Engine())
    assert captured and result['status']=='completed' and not result['issues']


def test_local_visual_budget_allows_two_regions_and_final_submission(tmp_path,monkeypatch):
    import native3d.verification as v
    roles=[]
    class Backend:
        def __init__(self,role):self.role=role
        def decide(self,**kwargs):
            roles.append(self.role)
            if self.role=='visual_planner':
                arguments={'regions':[{'region_id':'a','bbox_xyxy':[0,0,.5,1],'reason':'Left coverage'},
                    {'region_id':'b','bbox_xyxy':[.5,0,1,1],'reason':'Right coverage'}],'coverage_note':'Focused coverage'}
            else:
                arguments={'status':'completed','summary':'Paired inspection','issues':[],
                    'coverage':{k:{'status':'checked','reference_observation':'Reference cue','current_observation':'Corresponding cue'} for k in v.VISUAL_DIMENSIONS}}
            return SimpleNamespace(tool='submit',arguments=arguments)
    def forbidden(*args,**kwargs):raise AssertionError('Visual-only check must not run geometry probe')
    monkeypatch.setattr(v,'probe',forbidden)
    ref=tmp_path/'ref.png';Image.new('RGB',(16,16)).save(ref)
    task={'folder':str(tmp_path),'manifest':MANIFEST,'target':'frozen.blend','reference_image':str(ref),
        'baseline':None,'views':[],'calibration':{},'asset_bindings':[],'target_graph':{},'scope':'local','goal':'Test',
        'targets':['chair'],'context':{},'view_policy':'requested_only','max_views':0,'checks':['visual']}
    result=verify_four_way(Specialists(backend_factory=lambda role,*a:Backend(role)),task,Engine())
    assert result['status']=='completed' and result['usage']['model_calls']==4
    assert roles.count('visual_region')==2 and roles[-1]=='verifier'


def test_outdoor_ground_only_is_valid_scope_without_claiming_room_shell(tmp_path):
    from native3d.geometry import camera_arrays
    from native3d.geometry_verifier import check_geometry
    camera={'position':[0,-5,5],'look_at':[0,0,0],'up':[0,0,1],'lens_mm':50}
    matrix,K=camera_arrays(camera,100,100)
    xx,yy=np.meshgrid(np.linspace(-5,5,100),np.linspace(-1,9,100));world=np.stack([xx,yy,xx*0],axis=-1)
    points=(world-matrix[:3,3])@matrix[:3,:3]@np.diag([1,-1,-1])
    np.savez(tmp_path/'geometry.npz',points_camera=points,confidence=np.ones((100,100)),K=K)
    Image.new('L',(100,100),255).save(tmp_path/'mask.png');Image.new('RGB',(100,100)).save(tmp_path/'ref.png')
    graph={'scene':{'scene_type':'outdoor'},'inventory':[{'instance_id':'floor','category':'ground','label':'parking ground'}]}
    measured={'assets':{'floor':{'structural_role':'floor','plane':{'normal':[0,0,1],'point':[0,0,0]}}}}
    task={'target_graph':graph,'reference_image':str(tmp_path/'ref.png'),'manifest':{'active_camera':'C','cameras':{'C':camera}}}
    reference={'vggt':{'status':'completed','geometry_path':str(tmp_path/'geometry.npz')},'detect':{'status':'completed','detections':[
        {'target_instance_id':'floor','label':'ground','bbox_xyxy':[0,0,100,100],'mask_path':str(tmp_path/'mask.png'),'score':.9}]}}
    result=check_geometry(task,measured,reference,tmp_path)
    assert result['status']=='completed' and not result['coverage']['room_shell_applicable']
    assert not result['issues'] and result['registration']['status']=='conditional'


def test_completed_rejection_dismisses_partial_candidate_without_claiming_repair():
    p=support();state={'version':1,'issues':{},'events':[]}
    memory.apply_report(state,{**report([p]),'status':'partial'})
    decision={'issue_id':p['issue_id'],'decision':'reject','reason':'Intended support assignment; no defect established.'}
    retry=report([],verification_id='V2',candidate_decisions=[decision],branches={'physics':{}},evidence_verification_id='V1')
    memory.apply_report(state,{**retry,'status':'partial'})
    # Unadjudicated partial evidence remains review, not a confirmed defect.
    assert state['issues'][p['issue_id']]['status']=='needs_review'
    memory.apply_report(state,retry)
    assert state['issues'][p['issue_id']]['status']=='dismissed'
    assert len(state['issues'][p['issue_id']]['observations'])==1
    assert not memory.context(state)['recommendations']
    assert 'dismissal_reason' in state['issues'][p['issue_id']]
    memory.apply_report(state,report([p],verification_id='V3'))
    assert state['issues'][p['issue_id']]['status']=='open' and len(state['issues'][p['issue_id']]['observations'])==2


def test_recovered_assessment_does_not_double_count_cached_observation():
    p=support();state={'version':1,'issues':{},'events':[]}
    memory.apply_report(state,{**report([p]),'status':'partial'})
    memory.apply_report(state,report([p],verification_id='V2',evidence_verification_id='V1'))
    assert len(state['issues'][p['issue_id']]['observations'])==1


def test_three_final_calls_fit_after_two_detail_reads(tmp_path,monkeypatch):
    import native3d.verification as v
    candidates=[finding('3d_position',[f'object_{i}'],'x'*3000,['geometry3d'],identity='translation',
        measurement={'delta_xyz_m':[1.234567,2.345678,0],'registration_status':'conditional'},recommendation='y'*2000) for i in range(80)]
    calls=[]
    class Backend:
        def decide(self,**kwargs):
            calls.append(kwargs)
            task=json.loads(kwargs['messages'][1]['content'][0]['text'])
            assert len(task['candidate_table']['rows'])==80
            if len(calls)<3:
                return SimpleNamespace(tool='inspect_branch',arguments={'branch':'geometry3d','issue_ids':[i['issue_id'] for i in candidates[(len(calls)-1)*8:len(calls)*8]]})
            assert [t['function']['name'] for t in kwargs['tools']]==['submit']
            return SimpleNamespace(tool='submit',arguments={'status':'completed','summary':'Completed all candidate dispositions',
                'candidate_decisions':[{'issue_id':i['issue_id'],'decision':'reject','reason':'Synthetic fixture.'} for i in candidates]})
    monkeypatch.setattr(v,'probe',lambda *a,**k:{'status':'completed','assets':{},'pairs':[],'supports':[]})
    monkeypatch.setattr(v,'check_geometry',lambda *a,**k:{'status':'completed','issues':candidates})
    ref=tmp_path/'ref.png';Image.new('RGB',(8,8)).save(ref)
    task={'folder':str(tmp_path),'manifest':MANIFEST,'target':'frozen.blend','reference_image':str(ref),'baseline':None,'views':[],
        'calibration':{},'asset_bindings':[],'target_graph':{},'scope':'local','goal':'Test','targets':[f'object_{i}' for i in range(80)],
        'verifier_history':candidates,'context':{},'view_policy':'requested_only','max_views':0,'checks':['geometry3d']}
    result=verify_four_way(Specialists(backend_factory=lambda *a:Backend()),task,Engine())
    assert result['status']=='completed' and result['usage']['model_calls']==3
    assert len(result['candidate_decisions'])==80 and not result['issues']


def test_final_schema_requires_structured_dispositions_not_just_summary():
    from native3d.verification import adjudication_schema
    from native3d.specialists import Assessment
    schema=adjudication_schema(Assessment,['I1','I2'])
    assert {'issues','candidate_decisions'}.issubset(schema['required'])
    decisions=schema['properties']['candidate_decisions']
    assert decisions['minItems']==decisions['maxItems']==2
    assert decisions['items']['properties']['issue_id']['enum']==['I1','I2']
    assert set(decisions['items']['required'])=={'issue_id','decision','reason'}


def test_atomic_state_write_retries_transient_windows_sharing_error(tmp_path,monkeypatch):
    from native3d import storage
    replace=storage.os.replace;attempts=[]
    def transient(source,target):
        attempts.append(1)
        if len(attempts)<3:raise PermissionError('simulated sharing violation')
        return replace(source,target)
    monkeypatch.setattr(storage.os,'replace',transient);monkeypatch.setattr(storage.time,'sleep',lambda _:None)
    path=tmp_path/'state.json';storage.write(path,{'version':2})
    assert storage.read(path)=={'version':2} and len(attempts)==3
    assert not list(tmp_path.glob('*.tmp'))


def test_atomic_state_write_does_not_mask_permanent_permission_failure(tmp_path,monkeypatch):
    from native3d import storage
    path=tmp_path/'state.json';storage.write(path,{'version':1});attempts=[]
    def denied(*args):attempts.append(1);raise PermissionError('permanent denial')
    monkeypatch.setattr(storage.os,'replace',denied);monkeypatch.setattr(storage.time,'sleep',lambda _:None)
    with pytest.raises(PermissionError):storage.write(path,{'version':2})
    assert len(attempts)==9 and storage.read(path)=={'version':1}
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.skipif(not __import__('os').environ.get('NATIVE3D_TEST_BLENDER'),reason='Real local Blender executable required')
def test_real_probe_confirms_penetration_and_support_gap_then_positive_contact(tmp_path):
    from native3d.blender import BlenderEngine
    from native3d.scene_probe import probe
    import os
    engine=BlenderEngine(os.environ['NATIVE3D_TEST_BLENDER']);empty=tmp_path/'empty.blend'
    engine.initialize(None,empty)
    source=tmp_path/'fixture/scene.blend';source.parent.mkdir()
    manifest=engine.execute(empty,source,"""import bpy
for name,location,scale in [('a',(0,0,1),(1,1,1)),('b',(.5,0,1),(1,1,1)),
    ('table',(4,0,.5),(1,1,.5)),('tray',(4,0,1.15),(.1,.1,.1))]:
    bpy.ops.mesh.primitive_cube_add(size=2, location=location)
    obj=bpy.context.object;obj.name=name;obj.scale=scale
"""
    )
    graph={'inventory':[{'instance_id':x} for x in ('a','b','table','tray')],
           'relations':[{'subject':'tray','target':'table','relation':'on','confidence':1}]}
    bindings=validate_bindings([{'instance_id':x,'objects':[x],'front_world':[0,1,0],'front_evidence':'Fixture front.'} for x in ('a','b','table','tray')],manifest,graph)
    measured=probe(engine,source,tmp_path/'probe1',bindings,graph)
    assert next(p for p in measured['pairs'] if {p['a'],p['b']}=={'a','b'})['status']=='confirmed'
    s=measured['supports'][0]
    assert s['gap_m']==pytest.approx(.05,abs=1e-5) and s['gap_lower_bound_m']==pytest.approx(.05,abs=1e-5)
    first=physics_checks(measured);gap=next(i for i in first['issues'] if i['kind']=='physics_support_gap')
    state={'version':1,'events':[],'issues':{}}
    memory.apply_report(state,report([gap],branches={'physics':first}))
    fixed=tmp_path/'fixed/scene.blend';fixed.parent.mkdir()
    engine.execute(source,fixed,"bpy.data.objects['tray'].location.z-=.0462\nbpy.data.objects['tray'].rotation_euler.z=3.141592653589793")
    after=probe(engine,fixed,tmp_path/'probe2',bindings,graph)
    assert after['supports'][0]['gap_m']==pytest.approx(.0038,abs=1e-5)
    assert after['assets']['tray']['front_world']==pytest.approx([0,-1,0],abs=1e-5)
    memory.apply_report(state,report([{**gap,'status':'resolved'}],verification_id='V2',branches={'physics':physics_checks(after)}))
    assert state['issues'][gap['issue_id']]['status']=='resolved'
