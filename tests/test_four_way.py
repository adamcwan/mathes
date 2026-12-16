import copy,json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from native3d.scene_contract import compact_manifest,validate_bindings,finding
from native3d.geometry import project,robust_plane,semantic_checks,physics_checks,match_instances
from native3d.verification import crop_pair,CallBudget
from native3d import memory
from native3d.refinement import refine


CAM={'matrix_world':[[1,0,0,0],[0,1,0,0],[0,0,1,5],[0,0,0,1]],'lens_mm':50,'projection':'perspective'}


def test_compact_scene_never_injects_repeated_shader_graphs():
    o={'type':'MESH','parent':None,'bbox_min':[0,0,0],'bbox_max':[1,1,1],'materials':[{'nodes':'x'*10000}]}
    m={'objects':{f'leg.{i:03}':o for i in range(2000)}}
    summary=compact_manifest(m)
    assert len(json.dumps(summary))<5000 and 'nodes' not in json.dumps(summary)
    assert summary['assets']['leg']['part_count']==2000


def test_binding_requires_explicit_extra_and_unique_membership():
    m={'objects':{'a':{},'b':{}}};g={'inventory':[{'instance_id':'chair'}]}
    with pytest.raises(ValueError):validate_bindings([{'instance_id':'chair','objects':['a','a']}],m,g)
    with pytest.raises(ValueError):validate_bindings([{'instance_id':'extra','objects':['a']}],m,g)
    assert validate_bindings([{'instance_id':'extra','objects':['a'],'target_status':'uncertain'}],m,g)


def test_plane_fit_rejects_outliers_and_project_has_correct_camera_convention():
    rng=np.random.default_rng(2);p=np.c_[rng.uniform(-2,2,(500,2)),np.zeros(500)]
    p=np.r_[p,rng.normal(size=(50,3))]
    fit=robust_plane(p)
    assert abs(fit['normal'][2])>.99 and fit['inlier_fraction']>.8
    xy,z,valid=project([[0,0,0],[1,0,0]],CAM)
    assert valid.all() and xy[1,0]>xy[0,0] and z[0]==5


def test_duplicate_classes_without_localization_are_not_arbitrarily_matched():
    g={'inventory':[{'instance_id':'a','category':'chair','label':'chair'},{'instance_id':'b','category':'chair','label':'chair'}]}
    d=[{'label':'chair','score':.9,'bbox_xyxy':[0,0,30,30]}]
    assert not match_instances(g,d,(100,100))


def test_semantic_facing_and_physics_use_distinct_evidence():
    assets={'a':{'center':[0,0,0],'dimensions':[1,1,1],'front_world':[-1,0,0]},'b':{'center':[2,0,0]}}
    probe={'assets':assets,'pairs':[{'a':'a','b':'b','status':'confirmed','penetration_lower_bound_m':.02,'witnesses':[]}],'supports':[]}
    graph={'inventory':[],'relations':[{'subject':'a','target':'b','relation':'faces','confidence':.9}]}
    semantic=semantic_checks(graph,probe,CAM)
    physics=physics_checks(probe)
    assert semantic['issues'][0]['measurement']['facing_angle_deg']==180
    assert physics['issues'][0]['kind']=='physics_penetration'


def test_partial_evidence_persists_but_does_not_close_or_mark_verified():
    state={'version':1,'issues':{},'events':[]}
    f=finding('physics',['chair'],'gap',['physics'])
    report={'status':'partial','verified_version':1,'verification_id':'V1','scope':'scene','issues':[f,f]}
    memory.apply_report(state,report);iid=f['issue_id']
    assert len(state['issues'][iid]['observations'])==1 and 'latest_verified' not in state
    report['issues']=[{**f,'status':'resolved'}];memory.apply_report(state,report)
    assert state['issues'][iid]['status']=='open'
    report.update(status='completed',stale=True);memory.apply_report(state,report)
    assert state['issues'][iid]['status']=='open'


def test_dynamic_rank_explains_attempts_and_critical_always_returned():
    state={'version':1,'issues':{},'events':[]}
    for k in range(5):
        f=finding('visual',[str(k)],'difference',['visual'],severity='critical' if k==4 else 'major')
        memory.apply_report(state,{'status':'completed','verified_version':1,'verification_id':str(k),'scope':'scene','issues':[f]})
    rows=memory.context(state)['recommendations'];iid=rows[1]['issue_id'];before=rows[1]['priority_score']
    state['events'].append({'addresses_issue_ids':[iid]})
    allrows=memory.context(state,limit=None)['recommendations']
    row=next(x for x in allrows if x['issue_id']==iid)
    assert row['priority_score']<before and row['ranking_reasons']['repair_attempts']==1
    assert any(x['severity']=='critical' for x in rows)


def test_corresponding_crops_preserve_pixel_coordinates(tmp_path):
    a=np.zeros((100,100,3),dtype=np.uint8);a[:,50:]=255
    for n in ['ref','cur']:Image.fromarray(a).save(tmp_path/(n+'.png'))
    paths=crop_pair(tmp_path/'ref.png',tmp_path/'cur.png',[.4,.2,.8,.7],tmp_path,'x')
    assert np.array_equal(np.array(Image.open(paths[0])),np.array(Image.open(paths[1])))
    with pytest.raises(ValueError):crop_pair(paths[0],paths[1],[-1,0,1,1],tmp_path,'bad')


def test_floor_supported_furniture_does_not_raise_room_floor():
    rows=[{'instance_id':'floor','position_xyz':[0,0,0],'size_wdh':[10,10,.1],'support_class':'floor'},
          {'instance_id':'cabinet','position_xyz':[0,0,.1],'size_wdh':[1,1,2],'support_class':'floor'},
          {'instance_id':'rug','position_xyz':[1,0,.1],'size_wdh':[2,2,.02],'support_class':'on'}]
    r=refine(estimates=rows,edges=[{'subject':'cabinet','relation':'on','target':'floor'},{'subject':'rug','relation':'on','target':'floor'}],host_ids=['cabinet','rug'])
    assert r['normalized_support_classes']['cabinet']=='on'
    assert next(x for x in r['refined_estimates'] if x['instance_id']=='rug')['position_xyz'][2]<.2


def test_part_edit_invalidates_logical_issue_without_resolving_it():
    state={'asset_bindings':[{'instance_id':'chair','objects':['seat','leg']}],
           'issues':{'I1':{'objects':['chair'],'status':'open'}}}
    memory.invalidate(state,{'changed':['leg']})
    assert state['issues']['I1']['status']=='needs_review'


def test_float32_camera_jitter_is_not_a_camera_edit():
    a={'matrix_world':[[.891053617,-.24864788],[.45289796,.43154195]],'lens_mm':81.34201}
    b=copy.deepcopy(a);b['matrix_world'][1][1]-=2e-7
    assert memory.same_value(a,b)
    b['matrix_world'][1][1]+=.001
    assert not memory.same_value(a,b)


def test_last_inference_reserves_submission_instead_of_more_exploration(tmp_path):
    from native3d.specialists import ExploratoryLoop,schema
    from types import SimpleNamespace
    offered=[]
    class Backend:
        def decide(self,**kwargs):
            offered.append([x['function']['name'] for x in kwargs['tools']])
            return SimpleNamespace(tool='inspect' if len(offered)==1 else 'submit',arguments={} if len(offered)==1 else {'status':'partial','summary':'Evidence limited'})
    result=ExploratoryLoop(Backend(),max_steps=2).run('check',{},[schema('inspect','read',{'type':'object'})],{'inspect':lambda:{'ok':True}}, {'type':'object'},tmp_path)
    assert offered==[['inspect','submit'],['submit']] and result['status']=='partial'


def test_partial_branch_recheck_cannot_resolve_unchecked_3d_issue():
    f=finding('3d_position',['table'],'offset',['geometry3d']);state={'version':1,'issues':{f['issue_id']:f},'events':[]}
    memory.apply_report(state,{'status':'completed','verified_version':1,'verification_id':'V2','scope':'local','targets':['table'],
                              'branches':{'physics':{}},'issues':[{**f,'status':'resolved','evidence_ids':['physics']}]})
    assert state['issues'][f['issue_id']]['status']=='open'


def test_four_way_retains_nonvisual_evidence_when_render_fails(tmp_path,monkeypatch):
    import native3d.verification as v
    from native3d.specialists import Specialists
    from types import SimpleNamespace
    class Backend:
        def decide(self,**kwargs):return SimpleNamespace(tool='submit',arguments={'status':'partial','summary':'Missing visual evidence','issues':[]})
    class Engine:
        def render(self,*args,**kwargs):raise RuntimeError('render unavailable')
    monkeypatch.setattr(v,'probe',lambda *a,**k:{'status':'completed','assets':{},'pairs':[],'supports':[]})
    monkeypatch.setattr(v,'check_geometry',lambda *a,**k:{'status':'completed','issues':[]})
    monkeypatch.setattr(v,'semantic_checks',lambda *a,**k:{'status':'completed','issues':[]})
    image=tmp_path/'ref.png';Image.new('RGB',(32,32)).save(image)
    task={'folder':str(tmp_path),'manifest':{'cameras':{'Camera':CAM},'active_camera':'Camera','objects':{}},
          'target':'frozen.blend','reference_image':str(image),'baseline':None,'views':[],'calibration':{},
          'asset_bindings':[],'target_graph':{},'scope':'scene','goal':'test','targets':[],'context':{},
          'view_policy':'requested_only','max_views':3}
    result=v.verify_four_way(Specialists(backend_factory=lambda *a:Backend()),task,Engine())
    assert result['status']=='partial' and result['branches']['visual']['status']=='failed'
    assert result['branches']['physics']['status']=='completed' and (tmp_path/'physics.json').is_file()


def test_local_recheck_exposes_positive_contacts_and_only_requested_tools(tmp_path,monkeypatch):
    import native3d.verification as v
    from native3d.specialists import Specialists
    from types import SimpleNamespace
    old=finding('physics_support_gap',['ashtray','table'],'gap',['physics'],identity='on')
    contact={'subject':'ashtray','target':'table','relation':'on','gap_m':.0038}
    class Engine:
        def render(self,source,path,*args,**kwargs):Image.new('RGB',(16,16)).save(path)
    class Backend:
        def decide(self,**kwargs):
            task=json.loads(kwargs['messages'][1]['content'][0]['text'])
            assert task['requested_checks']==['physics','semantic']
            assert task['branches']['physics']['contact_measurements'][0]['gap_m']<.005
            offered=next(t for t in kwargs['tools'] if t['function']['name']=='inspect_branch')
            assert offered['function']['parameters']['properties']['branch']['enum']==['physics','semantic']
            assert 'Only requested_checks are in scope' in kwargs['messages'][0]['content']
            return SimpleNamespace(tool='submit',arguments={'status':'completed','summary':'Current contact is measured',
                'issues':[{**old,'status':'resolved','evidence_ids':['physics','semantic']}]})
    monkeypatch.setattr(v,'probe',lambda *a,**k:{'status':'completed','assets':{},'supports':[contact],'pairs':[]})
    monkeypatch.setattr(v,'semantic_checks',lambda *a,**k:{'status':'completed','issues':[],
        'evaluated_relations':[{**contact,'satisfied':True,'measurement':{'gap_m':.0038}}]})
    image=tmp_path/'ref.png';Image.new('RGB',(16,16)).save(image)
    task={'folder':str(tmp_path),'manifest':{'cameras':{'Camera':CAM},'active_camera':'Camera','objects':{}},
          'target':'frozen.blend','reference_image':str(image),'baseline':None,'views':[],'calibration':{},
          'asset_bindings':[],'target_graph':{},'scope':'local','goal':'test','targets':['ashtray','table'],'context':{},
          'checks':['physics','semantic'],'verifier_history':[old], 'view_policy':'requested_only','max_views':0}
    result=v.verify_four_way(Specialists(backend_factory=lambda *a:Backend()),task,Engine())
    assert result['status']=='completed' and result['issues'][0]['issue_id']==old['issue_id']
    state={'version':2,'issues':{old['issue_id']:old},'events':[]}
    memory.apply_report(state,{**result,'verified_version':2,'verification_id':'V2','scope':'local','targets':['ashtray','table']})
    assert state['issues'][old['issue_id']]['status']=='resolved'
