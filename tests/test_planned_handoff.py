"""Offline protocol tests: ownership, asynchronous handoff, recovery and cache."""
import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
from native3d.build_plans import assembly_bounds, BuildPlans
from native3d.asset_batches import AssetBatches
from native3d.service import SceneService
from native3d.storage import read,write
from test_service import Engine,MANIFEST


I=np.eye(4).tolist()
def graph():
    return {'inventory':[{'instance_id':x,'label':x,'category':'furniture'} for x in ('host','child','copy','floor')],
            'relations':[], 'estimated_layout':[
                {'instance_id':'host','position_xyz':[0,0,0],'size_wdh':[1,1,1],'yaw_deg':0},
                {'instance_id':'child','position_xyz':[1,0,0],'size_wdh':[1,1,1],'yaw_deg':0},
                {'instance_id':'copy','position_xyz':[4,0,0],'size_wdh':[1,1,1],'yaw_deg':90}]}

def plan(repeat=False):
    unit={'id':'host','route':'creator','includes':['child']}
    if repeat: unit['instances']=[{'instance_id':'host'},{'instance_id':'copy'}]
    return {'scene_from_reference':I,'units':[unit]}

class AssemblyEngine(Engine):
    def execute(self,source,target,code,timeout=300):
        if 'native3d_instance_id' not in code:return super().execute(source,target,code,timeout)
        self.calls+=1;m=read(source)
        for iid in set(re.findall(r"\['native3d_instance_id'\]='([^']+)'",code)):
            for name,typ in [(iid,'EMPTY'),(iid+'_mesh','MESH')]:
                m['objects'][name]={'type':typ,'visible':True,'instance_id':iid,'creator_job_id':'J',
                                    'bbox_min':[-1,-1,0],'bbox_max':[1,1,1],'matrix_world':I}
        write(target,m);return m

class Jobs:
    def __init__(self):
        self.items={};self.submissions=0;self.accepts=0
        self.store=SimpleNamespace(find_by_idempotency=lambda key:next((SimpleNamespace(job_id=j) for j,r in self.items.items() if r['idempotency_key']==key),None))
    def creator(self,*a,**k):return self
    def _pump(self,*a):pass
    def create(self,paths,items,engine):
        result=[]
        for i,spec in enumerate(items):
            self.submissions+=1;jid='J'+str(i);self.items[jid]={**spec,'job_id':jid,'status':'QUEUED','visual_verdict':'pass'}
            result.append({'ok':True,'data':{'job_id':jid}})
        return result
    def manage(self,paths,action,jid,engine):
        assert action=='accept';self.accepts+=1;self.items[jid]['status']='PUBLISHED';return {'ok':True}
    def import_code(self,p,j,placement,e,**fit):
        assert fit['target_size_wdh']==[2.,1.,1.] and fit['fit_mode']=='uniform_width'
        return '# load existing mesh'

@pytest.fixture
def ready(tmp_path,monkeypatch):
    jobs=Jobs();engine=AssemblyEngine();s=SceneService(tmp_path,engine,jobs);s.initialize('r')
    p=s.paths('r');state=read(p.state);state.update(target_graph=graph(),graph_version=1);s._save(p,state)
    def item(self,p,row,imported=()):
        j=copy.deepcopy(jobs.items[row['job_id']]);j.update(generation_status='running' if j['status']=='QUEUED' else 'review_ready',
             candidate_revision=1,candidate_blend=None,review_required=j['visual_verdict']=='revise')
        return j
    monkeypatch.setattr(AssetBatches,'_item',item)
    return s,jobs,engine


def test_asymmetric_union_returns_offset_and_rotated_member_extent():
    layouts={x['instance_id']:x for x in graph()['estimated_layout']}
    b=assembly_bounds(layouts,'host',['child'])
    assert b['size_wdh']==[2,1,1] and b['bottom_center_reference']==[.5,0,0]
    layouts['host']['yaw_deg']=90
    b=assembly_bounds(layouts,'host',['child'])
    assert np.allclose(b['size_wdh'],[1,2,1])
    with pytest.raises(ValueError,match='LAYOUT_REQUIRED'):assembly_bounds(layouts,'host',['missing'])


def test_ownership_and_no_default_placement(ready):
    s,_,_=ready;data=plan();data['units'].append({'id':'child','route':'procedural'})
    with pytest.raises(ValueError,match='OWNERSHIP'):s.set_build_plan('r',1,'bad',plan=data)
    data=plan();data['units'][0]['instances']=[{'instance_id':'host'},{'instance_id':'floor'}]
    with pytest.raises(ValueError,match='LAYOUT_REQUIRED'):s.set_build_plan('r',1,'missing',plan=data)


def test_one_handoff_survives_independent_edits_retries_and_restart(ready):
    s,jobs,e=ready
    p=s.set_build_plan('r',1,'plan',plan=plan(True))['build_plan']['plan_id']
    receipt=s.create_asset_batch('r',idempotency_key='one',plan_id=p);bid=receipt['batch']['batch_id']
    assert s.create_asset_batch('r',idempotency_key='another',plan_id=p)['batch']['batch_id']==bid
    assert jobs.submissions==1 and e.calls==0
    waiting=s.await_asset_batch('r',bid,0,False)
    assert waiting['batch']['generation_status']=='running' and e.calls==0
    # The main agent may keep working; neither worker completion nor status imports.
    s.execute_code('r','room','Build independent room',0,'room')
    jobs.items['J0']['status']='REVIEW_READY'
    assert s.get_asset_batch('r',bid)['context']['current_version']==1
    result=s.await_asset_batch('r',bid,0,False)
    assert result['batch']['handoff_status']=='imported' and e.calls==2
    assert result['context']['current_version']==2 and jobs.accepts==1
    registry=read(s.paths('r').state)['asset_bindings']
    assert {x['instance_id'] for x in registry}=={'host','copy','child'}
    child=next(x for x in registry if x['instance_id']=='child')
    assert child['objects']==[] and child['representation']=='embedded'
    resumed=SceneService(s.runs_root,e,jobs)
    again=resumed.await_asset_batch('r',bid,0,False)
    assert again['batch']['import_result']['replayed'] and e.calls==2
    assert not s.finish('r','not verified')['ok']


def test_dependency_conflict_keeps_candidate_and_scene(ready):
    s,jobs,e=ready;pid=s.set_build_plan('r',1,'p',plan=plan())['build_plan']['plan_id']
    bid=s.create_asset_batch('r',idempotency_key='b',plan_id=pid)['batch']['batch_id']
    jobs.items['J0']['status']='REVIEW_READY';p=s.paths('r');state=read(p.state)
    state['target_graph']['estimated_layout'][0]['position_xyz']=[2,0,0];s._save(p,state)
    result=s.await_asset_batch('r',bid,0,False)['batch']
    assert result['handoff_status']=='blocked' and 'DEPENDENCY_CHANGED' in result['import_result']['error']
    assert jobs.submissions==1 and e.calls==0 and read(p.state)['version']==0


def test_legacy_revise_never_auto_passes_and_ownership_blocks_duplicate_build(ready):
    s,jobs,e=ready;pid=s.set_build_plan('r',1,'p',plan=plan())['build_plan']['plan_id']
    bid=s.create_asset_batch('r',idempotency_key='b',plan_id=pid)['batch']['batch_id']
    jobs.items['J0'].update(status='REVIEW_READY',visual_verdict='revise')
    assert s.await_asset_batch('r',bid,0,False)['batch']['handoff_status']=='decision_required'
    duplicate=s.execute_code('r','host','Duplicate asset',0,'bad')
    assert not duplicate['ok'] and 'OWNERSHIP_CONFLICT' in duplicate['error']
    assert read(s.paths('r').state)['version']==0 and jobs.accepts==0


def test_failed_import_is_atomic(ready,monkeypatch):
    s,jobs,e=ready;pid=s.set_build_plan('r',1,'p',plan=plan())['build_plan']['plan_id']
    bid=s.create_asset_batch('r',idempotency_key='b',plan_id=pid)['batch']['batch_id'];jobs.items['J0']['status']='REVIEW_READY'
    before=s.paths('r').scene.read_bytes()
    monkeypatch.setattr(e,'execute',lambda *a:(_ for _ in ()).throw(RuntimeError('import broke')))
    result=s.await_asset_batch('r',bid,0,False)['batch']
    assert result['handoff_status']=='blocked' and s.paths('r').scene.read_bytes()==before
    assert read(s.paths('r').state)['version']==0


def test_reference_cache_rebases_and_detects_corruption(tmp_path,monkeypatch):
    from native3d.evidence_cache import reference_model
    calls=[];image=tmp_path/'ref.png';Image.new('RGB',(4,4)).save(image)
    def compute(mode,request,config):
        calls.append(1);out=Path(request['out']);out.mkdir(parents=True,exist_ok=True)
        Image.new('RGB',(4,4)).save(out/'depth.png')
        return {'status':'completed','depth_image':str(out/'depth.png')}
    monkeypatch.setattr('native3d.reference.run_model',compute)
    a=reference_model('vggt',{'image':str(image),'out':str(tmp_path/'a')},{},tmp_path/'cache')
    b=reference_model('vggt',{'image':str(image),'out':str(tmp_path/'b')},{},tmp_path/'cache')
    assert not a['cache']['hit'] and b['cache']['hit'] and len(calls)==1
    assert Path(b['depth_image']).parent==tmp_path/'b'
    (tmp_path/'cache'/b['cache']['cache_id']/'data/depth.png').write_bytes(b'corrupt')
    reference_model('vggt',{'image':str(image),'out':str(tmp_path/'c')},{},tmp_path/'cache')
    assert len(calls)==2


def test_layout_revision_reuses_existing_generation(ready):
    s,jobs,_=ready;pid=s.set_build_plan('r',1,'p',plan=plan())['build_plan']['plan_id']
    s.create_asset_batch('r',idempotency_key='b',plan_id=pid)
    p=s.paths('r');state=read(p.state)
    for row in state['target_graph']['estimated_layout']:
        if row['instance_id'] in ('host','child'):row['position_xyz'][0]+=1
    state['graph_version']=2;s._save(p,state)
    revised=s.set_build_plan('r',2,'p2',plan=plan())['build_plan']['plan_id']
    new=s.create_asset_batch('r',idempotency_key='b2',plan_id=revised)
    assert jobs.submissions==1
    assert read(Path(new['batch']['manifest_path']))['items'][0]['job_id']=='J0'


def test_individual_mask_cache_only_computes_missing_boxes(tmp_path,monkeypatch):
    from native3d.evidence_cache import reference_model
    calls=[];image=tmp_path/'ref.png';Image.new('RGB',(8,8)).save(image)
    def compute(mode,req,config):
        calls.append(req['boxes']);out=Path(req['out']);out.mkdir(parents=True,exist_ok=True);rows=[]
        for i,box in enumerate(req['boxes']):
            mask=out/('mask_'+str(i)+'.png');Image.new('L',(8,8),255).save(mask);rows.append({**box,'mask_path':str(mask)})
        return {'status':'completed','detections':rows}
    monkeypatch.setattr('native3d.reference.run_model',compute)
    a={'instance_id':'a','bbox_xyxy':[0,0,4,4]};b={'instance_id':'b','bbox_xyxy':[4,0,8,4]}
    reference_model('segment',{'image':str(image),'boxes':[a],'out':str(tmp_path/'one')},{},tmp_path/'cache')
    result=reference_model('segment',{'image':str(image),'boxes':[a,b],'out':str(tmp_path/'two')},{},tmp_path/'cache')
    assert calls==[[a],[b]] and result['cache']['reused_masks']==1
    assert len(result['detections'])==2 and all(Path(r['mask_path']).is_file() for r in result['detections'])


def test_geometry_preflight_does_not_launch_incomplete_check(tmp_path):
    from native3d.native_tasks import NativeTasks
    ref=tmp_path/'ref.png';Image.new('RGB',(8,8)).save(ref)
    s=SceneService(tmp_path/'runs',Engine(),SimpleNamespace(config={}));s.initialize('r',reference_image=str(ref))
    tasks=NativeTasks(s)
    try:
        # Read-only preflight does not need to create a verifier (and its accepted camera) here.
        tid=tasks.begin_perception('r')['task_id'];folder,task=tasks._task('r',tid)
        task['role']='verifier';task['requested_checks']=['geometry3d'];write(folder/'session.json',task)
        card=tasks.run_scene_checks('r',tid,['geometry3d'])
        assert not card['checks_ready'] and set(card['missing_evidence'])=={'vggt','segment'}
        assert not read(folder/'session.json')['jobs']
    finally:tasks.pool.shutdown()


def test_verified_front_outweighs_bbox_axis_permutation():
    from native3d.specialists import legacy_imports
    legacy_imports()
    from assets.canonical_pose import semantic_axis_to_canonical
    from assets.pose_descriptor import AssetPoseDescriptor
    desc=AssetPoseDescriptor(up_axis='+Z',descriptor_confidence=.2,
         semantic_dimensions={'width_axis':'Y','depth_axis':'Z','height_axis':'X'},
         front_axis_candidates=[{'axis':'+Y','confidence':.85,'evidence':'front_yaw_picker_verified'}])
    matrix,meta=semantic_axis_to_canonical(desc.semantic_dimensions,up_axis=desc.up_axis,
              local_bbox_size=[1,2,3],target_size_wdh=[2,1,3],verified_front_axis=desc.verified_front())
    assert meta['verified_front_locked'] and meta['front_descriptor_reconciled']
    assert np.allclose(matrix,I)


def test_windows_read_sharing_violation_is_bounded(tmp_path,monkeypatch):
    path=tmp_path/'state.json';write(path,{'version':3});original=Path.read_text;calls=[]
    def transient(self,*a,**k):
        if self==path:
            calls.append(1)
            if len(calls)<3:raise PermissionError('sharing violation')
        return original(self,*a,**k)
    monkeypatch.setattr(Path,'read_text',transient)
    assert read(path)=={'version':3} and len(calls)==3
    calls.clear()
    monkeypatch.setattr(Path,'read_text',lambda *a,**k:(_ for _ in ()).throw(PermissionError('permanent')))
    with pytest.raises(PermissionError):read(path)
