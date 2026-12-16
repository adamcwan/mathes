"""Regression tests for dining failure mechanisms; no paid models/providers."""
import copy
import json
import time
from pathlib import Path
import pytest
from native3d.refinement import refine,request_from_graph
from native3d.storage import read,write
from native3d.asset_batches import AssetBatches
from native3d.service import SceneService
from test_native_tasks import native,scene,wait
from test_planned_handoff import ready,plan


def test_compact_perception_handoff_commits_full_graph_without_parent_read(native):
    service,tasks=native;tid=tasks.begin_perception('case')['task_id']
    card=tasks.submit_perception('case',tid,result=scene())
    assert 'estimated_layout' not in card['result'] and 'inventory' not in card['result']
    assert len(card['result']['inventory_index'])==2
    registered=service.set_target_graph('case',graph_path=card['graph_path'],source='native specialist')
    state=read(service.paths('case').state)
    assert len(state['target_graph']['estimated_layout'])==2
    full=tasks.submit_perception('case',tid,result_detail='full')
    assert len(full['result']['relations'])==1 and full['result_detail']=='full'
    assert 'estimated_layout' not in tasks.submit_perception('case',tid)['result']


def test_scene_refine_review_is_real_and_adoption_can_be_rejected(native):
    service,tasks=native;tasks.config['require_scene_refine_review']=True
    tid=tasks.begin_perception('case')['task_id'];folder,_=tasks._task('case',tid);draft=folder/'draft.json';write(draft,scene())
    with pytest.raises(ValueError,match='REFINE_REVIEW_REQUIRED'):tasks.submit_perception('case',tid,result=scene())
    job=tasks.refine_layout('case',tid,graph_path=str(draft))['job_id']
    result=wait(tasks,tid,job)
    assert len(result['result']['image_paths'])==2
    data=scene();data['refinement_review']={'selection':'original','reason':'Original supported relation retained after comparing both BEVs','refine_job_id':job,'inspected_bev':True}
    card=tasks.submit_perception('case',tid,result=data)
    assert card['result']['refinement_status']=='rejected'
    assert read(Path(card['full_report_path']))['refinement_history']


def test_partial_can_disclose_unavailable_refine(native):
    _,tasks=native;tasks.config['require_scene_refine_review']=True
    tid=tasks.begin_perception('case')['task_id'];data=scene();data['status']='partial'
    data['refinement_review']={'selection':'unavailable','reason':'Insufficient reliable dimensions','inspected_bev':False}
    assert not tasks.submit_perception('case',tid,result=data)['ok']


def room_graph():
    return {'coordinate_frame':'reference_camera_canonical','inventory':[
        {'instance_id':'floor','role':'shell','category':'floor'},
        {'instance_id':'wall','role':'shell','category':'wall'},
        {'instance_id':'panel','role':'host','category':'art'}],
        'estimated_layout':[
          {'instance_id':'floor','position_xyz':[0,0,-.1],'size_wdh':[4,4,.1],'yaw_deg':0,'confidence':.8,'support_class':'floor'},
          {'instance_id':'wall','position_xyz':[0,-2,0],'size_wdh':[4,.1,3],'yaw_deg':0,'confidence':.8,'support_class':'wall'},
          {'instance_id':'panel','position_xyz':[0,-2.03,1],'size_wdh':[1,.08,1],'yaw_deg':0,'confidence':.6,'support_class':'hang'}],
        'relations':[{'subject':'panel','relation':'attached_to','target':'wall','confidence':.8}]}


def test_refine_uses_actual_inner_plane_and_does_not_project_panel_outside():
    request,omitted=request_from_graph(room_graph());out=refine(**request)
    wall=out['wall_planes'][0]
    assert wall['inward_normal']==[0,1,0] and wall['point'][1]==pytest.approx(-1.95)
    panel=next(r for r in out['refined_estimates'] if r['instance_id']=='panel')
    assert panel['position_xyz'][1]-.04>=-1.951
    assert out['effective_edges'][0]['relation']=='against' and not omitted


def test_refine_unknown_boxes_and_ambiguous_attachment_are_not_guessed():
    g=room_graph();g['estimated_layout'][2]['position_xyz']=None
    request,omitted=request_from_graph(g)
    assert omitted==['panel'] and len(request['estimates'])==2 and not request['edges']
    g=room_graph();g['relations'][0]['target']='floor'
    request,_=request_from_graph(g);out=refine(**request)
    assert not out['effective_edges'] and any('Ambiguous attachment' in x for x in out['limitations'])


def test_floor_support_alias_is_actually_projected():
    g=room_graph();g['estimated_layout'][2].update(position_xyz=[0,0,.2],support_class='on')
    g['relations']=[{'subject':'panel','relation':'supported_by','target':'floor','confidence':.9}]
    req,_=request_from_graph(g);out=refine(**req)
    row=next(x for x in out['refined_estimates'] if x['instance_id']=='panel')
    assert abs(row['position_xyz'][2])<.03


def test_delta_handoff_after_explicit_accept_replays_and_survives_restart(ready,monkeypatch):
    service,jobs,engine=ready
    monkeypatch.setattr(jobs,'import_code',lambda *args,**kwargs:'# retained provider mesh')
    data=plan();data['units'].append({'id':'copy','route':'creator'})
    pid=service.set_build_plan('r',1,'plan',plan=data)['build_plan']['plan_id']
    bid=service.create_asset_batch('r',idempotency_key='batch',plan_id=pid)['batch']['batch_id']
    jobs.items['J0']['status']='REVIEW_READY';jobs.items['J1'].update(status='REVIEW_READY',visual_verdict='revise')
    first=service.await_asset_batch('r',bid,0,False)['batch']
    assert first['import_result']['imported_instances']==['host'] and len(first['decision_required'])==1
    assert read(service.paths('r').state)['version']==1
    service.review_asset_batch('r',bid,[{'job_id':'J1','action':'accept'}])
    second=service.await_asset_batch('r',bid,0,False)['batch']
    assert second['handoff_status']=='imported' and not second['decision_required']
    assert second['import_result']['imported_instances']==['copy']
    assert jobs.submissions==2 and read(service.paths('r').state)['version']==2
    resumed=SceneService(service.runs_root,engine,jobs)
    replay=resumed.await_asset_batch('r',bid,0,False)['batch']
    assert replay['import_result']['replayed'] and engine.calls==2
    assert len(read(service.paths('r').state)['assemblies'])==2


def test_wait_hint_is_deadline_bounded_and_retains_original_batch():
    record={'batch_id':'B'+'1'*24,'deadline_epoch':time.time()+12}
    hint=AssetBatches.wait_hint(record)
    assert 0<hint['sleep_seconds']<=12 and hint['resume_batch_id']==record['batch_id']
    assert not hint['short_poll_fallback']
    record['deadline_epoch']=time.time()-1
    assert AssetBatches.wait_hint(record)['sleep_seconds']==0


def test_legacy_import_receipt_skips_existing_meshes_without_reimport(ready):
    s,jobs,e=ready;pid=s.set_build_plan('r',1,'p',plan=plan())['build_plan']['plan_id']
    bid=s.create_asset_batch('r',idempotency_key='b',plan_id=pid)['batch']['batch_id']
    jobs.items['J0']['status']='REVIEW_READY'
    first=s.await_asset_batch('r',bid,0,False)['batch']['import_result']
    p=s.paths('r');state=read(p.state)
    for row in state['assemblies'].values():row.pop('import_identity');row.pop('candidate_revision')
    state['requests']['handoff_'+bid]={'result':first,'signature':'legacy'};s._save(p,state)
    again=s.await_asset_batch('r',bid,0,False)['batch']['import_result']
    assert again['replayed'] and e.calls==1


def test_removed_imported_instance_is_not_silently_recreated(ready):
    s,jobs,e=ready;pid=s.set_build_plan('r',1,'p',plan=plan())['build_plan']['plan_id']
    bid=s.create_asset_batch('r',idempotency_key='b',plan_id=pid)['batch']['batch_id'];jobs.items['J0']['status']='REVIEW_READY'
    s.await_asset_batch('r',bid,0,False)
    p=s.paths('r');state=read(p.state);state['manifest']['objects']={}
    s._save(p,state)
    again=s.await_asset_batch('r',bid,0,False)['batch']
    assert again['handoff_status']=='blocked' and 'HISTORY_STALE' in again['import_result']['error']
    assert e.calls==1


def test_old_front_cache_is_invalid_after_renormalization(tmp_path):
    import os
    from native3d.specialists import legacy_imports
    legacy_imports()
    from assets.front_yaw_picker import load_job_front_pick
    normal=tmp_path/'generator/candidates/a/normalize';pick=normal/'front_pick/front_pick.json'
    write(pick,{'ok':True,'choice':'A','applied':True});os.utime(pick,(100,100))
    marker=normal/'normalization.json';write(marker,{'revision':'world_xy_v2'});os.utime(marker,(200,200))
    assert load_job_front_pick(tmp_path) is None
    os.utime(pick,(300,300))
    assert load_job_front_pick(tmp_path)['choice']=='A'


def test_acceptance_is_scoped_to_candidate_revision(ready,monkeypatch):
    s,jobs,e=ready;pid=s.set_build_plan('r',1,'p',plan=plan())['build_plan']['plan_id']
    bid=s.create_asset_batch('r',idempotency_key='b',plan_id=pid)['batch']['batch_id']
    jobs.items['J0'].update(status='REVIEW_READY',visual_verdict='revise')
    s.review_asset_batch('r',bid,[{'job_id':'J0','action':'accept'}])
    original=AssetBatches._item
    def changed(self,*args,**kwargs):
        row=original(self,*args,**kwargs);row.update(candidate_revision=2,status='REVIEW_READY',review_required=True)
        return row
    monkeypatch.setattr(AssetBatches,'_item',changed)
    result=s.await_asset_batch('r',bid,0,False)['batch']
    assert result['handoff_status']=='decision_required' and e.calls==0 and jobs.submissions==1


@pytest.mark.skipif(not __import__('os').environ.get('NATIVE3D_TEST_BLENDER'),reason='Local Blender opt-in; no providers')
def test_real_blender_internal_files_fit_long_windows_run_path(tmp_path):
    import os
    from native3d.blender import BlenderEngine
    folder=tmp_path
    while len(str(folder.resolve()))<222:folder=folder/'nested_path'
    result=BlenderEngine(os.environ['NATIVE3D_TEST_BLENDER'])._run(None,folder,"manifest={'status':'completed'}")
    assert result['status']=='completed'
