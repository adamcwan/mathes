"""Offline review artifacts and target/scene separation; no model credentials."""
import copy
import json
import time
from types import SimpleNamespace
from PIL import Image
from native3d.layout_preview import layout_preview
from native3d.storage import read, write, digest
from native3d.service import SceneService
from native3d.server import content
from native3d.specialists import Specialists
from native3d.verification import visual_branch, CallBudget
from test_perception_contract import scene
from test_service import Engine


def test_bev_preserves_unknowns_and_distinguishes_yaw_from_semantic_front(tmp_path):
    graph=scene();graph['estimated_layout'][0]['yaw_deg']=90
    graph['estimated_layout'][1]['position_xyz']=None
    graph['estimated_layout'][1]['size_wdh']=None
    result=layout_preview(graph,tmp_path)
    meta=read(tmp_path/'layout_review.json')
    assert result['status']=='ready' and result['unknown_positions']==['book']
    assert not meta['items'][1]['drawn'] and meta['items'][1]['position_xyz'] is None
    assert abs(meta['items'][0]['estimated_heading_xy'][0]+1)<1e-8
    assert meta['pixel_mapping']['positive_x']=='left' and meta['pixel_mapping']['positive_y']=='down'
    assert 'front_world' not in meta['items'][0]
    with Image.open(result['image_paths'][0]) as im:
        im.verify()
    # A positioned object with unknown extent/yaw stays a centre marker.
    graph['estimated_layout'][1].update(position_xyz=[.3,0,.75],size_wdh=None,yaw_deg=None)
    marker=layout_preview(graph,tmp_path/'marker')
    row=read(tmp_path/'marker/layout_review.json')['items'][1]
    assert marker['status']=='ready' and row['drawn'] and row['footprint_xy'] is None
    assert 'estimated_heading_xy' not in row


def test_perception_returns_image_but_does_not_commit_graph_or_scene(tmp_path):
    class Perceiver:
        def perceive(self,task,folder):return scene()
    engine=Engine();service=SceneService(tmp_path,engine,Perceiver())
    service.initialize('run','Inspect the reference')
    initial=digest(service.paths('run').scene)
    result=service.perceive_scene('run')
    assert result['result']['layout_review']['status']=='ready'
    assert any(c.type=='image' for c in content(result))
    state=read(service.paths('run').state)
    assert state['version']==0 and 'target_graph' not in state
    assert initial==digest(service.paths('run').scene) and engine.calls==0
    assert read(service.paths('run').root/'state/artifacts.json')


def test_host_revision_regenerates_bev_and_invalidates_checks_without_scene_edit(tmp_path):
    engine=Engine();service=SceneService(tmp_path,engine)
    service.initialize('run','Inspect')
    raw=scene();source=tmp_path/'raw_perception.json';write(source,raw);source_hash=digest(source)
    first=service.set_target_graph('run',raw,source=str(source),notes='Initial review')
    state=read(service.paths('run').state)
    state.update(latest_verified=0,latest_full_verified=0,issues={'I1':{'issue_id':'I1','description':'A measured issue','status':'open','objects':['book']}})
    write(service.paths('run').state,state)
    revised=copy.deepcopy(state['target_graph']);revised['estimated_layout'][1]['position_xyz'][0]=.3
    second=service.set_target_graph('run',revised,source='host RGB review',notes='Correct visible placement')
    current=read(service.paths('run').state)
    assert second['graph_version']==2 and current['version']==0 and engine.calls==0
    assert current['latest_full_verified'] is None and current['issues']['I1']['status']=='needs_review'
    assert current['target_graph']['host_notes']=='Correct visible placement'
    assert first['layout_review']['image_paths']!=second['layout_review']['image_paths']
    assert current['target_graph']['layout_review']==second['layout_review']
    assert digest(source)==source_hash
    assert read(service.paths('run').root/'state/target_graph_v0001.json')['estimated_layout'][1]['position_xyz'][0]==0


def test_preview_does_not_fabricate_layout_or_an_unknown_frame(tmp_path):
    assert layout_preview({'inventory':[]},tmp_path)['status']=='unavailable'
    graph=scene();graph['coordinate_frame']='arbitrary_world'
    assert layout_preview(graph,tmp_path)['status']=='unavailable'
    assert not list(tmp_path.glob('*.png'))


def test_visual_tasks_are_image_grounded_not_supplied_numeric_layout(tmp_path):
    captured=[]
    class Backend:
        def __init__(self,role):self.role=role
        def decide(self,**kwargs):
            payload=json.loads(kwargs['messages'][1]['content'][0]['text'])
            captured.append((self.role,payload))
            if self.role=='visual_planner':
                args={'regions':[{'region_id':'a','bbox_xyxy':[0,0,.5,.9],'reason':'visible repeated objects'},
                                 {'region_id':'b','bbox_xyxy':[.5,.1,1,1],'reason':'other coverage'}],
                      'coverage_note':'Two regions only'}
            else:args={'status':'completed','summary':'Mock evidence review','issues':[],
                       'coverage':{k:{'status':'checked','reference_observation':'Visible reference evidence','current_observation':'Visible current evidence'}
                                   for k in ('counts','facing','appearance','image_layout')}}
            return SimpleNamespace(tool='submit',arguments=args)
    reference=tmp_path/'reference.png';current=tmp_path/'current.png'
    Image.new('RGB',(32,32)).save(reference);Image.new('RGB',(32,32)).save(current)
    graph=scene();graph['estimated_layout'][0]['position_xyz']=[999999,999999,999999]
    specialists=Specialists(backend_factory=lambda role,folder:Backend(role))
    result=visual_branch(specialists,{'goal':'Compare','reference_image':str(reference),'target_graph':graph},str(current),
                         CallBudget(6,time.time()+3000),tmp_path/'visual')
    assert result['status']=='completed' and len(captured)==3
    for role,payload in captured:
        assert '999999' not in json.dumps(payload)
        if role=='visual_region':
            assert len(payload['image_order'])==4 and payload['instances'][0]['instance_id']=='table'
