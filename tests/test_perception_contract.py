"""Synthetic offline contracts; these are not full-scene model performance results."""
import copy
import pytest
from native3d.perception_contract import ScenePerception,validate_result
from native3d.specialists import Specialists
from test_specialists import Backend


def scene():
    return {'status':'completed','summary':'A book supported by a table','scope':'scene',
        'coordinate_frame':'reference_camera_canonical','units':'metres_degrees',
        'inventory':[{'instance_id':'table','label':'table','category':'furniture','role':'host','importance':'primary'},
                     {'instance_id':'book','label':'red book','category':'book','role':'child','parent_id':'table'}],
        'relations':[{'subject':'book','relation':'on','target':'table','confidence':.8}],
        'estimated_layout':[{'instance_id':'table','position_xyz':[0,0,0],'size_wdh':[1,.6,.75],'yaw_deg':0,'confidence':.5},
                            {'instance_id':'book','position_xyz':[0,0,.75],'size_wdh':[.2,.1,.03],'yaw_deg':0,'confidence':.5,'support_class':'on'}],
        'camera':{'projection':'unknown','position_xyz':None,'look_at':None,'confidence':.2,'notes':'Single image does not determine focal length'},
        'scene':{'scene_type':'partial','shell_layout':'none','has_ceiling':None,'room_size_wdh':None,'scale_assumption':'Assumed one-metre table width; not measured'},
        'coverage':{'inventory_complete':True,'omitted_regions':[]},'uncertainties':['Scale ambiguous']}


def test_full_scene_includes_inventory_relations_camera_structure():
    d=validate_result(scene(),{'scope':'scene'},[])
    assert len(d['inventory'])==2 and d['relations'][0]['relation']=='on'
    assert d['scene']['room_size_wdh'] is None and d['camera']['position_xyz'] is None
    assert d['refinement_status']=='not_requested'


@pytest.mark.parametrize('change',[lambda d:d['estimated_layout'].pop(),
    lambda d:d['relations'][0].update(target='missing'),
    lambda d:d['inventory'][0].update(parent_id='book'),
    lambda d:d['coverage'].update(inventory_complete=False),
    lambda d:d['estimated_layout'][0].update(size_wdh=[-1,1,1])])
def test_invalid_scene_contract_is_rejected(change):
    d=scene();change(d)
    with pytest.raises(ValueError):ScenePerception.model_validate(d)


def test_cannot_claim_refine_without_executed_tool():
    d=scene();d['estimated_layout'][0]['source']='vlm_refined'
    with pytest.raises(ValueError,match='no actual tool evidence'):validate_result(d,{'scope':'scene'},[])


def test_full_scene_subagent_refine_then_submit(tmp_path):
    d=scene()
    raw=[{k:v for k,v in x.items() if k!='source'} for x in d['estimated_layout']]
    for x in d['estimated_layout']:x['source']='vlm_refined'
    backend=Backend([('refine_layout',{'estimates':raw,'edges':[{'subject':'book','relation':'on','target':'table'}],'host_ids':['table']}),('submit',d)])
    s=Specialists(backend_factory=lambda *a:backend)
    s.registry=lambda *a:(_ for _ in ()).throw(AssertionError('No learned providers allowed'))
    r=s.perceive({'scope':'scene','goal':'Entire scene','reference_image':None},tmp_path)
    assert r['status']=='completed' and r['refinement_status']=='applied'
    assert len(r['estimated_layout'])==2 and len(r['refinement_history'])==1
    assert backend.calls==2


def test_scope_cannot_silently_shrink():
    d=scene();d['scope']='local'
    with pytest.raises(ValueError,match='scope differs'):validate_result(d,{'scope':'scene'},[])


def test_service_retains_perception_report_on_resume(tmp_path):
    from native3d.service import SceneService
    from test_service import Engine
    class Perceiver:
        def perceive(self,task,folder):
            assert task['scope']=='scene' and 'ALL' not in task['goal']
            return validate_result(scene(),task,[])
    s=SceneService(tmp_path,Engine(),Perceiver());s.initialize('run','Whole reference')
    r=s.perceive_scene('run')
    assert r['ok']
    s=SceneService(tmp_path,Engine(),Perceiver())
    assert s.get_context('run')['perception_reports'][-1]['scope']=='scene'
