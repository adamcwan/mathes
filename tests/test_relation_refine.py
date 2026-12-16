"""Deterministic geometry/transport checks, without external models or scenes."""
import copy,math
import numpy as np
import pytest
from native3d.refinement import refine,request_from_graph


def box(i,p=(0,0,0),s=(1,.5,1),yaw=0,**kwargs):
    return dict(instance_id=i,position_xyz=p,size_wdh=s,yaw_deg=yaw,confidence=.8,**kwargs)


def lookup(result):return {r['instance_id']:r for r in result['refined_estimates']}


def rot(a):
    a=math.radians(a);return np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])


def test_parent_translation_and_rotation_transport_nested_unknown_heading():
    rows=[box('host'),box('child',(1,0,.8),(.2,.1,.2),yaw=None),box('grandchild',(1.1,0,1),(.05,.05,.1)),box('target',(-2,0,0))]
    r=refine(estimates=rows,parents={'child':'host','grandchild':'child'},fixed_ids=['target'],
             edges=[dict(subject='host',relation='facing',target='target',angular_tolerance_deg=0)])
    out=lookup(r);h=out['host']
    assert h['yaw_deg']==pytest.approx(90,abs=.1)
    assert out['child']['yaw_deg'] is None
    assert np.allclose(out['child']['position_xyz'][:2],np.array(h['position_xyz'][:2])+rot(h['yaw_deg'])@np.array([1,0]),atol=1e-7)
    assert np.allclose(out['grandchild']['position_xyz'][:2],np.array(h['position_xyz'][:2])+rot(h['yaw_deg'])@np.array([1.1,0]),atol=1e-7)
    assert out['grandchild']['yaw_deg']==pytest.approx(h['yaw_deg'],abs=1e-7)
    assert out['child']['size_wdh']==list(rows[1]['size_wdh'])


def test_mounted_thin_axis_alignment_preserves_dimensions_and_unrelated_pose():
    rows=[box('floor',s=(4,4,.1),support_class='floor'),box('wall',(-2,0,0),(4,.1,3),90,support_class='wall'),
          box('panel',(-1.9,0,1),(.08,.7,1),90),box('other',(0,1,0))]
    r=refine(estimates=rows,host_ids=['other'],parents={'panel':'wall'},edges=[dict(subject='panel',relation='mounted_on',target='wall')])
    out=lookup(r)
    assert out['panel']['size_wdh']==[.08,.7,1]
    assert abs(out['panel']['yaw_deg'])<.1
    assert out['wall']['position_xyz']==list(rows[1]['position_xyz']) and out['wall']['yaw_deg']==90
    assert out['other']['position_xyz']==list(rows[3]['position_xyz']) and out['other']['yaw_deg']==0
    assert any('semantic front' in s for s in r['limitations'])
    assert all(c['satisfied'] for c in r['constraint_diagnostics'])


def test_unknown_host_surface_preserves_seat_height_not_bbox_top():
    r=refine(estimates=[box('seat',s=(1,1,1.2)),box('bag',(0,0,.45),(.2,.1,.3))],
             parents={'bag':'seat'},edges=[dict(subject='bag',relation='supported_by',target='seat')])
    assert lookup(r)['bag']['position_xyz'][2]==pytest.approx(.45)
    assert any('Support surface unknown' in s for s in r['limitations'])


def test_inside_is_not_on_and_does_not_lift_cubby_contents():
    r=refine(estimates=[box('cabinet',s=(1,1,2)),box('book',(0,0,.2),(.2,.2,.3))],
             parents={'book':'cabinet'},edges=[dict(subject='book',relation='inside',target='cabinet',containment='full')])
    assert lookup(r)['book']['position_xyz'][2]==pytest.approx(.2)


def test_hanging_chain_orients_panel_without_forcing_it_against_wall():
    rows=[box('floor',s=(4,4,.1),support_class='floor'),box('wall',(-2,0,0),(4,.1,3),90,support_class='wall'),
          box('rod',(-1.85,0,2),(.1,2,.05),90),box('panel',(-1.7,0,.4),(.08,1.8,1.7),90)]
    r=refine(estimates=rows,parents={'rod':'wall','panel':'wall'},edges=[
        dict(subject='rod',relation='mounted_on',target='wall'),dict(subject='panel',relation='hanging_from',target='rod')])
    out=lookup(r)
    assert r['parent_map']['panel']=='rod'
    assert abs(out['rod']['yaw_deg'])<.1 and abs(out['panel']['yaw_deg'])<.1
    assert out['panel']['position_xyz'][0]-(-1.95)-.04>.005 # not forced flush to wall
    assert np.linalg.norm(np.array(out['panel']['position_xyz'][:2])-np.array(out['rod']['position_xyz'][:2]))==pytest.approx(.15,abs=.002)


def test_consistent_layout_and_bbox_overlap_are_not_rearranged():
    rows=[box('a'),box('b')]
    r=refine(estimates=rows)
    assert all(c['delta_xyz']==[0,0,0] and c['delta_yaw_deg']==0 for c in r['changes'])
    assert r['energy']['after']==0


def test_impossible_relations_are_partial_and_bounded_not_a_false_pass():
    r=refine(estimates=[box('a'),box('left',(-2,0,0)),box('right',(2,0,0))],fixed_ids=['left','right'],
             edges=[dict(subject='a',relation='faces',target='left'),dict(subject='a',relation='faces',target='right')],max_axis_shift_m=.05)
    assert r['status']=='partial' and any(not d['satisfied'] for d in r['constraint_diagnostics'])
    assert max(abs(v) for c in r['changes'] for v in c['delta_xyz'])<=.050001


def test_unknown_heading_keeps_child_in_request_and_unknown_at_output():
    g={'inventory':[{'instance_id':'a','role':'host'},{'instance_id':'b','role':'child','parent_id':'a'}],
       'estimated_layout':[box('a'),box('b',(0,0,.5),yaw=None)],'relations':[]}
    req,omitted=request_from_graph(g)
    assert not omitted and req['parents']=={'b':'a'}
    assert lookup(refine(**req))['b']['yaw_deg'] is None


def test_fixed_pose_is_not_restored_after_the_solve_or_detached_from_children():
    rows=[box('a'),box('b',(0,0,1)),box('c',(0,0,1.5)),box('target',(-2,0,0))]
    r=refine(estimates=rows,parents={'b':'a','c':'b'},fixed_ids=['b','target'],
             edges=[dict(subject='a',relation='faces',target='target',angular_tolerance_deg=0)])
    assert lookup(r)['b']['position_xyz']==[0,0,1] and lookup(r)['b']['yaw_deg']==0
    assert lookup(r)['c']['position_xyz']==[0,0,1.5]


def test_cycles_rejected_and_confidence_never_raised():
    with pytest.raises(ValueError,match='Cyclic'):
        refine(estimates=[box('a'),box('b')],parents={'a':'b','b':'a'})
    r=refine(estimates=[box('a')])
    assert lookup(r)['a']['confidence']==.8


def test_names_do_not_select_scene_specific_rules():
    rows=[box('a'),box('b',(0,0,.45),(.2,.1,.2))]
    first=refine(estimates=rows,parents={'b':'a'},edges=[dict(subject='b',relation='supported_by',target='a')])
    mapping={'a':'arbitrary_machine','b':'arbitrary_prop'};renamed=copy.deepcopy(rows)
    for row in renamed:row['instance_id']=mapping[row['instance_id']]
    second=refine(estimates=renamed,parents={mapping['b']:mapping['a']},edges=[dict(subject=mapping['b'],relation='supported_by',target=mapping['a'])])
    assert np.allclose(lookup(first)['b']['position_xyz'],lookup(second)[mapping['b']]['position_xyz'])


def test_host_translation_carries_a_nested_child_without_world_snapback():
    rows=[box('floor',s=(4,4,.1),support_class='floor'),box('wall',(0,-2,0),(4,.1,3),support_class='wall'),
          box('host',(0,-1.8,0)),box('child',(.2,-1.8,.4),(.2,.1,.2),yaw=None)]
    r=refine(estimates=rows,parents={'child':'host'},edges=[dict(subject='host',relation='against',target='wall')])
    d={c['instance_id']:np.array(c['delta_xyz']) for c in r['changes']}
    assert np.linalg.norm(d['host'])>.05 and np.allclose(d['child'],d['host'],atol=1e-7)




def test_facing_cone_does_not_force_a_valid_pose_to_track_target_centre():
    r=refine(estimates=[box('seat'),box('table',(1,1,0))],edges=[dict(subject='seat',relation='facing',target='table')])
    assert r['status']=='completed'
    assert all(np.linalg.norm(c['delta_xyz'])<1e-8 and abs(c['delta_yaw_deg'])<1e-8 for c in r['changes'])


def test_unknown_support_preserves_relative_height_when_support_moves():
    rows=[box('floor',s=(4,4,.1),support_class='floor'),box('support',s=(1,1,1.2)),box('prop',(0,0,.45),(.1,.1,.1))]
    r=refine(estimates=rows,edges=[dict(subject='support',relation='supported_by',target='floor'),
                                dict(subject='prop',relation='supported_by',target='support')])
    out=lookup(r)
    assert out['support']['position_xyz'][2]>.09
    assert out['prop']['position_xyz'][2]-out['support']['position_xyz'][2]==pytest.approx(.45,abs=.002)
    assert any(c['edge'].get('measurement_source')=='initial_relative_height_not_measured_contact' for c in r['constraint_diagnostics'])


def test_child_row_rotates_in_the_common_parent_frame_not_world_frame():
    rows=[box('host'),box('a',(-.4,0,.8),(.1,.1,.1)),box('b',(0,0,.8),(.1,.1,.1)),box('c',(.4,0,.8),(.1,.1,.1)),box('target',(-2,0,0))]
    r=refine(estimates=rows,parents={i:'host' for i in ['a','b','c']},fixed_ids=['target'],
             groups=[{'kind':'row','members':['a','b','c']}],
             edges=[dict(subject='host',relation='faces',target='target',angular_tolerance_deg=0)])
    out=lookup(r);delta=np.array(out['c']['position_xyz'][:2])-np.array(out['a']['position_xyz'][:2])
    assert np.allclose(delta,rot(out['host']['yaw_deg'])@np.array([.8,0]),atol=1e-6)
    assert r['status']=='completed'
