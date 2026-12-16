import pytest
from native3d.fast_perception import expand_draft
from test_fast_perception import scene, fast, final, native
from native3d.storage import read
from pathlib import Path


def draft():
    d=scene();d.pop('inventory');d.pop('estimated_layout');d['relations']=[]
    d['numeric_encoding']='cm_bbox1000_conf100'
    d['items_text']='1|table|=|h|-|-|100,200,0|100,60,75|90|60|-\n2|tray|=|c|1|-|^20,0,75|20,20,5|^0|50|-\n3|cup|=|c|2|-|^0,10,5|6,6,10|^15|40|-'
    return d


def test_nested_parent_local_expands_without_refine_or_confidence_change():
    d=expand_draft(draft());rows={r['instance_id']:r for r in d['estimated_layout']}
    assert rows['2']['position_xyz']==pytest.approx([1,2.2,.75])
    assert rows['3']['position_xyz']==pytest.approx([.9,2.2,.8])
    assert rows['3']['yaw_deg']==105 and rows['3']['confidence']==.4
    assert all(r['source']=='vlm_estimate' for r in rows.values())


def test_parent_local_never_invents_unknown_parent_pose():
    d=draft();d['items_text']=d['items_text'].replace('|90|60|','|-|60|')
    with pytest.raises(ValueError,match='known finite parent yaw'):expand_draft(d)


def test_parent_local_cycles_and_wrong_field_fail_explicitly():
    d=draft();d['items_text']=d['items_text'].replace('table|=|h|-|','table|=|c|3|').replace('|100,200,0|','|^0,0,0|')
    with pytest.raises(ValueError,match='Cyclic'):expand_draft(d)
    d=draft();d['items_text']=d['items_text'].replace('|100,60,75|','|^100,60,75|')
    with pytest.raises(ValueError,match='never bbox/size'):expand_draft(d)


def test_parent_local_packed_and_si_preserve_identical_geometry():
    d=draft();packed=expand_draft(d)
    d.pop('numeric_encoding');d['items_text']='1|table|=|h|-|-|1,2,0|1,.6,.75|90|.6|-\n2|tray|=|c|1|-|^.2,0,.75|.2,.2,.05|^0|.5|-\n3|cup|=|c|2|-|^0,.1,.05|.06,.06,.1|^15|.4|-'
    assert packed==expand_draft(d)


def test_review_parent_changes_propagate_but_explicit_world_override_wins(fast):
    _,t=fast;tid=t.begin_perception('case')['task_id'];t.review_perception('case',tid,result=draft())
    update=final();update['updates']=[{'instance_id':'1','position_xyz':[2,3,0],'yaw_deg':0},
                                  {'instance_id':'3','position_xyz':[8,9,1]}]
    card=t.submit_perception('case',tid,result=update)
    rows={r['instance_id']:r for r in read(Path(card['graph_path']))['estimated_layout']}
    assert rows['2']['position_xyz']==pytest.approx([2.2,3,.75])
    assert rows['2']['yaw_deg']==0
    assert rows['3']['position_xyz']==[8,9,1] and rows['3']['yaw_deg']==15


def test_identical_active_begin_is_idempotent_and_keeps_original_deadline(fast):
    from concurrent.futures import ThreadPoolExecutor
    _,t=fast
    with ThreadPoolExecutor(max_workers=2) as pool:
        cards=list(pool.map(lambda _:t.begin_perception('case'),range(2)))
    assert cards[0]['task_id']==cards[1]['task_id']
    assert cards[0]['deadline_epoch']==cards[1]['deadline_epoch']
    assert len(list(t.service.paths('case').root.glob('perception/*/session.json')))==1


def test_explicit_request_id_survives_submission_and_rejects_changed_input(fast):
    _,t=fast;tid=t.begin_perception('case',request_id='one')['task_id']
    t.review_perception('case',tid,result=draft())
    card=t.submit_perception('case',tid,result=final())
    assert t.begin_perception('case',request_id='one')==card
    with pytest.raises(ValueError,match='REQUEST_ID_REUSED'):t.begin_perception('case',goal='different',request_id='one')
    assert t.begin_perception('case',request_id='two')['task_id']!=tid


def test_review_uses_the_program_generated_draft_path_if_omitted(fast):
    from native3d.storage import write
    _,t=fast;tid=t.begin_perception('case')['task_id'];folder,_=t._task('case',tid)
    write(folder/'draft_input.json',draft())
    assert t.review_perception('case',tid)['result']['reviewed_revision']==1


def test_explicit_facing_target_uses_canonical_positive_y_front():
    d=draft();d['items_text']='1|seat|=|h|-|-|0,0,0|100,100,100|>2|80|-\n2|table|=|h|-|-|100,0,0|100,60,75|>1|70|-'
    r=expand_draft(d)['estimated_layout']
    assert r[0]['yaw_deg']==-90 and r[1]['yaw_deg']==90


def test_facing_target_recomputed_after_target_moves(fast):
    _,t=fast;d=draft();d['items_text']='1|seat|=|h|-|-|0,0,0|100,100,100|>2|80|-\n2|table|=|h|-|-|100,0,0|100,60,75|0|70|-'
    tid=t.begin_perception('case')['task_id'];t.review_perception('case',tid,result=d)
    f=final();f['updates']=[{'instance_id':'2','position_xyz':[0,1,0]}]
    card=t.submit_perception('case',tid,result=f)
    r=read(Path(card['graph_path']))['estimated_layout']
    assert r[0]['yaw_deg']==0


def test_late_review_preserves_partial_without_an_extra_submission_turn(fast):
    import time
    from native3d.storage import write
    _,t=fast;tid=t.begin_perception('case')['task_id'];folder,task=t._task('case',tid)
    task['deadline_epoch']=time.time()-1;write(folder/'session.json',task)
    data=draft();data['self_check']=final()['self_check']
    card=t.review_perception('case',tid,result=data,complete_if_checked=True)
    assert card['submission_accepted'] and card['result']['status']=='partial'
    assert read(folder/'self_review.json')['performed'] is False
    assert len(read(Path(card['graph_path']))['inventory'])==3


def test_typed_wall_plan_canonicalizes_shell_alias_but_not_conflicting_plane():
    d=draft();d['items_text']='w|left wall|=|s|-|-|-|-|-|50|-'
    d['shell_plan']={'corners':{'a':[0,0],'b':[2,1]},'walls':[['w','a','b',0,3,.1]]}
    parsed=expand_draft(d)
    assert parsed['inventory'][0]['category']=='wall'
    assert parsed['estimated_layout'][0]['support_class']=='wall'
    d['items_text']=d['items_text'].replace('left wall|=','left wall|ceiling')
    with pytest.raises(ValueError,match='conflicts'):expand_draft(d)
