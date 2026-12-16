"""Default comparison handoff, actual choice, image evidence and recovery."""
import copy,time
from pathlib import Path
import pytest
from native3d.storage import read,write
from native3d.server import content
from native3d.delivery import project
from test_fast_perception import fast, scene, final, native


def begin(fast):
    service,tasks=fast;tasks.config['perception']['review_refinement']=True
    return service,tasks,tasks.begin_perception('case')['task_id']


def draft():
    d=scene()
    d['inventory'].append({'instance_id':'floor','label':'floor','role':'shell','category':'floor'})
    d['estimated_layout'].append({'instance_id':'floor','position_xyz':[0,0,0],'size_wdh':[4,4,.1],'yaw_deg':0,'confidence':.9,'support_class':'floor','source':'vlm_estimate'})
    d['relations'].append({'subject':'table','relation':'supported_by','target':'floor','confidence':.9})
    d['self_check']=final()['self_check']
    return d


def choose(selection):
    d=final();d['refinement_review']={'selection':selection,'reason':'Compared original reference and both same-scale BEVs; selected supported layout.','inspected_bev':True}
    return d


def test_reference_only_shortcut_defers_to_two_images_and_explicit_choice(fast):
    _,t,tid=begin(fast);card=t.review_perception('case',tid,result=draft(),complete_if_checked=True)
    assert card['result']['refine_enabled'] and card['result']['completion_deferred'] and not card.get('submission_accepted')
    comp=card['result']['refinement_comparison'];assert comp['status']=='available' and len(comp['image_paths'])==2
    assert comp['changed_count']>=1 and 'table' in comp['changed_ids']
    assert sum(b.type=='image' for b in content(card,operation='review_perception'))>=2
    with pytest.raises(ValueError,match='E_REFINEMENT_CHOICE'):t.submit_perception('case',tid,result=final())
    bad=choose('refined');bad['refinement_review']['inspected_bev']=False
    with pytest.raises(ValueError,match='inspect'):t.submit_perception('case',tid,result=bad)


def test_select_refined_adopts_actual_result_and_parent_local_child(fast):
    s,t,tid=begin(fast);d=draft()
    d['estimated_layout'][1]['position_xyz']={'parent_offset_xyz':[0,0,.75]}
    card=t.review_perception('case',tid,result=d);expected=read(Path(card['result']['refinement_comparison']['candidate_path']))
    result=t.submit_perception('case',tid,result=choose('refined'));actual=read(Path(result['graph_path']))
    assert actual['refinement_status']=='applied' and actual['refinement_review']['selection']=='refined'
    assert len(actual['refinement_history'])==1
    assert actual['estimated_layout'][0]['position_xyz']==pytest.approx(expected['estimated_layout'][0]['position_xyz'])
    assert actual['estimated_layout'][1]['position_xyz']==pytest.approx(expected['estimated_layout'][1]['position_xyz'])
    assert actual['estimated_layout'][1]['position_xyz'][2]>.84
    assert read(s.paths('case').state)['version']==0


def test_select_original_preserves_estimate_and_records_rejection(fast):
    _,t,tid=begin(fast);d=draft();t.review_perception('case',tid,result=d)
    result=t.submit_perception('case',tid,result=choose('original'));data=read(Path(result['graph_path']))
    assert data['refinement_status']=='rejected' and data['refinement_review']['selection']=='original'
    assert data['estimated_layout'][0]['position_xyz']==[0,0,0]
    assert data['estimated_layout'][1]['position_xyz']==[0,0,.75]
    assert all(r['source']=='vlm_estimate' for r in data['estimated_layout'])


def test_repeated_review_and_restart_reuse_calculation_and_images(fast,monkeypatch):
    _,t,tid=begin(fast);card=t.review_perception('case',tid,result=draft())
    from native3d import refinement
    monkeypatch.setattr(refinement,'refine',lambda **kw:pytest.fail('Comparison recalculated'))
    again=t.review_perception('case',tid)
    assert again['result']['refinement_comparison']==card['result']['refinement_comparison']
    recovered=t.get_specialist_task('case',tid)
    assert recovered['result']['refinement_comparison']['revision']==1 and len(recovered['artifacts'])>=2
    assert len(t._task('case',tid)[1]['refinements'])==1


def test_shared_axes_red_pose_metadata_including_z_only(fast):
    _,t,tid=begin(fast);card=t.review_perception('case',tid,result=draft());comp=card['result']['refinement_comparison']
    metas=[read(Path(p).with_name('layout_review.json')) for p in comp['image_paths']]
    assert metas[0]['bounds_xy']==metas[1]['bounds_xy'] and metas[0]['highlighted_ids']==metas[1]['highlighted_ids']
    for meta in metas:
        table=next(r for r in meta['items'] if r['instance_id']=='table')
        assert table['highlighted'] and 'z ' in table['change_annotation']
    assert any(abs(r['delta_xyz'][2])>.01 for r in comp['changes'])


def test_failed_refine_does_not_fake_adoption_or_retry(fast,monkeypatch):
    _,t,tid=begin(fast)
    from native3d import refinement
    monkeypatch.setattr(refinement,'refine',lambda **kw:(_ for _ in ()).throw(RuntimeError('fixture solver failed')))
    card=t.review_perception('case',tid,result=draft());comp=card['result']['refinement_comparison']
    assert comp['status']=='unavailable' and comp['error'] and comp['changed_count']==0
    with pytest.raises(ValueError,match='candidate unavailable'):t.submit_perception('case',tid,result=choose('refined'))
    result=t.submit_perception('case',tid,result=choose('unavailable'));data=read(Path(result['graph_path']))
    assert not data['refinement_history'] and data['refinement_review']['selection']=='unavailable'
    assert data['refinement_status']=='unavailable'
    assert data['estimated_layout'][0]['position_xyz']==[0,0,0]


def test_tampered_candidate_cannot_be_adopted(fast):
    _,t,tid=begin(fast);card=t.review_perception('case',tid,result=draft());p=Path(card['result']['refinement_comparison']['candidate_path'])
    d=read(p);d['estimated_layout'][0]['position_xyz'][0]=999;write(p,d)
    with pytest.raises(ValueError,match='E_REFINEMENT_CHANGED'):t.submit_perception('case',tid,result=choose('refined'))


def test_expert_override_is_not_mislabeled_as_refiner_output(fast):
    _,t,tid=begin(fast);t.review_perception('case',tid,result=draft());f=choose('refined')
    f['updates']=[{'instance_id':'book','position_xyz':[.2,0,.75]}]
    c=t.submit_perception('case',tid,result=f);d=read(Path(c['graph_path']))
    assert d['estimated_layout'][1]['source']=='vlm_estimate' and d['estimated_layout'][1]['position_xyz']==[.2,0,.75]


def test_expired_choice_is_partial_without_claimed_inspection(fast):
    _,t,tid=begin(fast);t.review_perception('case',tid,result=draft());folder,session=t._task('case',tid)
    session['deadline_epoch']=time.time()-1;write(folder/'session.json',session)
    c=t.submit_perception('case',tid,result=final());d=read(Path(c['graph_path']))
    assert d['status']=='partial' and not d['self_review']['inspected_bev'] and d['refinement_review']['selection']=='unavailable'
    assert d['refinement_status']=='unreviewed'
    assert d['estimated_layout'][0]['position_xyz']==[0,0,0]


def test_adopted_choice_reason_survives_parent_short_card(fast):
    _,t,tid=begin(fast);t.review_perception('case',tid,result=draft());c=t.submit_perception('case',tid,result=choose('refined'))
    projected=project(c,operation='submit_perception')
    assert projected['result']['refinement_review']['selection']=='refined'
    assert projected['result']['refinement_review']['reason'] and 'inventory' not in projected['result']
