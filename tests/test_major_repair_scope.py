from copy import deepcopy
from native3d import repair_scope as scope
from native3d.issue_groups import normalize, review_candidates
from native3d.compact_policy import initial, select
from native3d.collision_priority import recommendations

def f(cls, aspect='appearance', impact=90, iid='floor'):
    return dict(objects=[iid],category='asset_appearance',aspect=aspect,
        repair_class=cls,reference_observation='Reference',current_observation='Current',
        impact_score=impact,actionability='repair',severity='major')

def test_cosmetic_cannot_enter_merge_or_crowd_out_orientation():
    local={'visual_region_1':{'findings':[f('cosmetic_detail')]}}
    assert not normalize(local,{})[0]
    assert not review_candidates({},local,limit=1)

def test_global_can_exclude_or_strip_mixed_candidate_without_rewriting_history():
    obs={'visual_region_1':{'findings':[f('structural_error','shape')]},
         'visual_global':{'repair_scope_review':[dict(candidate_id='floor:asset_appearance',
              repair_class='structural_error',repair_target='Reference solid support; current missing support.')],
              'findings':[],'repair_effects':[{'issue_id':'old','outcome':'improved'}]}}
    original=deepcopy(obs);out=scope.adjudicate(obs,{})
    assert out['visual_region_1']['findings'][0]['current_observation'].endswith('missing support.')
    assert out['visual_global']['repair_effects']==original['visual_global']['repair_effects']
    obs['visual_global']['repair_scope_review'][0]['repair_class']='cosmetic_detail'
    assert not scope.adjudicate(obs,{})['visual_region_1']['findings']
    assert original['visual_region_1']['findings'][0]['current_observation']=='Current'

def test_structure_precedes_appearance_at_all_selection_points():
    fs=[f('major_appearance_error',impact=99,iid='board'),f('structural_error','shape',30,'table')]
    obs={'visual_region_1':{'findings':fs}}
    assert review_candidates({},obs,limit=1)[0]['objects']==['table']
    rows=normalize(obs,{})[0]
    assert select(initial(),rows)[0]['objects']==['table']
    assert recommendations(initial(),rows,1,4)[0]['objects']==['table']

def test_blackboard_defining_pattern_is_not_filtered_as_texture():
    assert scope.filter_result({'findings':[f('major_appearance_error',iid='board')]})['findings']

def test_old_unclassified_history_not_silently_promoted():
    row=f('structural_error');row.pop('repair_class')
    assert not scope.adjudicate({'visual_region_1':{'findings':[row]}},{})['visual_region_1']['findings']

def test_historical_cosmetic_never_reenters_focus_or_recommendations():
    rows=normalize({'visual_region_1':{'findings':[f('major_appearance_error')]}},{})[0]
    rows[0]['repair_class']='cosmetic_detail'
    assert select(initial(),rows)==[]
    assert recommendations(initial(),rows,6,4)==[]

def test_missing_scope_review_does_not_authorize_local_repair():
    out=scope.adjudicate({'visual_region_1':{'findings':[f('structural_error')]}},{})
    assert out['visual_region_1']['findings'][0]['actionability']=='review'
