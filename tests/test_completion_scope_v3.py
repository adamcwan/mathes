import copy
import pytest
from native3d.verification_completion import lighting_coverage,complete_assessment,mark_mapping_gaps
from native3d.verification import enforce_candidate_review
from native3d.specialists import Assessment
from native3d.delivery import project
from native3d.fixed_verifier import normalized_probe
from native3d import memory


def issue(i='I',kind='physics_penetration'):
    return dict(issue_id=i,kind=kind,objects=['a'],description='positive witness',severity='major',confidence=.9,
                status='open',actionability='repair',evidence_ids=['physics'],measurement={})


def assessment():
    return {'status':'partial','summary':'actual evidence','issues':[issue()],
        'candidate_decisions':[{'issue_id':'I','decision':'keep','reason':'positive witness','severity':'major'},
                               {'issue_id':'V','decision':'keep','reason':'paired pixels','source_branch':'visual'}],
        'coverage':dict.fromkeys(('identity','counts','facing','shape','appearance','image_layout','lighting'),'checked'),
        'branches':{b:{'status':'completed'} for b in ('physics','semantic','visual','geometry3d')},
        'unreviewed_candidate_ids':['deferred'],'limitations':[]}


def finish(r,selected_visual=('V',),all_visual=('V','other'),task=None):
    return complete_assessment(r,{'physics','semantic','visual','geometry3d'},{'I'},set(selected_visual),set(all_visual),
        task or {'external_scene':{'registration_source':'assumed_default'}})


@pytest.mark.parametrize('verdict,expected',[('consistent','checked'),('mismatch','checked'),('uncertain','uncertain'),('not_applicable','not_checked')])
def test_lighting_records_check_not_obligation_to_report_a_defect(verdict,expected):
    assert lighting_coverage([{'check_id':'lighting','verdict':verdict}])==expected


def test_missing_or_duplicate_lighting_is_not_manufactured_as_checked():
    assert lighting_coverage([])=='not_checked'
    assert lighting_coverage([{'check_id':'lighting','verdict':'consistent'}]*2)=='not_checked'


def test_full_selected_workset_completes_with_deferred_candidates_retained():
    r=assessment();out=finish(r)
    assert out['status']=='completed' and out['adjudication_status']=='completed'
    assert out['coverage_status']=='partial' and out['scene_quality']=='needs_changes'
    assert out['unreviewed_candidate_ids']==['deferred']
    assert out['coverage']['selected_workset_complete'] is True
    assert out['coverage']['all_candidates_adjudicated'] is False
    assert out['coverage']['full_validation_eligible'] is False
    Assessment.model_validate(out)


def test_ids_not_counts_define_visual_completion():
    r=assessment();r['candidate_decisions'][-1]['issue_id']='different'
    out=finish(r);assert out['status']=='partial'
    assert out['coverage']['missing_selected_visual_ids']==['V']


def test_uncertain_disposition_is_reviewed_without_becoming_confirmed():
    r=assessment();r['candidate_decisions'][0]['decision']='uncertain';r['issues'][0]['status']='needs_review'
    out=finish(r);assert out['adjudication_status']=='completed' and out['scene_quality']=='undetermined'


def test_unavailable_geometry_or_identity_keeps_coverage_partial_but_execution_finishes():
    r=assessment();r['branches']['geometry3d']['status']='partial'
    r['branches']['semantic']['coverage']={'missing_reference_geometry_count':3,'evaluated':0,'unverified_relations':2}
    out=finish(r);assert out['execution_status']=='completed' and out['coverage_status']=='partial'
    assert not out['coverage']['full_validation_eligible']


@pytest.mark.parametrize('failure',['observer','branch','missing_numeric','missing_visual','invalid_decision'])
def test_actual_failures_remain_partial(failure):
    r=assessment()
    if failure=='observer':r['coverage']['visual_windows']={'status':'partial'}
    elif failure=='branch':r['branches']['physics']['status']='failed'
    elif failure=='missing_numeric':r['candidate_decisions']=r['candidate_decisions'][1:]
    elif failure=='missing_visual':r['candidate_decisions']=r['candidate_decisions'][:1]
    else:r['coverage']['candidate_validation_errors']=['duplicate']
    assert finish(r)['status']=='partial'


def test_true_exhaustive_coverage_is_distinct_from_problem_free_scene():
    r=assessment();r['unreviewed_candidate_ids']=[]
    out=finish(r,all_visual=('V',),task={'external_scene':{'registration_source':'independent_evidence'}})
    assert out['coverage_status']=='complete' and out['coverage']['full_validation_eligible']
    assert out['scene_quality']=='needs_changes'


def test_bounded_enforcement_retains_nonselected_issue_without_requiring_its_verdict():
    candidates=[issue('I'),issue('D')];r=assessment();r['candidate_decisions']=r['candidate_decisions'][:1]
    out=enforce_candidate_review(r,candidates,{},review_ids={'I'})
    assert out['coverage']['missing_selected_candidate_ids']==[]
    assert out['unreviewed_candidate_ids']==['D'] and out['coverage']['deferred_numeric_count']==1
    assert next(i for i in out['issues'] if i['issue_id']=='D')['status']=='needs_review'
    with pytest.raises(ValueError):enforce_candidate_review(assessment(),candidates,{},review_ids={'unknown'})


def test_same_count_cannot_hide_missing_numeric_or_duplicate_decision():
    r=assessment();r['candidate_decisions']=[{'issue_id':'I','decision':'keep','reason':'witness'}]*2
    out=enforce_candidate_review(r,[issue('I'),issue('J')],{},review_ids={'I','J'})
    assert out['status']=='partial' and out['coverage']['missing_selected_candidate_ids']==['J']
    assert out['coverage']['candidate_validation_errors']


def test_role_recovery_requires_exact_identity_and_suitable_actual_mesh_plane():
    graph={'inventory':[{'instance_id':'ground','category':'ground','role':'host'}]}
    probe={'assets':{'ground':{'structural_role':None,'samples':[[0,0,0]],'plane':{'normal':[0,0,1]}},
                     'shell':{'structural_role':'shell','samples':[[0,0,0]],'plane':{'normal':[0,0,1]}}}}
    out=normalized_probe(probe,graph)
    assert out['assets']['ground']['structural_role']=='floor' and probe['assets']['ground']['structural_role'] is None
    assert out['assets']['shell']['structural_role']=='shell'
    probe['assets']['ground']['plane']['normal']=[1,0,0]
    assert normalized_probe(probe,graph)['assets']['ground']['structural_role'] is None


def test_identity_gap_is_not_a_confirmed_missing_asset_or_count():
    graph={'inventory':[{'instance_id':'a'},{'instance_id':'b'}]}
    r={'issues':[issue('I','semantic_missing')],'coverage':{}}
    out=mark_mapping_gaps(r,graph,{'assets':{'b':{'samples':[[0,0,0]]}}})
    assert out['coverage']['missing_reference_geometry_count']==1
    assert out['issues'][0]['status']=='needs_review' and out['issues'][0]['actionability']=='diagnostic'
    assert out['issues'][0]['measurement']['requires_identity_mapping']


def test_scene_domain_survives_target_conversion_without_metric_hypotheses():
    from native3d.external_scene import _target
    raw={'inventory':[],'relations':[],'scene':{'scene_type':'outdoor','has_ceiling':False,'room_size_wdh':[8,9,10]},
        'estimated_layout':[{'position_xyz':[1,2,3]}],'camera':{'lens':32}}
    target=_target(raw,None)
    assert target['scene']=={'scene_type':'outdoor','has_ceiling':False}
    assert 'camera' not in target and 'estimated_layout' not in target


def test_four_statuses_survive_strict_schema_and_compact_delivery(tmp_path):
    out=Assessment.model_validate(finish(assessment())).model_dump()
    card=project({'run_root':str(tmp_path),'report':out},persist=False)
    assert card['report']['execution_status']=='completed' and card['report']['coverage_status']=='partial'
    assert card['report']['scene_quality']=='needs_changes'


def test_completed_bounded_report_cannot_close_unselected_or_failed_branch_history():
    def reviewed_report():
        issue = dict(issue_id='I',kind='visual',objects=['seat'],status='open')
        state = dict(version=2,issues={'I':issue},latest_full_verified=None)
        report = dict(verification_id='review',verified_version=2,scope='scene',
                      issues=[dict(issue,status='resolved',evidence_ids=['visual'])],
                      coverage={'completion_protocol':'verification_completion_v2'},
                      branches={'visual':{'positive_rechecks':[
                          dict(issue_id='I',satisfied=True,explanation='Visible in the new crop')]}})
        return state,report
    for selected,branch,expected in [(False,'completed','open'),(True,'failed','open'),(True,'completed','resolved')]:
        s,r=reviewed_report();r['status']='completed'
        r['coverage'].update(completion_revision='bounded_completion_v3',adjudication_complete=True,
            adjudicated_issue_ids=['I'] if selected else [])
        r['branches']['visual']['status']=branch
        memory.apply_report(s,r)
        assert s['issues']['I']['status']==expected or (expected=='open' and s['issues']['I']['status']=='needs_review')
        assert s['latest_full_verified'] is None
