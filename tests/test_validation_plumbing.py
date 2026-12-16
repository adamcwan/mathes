from copy import deepcopy
from pathlib import Path
import json
import pytest
from native3d import verification_evidence as ve,repair_packets as pk,repair_experience as rx,recommendation_closure as rc
from native3d.assessment_normalize import unique_rows,normalize_fields,concise_schema
from native3d.public_json import load_assessment_json
from native3d.storage import write,digest
from test_assisted_build import setup_assisted


def packet_case():
    """One confirmed translation, paired images and an independent visual recheck."""
    iid = 'I1'
    issue = dict(issue_id=iid, status='open', objects=['chair'], kind='visual_layout')
    state = dict(run_id='test', version=2, scene_sha256='after', repair_experience=rx.initial('suggest'),
                 issues={iid: deepcopy(issue)})
    attempt = dict(attempt_id='A1', issue_id=iid, record_status='recorded', event_ids=[1], before_version=1, after_version=2,
                   before_sha256='before', after_sha256='after', before_reference_sha256='ref',
                   actual_change_confirmed=True, graph_comparable=True, camera_changed=False,
                   actual_changed_objects=['chair'], facts={}, methods=[{'method':'Translate chair'}])
    context = dict(protocol=pk.PROTOCOL, attempts=[attempt], history=[deepcopy(issue)], catalog_revision=0)
    assessment = dict(
        new_problem_types=[dict(ref='new:shift', name='Offset', boundary='Chair position in the image')],
        new_method_types=[dict(ref='new:move', name='Translation', boundary='Move the asset root')],
        problem_assignments=[dict(issue_id=iid, type_ref='new:shift', condition_keys=[], reason='Offset')],
        problem_assignment_groups=[],
        repair_assessments=[dict(issue_id=iid, method_ref='new:move', outcome='improved', evidence_level='visual',
                                 evidence_ids=[], condition_keys=[], combined_method=False, reason='Closer alignment')])
    report = dict(verification_id='V2', verified_version=2, status='completed', issues=[issue],
                  snapshot=dict(reference_sha256='ref', scene_sha256='after', graph_version=1),
                  evidence=[dict(evidence_id=k) for k in ('visual_reference','visual_current')],
                  repair_rechecks=[dict(issue_id=iid, outcome='improved', explanation='Smaller image offset')],
                  repair_experience=dict(assessment=assessment,
                                         comparisons=[dict(issue_id=iid, visual_pair_comparable=True)]))
    return state, context, report, iid


def ready():
    s,c,r,i=packet_case();c['validation_protocol']=ve.PROTOCOL
    s['validation_plumbing']={'enabled':True};s['repair_packet_protocol']='explicit_repair_v2'
    a=c['attempts'][0];a['method_scope_consistent']=True
    c['cached_frames']={};r['repair_experience']['comparisons'][0]['service_evidence']={
        'visual_current_delivered':True,'visual_pair_delivered':True,
        'visual_evidence_ids':['visual_reference','visual_current'],'numeric_evidence_ids':[]}
    for row in r['repair_experience']['assessment']['repair_assessments']:
        row.pop('evidence_ids');row.pop('evidence_level')
    return s,c,r,i


def test_server_owns_citations_and_receipt_is_idempotent():
    s,c,r,i=ready();r['repair_experience']['assessment']['repair_assessments'][0].pop('combined_method')
    result=pk.commit(s,r,c,rx._commit_v1)
    case=next(iter(s['repair_experience']['cases'].values()))
    assert case['outcome']=='improved' and case['weight']==.5
    assert case['evidence_ids']==['visual_reference','visual_current']
    assert result['repair_receipts'][0]['vote_status']=='counted'
    pk.commit(s,r,c,rx._commit_v1)
    assert len(s['repair_experience']['cases'])==1


def test_multiple_effects_have_batch_completion_not_last_row_status():
    s,c,r,i=ready();j='I_second'
    c['attempts'].append({**deepcopy(c['attempts'][0]),'issue_id':j,'attempt_id':'A2'})
    c['history'].append({**deepcopy(c['history'][0]),'issue_id':j})
    r['issues'].append({**deepcopy(r['issues'][0]),'issue_id':j})
    r['repair_rechecks'].append({**deepcopy(r['repair_rechecks'][0]),'issue_id':j})
    e=r['repair_experience'];e['comparisons'].append({**deepcopy(e['comparisons'][0]),'issue_id':j})
    a=e['assessment'];a['problem_assignments'].append({**deepcopy(a['problem_assignments'][0]),'issue_id':j})
    a['repair_assessments'].append({**deepcopy(a['repair_assessments'][0]),'issue_id':j})
    status=pk.commit(s,r,c,rx._commit_v1)
    assert status['returned_count']==2 and status['scored_case_count']==2 and not status['unreviewed_issue_ids']


def test_conflicting_effect_row_is_unknown_not_first_row_wins():
    s,c,r,i=ready();a=r['repair_experience']['assessment']['repair_assessments']
    a.append({**deepcopy(a[0]),'outcome':'regressed'})
    pk.commit(s,r,c,rx._commit_v1)
    assert next(iter(s['repair_experience']['cases'].values()))['weight']==0


@pytest.mark.parametrize('bad',['not_delivered','no_before','no_actual_edit','changed_target','conflict'])
def test_actual_guards_still_prevent_votes(bad):
    s,c,r,i=ready();proof=r['repair_experience']['comparisons'][0]['service_evidence']
    if bad=='not_delivered':proof['visual_current_delivered']=False
    if bad=='no_before':proof['visual_pair_delivered']=False;r['repair_experience']['comparisons'][0]['visual_pair_comparable']=False
    if bad=='no_actual_edit':c['attempts'][0]['actual_change_confirmed']=False
    if bad=='changed_target':c['attempts'][0]['graph_comparable']=False
    if bad=='conflict':r['repair_rechecks'][0]['outcome']='regressed'
    pk.commit(s,r,c,rx._commit_v1)
    assert next(iter(s['repair_experience']['cases'].values()))['weight']==0


def test_classification_pending_does_not_erase_supported_effect():
    s,c,r,i=ready();ann=r['repair_experience']['assessment'];ann['problem_assignments']=[]
    ann['repair_assessments'][0]['method_ref']=None
    pk.commit(s,r,c,rx._commit_v1)
    case=next(iter(s['repair_experience']['cases'].values()))
    assert case['outcome']=='improved' and case['classification_status']=='pending' and case['method_type_id'] is None


def test_same_and_conflicting_duplicates_are_local():
    a={'issue_id':'i','outcome':'improved'};b={'issue_id':'j','outcome':'unchanged'}
    rows,errors=unique_rows([a,a,b]);assert len(rows)==2 and not errors
    rows,errors=unique_rows([a,{**a,'outcome':'regressed'},b]);assert rows==[b] and errors[0]['id']=='i'


def test_bad_repair_row_does_not_erase_good_effect():
    s,c,r,i=ready();r['repair_experience']['assessment']['repair_assessments'].append({'issue_id':'bad','outcome':'illegal'})
    pk.commit(s,r,c,rx._commit_v1)
    assert next(iter(s['repair_experience']['cases'].values()))['outcome']=='improved'


def test_long_method_and_invalid_neighbor_do_not_abort_verify_annotations(tmp_path):
    s={'version':2,'scene_sha256':'now','validation_plumbing':{'enabled':True},'reports':[{'verification_id':'V1','status':'partial'}]}
    pk.submit_methods(tmp_path,s,[{'issue_ids':['I1'],'method':'x'*501},{'issue_ids':[],'method':'bad'}])
    assert len(s['repair_submissions'])==1 and s['repair_submission_warnings']
    journal=Path(next(iter(s['repair_submissions'].values()))['native_save_record_path'])
    assert len(json.loads(journal.read_text())['records'][0]['repair_attempts'][0]['method'])==501


def test_bad_annotation_does_not_block_real_service_handoff(setup_assisted):
    service,engine,verifier,scene,graph=setup_assisted
    verifier.config['recommendation_policy'] = pk.POLICY
    verifier.config['verification']['mode'] = 'api_fixed'
    verifier.config['verification']['validation_plumbing']={'enabled':True}
    result=service.verify_scene('run',scene_path=str(scene),perception_ref=str(graph),
        repair_attempts=[{'issue_ids':[],'method':'bad'},{'issue_ids':['I1'],'method':'x'*501}])
    assert result['report']['execution_status'] in ('completed',None) and verifier.calls==1
    assert result['report']['repair_annotation_status']['core_verification_blocked'] is False


def test_empty_recommendation_does_not_reject_previous_batch(tmp_path):
    s={'validation_plumbing':{'enabled':True},'recommendation_closure':{'enabled':True},'version':2,'scene_sha256':'now',
       'recommendation_history':[{'verification_id':'V1','recommendations':[{'issue_id':'I1'}]},{'verification_id':'V2','recommendations':[]}]}
    pk.submit_methods(tmp_path,s,[{'issue_ids':['I1'],'method':'Move camera, not the table'}])
    result=rc.register_dispositions(s,None)
    assert result['accepted_count']==1 and result['status']=='recorded'


def test_delivered_requires_matching_response_and_unchanged_bytes(tmp_path):
    p=tmp_path/'x.png';p.write_bytes(b'image');api=tmp_path/'visual_global_api';api.mkdir()
    req={'request_id':'r','image_manifest':ve.request_manifest([p],{'image_order':['reference']})}
    write(api/'request.json',req)
    assert ve.delivered(tmp_path,'visual_global')==[]
    write(api/'response.json',{'request_id':'r'})
    assert len(ve.delivered(tmp_path,'visual_global'))==1
    p.write_bytes(b'changed');assert not ve.delivered(tmp_path,'visual_global')


def test_concise_wire_schema_needs_no_evidence_echo():
    schema={'type':'object','properties':{'repair_rechecks':rx.visual_recheck_schema()}}
    short=concise_schema(schema)['properties']['repair_rechecks']['items']
    assert 'evidence_ids' not in short['required'] and 'evidence_ids' not in short['properties']


def test_bounded_json_recovery_and_conflicting_keys():
    obj,notes=load_assessment_json('{"x":1}}',{})
    assert obj=={'x':1} and notes
    for bad in ['{"x":1}{"x":2}','{"x":','{"x":1,"x":2}']:
        with pytest.raises((ValueError,json.JSONDecodeError)):load_assessment_json(bad,{})


def test_alias_recovery_preserves_conflict_as_uncertainty():
    schema={'type':'object','properties':{'current_cues':{'type':'string'},'verdict':{'enum':['consistent','uncertain']}},'additionalProperties':False}
    obj,notes=normalize_fields({'current_cues':'one','current_observation':'two','verdict':'consistent'},schema)
    assert obj['current_cues']=='one' and obj['verdict']=='uncertain' and notes[0]['raw_supplement']=='two'


def test_same_saved_interval_is_one_attempt_even_with_extra_annotation():
    s,c,r,i=ready();a=c['attempts'][0];b=deepcopy(a)
    b['attempt_id']='new_annotation';b['event_ids']=[2];b['methods']=[{'method':'Same executed translation, more detail'}]
    ledger={x['attempt_id']:deepcopy(x) for x in [a,b]}
    out=ve.coalesce_intervals([a,b],ledger)
    assert len(out)==1 and ledger[b['attempt_id']]['duplicate_of']==a['attempt_id']
    assert set(out[0]['event_ids'])=={1,2}
    b['after_sha256']='different'
    assert len(ve.coalesce_intervals([a,b]))==2


def test_positive_mesh_result_is_not_blocked_by_occluded_visual_observer():
    s,c,r,i=ready();r['repair_rechecks'][0]['outcome']='unknown'
    r['repair_experience']['assessment']['repair_assessments'][0]['outcome']='resolved';r['issues']=[]
    comp=r['repair_experience']['comparisons'][0]
    comp.update(branch='physics',positive_predicate={'branch':'physics','measurement':{'satisfied':True}})
    comp['service_evidence']['numeric_evidence_ids']=['physics','repair_measurements']
    r['evidence'] += [{'evidence_id':'physics'},{'evidence_id':'repair_measurements'}]
    pk.commit(s,r,c,rx._commit_v1)
    case=next(iter(s['repair_experience']['cases'].values()))
    assert case['outcome']=='resolved' and case['weight']==1.
