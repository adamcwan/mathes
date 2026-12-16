from copy import deepcopy
import pytest
from native3d import repair_packets as packets, repair_experience as rx


def sample():
    return {'version':5,'scene_sha256':'current','repair_packet_protocol':'explicit_repair_v2',
        'recommendation_closure':{'enabled':True,'reference_sha256':'reference'},
        'issues':{i:{'issue_id':i,'status':'open'} for i in ['camera','shape','alias']},
        'repair_experience':{'mode':'suggest','catalog':{'method':{'M':{'name':'Camera translation','boundary':'Camera only'}}},
            'issue_profiles':{i:{'problem_type_id':'P','facts':{'root_available':True}} for i in ['camera','shape','alias']},
            'cases':{'E':{'case_id':'E','issue_id':'camera','method_type_id':'M','problem_type_id':'P',
                'weight':.5,'outcome':'improved','conditions':{},'attempt_id':'A',
                'interval':{'before_sha256':'before','after_sha256':'after','event_ids':[1]}}}}}


def hint(s,i='camera'):
    return next((r['methods'] for r in packets.method_hints(s) if r['issue_id']==i),[])


def test_hint_matches_delivery_and_does_not_mutate_or_reorder():
    s=sample();before=deepcopy(s);rows=[{'issue_id':'camera','priority_score':82},{'issue_id':'shape','priority_score':71}]
    out=rx._recommendations_v1(s,rows)
    assert hint(s)[0]['score']==out[0]['solution_experience']['preferred']['score']==.1
    assert hint(s,'shape')==[]  # Shared broad taxonomy is not proven applicability.
    assert [(r['issue_id'],r['priority_score']) for r in out]==[('camera',82),('shape',71)]
    assert s==before and 'solution_experience' not in rows[0]


def test_confirmed_continuity_duplicate_vote_counted_once():
    s=sample();s['issue_continuity_links']={'L':{'issue_id':'camera','prior_issue_id':'alias','reference_sha256':'reference'}}
    s['repair_experience']['cases']['E2']={**deepcopy(s['repair_experience']['cases']['E']),'case_id':'E2','issue_id':'alias'}
    assert hint(s)[0]['valid_cases']==1 and hint(s)[0]['score']==.1
    assert hint(s,'alias')[0]['score']==.1


def test_conflicting_interval_does_not_gain_vote():
    s=sample();s['repair_experience']['cases']['E2']={**deepcopy(s['repair_experience']['cases']['E']),'case_id':'E2','outcome':'regressed'}
    assert hint(s)==[]
    assert rx._recommendations_v1(s,[{'issue_id':'camera'}])[0]['solution_experience']['preferred'] is None


def test_explicit_applicability_requires_current_version_hash_and_conditions():
    s=sample();s['method_applicability']={'shape':{'M':{'applicable':True,'version':5,'scene_sha256':'current'}}}
    assert hint(s,'shape')[0]['score']==.1
    s['method_applicability']['shape']['M']['version']=4
    assert hint(s,'shape')==[]
    s['method_applicability']['shape']['M']['version']=5
    s['repair_experience']['cases']['E']['conditions']={'root_available':True}
    s['repair_experience']['issue_profiles']['shape']['facts']['root_available']=None
    assert hint(s,'shape')==[]


@pytest.mark.parametrize('outcome,score',[('unchanged',0.),('regressed',-.2)])
def test_signed_hints_do_not_promote_nonpositive_methods(outcome,score):
    s=sample();s['repair_experience']['cases']['E']['outcome']=outcome
    assert hint(s)[0]['score']==score
    assert rx._recommendations_v1(s,[{'issue_id':'camera'}])[0]['solution_experience']['preferred'] is None


def test_new_vote_can_remove_prior_advice_so_fresh_draft_is_required():
    s=sample();assert hint(s)[0]['score']==.1
    s['repair_experience']['cases']['E2']={**deepcopy(s['repair_experience']['cases']['E']),
        'case_id':'E2','outcome':'regressed','attempt_id':'B','interval':{'before_sha256':'after','after_sha256':'current','event_ids':[2]}}
    assert hint(s)[0]['score']<0
    s['repair_experience']['proposals']={'camera':{'issue_id':'camera','version':5,'scene_sha256':'current',
        'method':'Check occlusion before changing distance','reason':'Prior distance change regressed','status':'proposed_unverified'}}
    out=packets.attach_advice(s,[{'issue_id':'camera'}])[0]
    assert out['recommended_method']['status']=='proposed_unverified'
    s['repair_experience']['proposals']['camera']['version']=4
    assert packets.attach_advice(s,[{'issue_id':'camera'}])[0]['recommended_method']['status']=='proposal_unavailable'
