from copy import deepcopy
import pytest
from native3d import repair_packets as packets
from test_advice_score_consistency import sample, hint


def veto(s, issue='camera', **extra):
    s.setdefault('method_applicability', {}).setdefault(issue, {})['M'] = {
        'applicable': False, 'reason': 'Current evidence contradicts this mechanism',
        'version': 5, 'scene_sha256': 'current', **extra}


def test_current_veto_preserves_history_and_ranking_but_uses_fresh_draft():
    s = sample(); veto(s)
    s['repair_experience']['proposals'] = {'camera': {
        'issue_id': 'camera', 'version': 5, 'scene_sha256': 'current',
        'method': 'Test camera alone', 'reason': 'Mixed changes are not isolated',
        'status': 'proposed_unverified'}}
    before = deepcopy(s)
    rows = packets.attach_advice(s, [{'issue_id': 'camera', 'priority_score': 82}])
    assert rows[0]['recommended_method']['method'] == 'Test camera alone'
    assert rows[0]['priority_score'] == 82
    assert s == before
    assert hint(s) == []


@pytest.mark.parametrize('override', [{'version':4}, {'scene_sha256':'old'}])
def test_stale_veto_does_not_remove_own_history(override):
    s = sample(); veto(s, **override)
    assert hint(s)[0]['score'] == .1


def test_missing_judgment_keeps_own_history_but_not_cross_issue_transfer():
    s = sample()
    assert hint(s)[0]['score'] == .1
    assert hint(s, 'shape') == []


def test_prompt_states_numeric_identity_mapping_and_current_applicability():
    assert 'candidate_issue_ids[index]' in packets.REVIEW_PROMPT
    assert 'BOTH numerical decisions and visual_decisions' in packets.REVIEW_PROMPT
    assert 'INCLUDING reuse on the same issue' in packets.REVIEW_PROMPT


def test_missing_applicability_does_not_discard_core_verdict():
    from native3d.fixed_api import validate_sections
    schema=packets.add_schema({'type':'object','properties':{'summary':{'type':'string'}},
        'required':['summary'],'additionalProperties':False},['camera'])
    assert 'method_applicability' in schema['required']
    result, errors, soft = validate_sections({'summary':'Core verdict preserved'},schema,
        soft_fields=['priority_assessments','method_proposals','method_applicability'])
    assert result=={'summary':'Core verdict preserved'} and errors==[]


def test_veto_applies_to_alias_continuity_and_group():
    s = sample(); s['issues']['camera']['aliases'] = ['old-camera']
    veto(s)
    case = s['repair_experience']['cases']['E']
    assert not packets.cross_issue_allowed(s, case, ['old-camera'])
    s['issue_continuity_links'] = {'L': {'issue_id':'camera', 'prior_issue_id':'alias', 'reference_sha256':'reference'}}
    veto(s, 'alias')
    assert not packets.cross_issue_allowed(s, case, ['alias'])
    assert not packets.cross_issue_allowed(s, case, ['camera','shape'])


@pytest.mark.parametrize('applicable,key,accepted', [
    (False,'front_confirmed',True), (True,'front_confirmed',False),
    (False,'invented_fact',False)])
def test_missing_fact_can_support_negative_not_positive_judgment(applicable,key,accepted):
    s = sample()
    report = {'verified_version':5, 'verification_id':'V', 'issues':[
        {'issue_id':'camera','status':'open','actionability':'repair','objects':[]}],
        'repair_experience':{'method_applicability':[{
            'issue_id':'camera','method_type_id':'M','applicable':applicable,
            'reason':'Required fact is unknown','condition_keys':[key]}]}}
    packets.apply_review_metadata(s, report)
    assert ('M' in s.get('method_applicability',{}).get('camera',{})) is accepted
