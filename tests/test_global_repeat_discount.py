from copy import deepcopy
import pytest
from native3d.compact_policy import initial, priority, record_effects
from native3d.issue_groups import normalize, group_findings

def row(category='background_appearance', iid='wall'):
    return dict(issue_id='I_'+iid,kind='visual_'+category,objects=[iid],
        category=category,aspect='appearance',subject_id=iid,
        group_key=iid+':'+category,impact_score=80,ranking_impact=64,
        measurement={},actionability='repair',status='open')

@pytest.mark.parametrize('category',['global','background_appearance'])
def test_real_global_repair_halves_recommendation_not_severity(category):
    ledger=initial();r=row(category);before=priority(ledger,r)
    assert priority(ledger,r)==before  # seeing it again is not an attempt
    cases=record_effects(ledger,'interval',[{'issue_ids':[r['issue_id']],'method':'One correction'}],
                         [{'issue_id':r['issue_id'],'outcome':'unchanged'}])
    after=priority(ledger,r)
    assert after['global_repeat_factor']==.5
    assert after['raw_priority_score']==pytest.approx((84-4-8)*.5)
    assert after['impact_score']==80 and cases[0]['outcome']=='unchanged'
    record_effects(ledger,'interval',[{'issue_ids':[r['issue_id']],'method':'One correction'}],[])
    assert priority(ledger,r)['global_repeat_factor']==.5

def test_failed_execution_and_asset_pose_do_not_get_global_discount():
    for category,failed in [('background_appearance',True),('asset_pose',False)]:
        ledger=initial();r=row(category);priority(ledger,r)
        record_effects(ledger,'x',[{'issue_ids':[r['issue_id']],'method':'Move root','execution_failed':failed}],[])
        assert priority(ledger,r)['global_repeat_factor']==1.

def test_inconclusive_3d_allows_independently_clear_visual_gap():
    f=dict(objects=['counter'],category='asset_pose',aspect='position',
        reference_observation='Adjoining countertops',current_observation='Wide visible gap',
        impact_score=70,severity='major',actionability='repair')
    raw=normalize({'visual_region_1':{'findings':[f]}},{})[0]
    result=group_findings(raw,{},judgements={'counter:asset_pose':dict(
        verdict='inconclusive',supported_aspects=[],evidence_ids=[],support_score=0,
        reason='3D does not isolate translation; RGB establishes the gap.',actionability='repair')})[0]
    assert result['actionability']=='repair'
    assert result['evidence_weight']==.8
    assert result['supported_evidence_ids']==[]
