from copy import deepcopy
import pytest
from native3d import recommendation_priority as p
from native3d import advisor_bank as bank
from native3d import hierarchical_issues as h
from native3d.compact_service import context


def ledger_and_rows():
    ledger={'scene_identity':'test','pipeline':'parallel_v1','advisor_mode':'mathes_v1'}
    p.configure(ledger,{'parallel':{'recommendation_decay':{'enabled':True,'weight':10}}})
    rows=[]
    for iid,s in [('old',85),('fresh',78)]:
        r={'issue_id':iid,'objects':[iid],'family':'orientation','subtype':'orientation',
           'description':'facing','kind':'visual_orientation','severity_score':s,
           'global_decision':'keep','status':'open','actionability':'repair',
           'visual_subject':iid=='old','clear_error':True}
        bank.identify(ledger,r);rows.append(r)
    b=bank.bank(ledger);iid=rows[0]['issue_instance_id']
    b['attempts'].update({
      'a':{'attempt_id':'same','issue_instance_id':iid,'executed':True},
      'duplicate':{'attempt_id':'same','issue_instance_id':iid,'executed':True},
      'missing':{'attempt_id':'missing','issue_instance_id':iid,'executed':False}})
    for r in rows:r.update(p.priority(ledger,r))
    return ledger,rows


def test_ten_point_decay_counts_unique_executed_attempts():
    ledger,rows=ledger_and_rows()
    assert (rows[0]['severity_score'],rows[0]['attempt_count'],rows[0]['priority_score'])==(85,1,75)
    assert rows[1]['priority_score']==78


def test_actual_selection_uses_decayed_score_before_semantic_bands(monkeypatch):
    ledger,rows=ledger_and_rows();monkeypatch.setattr(h,'executable',lambda *a:True)
    chosen,_=h.select(ledger,rows,{'construction_policy':{'revision_policy':'evidence_revision_v1'}},{},set(),1)
    assert chosen==[rows[1]]


def test_decay_applies_before_one_asset_filter(monkeypatch):
    ledger,rows=ledger_and_rows();rows[1]['objects']=rows[0]['objects']
    monkeypatch.setattr(h,'executable',lambda *a:True)
    chosen,_=h.select(ledger,rows,{}, {},set(),6)
    assert chosen==[rows[1]]


def test_zero_priority_is_not_recommended_or_marked_resolved(monkeypatch):
    ledger,rows=ledger_and_rows();r=rows[0];r['severity_score']=10;r.update(p.priority(ledger,r))
    monkeypatch.setattr(h,'executable',lambda *a:True)
    chosen,_=h.select(ledger,[r],{}, {},set(),6)
    assert chosen==[] and r['status']=='open' and r['priority_score']==0
    ledger.update(issues={r['issue_id']:r},recommendations=[],last_verification={})
    c=context({'version':1,'compact_verifier':ledger})
    assert c['ranking_version']=='parallel_v1:severity_minus_attempts'
    assert c['suspended_repairs'][0]['priority_score']==0


def test_disabled_decay_retains_severity_ranking():
    ledger,rows=ledger_and_rows();p.configure(ledger,{'parallel':{}})
    assert p.priority(ledger,rows[0])['priority_score']==85


@pytest.mark.parametrize('weight',[-1,float('inf'),'10',True])
def test_invalid_weight_is_not_silently_accepted(weight):
    with pytest.raises(ValueError):p.configure({}, {'parallel':{'recommendation_decay':{'enabled':True,'weight':weight}}})
