from copy import deepcopy
import pytest
from native3d import report_groups as g, hierarchical_issues as h
from native3d.parallel_effects import formal_batch


def row(i, family='pose', score=50, source='visual_region_1', decision='keep'):
    return dict(issue_id=i, issue_instance_id=i, family=family, subtype='position',
                objects=[i], description='fact '+i, severity_score=score, priority_score=score,
                measurement={'current_impact_score':score}, global_decision=decision,
                source_modules=[source], global_reason='uncertain contact' if family=='collision' else '',
                persistent_rounds=0)


def test_switches_default_off_and_validate_exact_spelling():
    ledger={};g.configure(ledger,{})
    assert ledger=={'collision_merge':False,'semanic_merge':False}
    for key in g.KEYS:
        with pytest.raises(ValueError):g.configure({}, {'parallel':{key:1}})


def test_uncertain_contacts_retain_model_evidence_even_without_merge():
    rows=[row('C','collision',decision='review'),row('D','collision',decision='dismiss'),row('V',decision='review')]
    g.admit_collisions(rows)
    assert [r['global_decision'] for r in rows]==['review','dismiss','review']
    assert rows[0]['collision_assessment']['decision']=='review'
    assert rows[1]['collision_assessment']['decision']=='dismiss'
    assert rows[0]['collision_assessment']['reason']=='uncertain contact'
    assert rows[0]['severity_score']==50


def test_two_bundles_reserve_two_slots_and_keep_all_atomic_conditions():
    collisions=[row('C'+str(i),'collision',80-i) for i in range(5)]
    semantic=[row('S'+str(i),'missing',70-i,'semantic') for i in range(2)]
    visual=[row('V'+str(i),score=90-i) for i in range(6)]
    original=deepcopy(collisions+semantic+visual)
    reserved, normal, members=g.partition({'collision_merge':True,'semanic_merge':True},original,6)
    selected=reserved+sorted(normal,key=lambda r:-r['priority_score'])[:6-len(reserved)]
    cards=g.project(selected,members)
    assert len(cards)==6
    assert [c.get('report_member_count') for c in cards[:2]]==[5,2]
    assert [c['report_group'] for c in cards[:2]]==['collision','semantic']
    assert [c['issue_id'] for c in cards[2:]]==['V0','V1','V2','V3']
    assert {c['issue_id'] for c in g.expand(cards)}=={'C'+str(i) for i in range(5)}|{'S0','S1','V0','V1','V2','V3'}
    assert all(c['description'].startswith('fact ') for c in original)
    assert cards[0]['advice_scope']=={'issue_ids':['C0'],'scope':'representative_only'}


def test_empty_groups_release_slots_and_collision_has_source_precedence():
    rows=[row('C','collision',source='semantic'),row('V')]
    reserved,normal,members=g.partition({'collision_merge':True,'semanic_merge':True},rows,6)
    assert len(reserved)==1 and members['C'][0]=='collision' and normal==[rows[1]]
    reserved,normal,members=g.partition({},rows,6)
    assert not reserved and normal==rows and not members


def test_semantic_provenance_recovers_cross_module_member_without_changing_pool():
    rows=[row('A')];rows[0]['source_issue_ids']=['A','B']
    g.source_provenance(rows,{'visual_region_1':[row('A')],'semantic':[row('B')]})
    assert rows[0]['report_source_modules']==['semantic','visual_region_1']
    assert rows[0]['source_modules']==['visual_region_1']


def test_group_representative_uses_existing_weighted_priority_not_raw_severity():
    a=row('A','collision',90);a['priority_score']=40
    b=row('B','collision',70)
    reserved,_,members=g.partition({'collision_merge':True},[a,b],6)
    assert reserved[0]['issue_id']=='B'
    assert len(members['B'][1])==2


def test_collision_reporting_does_not_require_executable_plan(monkeypatch):
    def reject(*args):return False
    monkeypatch.setattr(h,'executable',reject)
    selected,blocked=h.select({'recommendation_decay':{'enabled':True}},[row('C','collision'),row('V')],{}, {}, [],6)
    assert [r['issue_id'] for r in selected]==['C']
    assert [r['issue_id'] for r in blocked]==['V']


def test_formal_effects_expand_group_without_spreading_representative_attempt():
    children=[row('C1','collision',80),row('C2','collision',70)]
    reserved,_,members=g.partition({'collision_merge':True},children,6)
    cards=g.project(reserved,members)
    task={'version':2,'compact_attempts':[{'attempt_id':'A','issue_ids':['C1'],'execution_status':'executed','actual_operation':'root_pose'}]}
    batch=formal_batch(task,{'recommendations':cards,'issues':{r['issue_id']:r for r in children}})
    assert len(batch)==2
    assert batch[0]['attempt']['execution_status']=='executed'
    assert batch[1]['attempt']['execution_status']=='not_executed'
    assert batch[0]['issue']['description']=='fact C1'


def test_compact_receipt_lists_pairs_and_does_not_count_group_children_as_other():
    from native3d.verifier_wire import receipt
    child=row('C','collision');child['context_objects']=['wall']
    reserved,_,members=g.partition({'collision_merge':True},[child],6)
    cards=g.project(reserved,members)
    assert 'C ↔ wall' in cards[0]['description']
    assert cards[0]['objects']==['C','wall']
    report={'compact_verifier':{'recommendations':cards},'issues':[child,row('other')]}
    result=receipt({'report':report},{'full_receipt_artifact_id':'A','full_receipt_path':'report.json'})
    assert result['other_issue_count']==1
    assert result['report_groups'][0]['member_issue_ids']==['C']
