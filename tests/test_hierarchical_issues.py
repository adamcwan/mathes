from copy import deepcopy
from pathlib import Path
import json
import pytest
from native3d import hierarchical_issues as h
from native3d import advisor_bank as bank
from native3d.compact_policy import initial
from native3d.parallel_effects import outcome

def row(asset='plant',sub='shape',severity=70,member='self',presence=1):
    f=h.CATALOG[sub][1]
    return dict(issue_id=asset+sub+str(severity),objects=[asset] if asset else [],family=f,subtype=sub,
        member_ref=member,presence=presence,description=sub+' defect',kind='visual_'+f,
        category='asset_appearance',aspect='shape',measurement={'current_impact_score':severity},
        global_decision='keep',severity_score=severity,status='open')

def ledger():
    l=initial();l.update(problem_policy=h.VERSION,scene_identity='scene1');return l

def test_parent_stable_across_description_subtype_observer_and_replacement():
    l=ledger();a=row();first=h.bind(l,a,observe='1')
    b=row(sub='pattern');b.update(description='different wording',issue_id='other_observer');second=h.bind(l,b,observe='2')
    assert first==second and b['persistent_rounds']==2
    h.bind(l,b,observe='2');assert b['persistent_rounds']==2
    c=row(sub='missing',presence=2);assert h.bind(l,c,observe='2')!=first

def test_global_family_stable_and_scene_namespaced():
    l=ledger();a=row('', 'brightness');b=row('','color_cast')
    assert h.bind(l,a)==h.bind(l,b)
    other=ledger();other['scene_identity']='another';assert h.bind(other,row('','brightness'))!=a['issue_instance_id']

def test_return_after_unobserved_round_keeps_identity_not_false_occurrence():
    l=ledger();a=row();iid=h.bind(l,a,observe='1')
    h.bind(l,a);assert a['persistent_rounds']==1
    h.bind(l,a,observe='3');assert a['issue_instance_id']==iid and a['persistent_rounds']==2

def test_legacy_migration_preserves_actual_case_and_alias():
    l=initial();a=row();a['persistent_rounds']=2;old=bank.identify(l,a)
    bank.record(l,1,[dict(attempt_id='A',issue_ids=[a['issue_id']],actual_operation='edit',execution_status='executed')],[],[a])
    h.migrate(l,[a],[],{'run_id':'scene1'})
    assert a['issue_instance_id']!=old
    case=next(iter(bank.bank(l)['attempts'].values()))
    assert case['attempt_id']=='A' and case['issue_instance_id']==a['issue_instance_id']
    h.bind(l,a,observe='3');assert a['persistent_rounds']==3

def test_cross_class_absence_normalized_before_quota():
    si=list(h.CATALOG).index('shape');mi=list(h.CATALOG).index('missing')
    raw=h.visual_rows({'f':[[0,si,'flower',2,'flower absent',80],[0,mi,'flower',2,'flower absent',75]],'new':[]},'v',['shelf'])
    candidates,stats,_=h.candidate_pool({'v':raw},3,6)
    assert len(candidates)==1 and candidates[0]['family']=='missing'
    assert stats['_dedup']['duplicates_removed']==1

def test_presence_contradiction_never_auto_becomes_two_repairs():
    a=row('shelf','missing',80,'flower',2);b=row('shelf','shape',70,'flower',1)
    candidates,stats,_=h.candidate_pool({'v':[a,b]},3,6)
    decoded,_=h.decode_global({'r':[[i,1,80,'keep'] for i in range(2)]},candidates,[])
    assert stats['_dedup']['presence_conflicts']==2
    assert all(r['global_decision']=='review' for r in decoded)

def test_multiple_missing_members_are_one_child_with_all_facets():
    a=row('shelf','missing',80,'flower',2);b=row('shelf','missing',70,'cup',2)
    candidates,_,_=h.candidate_pool({'v':[a,b]},3,6)
    assert len(candidates)==1 and len(candidates[0]['facets'])==2

def test_executable_selection_skips_blocked_shape_and_keeps_pattern(monkeypatch):
    from native3d import parallel_advice
    monkeypatch.setattr(parallel_advice,'allowed_for',lambda *args:(['material_edit','root_pose'],'test'))
    l=ledger();rows=[row(sub='shape',severity=95),row(sub='pattern',severity=75),row(sub='base_color',severity=55),row('chair','orientation',60)]
    for r in rows:h.bind(l,r,observe='1')
    selected,blocked=h.select(l,rows,{}, {},set(),6)
    assert [(r['objects'][0],r['subtype']) for r in selected]==[('plant','pattern'),('chair','orientation')]
    assert blocked[0]['subtype']=='shape'

def test_global_one_per_family_not_one_for_entire_scene(monkeypatch):
    from native3d import parallel_advice
    monkeypatch.setattr(parallel_advice,'allowed_for',lambda *a:(['lighting','camera'],'test'))
    l=ledger();rows=[row('','brightness',90),row('','direction',80),row('','projection',70)]
    for r in rows:h.bind(l,r,observe='1')
    selected,_=h.select(l,rows,{}, {},set(),6)
    assert [r['subtype'] for r in selected]==['brightness','projection']

def test_effect_scope_preserved_without_inheriting_current_child():
    l=ledger();a=row(sub='shape');h.bind(l,a)
    target=h.scope(a);attempt=dict(attempt_id='A',issue_ids=[a['issue_id']],actual_operation='edit',execution_status='executed',target_scope=target)
    result=outcome({'issue':a,'attempt':attempt,'family':a['family'],'target_scope':target},.7,'OK',['E'])
    cases=bank.record(l,1,[attempt],[result],[a]);case=cases[0]
    h.bind(l,row(sub='pattern'),observe='2')
    assert case['target_scope']['subtype']=='shape' and case['effect_scope']['subtype']=='shape'

def test_cross_subtype_utility_is_transfer_not_claimed_success():
    l=ledger();a=row();h.bind(l,a);b=bank.bank(l)
    b['strategy_types']['S']={'strategy_type_id':'S','problem_type_id':'P_appearance_geometry',
        'label':'generic','operation_kind':'geometry_edit','boundary':'editable'}
    b['attempts']['C']={'case_id':'C','attempt_id':'A','issue_instance_id':a['issue_instance_id'],
        'strategy_type_id':'S','executed':True,'effect_score':.8,'actual_operation':'edit','parameters':{},
        'effect_scope_status':'scoped','target_scope':{'subtype':'shape'}}
    other=row(sub='pattern');h.bind(l,other)
    options=bank.sample(l,other,2)['candidates'];hist=next(x for x in options if x['kind']=='historical')
    assert hist['utility']==0 and not hist['utility_observed'] and hist['transfer_sample_count']==1

def test_new_type_stays_in_supplied_scene_registry_and_reuses_known_type():
    proposal={'x':[row()]};r=proposal['x'][0];r.update(subtype='proposal:p',type_proposal=['p',3,'pattern alias','include','exclude','why'])
    registry={}
    h.resolve_local_types(proposal,registry,lambda *a,**kw:{'result':{'bindings':[{'ref':'proposal:p','type':'pattern'}],'new':[]}},Path('.'))
    assert r['subtype']=='pattern' and registry=={}
    assert ledger().get('local_subtypes',{})=={}

def test_no_extra_model_call_without_new_type_proposals():
    h.resolve_local_types({'v':[row()]},{},lambda *a:pytest.fail('unexpected call'),Path('.'))

def test_no_global_identity_fields_and_old_profile_retained():
    assert len(h.global_schema(1)['properties']['r']['items']['prefixItems'])==4
    root=Path(__file__).resolve().parents[1]
    new=json.loads((root/'configs/deployed_codex_compact.json').read_text())
    assert new['verification']['parallel']['problem_policy']==h.VERSION

def test_collision_pair_uses_measured_owner_not_pair_slot(monkeypatch):
    from native3d import parallel_advice
    monkeypatch.setattr(parallel_advice,'allowed_for',lambda *a:(['root_pose','quality_replacement'],'test'))
    a=row('shelf','missing',90,'flower',2)
    pair=row('wall','collision',80);pair['objects']=['wall','shelf']
    pair['measurement']['witnesses']=[{'subject':'shelf','inside':'wall'}]
    candidates,_,_=h.candidate_pool({'v':[a],'physics':[pair]},3,6)
    l=ledger()
    for r in candidates:h.bind(l,r,observe='1')
    selected,_=h.select(l,candidates,{}, {},set(),6)
    assert len(selected)==1 and selected[0]['subtype']=='missing'
    collision=next(r for r in candidates if r['subtype']=='collision')
    assert collision['objects']==['shelf'] and collision['context_objects']==['wall']

def test_ambiguous_collision_pair_keeps_evidence_without_inventing_owner():
    r=row('a','collision');r['objects']=['a','b']
    h.normalize_owner(r)
    assert r['objects']==[] and r['context_objects']==['a','b'] and r['presence_conflict']

def test_inventory_change_does_not_reset_scene_identity():
    l=initial();h.migrate(l,[],[],{'target_graph':{'nodes':['a']}})
    a=row();first=h.bind(l,a,observe='1')
    h.migrate(l,[],[],{'target_graph':{'nodes':['a','new']}})
    assert h.bind(l,row(sub='pattern'),observe='2')==first

def test_unassigned_pairs_stay_diagnostic_not_large_global_candidate():
    pairs=[]
    for i in range(30):
        r=row('a','collision');r['objects']=['a','b'+str(i)];pairs.append(r)
    candidates,stats,_=h.candidate_pool({'physics':pairs},3,6)
    assert candidates==[] and len(stats['_dedup']['unassigned_diagnostics'])==30

@pytest.mark.parametrize('word,value',[('sixty',60),('seventy-five',75),('one hundred',100)])
def test_exact_numeric_word_recovery_for_tuple_scores(word,value):
    from native3d.public_json import load_assessment_json
    response='{"f":[[0,0,"self",1,"literal sixty [ remains text",'+word+']],"new":[]}'
    parsed,edits=load_assessment_json(response,h.local_schema(['asset'],6))
    assert parsed['f'][0][5]==value and parsed['f'][0][4]=='literal sixty [ remains text'
    assert edits[0]['reason']=='exact_schema_tuple_score_literal'

def test_tuple_recovery_never_invents_missing_score_or_converts_asset_index():
    from native3d.public_json import load_assessment_json
    for response in ('{"f":[[sixty,0,"self",1,"x",60]],"new":[]}',
                     '{"f":[[0,0,"self",1,"x",approximately]],"new":[]}'):
        with pytest.raises(ValueError):load_assessment_json(response,h.local_schema(['asset'],6))

def test_old_global_tuple_uses_same_exact_parser_without_new_model_call():
    from native3d.public_json import load_assessment_json
    from native3d.parallel_candidates import global_schema
    parsed,edits=load_assessment_json('{"r":[[0,1,sixty,-1,-1,"evidence"]]}',global_schema(1))
    assert parsed['r'][0][2]==60 and len(edits)==1

def test_whole_object_presence_conflict_is_also_held():
    candidates,_,_=h.candidate_pool({'v':[row(sub='missing',presence=2),row(sub='shape',presence=1)]},3,6)
    assert all(r['presence_conflict'] for r in candidates)

@pytest.mark.parametrize('kind,op,expected',[
    ('constraints_exhausted','quality_replacement','MODEL_EXHAUSTION_CONTRADICTS_ALLOWED_OPERATIONS'),
    ('reuse','material_edit','OPERATION_OUTSIDE_SAMPLED_STRATEGY')])
def test_advice_cannot_invent_exhaustion_or_change_sampled_mechanism(kind,op,expected):
    from native3d.parallel_advice import install
    rows=[row()]
    payload={'history':{},'issues':[{'selected_subtype':'shape','target_scope':{'subtype':'shape'},
        'same_issue_history':[],'related_type_history':[],'allowed_operations':['quality_replacement','material_edit'],
        'sampled':{'kind':'historical','strategy_type_id':'S','operation_kind':'quality_replacement'}}]}
    card={'i':0,'kind':kind,'operation_kind':op,'history_used':[],
        **{k:'text' for k in ('basis','rule','action','parameters','conditions','check')}}
    assert not install(rows,{'cards':[card]},payload)
    assert rows[0]['strategy_card']['kind']=='needs_probe'
    assert rows[0]['strategy_card']['validation']['reason']==expected
    assert rows[0]['strategy_card']['strategy'] is None
