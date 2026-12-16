from copy import deepcopy
import json
import pytest
from native3d import advice_policy as policy,hierarchical_issues as h,parallel_advice as advice
from native3d import advisor_bank as bank,strategy_feedback as sf,repair_records as records,parallel_effects as effects
from native3d.compact_policy import initial


def fixture():
    l=initial();l.update(advice_policy=policy.VERSION,problem_policy=h.VERSION,scene_identity='scene')
    r=dict(issue_id='observed',objects=['object'],family='pose',subtype='position',member_ref='self',
        description='Object conflicts with support opening',measurement={},severity_score=80,priority_score=80,
        global_decision='keep',persistent_rounds=1)
    h.bind(l,r);r['issue_id']=r['issue_instance_id']
    return l,r


@pytest.mark.parametrize('subtype',[t[0] for t in h.TYPES])
def test_subtype_does_not_remove_actual_capabilities(subtype):
    l,r=fixture();r.update(subtype=subtype,family=h.CATALOG[subtype][1])
    task={'construction_policy':{'revision_policy':'evidence_revision_v1'}}
    assert h.executable(l,r,task,{},[])
    assert set(r['execution_check']['allowed_operations'])==set(advice.OPS)


def test_no_proposed_method_does_not_hide_true_issue(monkeypatch):
    l,r=fixture();monkeypatch.setattr(h,'executable',lambda *a:False)
    selected,blocked=h.select(l,[r],{}, {},[],6)
    assert selected==[r] and blocked


def test_true_tool_constraints_remain_even_with_stale_execution_check(monkeypatch):
    l,r=fixture();r['execution_check']={'allowed_operations':['geometry_edit']}
    monkeypatch.setattr(advice,'constraints',lambda *a:(['root_pose'],'real available tools'))
    assert advice.allowed_for(l,r,{}, {},[])[0]==['root_pose']


def test_unknown_identity_preserves_optional_action_and_records_proposal():
    l,r=fixture();ctx=dict(advice_authority='reference_only',selected_subtype='position',target_scope={'subtype':'position'},
        allowed_operations=['geometry_edit','root_pose'],same_issue_history=[],related_type_history=[],sampled={'kind':'explore'},identity_candidates=[])
    payload={'issues':[ctx],'history':{},'_history_map':{},'_identity_policy':'test','_identity_registry':{},'identity_catalog':{},'_advice_context':{'run_id':'run'}}
    c=dict(i=0,kind='explore',operation_kind='geometry_edit',history_used=[],basis='opening mismatch',rule='measure both',
        action='Edit related support geometry',parameters='current opening',conditions='',check='Verify relation')
    assert not advice.install([r],{'cards':[c]},payload,ledger=l)
    assert r['strategy_card']['action']=='Edit related support geometry'
    assert r['strategy_card']['identity_check']['blocks_action'] is False
    m=r['recommended_method'];assert m['authority']=='reference_only' and m['target_role']=='issue_objects_not_edit_boundary'
    assert m['proposal_ref'] in l['advice_proposals']


def feedback_fixture(tmp_path):
    l,r=fixture();l['advice_scene_sha256']='current'
    r['recommended_method']={'method':'Translate target within fixed support','mechanism':'fixed-support translation','strategy_type_id':'S1'}
    ref=sf.register(l,r,{'snapshot':{'scene_sha256':'before'}})
    p=tmp_path/'probe.json';p.write_text(json.dumps({'trial':{'interior_vertices':9,'candidate_pose':[0,1,0]}}),'utf8')
    record=records.clean({'issue_ids':[r['issue_id']],'proposal_ref':ref,'execution_status':'not_executed',
        'failure_reason':'The proposed tested placement intersects the fixed support','basis_refs':[str(p)+'#/trial']})
    task={'snapshot':{'scene_sha256':'current'},'compact_attempts':[record]}
    sf.ingest(l,task)
    return l,r,ref,record,task


def test_failure_is_separate_from_execution_deduplicated_and_has_scoped_utility(tmp_path):
    l,r,ref,record,task=feedback_fixture(tmp_path)
    assert not task['compact_attempts']
    items=sf.packet(l);assert len(items)==1
    sf.assess(l,items,{'strategy_feedback':[[0,1,'This trial is infeasible in current fixed geometry']]})
    f=next(iter(l['strategy_feedback'].values()))
    assert f['utility_score']==-1 and f['execution_effect_score'] is None and not f['counts_as_scene_edit']
    assert sf.utility_values(l,r,'S1',[])==[-1]
    assert sf.utility_values(l,r,'OTHER',[])==[]
    assert not bank.bank(l)['attempts']
    assert bank.priority(l,r)['attempt_count']==0
    task['compact_attempts']=[record];sf.ingest(l,task)
    assert len(l['strategy_feedback'])==1
    l['advice_scene_sha256']='changed'
    assert sf.scores(l,r,'S1',[])==[]
    assert not sf.for_advice(l,r)[0]['applies_current']


def test_confirmed_failure_does_not_double_count_or_rewrite_physical_effect(tmp_path):
    l,r,ref,_,_=feedback_fixture(tmp_path);sf.assess(l,sf.packet(l),{'strategy_feedback':[[0,1,'confirmed trial']]})
    case={'effect_score':0.,'proposal_ref':ref}
    assert sf.utility_values(l,r,'S1',[case])==[-1]
    assert case['effect_score']==0
    case['effect_score']=.6
    assert sf.utility_values(l,r,'S1',[case])==[.6]


def test_no_evidence_no_failure_penalty_and_historical_failure_not_current(tmp_path):
    l,r,_,_,_=feedback_fixture(tmp_path);item=sf.packet(l)
    l['strategy_feedback'][item[0]['feedback_id']]['evidence']=[]
    sf.assess(l,item,{'strategy_feedback':[[0,1,'bare allegation']]})
    assert sf.utility_values(l,r,'S1',[])==[]
    l,r,_,_,_=feedback_fixture(tmp_path);sf.assess(l,sf.packet(l),{'strategy_feedback':[[0,2,'Old support was too small; current geometry differs']]})
    f=next(iter(l['strategy_feedback'].values()))
    assert f['utility_score']==-1 and not f['applies_current']
    assert sf.utility_values(l,r,'S1',[])==[]


def test_unknown_proposal_does_not_punish_an_unrelated_sampled_strategy(tmp_path):
    l,r,_,record,task=feedback_fixture(tmp_path)
    record['proposal_ref']='missing';task['compact_attempts']=[record];sf.ingest(l,task)
    bad=[f for f in l['strategy_feedback'].values() if f['status']=='unattributed']
    assert len(bad)==1 and bad[0]['utility_score'] is None


def test_confirmed_failure_changes_sampler_utility_without_creating_scene_edit(tmp_path):
    l,r,ref,_,_=feedback_fixture(tmp_path);sf.assess(l,sf.packet(l),{'strategy_feedback':[[0,1,'confirmed trial']]})
    b=bank.bank(l);b['mechanism_protocol']='mechanism_v2'
    b['strategy_types']['S1']=dict(problem_type_id=r['problem_type_id'],label='translation test',operation_kind='root_pose',boundary='fixed support',protocol='mechanism_v2')
    b['strategy_types']['S1'].update(mechanism='translation test',requires='fixed geometry',exclude='',steps_template=[],slots={},preserve=[],check='compare',version='test')
    result=bank.sample(l,r,'current',['root_pose'])
    candidate=next(c for c in result['candidates'] if c.get('strategy_type_id')=='S1')
    assert candidate['utility']==-1 and candidate['count']==0 and candidate['strategy_failure_samples']==1


def test_joint_edit_is_evaluated_for_original_issue_with_related_object_evidence(monkeypatch):
    seen={}
    monkeypatch.setattr(effects,'marked_image',lambda path,bounds,ids,dest:(path,list(ids)))
    item={'issue':{'issue_id':'original','objects':['object'],'description':'Object/support relation'},'family':'appearance_geometry',
        'attempt':{'attempt_id':'A1','execution_status':'executed','instance_ids':['support'],'actual_operation':'geometry_edit'}}
    task={'reference_image':'reference','construction_policy':{'revision_policy':'evidence_revision_v1'}}
    def request(name,prompt,payload,*a,**kw):seen.update(payload);return {'result':{'score':.8,'code':'OK'}}
    from pathlib import Path
    out=effects.judge(item,task,'before','current',Path('unused'),request,{}, {'assets':{'support':{}}},{'assets':{'support':{}}},{},{},{},{})
    assert set(seen['actual_edit_objects'])=={'object','support'}
    assert out['issue_id']=='original' and out['effect_score']==.8


def test_relation_without_unique_repair_owner_is_retained_in_autonomous_mode():
    from native3d.quality_candidates import Candidates
    r=dict(issue_id='pair',kind='physics_surface_intersection',objects=['a','b'],description='current surface contact',
        measurement={'a':'a','b':'b','current_impact_score':70,'contact_metrics':[{'subject':'a','status':'sampled'},{'subject':'b','status':'sampled'}]})
    selected,_,_=Candidates([],[],autonomous=True).candidate_pool({'physics':[r]},3,6)
    assert len(selected)==1 and selected[0]['objects']==[] and selected[0]['relation_scope']
    assert selected[0]['context_objects']==['a','b']


def test_combined_attempt_retains_all_actual_edit_objects():
    task={'version':2,'compact_attempts':[
        {'issue_ids':['original'],'attempt_id':'a','actual_operation':'geometry_edit','execution_status':'executed','instance_ids':['support']},
        {'issue_ids':['original'],'attempt_id':'b','actual_operation':'root_pose','execution_status':'executed','instance_ids':['object']}]}
    batch=effects.formal_batch(task,{'recommendations':[{'issue_id':'original','family':'pose','objects':['object']}]})
    assert len(batch)==1 and batch[0]['attempt']['instance_ids']==['object','support']


def test_missing_related_box_does_not_discard_full_scene_evidence(monkeypatch):
    seen={}
    monkeypatch.setattr(effects,'marked_image',lambda path,bounds,ids,dest:(path,['object']))
    item={'issue':{'issue_id':'original','objects':['object'],'description':'Object/support relation'},'family':'appearance_geometry',
        'attempt':{'attempt_id':'a','execution_status':'executed','instance_ids':['support'],'actual_operation':'geometry_edit'}}
    task={'reference_image':'reference','construction_policy':{'revision_policy':'evidence_revision_v1'}}
    def request(name,prompt,payload,*a,**kw):seen.update(payload);return {'result':{'score':None,'code':'INSUFFICIENT_EVIDENCE'}}
    from pathlib import Path
    result=effects.judge(item,task,'before','current',Path('unused'),request,{}, {'assets':{'support':{}}},{},{},{},{},{})
    assert seen['unmarked_objects']=={'before':['support'],'current':['support']}
    assert result['effect_score'] is None


def test_malformed_optional_feedback_does_not_discard_valid_global_rows(tmp_path,monkeypatch):
    import openai
    from types import SimpleNamespace
    from native3d.fixed_api import structured_request
    result={'r':[[0,1,80,'visible']],'strategy_feedback':[[0,1,'supported'],[1,'invalid','bad row']]}
    class Client:
        def __init__(self,**kw):self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
        def close(self):pass
        def create(self,**kw):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(result),tool_calls=[]))],usage=None,id='offline',model='offline')
    monkeypatch.setenv('NATIVE3D_API_KEY','offline-test-key');monkeypatch.setattr(openai,'OpenAI',Client)
    schema={'type':'object','properties':{'r':{'type':'array','minItems':1,'items':{'type':'array'}},'strategy_feedback':sf.schema(2)},'required':['r'],'additionalProperties':False}
    out=structured_request('review',{},schema,[],tmp_path,{'schema_transport':'prompt','row_validation_fields':['r','strategy_feedback']})
    assert out['result']['r']==result['r'] and out['result']['strategy_feedback']==[[0,1,'supported']]
    assert out['state']=='partial'


def test_malformed_evidence_remains_unknown_instead_of_breaking_verifier(tmp_path):
    l,r,_,record,task=feedback_fixture(tmp_path)
    record['basis_refs']=[{'path':17}, {'path':'missing.json','json_pointer':{}}]
    task['compact_attempts']=[record];sf.ingest(l,task)
    item=sf.packet(l)[-1]
    sf.assess(l,[item],{'strategy_feedback':[[0,1,'claim without readable evidence']]})
    assert l['strategy_feedback'][item['feedback_id']]['utility_score'] is None
