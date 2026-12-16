from copy import deepcopy
import pytest
from native3d import strategy_taxonomy_v3 as tax
from native3d import advisor_bank as bank
from native3d import parallel_advice as advice
from native3d.compact_policy import initial
from native3d.strategy_identity import variant_statistics, regeneration_request
from native3d.strategy_context_v3 import REGEN_ID, CORE


def issue(i='I1', asset='asset', f='appearance_geometry'):
    return dict(issue_id=i, description='Local details differ from reference', objects=[asset],
                family=f, category='asset_appearance', aspect=f, kind='visual_'+f,
                measurement={'current_impact_score':70})


def attempt(a='A1', i='I1'):
    return dict(attempt_id=a, issue_ids=[i], motivation='Reference has more local detail coverage.',
                mechanism='Preserve the backbone and increase editable local detail coverage.',
                actual_operation='Increase local detail size', parameters={'scale':1.2},
                execution_status='executed', execution_ref='receipt:'+a)


def card(ref='N1', name='程序化局部外观补足'):
    return dict(ref=ref, problem='appearance_geometry', name=name, basis='参考中局部细节覆盖不足',
                rule='按参考差异调整可编辑细节尺寸或补入局部构件', action='程序化局部编辑',
                when='可编辑且偏差可由局部细节处理', exclude='不处理整体位姿或表面纹理', op='geometry_edit')


def setup(count=1):
    ledger=initial();b=bank.bank(ledger);b['mechanism_protocol']='mechanism_v2'
    questions={};attempts={}
    for j in range(1,count+1):
        q=issue('I'+str(j),'asset'+str(j));a=attempt('A'+str(j),q['issue_id'])
        bank.identify(ledger,q);questions['Q'+str(j)]=q;attempts['A'+str(j)]=a
        bank.record(ledger,1,[a],[dict(issue_id=q['issue_id'],attempt_id=a['attempt_id'],outcome='improved',effect_score=.5,evidence_refs=['E'])],[q])
    return ledger,questions,attempts


def regeneration(count=1):
    ledger,q,a=setup(count)
    for ref, attempt_row in a.items():
        attempt_row.update(actual_operation='quality_replacement',steps=[{'op':'quality_replacement'}],
                       parameters={'provider': 'provider_'+ref},target_scope={'subtype':'shape'})
        for c in bank.bank(ledger)['attempts'].values():
            if c['attempt_id']==attempt_row['attempt_id']:
                c.update(deepcopy(attempt_row),target_scope={'subtype':'shape'},effect_scope_status='scoped')
    return ledger,q,a


def classify(ledger,q,a):
    narrow=card();narrow.update(name='仅结构生成替换',rule='仅结构',op='quality_replacement',exclude='排除纹理')
    return tax.commit(ledger,dict(p=[[r,v['family']] for r,v in q.items()],
        a=[[r,'N1'] for r in a],n=[narrow],m=[],invalid=[],pending=[],
        v=[[r,x['parameters']['provider'],'geometry','结构生成约束'] for r,x in a.items()]),q,a)


def test_provider_and_constraint_variants_share_canonical_type_even_with_bad_model_card():
    ledger,q,a=regeneration(2)
    a['A2']['mechanism']='按参考材质颜色约束重生成'
    r=classify(ledger,q,a);b=bank.bank(ledger)
    assert r['new_strategies']==1 and r['attempt_bindings']==2
    assert list(b['strategy_types'])==[REGEN_ID]
    c=b['strategy_types'][REGEN_ID]
    assert '仅结构' not in str(c) and '排除纹理' not in str(c)
    assert c['source_attempt_ids']==['A1','A2']
    assert {v['strategy_variant']['provider'] for v in b['attempts'].values()}=={'provider_A1','provider_A2'}


def test_known_regeneration_cannot_be_silently_bound_to_local_edit():
    ledger,q,a=regeneration()
    tax.commit(ledger,{'p':[['Q1','appearance_geometry']],'a':[['A1','N1']], 'n':[card()]},q,a)
    assert list(bank.bank(ledger)['strategy_types'])==[REGEN_ID]


@pytest.mark.parametrize('change',[{'execution_status':'not_executed'}, {'execution_ref':''}, {'mechanism':''}])
def test_canonical_rule_never_creates_experience_without_valid_execution(change):
    ledger,q,a=regeneration();a['A1'].update(change)
    classify(ledger,q,a)
    assert not bank.bank(ledger)['strategy_types']


@pytest.mark.parametrize('operation,steps',[
    ('retrieve_existing',[{'op':'retrieve_existing'}]),
    ('material_edit',[{'op':'material_edit'}])])
def test_retrieval_or_local_edit_cannot_be_forced_into_regeneration(operation,steps):
    ledger,q,a=regeneration();a['A1'].update(actual_operation=operation,steps=steps)
    assert not regeneration_request(a['A1'])
    r=tax.commit(ledger,{'p':[['Q1','appearance_geometry']], 'a':[['A1',REGEN_ID]]},q,a)
    assert not bank.bank(ledger)['strategy_types']
    assert r['pending'][0][1]=='REGEN_EXECUTION_PATH_UNCONFIRMED'


def test_regeneration_with_accompanying_placement_or_asset_replaced_maps_to_primary_regen():
    ledger,q,a=regeneration()
    a['A1'].update(actual_operation='Replaced piano package and re-aligned to wall',
                   steps=[{'op':'quality_replacement'},{'op':'root_pose'}],combined=True)
    assert regeneration_request(a['A1'])
    r=tax.commit(ledger,{'p':[['Q1','appearance_geometry']], 'a':[['A1',REGEN_ID]]},q,a)
    assert r['attempt_bindings']==1 and list(bank.bank(ledger)['strategy_types'])==[REGEN_ID]

    ledger2,q2,a2=regeneration()
    a2['A1'].update(actual_operation='Replaced piano by repair_of corrected package',
                    steps=[{'op':'replace_asset_package'}],asset_replaced=True)
    assert regeneration_request(a2['A1'])
    r2=tax.commit(ledger2,{'p':[['Q1','appearance_geometry']], 'a':[['A1',REGEN_ID]]},q2,a2)
    assert r2['attempt_bindings']==1 and list(bank.bank(ledger2)['strategy_types'])==[REGEN_ID]


def test_imperfect_operation_match_normalizes_to_primary_strategy_instead_of_dropping(monkeypatch):
    _,row,payload,p=proposal_fixture(monkeypatch,operation='combined')
    payload['_identity_registry']={'T0':'S_geo_edit'}
    payload['identity_catalog']={'T0':{'operation_kind':'geometry_edit','operation_kinds':['geometry_edit']}}
    payload['issues'][0]['_eligible_strategy_ids']=['S_geo_edit']
    advice.install([row],{'cards':[p],'identity':[[0,'T0','variant']]},payload)
    card_row=row['strategy_card']
    assert card_row['strategy']=='S_geo_edit'
    assert card_row['operation_kind']=='geometry_edit'
    assert card_row['identity_check']['status']=='matched_existing'
    assert card_row['identity_check']['raw_operation_kind']=='combined'
    assert card_row['identity_check']['normalized_to_primary'] is True

    _,row2,payload2,p2=proposal_fixture(monkeypatch,operation='camera')
    advice.install([row2],{'cards':[p2],'identity':[[0,'T0','variant']]},payload2)
    assert row2['strategy_card']['kind']=='needs_probe'
    assert row2['strategy_card']['identity_check']['reason']=='REGEN_OPERATION_MISMATCH'


def test_repeat_classification_preserves_variant_and_sources():
    ledger,q,a=regeneration();classify(ledger,q,a)
    old=deepcopy(bank.bank(ledger))
    result=tax.commit(ledger,{},q,a)
    assert result['attempt_bindings']==0
    assert bank.bank(ledger)['attempts']==old['attempts']
    assert bank.bank(ledger)['strategy_types']==old['strategy_types']


def test_fixed_regeneration_identity_cannot_merge_into_other_mechanism():
    ledger,q,a=regeneration();classify(ledger,q,a)
    b=bank.bank(ledger);b['strategy_types']['other']=deepcopy(b['strategy_types'][REGEN_ID])
    assert not tax.merge(b,REGEN_ID,'other')
    assert not tax.merge(b,'other',REGEN_ID)


def proposal_fixture(monkeypatch,eligible=True,operation='quality_replacement'):
    ledger,q,a=regeneration();classify(ledger,q,a)
    row=q['Q1'];row.update(severity_score=60,persistent_rounds=1,subtype='material',
        strategy_applicability={'eligible_strategy_ids':[REGEN_ID] if eligible else [],'decisions':[],'cache_key':'test'})
    monkeypatch.setattr(advice,'allowed_for',lambda *args:([operation],'allowed'))
    payload=advice.prepare(ledger,[row],{'version':2},{},set(),True,True)
    payload['issues'][0]['sampled']={'kind':'explore','strategy_type_id':None}
    proposed=dict(i=0,kind='explore',operation_kind=operation,history_used=[],
        basis='参考皮革粗糙',rule='修改材质生成约束',action='整体重生成替换',
        parameters='当前尺度与落位',conditions='替换额度允许',check='前后对照')
    return ledger,row,payload,proposed


def test_alt_duplicate_is_existing_variant_without_changing_sampling_record(monkeypatch):
    ledger,row,payload,p=proposal_fixture(monkeypatch)
    before=deepcopy(bank.bank(ledger)['attempts'])
    errors=advice.install([row],{'cards':[p],'identity':[[0,'new','new']]},payload)
    assert not errors
    result=row['strategy_card']
    assert result['kind']=='variant_retry' and result['strategy']==REGEN_ID
    assert result['identity_check']['status']=='matched_existing'
    assert payload['issues'][0]['sampled']['kind']=='explore'
    assert bank.bank(ledger)['attempts']==before  # Suggestions are not actual experience.


def test_alt_cannot_bypass_rejected_same_strategy(monkeypatch):
    _,row,payload,p=proposal_fixture(monkeypatch,False)
    advice.install([row],{'cards':[p],'identity':[[0,'new','new']]},payload)
    assert row['strategy_card']['kind']=='needs_probe'
    assert row['strategy_card']['identity_check']['reason']=='MATCHED_STRATEGY_FILTERED_OR_UNKNOWN'
    assert row['strategy_card']['strategy'] is None


@pytest.mark.parametrize('identity',[[],[[0,'bad','same']],[[0,'T0','same'],[0,'T0','same']],[[0,'unknown','unknown']]])
def test_missing_invalid_duplicate_identity_never_becomes_new_method(monkeypatch,identity):
    _,row,payload,p=proposal_fixture(monkeypatch)
    advice.install([row],{'cards':[p],'identity':identity},payload)
    assert row['strategy_card']['kind']=='needs_probe'


def test_general_existing_strategy_is_matched_in_same_advice_call(monkeypatch):
    _,row,payload,p=proposal_fixture(monkeypatch,operation='root_pose')
    payload['_identity_registry']={'T0':'S_visual_yaw'}
    payload['identity_catalog']={'T0':{'operation_kind':'root_pose'}}
    payload['issues'][0]['_eligible_strategy_ids']=['S_visual_yaw']
    advice.install([row],{'cards':[p],'identity':[[0,'T0','parameters']]},payload)
    assert row['strategy_card']['kind']=='parameter_retry'
    assert row['strategy_card']['strategy']=='S_visual_yaw'


def test_identity_check_does_not_silently_override_a_historical_draw(monkeypatch):
    _,row,payload,p=proposal_fixture(monkeypatch)
    payload['issues'][0]['sampled']={'kind':'historical','strategy_type_id':'some_other_method'}
    advice.install([row],{'cards':[p],'identity':[[0,'T0','variant']]},payload)
    assert row['strategy_card']['identity_check']['reason']=='SAMPLED_STRATEGY_IDENTITY_MISMATCH'
    assert row['strategy_card']['kind']=='needs_probe'


def test_subtype_and_variant_effects_are_separate_unknown_is_not_zero():
    ledger,q,a=regeneration(3);classify(ledger,q,a)
    cases=list(bank.bank(ledger)['attempts'].values())
    cases[0]['effect_score']=.8
    cases[1].update(target_scope={'subtype':'material'},effect_score=-.5)
    cases[2]['effect_score']=None
    groups=variant_statistics(cases)
    assert len(groups)==3
    assert [x['mean_effect'] for x in groups]==[.8,-.5,None]
    assert groups[-1]['unknown_count']==1


def test_new_context_overrides_provider_split_and_exposes_identity_schema():
    assert REGEN_ID in CORE and 'S14 Different' not in CORE and 'active provider switch stays separate' not in CORE
    assert 'Preserving a part does not mean that part is already correct' in CORE
    assert 'procedural_rebuild' in CORE
    assert 'identity' in advice.schema(6,True)['required']
    assert 'identity' not in advice.schema(6)['properties']


def test_regeneration_reuses_method_across_problem_families_without_transferring_reward(tmp_path,monkeypatch):
    from native3d import strategy_applicability as filt
    ledger,q,a=regeneration();classify(ledger,q,a);b=bank.bank(ledger)
    row=issue('I_missing','host','missing');row.update(subtype='missing',severity_score=70,persistent_rounds=1)
    bank.identify(ledger,row);row['problem_type_id']='P_missing'
    b['instances'][row['issue_instance_id']]['problem_type_id']='P_missing'
    monkeypatch.setattr(advice,'allowed_for',lambda *args:(['quality_replacement'],'allowance checked'))
    def request(*args,**kwargs):
        assert args[2]['q'][0]['generation_contract']['replacement_permission_and_budget']=='available'
        return {'result':{'v':[[0,0,1,'Allowed whole replacement can restore missing member']]}}
    filt.run(ledger,[row],{}, {},set(),tmp_path,request,{},policy='unified_v3')
    payload=advice.prepare(ledger,[row],{'version':3},{},set(),True,True)
    assert row['strategy_applicability']['eligible_strategy_ids']==[REGEN_ID]
    candidates=row['sampled_strategy']['candidates']
    known=next(c for c in candidates if c.get('strategy_type_id')==REGEN_ID)
    assert known['count']==0 and known['utility']==0 and not known['utility_observed']
    assert known['transfer_sample_count']==1
    assert payload['issues'][0]['related_type_history']==[]
    assert len(payload['issues'][0]['related_strategy_history'])==1
    assert payload['issues'][0]['identity_candidates']==['T0']
