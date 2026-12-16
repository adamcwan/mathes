from copy import deepcopy
from pathlib import Path
import pytest
from native3d.compact_policy import initial
from native3d import advisor_bank as bank
from native3d.parallel_candidates import preselect,decode_global
from native3d.parallel_effects import formal_batch,outcome,spatial_packet
from native3d.parallel_taxonomy import commit,VERSION
from native3d.parallel_advice import install

def issue(i='I1',family='orientation',asset='chair'):
    return dict(issue_id=i,description='Wrong orientation',objects=[asset],family=family,
        kind='visual_'+family,category='asset_pose',aspect=family,measurement={'current_impact_score':65})

def attempt(i='A1',iid='I1',executed=True):
    return dict(attempt_id=i,issue_ids=[iid],motivation='Reference confirms long axis parallel to wall.',
        mechanism='Measure wall tangent and asset axis, rotate their signed angular difference.',
        actual_operation='root_pose',execution_ref='X1',execution_status='executed' if executed else 'not_executed')

def test_module_cap_preserves_facets_and_orientation_separation():
    rows=[issue('I'+str(i),f,'chair') for i,f in enumerate(['appearance_geometry','appearance_geometry','pose','orientation','collision'])]
    selected,stats=preselect(rows,3,'test')
    assert stats['raw_count']==5 and stats['merged_count']==4 and len(selected)==3
    appearance=next(r for r in selected if r['family']=='appearance_geometry')
    assert len(appearance['facets'])==2

def test_global_identity_requires_same_asset_family_and_explicit_prior():
    old=issue();row=issue('new');rows,_=preselect([row],3,'local')
    verdict={'r':[dict(i=0,d='keep',s=70,prior='I1',duplicate_of=None,why='same persistent direction')]}
    out,errors=decode_global(verdict,rows,[old]);assert out[0]['issue_id']=='I1' and not errors
    old['objects']=['table'];out,_=decode_global(verdict,rows,[old]);assert out[0]['issue_id']=='new'

def test_duplicate_merges_use_max_severity_keep_all_conditions():
    rows,_=preselect([issue()],3,'local');other=deepcopy(rows[0]);other['issue_id']='I2';other['facets'][0]['description']='another condition'
    result={'r':[dict(i=0,d='keep',s=50,prior=None,duplicate_of=None,why='x'),dict(i=1,d='keep',s=70,prior=None,duplicate_of=0,why='same')]}
    out,_=decode_global(result,[rows[0],other],[])
    assert len(out)==1 and len(out[0]['facets'])==2 and out[0]['severity_score']==70

def test_formal_batch_does_not_count_commands_as_issues():
    ledger=initial();ledger['recommendations']=[issue('I'+str(i),asset='o'+str(i)) for i in range(6)]
    a=attempt();a['issue_ids']=['I0','I1'];a['steps']=[{'op':'rotate'},{'op':'translate'}]
    batch=formal_batch({'compact_attempts':[a],'version':2},ledger)
    assert len(batch)==6 and batch[0]['attempt']['attempt_id']==batch[1]['attempt']['attempt_id']
    assert batch[2]['attempt']['execution_status']=='not_executed'

def test_inseparable_multiple_attempts_are_one_joint_effect_source():
    ledger=initial();ledger['recommendations']=[issue()]
    batch=formal_batch({'compact_attempts':[attempt('A1'),attempt('A2')],'version':2},ledger)
    assert len(batch)==1 and batch[0]['attempt']['combined']
    assert batch[0]['attempt']['source_attempt_ids']==['A1','A2']

def test_taxonomy_valid_sources_survive_an_invalid_unexecuted_card():
    ledger=initial();r=issue();bank.identify(ledger,r);bank.bank(ledger)['mechanism_protocol']='mechanism_v2'
    a=attempt();b=attempt('A2','I2',False);r2=issue('I2',asset='table');bank.identify(ledger,r2)
    bank.record(ledger,1,[a,b],[outcome({'issue':r,'attempt':a,'family':'orientation'},.7,'OK',['E1'])],[r,r2])
    card=dict(ref='N1',problem='orientation',name='Parallel constraint rotation',basis='Confirmed parallel relation',
        rule='Difference of measured reference and asset axes',action='Rotate root',when='Valid axes and editable root',op='root_pose')
    result={'p':[['Q1','orientation'],['Q2','orientation']],'a':[['A1','N1'],['BAD','N2']],
            'n':[card,{**card,'ref':'N2','rule':'Unsupported operation'}],'pending':[]}
    result=commit(ledger,result,{'Q1':r,'Q2':r2},{'A1':a})
    assert result['attempt_bindings']==1 and result['new_strategies']==1
    strategy=next(iter(bank.bank(ledger)['strategy_types'].values()))
    assert strategy['source_attempt_ids']==['A1']
    sampled=bank.sample(ledger,r,2)
    assert any(o['kind']=='historical' and o['utility']==.7 for o in sampled['candidates'])
    cases=bank.bank(ledger)['attempts'].values();assert [c['effect_score'] for c in cases if not c['executed']]==[None]

def test_unknown_effect_can_classify_but_never_contributes_utility():
    ledger=initial();r=issue();bank.identify(ledger,r);bank.bank(ledger)['mechanism_protocol']='mechanism_v2'
    a=attempt();bank.record(ledger,1,[a],[outcome({'issue':r,'attempt':a,'family':'orientation'},None,'UNKNOWN',['E'])],[r])
    c=next(iter(bank.bank(ledger)['attempts'].values()));assert c['executed'] and c['effect_score'] is None
    assert bank.sample(ledger,r,2)['selected']['kind']=='explore'

def test_spatial_display_keeps_millimetre_gap_and_neighbor_positions():
    probe={'assets':{'chair':{'center':[0,0,.0039],'dimensions':[1,1,1]},'floor':{'center':[0,0,0]}},
           'supports':[{'subject':'chair','target':'floor','gap_m':.0039}]}
    packet=spatial_packet(['chair'],probe,{})
    assert packet['poses']['chair']['center'][-1]==0 and packet['supports'][0]['gap_mm']==3.9
    assert 'floor' in packet['poses']

def test_bad_advice_does_not_remove_valid_other_card():
    rows=[issue('I1'),issue('I2')]
    base=dict(kind='explore',strategy=None,history_used=[],basis='Observe',rule='Measure',action='Rotate',parameters='Recompute',conditions='Editable',check='Compare',operation_kind='root_pose')
    payload={'history':{},'issues':[{'same_issue_history':[],'related_type_history':[],'allowed_operations':['root_pose'],'sampled':{'kind':'explore'}}]*2}
    errors=install(rows,{'cards':[dict(i=0,**base),dict(i=1,**{**base,'history_used':['FAKE']})]},payload)
    assert rows[0]['recommended_method']['status']=='proposed' and rows[1]['recommended_method']['status']=='unavailable' and errors

def test_parallel_profile_preserves_old_mode():
    from native3d.storage import read
    from native3d.verifier_runtime import _validate
    root=Path(__file__).resolve().parents[1]
    cfg=_validate(read(root/'configs/deployed_codex_compact.json'),'compact')
    assert cfg['pipeline']=='parallel_v1'
    assert cfg.get('strategy_policy')=='unified_v3'


def test_reserve_duplicate_adds_evidence_without_taking_a_slot():
    from native3d.parallel_candidates import candidate_pool
    a=issue('A',asset='chair');a['measurement']['current_impact_score']=90
    b=issue('B',asset='table');b['measurement']['current_impact_score']=80
    reserve=issue('R',asset='chair');reserve['description']='Another unresolved condition';reserve['measurement']['current_impact_score']=60
    rows,stats,_=candidate_pool({'visual_region_1':[a], 'visual_region_2':[b,reserve]},1,2)
    assert len(rows)==2
    merged=next(r for r in rows if r['objects']==['chair'])
    assert set(merged['source_issue_ids'])=={'A','R'}
    assert merged['provisional_severity']==90 and len(merged['facets'])==2
    assert stats['_dedup']['visual_backfill_ids']==[]

def test_frozen_round_two_contains_journal_and_explicit_records():
    from native3d.storage import read
    import os
    supplied = os.getenv('MATHES_TEST_ROUND_TWO')
    if not supplied:
        pytest.skip('Optional second-round journal not configured')
    path = Path(supplied)
    task=read(path);batch=formal_batch(task,task['compact_ledger'])
    assert len(batch)==6
    assert sum(x['attempt']['execution_status']=='executed' for x in batch)==4
    assert sum(x['attempt']['execution_status']=='failed' for x in batch)==2

def test_short_numeric_literal_recovery_is_schema_scoped():
    from native3d.public_json import load_assessment_json
    text='{"f":[{"o":"chair","f":"pose","d":"gap","s": seventy}]}'
    schema={'type':'object','properties':{'f':{'type':'array','items':{'type':'object','properties':{'s':{'type':'number'}}}}}}
    result,edits=load_assessment_json(text,schema)
    assert result['f'][0]['s']==70 and edits[0]['reason']=='exact_english_integer_score_literal'
    with pytest.raises(ValueError):load_assessment_json(text,{'type':'object','properties':{}})

def test_complementary_lanes_keep_embedded_members_with_owner():
    from native3d.parallel_candidates import assign_lanes,canonical_hosts
    task={'target_graph':{'inventory':[{'instance_id':i} for i in ('a','b','leaf')]},
          'asset_bindings':[{'instance_id':'a'},{'instance_id':'b'},{'instance_id':'leaf','representation':'embedded','represented_by':'a'}]}
    lanes=assign_lanes(task,{'a':[0,0,.5,1],'b':[.5,0,1,1]})
    assert set(lanes[0]).isdisjoint(lanes[1]) and any('leaf' in lane and 'a' in lane for lane in lanes)
    row=canonical_hosts([issue('I1','appearance_geometry','leaf')],task)[0]
    assert row['objects']==['a'] and row['member_refs']==['leaf']

def test_two_visual_lists_merge_then_backfill_without_new_calls():
    from native3d.parallel_candidates import candidate_pool,merge_key
    def rows(prefix, names):
        return [dict(issue(prefix+str(i),asset=name),measurement={'current_impact_score':100-i}) for i,name in enumerate(names)]
    raw={'visual_region_1':rows('A',['a','b','c','d','e','f']),
         'visual_region_2':rows('B',['a','b','c','g','h','i'])}
    pool,stats,reserves=candidate_pool(raw,3,6)
    assert len(pool)==6 and len({merge_key(r) for r in pool})==6
    assert stats['_dedup']['visual_unique_before_backfill']==3
    assert len(stats['_dedup']['visual_backfill_ids'])==3
    assert len(next(r for r in pool if r['objects']==['a'])['facets'])==2
    assert reserves

def test_cross_module_merge_keeps_evidence_and_never_fills_with_fake_issues():
    from native3d.parallel_candidates import candidate_pool
    a=issue('v','pose');b=issue('n','pose')
    pool,stats,reserve=candidate_pool({'visual_region_1':[a],'physics':[b]},3,6)
    assert len(pool)==1 and len(pool[0]['facets'])==2 and not reserve
    assert set(pool[0]['source_modules'])=={'visual_region_1','physics'}

def test_compact_global_prior_indices_restore_only_packet_identity():
    from native3d.parallel_candidates import packet
    row=issue('new');rows,_=preselect([row],3,'local');prior=issue('OLD')
    payload=packet(rows,[prior])
    assert payload[0]['prior_candidates'][0]['j']==0 and 'issue_id' not in payload[0]['prior_candidates'][0]
    out,errors=decode_global({'r':[[0,1,80,0,-1,'same condition']]},rows,[prior])
    assert not errors and out[0]['issue_id']=='OLD'
