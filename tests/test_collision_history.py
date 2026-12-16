from copy import deepcopy
import json
from native3d import report_groups as g, quality_candidates as q
from native3d.collision_history import refresh,current_raw


def fact(owner='chair',target='wall',kind='physics_penetration',inside=27):
    return dict(issue_id=owner+':'+target+':'+kind,kind=kind,objects=[owner,target],family='collision',
        description='inside samples' if kind=='physics_penetration' else 'surface contact',
        measurement=dict(a=owner,b=target,triangle_hits=3,contact_metrics=[dict(subject=owner,target=target,status='sampled',inside_samples=inside,sample_count=128)],status='confirmed'),
        severity_score=80,priority_score=80,global_decision='keep',subtype='collision',member_ref='self',persistent_rounds=1)


def old_row(owner='chair',targets=('wall',)):
    row=fact(owner,targets[0]);row['issue_id']='P:'+owner;row['issue_instance_id']=row['issue_id'];row['objects']=[owner]
    row['facets']=[dict(issue_id=f['issue_id'],description=f['description'],measurement=f['measurement'],member_ref='self') for f in (fact(owner,t) for t in targets)]
    return row


def asset(lo,hi):return {'bbox_min':lo,'bbox_max':hi}


def test_recursive_display_readback_does_not_create_extra_issue_over_four_rounds():
    rows=[old_row('chair'),old_row('lamp')]
    ledger={'collision_merge':True,'recommendations':[], 'unresolved_findings':deepcopy(rows)}
    for _ in range(4):
        history=q.unresolved(ledger,[])
        assert len(history)==2
        assert not any(r.get('report_members') for r in history)
        reserved,_,members=g.partition(ledger,history,6)
        display=g.project(reserved,members)
        assert display[0]['report_member_count']==2
        assert display[0]['description'].count('Collision/contact observations in the scene')==1
        q.preserve_backlog(ledger,history,history)
        ledger['recommendations']=display
        ledger=json.loads(json.dumps(ledger))


def test_dirty_nested_tree_recovers_leaves_and_preserves_different_pairs():
    a=old_row(targets=('wall',));b=old_row(targets=('floor',))
    inner=dict(a,report_group='collision',report_members=[a,b],description='aggregate')
    outer=dict(inner,report_members=[inner,a],description='nested aggregate')
    result=g.expand([outer])
    assert len(result)==1 and len(result[0]['facets'])==2
    assert 'aggregate' not in result[0]['description']
    assert not result[0].get('report_group')
    assert len(outer['report_members'])==2


def test_current_measurement_replaces_old_count_without_resetting_parent():
    old=old_row();fresh=fact(inside=2)
    raw=current_raw({'physics':[fresh]},'scene-v2')
    rows,audit=refresh([old],raw,{'pairs':[fresh['measurement']]},'scene-v2')
    r=rows[0]
    assert r['issue_id']==old['issue_id'] and r['persistent_rounds']==1
    assert r['facets'][0]['measurement']['contact_metrics'][0]['inside_samples']==2
    assert r['facets'][0]['measurement']['evidence_scene_sha256']=='scene-v2'
    assert r['historical_collision_evidence'][0]['measurement']['contact_metrics'][0]['inside_samples']==27
    assert old['facets'][0]['measurement']['contact_metrics'][0]['inside_samples']==27


def test_strict_separation_closes_only_separated_counterpart():
    old=old_row(targets=('wall','floor'))
    probe={'assets':{'chair':asset([0,0,0],[1,1,1]),'wall':asset([2,0,0],[3,1,1]),'floor':asset([-2,-2,0],[2,2,0])}}
    rows,audit=refresh([old],{},probe,'v2')
    assert len(rows)==1 and len(rows[0]['facets'])==1
    assert rows[0]['facets'][0]['measurement']['b']=='floor'
    assert audit[0]['pair']==['chair','wall'] and audit[0]['status']=='resolved_by_separation'


def test_missing_probe_and_incomplete_bounds_never_resolve():
    old=old_row()
    for probe in ({},{'assets':{'chair':asset([0,0,0],[1,1,1]),'wall':dict(asset([2,0,0],[3,1,1]),parts=[{}])}}):
        rows,audit=refresh([old],{},probe,'v2')
        assert len(rows)==1 and not audit
        assert rows[0]['measurement']['status']=='current_measurement_unavailable'
        assert 'inside_samples' not in json.dumps(rows[0]['facets'])
        assert rows[0]['severity_score']==80


def test_zero_witnesses_with_overlapping_bounds_are_not_separation_proof():
    old=old_row();p=dict(a='chair',b='wall',triangle_hits=0,status='uncertain')
    rows,audit=refresh([old],{}, {'pairs':[p]},'v2')
    assert rows and not audit
    assert rows[0]['measurement']['triangle_hits']==0
    assert 'absence certificate' in rows[0]['description']


def test_collision_history_refresh_does_not_change_visual_backlog_or_bank():
    visual=dict(old_row(),family='appearance_geometry',subtype='shape',description='visual shape')
    rows,_=refresh([visual],{}, {},'v2')
    assert rows==[visual]
    ledger={'issues':{'A':visual},'advisor_bank':{'attempts':{'real':{'effect_score':.7}}}}
    before=deepcopy(ledger['advisor_bank']);g.clean_history(ledger)
    assert ledger['advisor_bank']==before


def test_current_surface_contact_does_not_inherit_old_penetration_facet_or_prior():
    old=old_row();current=fact(kind='physics_surface_intersection',inside=0)
    backlog=[old];api=q.Candidates([],backlog)
    selected,_,_=api.candidate_pool({'physics':[current]},3,6,probe={'pairs':[current['measurement']]},scene_sha='v2')
    assert len(selected)==1
    assert all(f['measurement']['contact_metrics'][0]['inside_samples']==0 for f in selected[0]['facets'])
    assert selected[0].get('prior') is None


def test_historical_unavailable_numbers_do_not_enter_global_packet():
    api=q.Candidates([],[old_row()])
    rows,_,_=api.candidate_pool({},3,6,probe={},scene_sha='v2')
    packet=json.dumps(api.packet(rows,[]))
    assert 'inside_samples' not in packet and '27' not in packet
    assert 'historical_unverified' in packet


def test_positive_current_pair_and_contradictory_bounds_are_not_silently_closed():
    old=old_row();fresh=fact()
    probe={'assets':{'chair':asset([0,0,0],[1,1,1]),'wall':asset([2,0,0],[3,1,1])}}
    rows,audit=refresh([old],current_raw({'physics':[fresh]},'v2'),probe,'v2')
    assert rows and audit[0]['status']=='current_evidence_conflict'


def test_semantic_bundle_readback_keeps_both_members_and_no_display_text():
    a=dict(old_row('plant'),family='missing',source_modules=['semantic'])
    b=dict(old_row('table'),family='missing',source_modules=['semantic'])
    ledger={'semanic_merge':True,'unresolved_findings':[a,b]}
    for _ in range(4):
        history=q.unresolved(ledger,[])
        chosen,_,members=g.partition(ledger,history,6)
        display=g.project(chosen,members)
        assert len(display)==1 and display[0]['report_member_count']==2
        assert all(not r.get('report_group') for r in g.expand(display))
        ledger['recommendations']=display
