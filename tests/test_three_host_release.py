from native3d.visual_delivery import scene_level_findings


def row(i,key='prop',predicate='shape',source='visual_region_2',severity='major'):
    return {'issue_id':str(i),'kind':'visual_'+predicate,'objects':['a'],
            'description':'Reference and current differ','severity':severity,'confidence':.9,
            'status':'open','actionability':'repair','evidence_ids':['e'],
            'measurement':{'finding_key':key,'predicate':predicate,'source_task':source}}


def test_minor_scene_finding_reaches_card_without_becoming_a_priority_or_forced_edit():
    r=row('g','scene_lighting','lighting','visual_global','minor');r['actionability']='review'
    out=scene_level_findings([r],[]);item=out['scene_level_findings'][0]
    assert item['severity']=='minor' and item['actionability']=='review' and not item['in_priority_list']
    assert item['evidence_ids']==['e']
    r['status']='dismissed';assert scene_level_findings([r],[])['scene_level_findings']==[]


def test_unadjudicated_global_observation_is_not_disclosed_as_an_adjudicated_finding():
    r=row('g','scene_lighting','lighting','visual_global')
    assert scene_level_findings([r],[],[])['scene_level_findings']==[]
    assert scene_level_findings([r],[],['g'])['scene_level_finding_count']==1


def test_scene_observer_provenance_survives_service_issue_card_and_delivery(tmp_path):
    from native3d.issue_protocol import issue_card
    from native3d.delivery import project
    r=row('g','scene_lighting','lighting','visual_global','minor')
    r['measurement']['huge_internal_array']=[0]*10000
    compact=issue_card(r)
    assert 'huge_internal_array' not in compact['measurement']
    result={'run_root':str(tmp_path),'report':{'status':'partial','issues':[compact],
        'coverage':{'visual_windows':{'status':'completed'},'adjudicated_issue_ids':['g']}},'context':{'recommendations':[]}}
    card=project(result,persist=False)
    assert card['report']['scene_level_finding_count']==1
    assert card['report']['scene_level_findings'][0]['severity']=='minor'
    assert card['report']['scene_level_findings'][0]['in_priority_list'] is False


def test_display_summary_overflow_cannot_discard_valid_evidence_or_relax_verdicts():
    import jsonschema,pytest
    from native3d.fixed_api import bound_summary
    schema={'type':'object','properties':{'summary':{'type':'string','maxLength':400},
        'decision':{'enum':['keep','reject']}},'required':['summary','decision']}
    raw={'summary':'x'*408,'decision':'keep'}
    normalized,notes=bound_summary(raw,schema)
    jsonschema.validate(normalized,schema)
    assert len(normalized['summary'])==400 and len(raw['summary'])==408
    assert notes[0]['original_chars']==408
    bad,_=bound_summary({**raw,'decision':'invented'},schema)
    with pytest.raises(jsonschema.ValidationError):jsonschema.validate(bad,schema)


def test_legacy_unknown_reservation_still_occupies_shared_account_capacity(tmp_path):
    import pytest
    from native3d.creator_resources import ResourcePool
    pool=ResourcePool(tmp_path/'new',[{'id':'a','quota_group':'same-token','limits':{'image':1}}])
    first=pool.reserve('image','hold',timeout=0)
    with pytest.raises(TimeoutError):pool.reserve('image','new',timeout=0)
    pool.release(first,outcome="completed")
    reservation=pool.reserve('image','new',timeout=0)
    pool.release(reservation,outcome="completed")
