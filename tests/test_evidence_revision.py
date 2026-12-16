from copy import deepcopy
from types import SimpleNamespace
import jsonschema
from native3d import quality_candidates as q
from native3d import hierarchical_issues as h
from native3d.quality_policy import VERSION
from native3d.creator_correction import apply_plan, diagnose, fixed_arguments
from native3d.storage import write

def finding(sub='support',severity=90,member='bottles'):
    return dict(issue_id='old_parent',objects=['shelf'],family=h.CATALOG[sub][1],subtype=sub,
        member_ref=member,description='Reference bottles rest on shelf; current bottles float below it.',
        severity_score=severity,measurement={'current_impact_score':severity},global_decision='keep',status='open')

def test_missing_local_observation_is_rechecked_and_unchanged_keeps_score():
    api=q.Candidates(['shelf'],[finding()]);rows,_,_=api.candidate_pool({},3,6)
    assert len(rows)==1 and rows[0]['historical_only']
    result={'r':[[0,3,23,'same visible gap',1,1,'primary']]}
    jsonschema.validate(result,api.global_schema(1))
    out,err=api.decode_global(result,rows,[])
    assert not err and out[0]['severity_score']==90 and out[0]['global_decision']=='keep'
    assert out[0]['clear_error'] and out[0]['visual_subject']

def test_unknown_retains_history_without_false_current_confirmation():
    old=finding();api=q.Candidates(['shelf'],[old]);rows,_,_=api.candidate_pool({},3,6)
    out,_=api.decode_global({'r':[[0,2,4,'occluded']]},rows,[])
    ledger={};q.preserve_backlog(ledger,[old],out)
    assert ledger['unresolved_findings'][0]['severity_score']==90
    assert out[0]['global_decision']=='review'
    out,_=api.decode_global({'r':[[0,0,0,'now supported by visible shelf']]},rows,[])
    q.preserve_backlog(ledger,[old],out);assert ledger['unresolved_findings']==[]

def test_same_parent_distinct_subtypes_keep_independent_prior_scores():
    api=q.Candidates(['shelf'],[finding(),finding('shape',70)])
    rows,_,_=api.candidate_pool({},3,6)
    out,_=api.decode_global({'r':[[1,3,0,'same'],[0,3,0,'same']]},rows,[])
    assert [r['severity_score'] for r in out]==[70,90]

def test_global_adjudication_focuses_only_on_candidates_without_new_field():
    api=q.Candidates(['shelf'],[]);si=list(h.CATALOG).index('support')
    raw=api.visual_rows({'f':[[0,si,'bottles',1,'Unsupported bottles',90,1,1]]},'local',['shelf'])
    rows,_,_=api.candidate_pool({'local':raw},3,6)
    assert 'new' not in api.global_schema(1)['properties']
    out,_=api.decode_global({'r':[[0,1,90,'visible gap',1,1]]},rows,[])
    assert len(out)==1

def test_old_observation_labels_do_not_duplicate_same_asset_subtype():
    api=q.Candidates(['shelf'],[finding(member='s5')]);si=list(h.CATALOG).index('support')
    raw=api.visual_rows({'f':[[0,si,'s2',1,'Unsupported bottle group',85,0,1]]},'local',['shelf'])
    rows,_,_=api.candidate_pool({'local':raw},3,6)
    assert len(rows)==1 and rows[0]['prior']['severity']==90
    assert {f['member_ref'] for f in rows[0]['facets']}=={'s2','s5'}

def test_priority_is_semantic_not_numeric_gate():
    a=finding();b=finding('shape',60);b.update(clear_error=True,visual_subject=True)
    assert sorted([a,b],key=q.rank)[0] is b
    api=q.Candidates(['shelf'],[])
    jsonschema.validate({'f':[[0,0,'self',1,'specific anchor mismatch',60,1,1]],'new':[]},api.local_schema(['shelf'],6))

def test_new_mode_capabilities_allow_local_edits_and_remove_one_replacement_quota():
    from native3d.parallel_advice import allowed_for
    from native3d.compact_policy import initial
    l=initial();r=finding();r['issue_instance_id']='i'
    allowed,_=allowed_for(l,r,{'construction_policy':{'revision_policy':VERSION}}, {},{'shelf'})
    assert {'geometry_edit','material_edit','quality_replacement'}<=set(allowed)

def test_creator_modes_route_real_changed_inputs(tmp_path):
    spec={'description':'cabinet with missing drawer','reference_image_uri':'ref.png'}
    ev={'old_input':'old.png','old_provider':'hunyuan3d'}
    d={'mode':'edit','change':'add wide lower drawer','preserve':'upper shelves','provider':''}
    route=apply_plan(spec,{'decision':d,'evidence':ev},'hunyuan3d')
    assert route['reference_image_uri']=='old.png' and 'wide lower drawer' in route['prompt']
    d.update(mode='provider',provider='trellis');route=apply_plan(spec,{'decision':d,'evidence':ev},'hunyuan3d')
    assert route['retained_mesh_input']=='old.png' and route['provider']=='trellis'
    write(tmp_path/'correction/route.json',route)
    assert fixed_arguments(tmp_path,{'provider':'hunyuan3d'})['provider']=='trellis'
    d['provider']='hunyuan3d';assert apply_plan(spec,{'decision':d,'evidence':ev},'hunyuan3d')['mode']=='inspect'

def test_creator_diagnosis_is_once_and_missing_evidence_does_not_reroll(tmp_path):
    spec={'description':'fix missing drawer','repair_of':'old'}
    result=diagnose(spec,{'error':'missing old job','images':[]},{},tmp_path,['trellis'],request=lambda *a:1/0)
    assert result['decision']['mode']=='inspect'
    assert diagnose(spec,{'error':'missing old job','images':[]},{},tmp_path,['trellis'])==result

def test_creator_diagnosis_unknown_response_never_reposts(tmp_path):
    import pytest
    write(tmp_path/'api/request.json',{'pending':True})
    with pytest.raises(RuntimeError):diagnose({'description':'fix'}, {}, {}, tmp_path, [], request=lambda *a:1/0)

def test_previous_cache_provenance_recovers_original_conditioning_image(tmp_path):
    from native3d.creator_correction import evidence
    current=tmp_path/'runs/current';cache=tmp_path/'cache';history=tmp_path/'history'
    image=tmp_path/'old.png';image.write_bytes(b'fixture')
    write(current/'asset_jobs/j/job.json',{'job_id':'j','asset_id':'shelf','published':{'sha256':'bad'}})
    write(cache/'bindings/current/j.json',{'entry_id':'e'})
    write(cache/'entries/e.json',{'provenance':{'run_id':'original','job_id':'source','provider':'hunyuan3d'}})
    write(history/'original/asset_jobs/source/job.json',{'generation_reference_uri':str(image)})
    cfg={'asset_cache':{'root':str(cache)},'creator_correction':{'historical_run_roots':[str(history)]}}
    ev=evidence(SimpleNamespace(root=current),{'repair_of':'shelf'},cfg)
    assert ev['old_input']==str(image) and ev['old_provider']=='hunyuan3d' and 'bad' in ev['rejected_hashes']

def test_support_member_can_be_locally_edited_without_moving_fused_host():
    from native3d.compact_policy import initial
    r=finding();r['issue_instance_id']='i';r['execution_check']={'allowed_operations':['root_pose']}
    assert h.executable(initial(),r,{'construction_policy':{'revision_policy':VERSION}}, {},set())
    assert 'geometry_edit' in r['execution_check']['allowed_operations']

def test_highest_severity_subtype_wins_within_asset_before_priority_groups():
    from native3d.compact_policy import initial
    a=finding();a.update(issue_instance_id='i',clear_error=True,visual_subject=False)
    b=finding('structure',78);b.update(issue_instance_id='j',clear_error=True,visual_subject=True)
    rows,_=h.select(initial(),[a,b],{'construction_policy':{'revision_policy':VERSION}}, {},set(),6)
    assert rows==[a]

def test_fixed_primary_really_receives_correction_provider_and_reference(tmp_path):
    from test_creator_fixed_fast import fixture
    from state.tool_result import ToolResult
    sub,job,loop=fixture(tmp_path)
    route={'provider':'trellis','retained_mesh_input':'old.png','prompt':'restore actual support'}
    write(sub.store.job_dir(job.job_id)/'correction/route.json',route)
    seen=[]
    def run(j,l,args,**kw):
        seen.append(args);return ToolResult(ok=True,tool='reference_to_mesh',summary='mesh')
    def review(j,l,result,**kw):l.finished=True;j.status='REVIEW_READY';return result
    sub._reference_to_mesh=run;sub._fast_after_generation=review
    sub._fixed_fast_initial(job,loop)
    assert seen[0]['provider']=='trellis' and seen[0]['retained_mesh_input']=='old.png'

def test_cache_rejected_old_mesh_never_reaches_visual_judge(tmp_path,monkeypatch):
    from native3d.asset_cache import AssetCache
    from native3d import asset_cache as module
    # Exercise the real lookup path with only storage/image preparation substituted.
    cache=object.__new__(AssetCache);cache.root=tmp_path;cache.cfg={};cache.config={};cache.audit=lambda *a,**k:None
    cache.valid=lambda e:True
    monkeypatch.setattr(module,'target_image',lambda *a:{'reference_sha256':'r'})
    monkeypatch.setattr(module,'compatible',lambda *a:True)
    req={'scene_sha256':'scene','spec':{'excluded_asset_hashes':['bad']}}
    assert cache.lookup(req,'r','j',candidates=[{'id':'bad','package_sha256':'bad'}]) is None
