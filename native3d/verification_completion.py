"""Bounded execution completion is distinct from evidence coverage and quality."""
REVISION='bounded_completion_v3'


def lighting_coverage(scene_checks):
    checks=[r for r in scene_checks if r.get('check_id')=='lighting' and r.get('source_task','visual_global')=='visual_global']
    if len(checks)!=1:return 'not_checked'
    verdict=checks[0].get('verdict')
    return 'checked' if verdict in ('consistent','mismatch') else 'uncertain' if verdict=='uncertain' else 'not_checked'


def complete_assessment(result,requested,selected_numeric_ids,selected_visual_ids,all_visual_ids,task,diagnostics_complete=True):
    """No missing observation/candidate is passed, closed, or silently removed."""
    coverage=result.setdefault('coverage',{});branches=result.get('branches',{})
    numeric=set(selected_numeric_ids);visual=set(selected_visual_ids);all_visual=set(all_visual_ids)
    decisions=result.get('candidate_decisions',[])
    numeric_done={d['issue_id'] for d in decisions if d.get('source_branch')!='visual'}
    visual_done={d['issue_id'] for d in decisions if d.get('source_branch')=='visual'}
    missing_numeric=sorted(numeric-numeric_done);missing_visual=sorted(visual-visual_done)
    missing_branches=sorted(set(requested)-set(branches));failed=[b for b in requested if branches.get(b,{}).get('status')=='failed' or branches.get(b,{}).get('error')]
    windows=coverage.get('visual_windows',{})
    visual_incomplete='visual' in requested and (branches.get('visual',{}).get('status')=='failed' or
        bool(windows and windows.get('status')!='completed') or any(coverage.get(x,'not_checked')=='not_checked' for x in
        ('identity','counts','facing','shape','appearance','image_layout','lighting')))
    selected_complete=not missing_numeric and not missing_visual and not coverage.get('candidate_validation_errors')
    execution_complete=selected_complete and not missing_branches and not failed and not visual_incomplete and diagnostics_complete
    semantic=branches.get('semantic',{});semcov=semantic.get('coverage',{})
    mapping_gaps=semcov.get('missing_reference_geometry_count',0) or semcov.get('unmapped_instances',0) or task.get('external_scene',{}).get('mapping_limitations')
    unverified=semantic.get('unverified_relations',[]) or semcov.get('unverified_relations',0)
    registered=task.get('external_scene',{}).get('registration_source') not in ('assumed_default','unestablished')
    # This gate concerns independent metric coverage, never whether the VLM ran.
    metric_limited='geometry3d' in requested and (not registered or branches.get('geometry3d',{}).get('registration',{}).get('status')=='unreliable')
    physics=branches.get('physics',{})
    unavailable_support=physics.get('coverage',{}).get('support_stability',{}).get('unavailable',0) or physics.get('support_stability',{}).get('coverage',{}).get('unavailable',0)
    evidence_complete=execution_complete and all(branches.get(b,{}).get('status')=='completed' for b in requested) and not mapping_gaps and not unverified and not metric_limited and not unavailable_support
    deferred_visual=sorted(all_visual-visual)
    all_reviewed=selected_complete and not result.get('unreviewed_candidate_ids') and not deferred_visual
    confirmed=[i for i in result.get('issues',[]) if i.get('status')=='open' and i.get('actionability','repair')=='repair'
               and i.get('issue_id') in numeric_done|visual_done]
    quality='needs_changes' if confirmed else 'no_confirmed_issues' if evidence_complete and all_reviewed else 'undetermined'
    coverage.update(completion_revision=REVISION,adjudication_complete=selected_complete,
        selected_workset_complete=selected_complete,all_candidates_adjudicated=all_reviewed,
        missing_selected_numeric_ids=missing_numeric,missing_selected_visual_ids=missing_visual,
        deferred_visual_count=len(deferred_visual),missing_branches=missing_branches,
        coverage_status='complete' if evidence_complete else 'partial',
        registration_source=task.get('external_scene',{}).get('registration_source'),
        full_validation_eligible=evidence_complete and all_reviewed and set(requested)=={'physics','semantic','geometry3d','visual'})
    reasons=[{'kind':'branch_coverage','branch':b,'status':branches.get(b,{}).get('status','missing')} for b in sorted(requested) if branches.get(b,{}).get('status')!='completed']
    if mapping_gaps:reasons.append({'kind':'identity_mapping_gap','missing_reference_geometry_count':semcov.get('missing_reference_geometry_count',0)})
    if unverified:reasons.append({'kind':'unverified_relations','count':len(unverified) if isinstance(unverified,list) else unverified})
    if metric_limited:reasons.append({'kind':'metric_registration_unverified','action':'Retain non-metric findings; no executable absolute displacement is certified.'})
    if unavailable_support:reasons.append({'kind':'support_samples_unavailable','count':unavailable_support})
    coverage['coverage_limits']=reasons
    result.update(status='completed' if execution_complete else 'partial',
        execution_status='completed' if execution_complete else 'partial',
        adjudication_status='completed' if selected_complete else 'partial',
        coverage_status=coverage['coverage_status'],scene_quality=quality)
    return result


def mapping_coverage(graph,probe):
    """Reference identity gaps are not proof that objects are absent visually."""
    expected={n['instance_id'] for n in graph.get('inventory',[]) if n.get('reference_status')!='not_established'}
    assets=probe.get('assets',{});mapped={i for i in expected if i in assets and assets[i].get('samples')}
    missing=sorted(expected-mapped)
    return {'reference_instance_count':len(expected),'bound_reference_geometry_count':len(mapped),
        'missing_reference_geometry_count':len(missing),'missing_reference_geometry_ids':missing[:12],
        'omitted_missing_reference_geometry_count':max(0,len(missing)-12),
        'binding_status':'needs_binding' if missing else 'available',
        'binding_recovery':'Supply explicit asset_bindings/asset_bindings_path or correct stable instance tags; do not infer mapping from names.' if missing else None}


def mark_mapping_gaps(result,graph,probe):
    result.setdefault('coverage',{}).update(mapping_coverage(graph,probe))
    expected={n['instance_id'] for n in graph.get('inventory',[]) if n.get('reference_status')!='not_established'}
    absent={i for i in expected if i not in probe.get('assets',{}) or not probe['assets'][i].get('samples')}
    for issue in result.get('issues',[]):
        if absent.intersection(issue.get('objects',[])) and issue.get('kind') in ('semantic_missing','semantic_count'):
            issue.update(status='needs_review',actionability='diagnostic',evidence_class='identity_mapping_gap')
            issue['description']='Reference identity lacks measurable registered geometry; establish binding before judging scene absence or count.'
            issue.setdefault('measurement',{})['requires_identity_mapping']=True
    return result
