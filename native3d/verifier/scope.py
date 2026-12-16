"""Scope and coverage of independent verification."""

from native3d.verifier.reporting.issue_protocol import snapshot_identity
from native3d.advisor.memory import scene_diff, same_value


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


def suggest(state):
    reports = [r for r in state.get('reports', []) if r.get('status') == 'completed'
               and not r.get('stale') and r.get('snapshot') and r.get('scope') == 'scene']
    if not reports:
        return {'scope': 'scene', 'targets': [], 'reasons': ['No completed baseline with dependency metadata'], 'advisory': True}
    previous = reports[-1]
    current = snapshot_identity(state)
    reasons = [k + ' changed' for k in ('graph_version', 'registry_sha256', 'camera_sha256', 'reference_sha256')
               if previous['snapshot'].get(k) != current.get(k)]
    baseline = state.get('versions', {}).get(str(previous['verified_version']))
    ancestors = set(); version = state['version']
    while version is not None and str(version) in state['versions']:
        ancestors.add(version); version = state['versions'][str(version)]['parent']
    if not baseline or previous['verified_version'] not in ancestors:
        reasons.append('Baseline is unavailable or is not an ancestor')
    before = baseline['manifest'] if baseline else {}
    after = state['manifest']
    # Lighting/background changes can invalidate every visual comparison.
    if not same_value(before.get('world'), after.get('world')) or not same_value(before.get('render_settings'),after.get('render_settings')):
        reasons.append('World lighting/render settings changed')
    diff = scene_diff(before, after)
    touched = set(sum(diff.values(), []))
    if not touched and baseline and baseline.get('sha256')!=state.get('scene_sha256'):
        reasons.append('Scene bytes changed without localized manifest changes')
    bindings = state.get('asset_bindings', [])
    for name in touched:
        row = after.get('objects', {}).get(name) or before.get('objects', {}).get(name, {})
        if row.get('type') in ('LIGHT', 'CAMERA'):
            reasons.append('Lighting/camera object changed'); break
    targets = {b['instance_id'] for b in bindings if touched.intersection(b.get('objects', []))}
    if touched - {n for b in bindings for n in b.get('objects', [])}:
        reasons.append('Unmapped changed objects need global review')
    shell_ids={n['instance_id'] for n in state.get('target_graph',{}).get('inventory',[])
               if n.get('role')=='shell' or n.get('category') in ('wall','floor','ceiling')}
    for b in bindings:
        if b['instance_id'] in targets and (b.get('structural_role') or b['instance_id'] in shell_ids):
            reasons.append('Room shell changed'); break
    if reasons:
        return {'scope': 'scene', 'targets': [], 'compare_version': previous['verified_version'],
                'reasons': sorted(set(reasons)), 'advisory': True}
    # Include relation neighbours and current AABB neighbours, not just the
    # target being edited. All pairs are still checked in the shared probe.
    neighbours = set(targets)
    for edge in state.get('target_graph', {}).get('relations', []):
        if targets.intersection((edge['subject'], edge['target'])):
            neighbours.update((edge['subject'], edge['target']))
    from native3d.modeling.scene_contract import asset_facts
    assets = asset_facts(after, bindings)
    for iid in targets:
        a = assets.get(iid)
        if not a: continue
        for other, b in assets.items():
            if all(a['bbox_min'][k] - .1 <= b['bbox_max'][k] and b['bbox_min'][k] - .1 <= a['bbox_max'][k] for k in range(3)):
                neighbours.add(other)
    return {'scope': 'local' if neighbours else 'scene', 'targets': sorted(neighbours),
            'compare_version': previous['verified_version'], 'advisory': True,
            'reasons': ['Changed assets plus relation/contact neighbours' if neighbours else 'No localized changes; do not create a redundant verification'],
            'final_delivery_requires': 'Current full four-branch verification; local reports never satisfy finish'}
