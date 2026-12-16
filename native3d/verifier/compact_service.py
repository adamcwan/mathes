"""Candidate-only SceneService integration; legacy vote/goal/advice commits bypassed."""
from copy import deepcopy
from pathlib import Path
from .compact_policy import PROTOCOL, migrate
from native3d.runtime.storage import digest, locked, write
from native3d.runtime.storage import read

def configure_task(task, state, attempts, config=None):
    task['compact_ledger'] = migrate(state)
    task['compact_attempts'] = deepcopy(attempts or [])
    if (config or {}).get('compact', {}).get('taxonomy_mode') in ('mechanism_v2','independent_v1'):
        from native3d.advisor.experience.records import collect
        task['compact_attempts'] = collect(task, state, attempts)
        task['advisor_mechanism_v2'] = True
        from native3d.advisor.bank import bank
        bank(task['compact_ledger'])['mechanism_protocol'] = 'mechanism_v2'
        if state.get('scene_sha256'):
            task.setdefault('snapshot', {})['scene_sha256'] = state['scene_sha256']
    from native3d.verifier.evidence import bind_before
    bind_before(task, state)
    if task.get('advisor_mechanism_v2'):
        before = task.get('compact_before', {})
        for a in task['compact_attempts']:
            if a.get('baseline_ref') and a['baseline_ref'] != before.get('verification_id'):
                a['assessment_blocker'] = 'requested_baseline_not_bound'
            supplied = a.get('before', {})
            if isinstance(supplied, dict) and supplied.get('scene_version') is not None and supplied['scene_version'] != before.get('scene_version'):
                a['assessment_blocker'] = 'requested_baseline_not_bound'
            if a.get('before_sha256') and a['before_sha256'] != before.get('scene_sha256'):
                a['assessment_blocker'] = 'requested_baseline_not_bound'
            if a.get('after_sha256') and a['after_sha256'] != state.get('scene_sha256'):
                a['assessment_blocker'] = 'after_snapshot_mismatch'
    # A compatible batch may address several of the 6+4 recommendations. Shared
    # asset/category decay still counts a real interval once, not once per alias.
    return task

def context(state, targets=None, issue_ids=None, limit=10, basic=False):
    from .compact_policy import priority
    compact = state['compact_verifier']
    ranking_version=compact.get('advisor_mode',PROTOCOL)
    if compact.get('advisor_mode') == 'mathes_v1':
        from native3d.advisor.bank import priority
    if compact.get('pipeline')=='parallel_v1':
        from native3d.advisor.recommendation.priority import priority,version
        ranking_version=version(compact)
    rows = deepcopy(compact.get('recommendations') or ([compact['selected']] if compact.get('selected') else []))
    ids, objects = set(issue_ids or []), set(targets or [])
    rows = [row for row in rows if (not ids or row['issue_id'] in ids) and
            (not objects or objects.intersection(row.get('objects', [])))]
    if limit is not None: rows = rows[:limit]
    suspended = []
    for candidate in compact.get('issues', {}).values():
        score = priority(compact, candidate)
        if score['priority_score'] <= 0:
            suspended.append({'issue_id': candidate['issue_id'], **score,
                              'actionability': 'disclose_only', 'status': 'unresolved'})
    return {'current_version': state['version'], 'recommendations': rows if not basic else [],
        'issues': rows if basic else [], 'ranking_version': ranking_version,
        'total_relevant_issues': len(compact.get('issues', {})),
        'verification_current': state.get('latest_verified') == state['version'],
        'latest_verified': state.get('latest_verified'), 'latest_full_verified': state.get('latest_full_verified'),
        'latest_assessed_version': state.get('latest_assessed_version'), 'builder_history': [],
        'review_issues': [], 'diagnostics': [], 'suspended_repairs': suspended,
        'verification_limits': compact.get('last_verification', {}),
        'all_open_issues': list(compact.get('issues', {}).values()) if limit is None else None,
        'geometry_module_reports':deepcopy(compact.get('geometry_module_reports',[])),
        'repair_outcomes': {'items': compact.get('last_outcomes', []), 'count': len(compact.get('last_outcomes', []))}}

def commit(service, paths, report, task, folder):
    with locked(paths.lock):
        state = service._load(paths)
        report['current_version'] = state['version']
        external = task.get('external_scene', {})
        if external:
            report['external_scene_sha256'] = external.get('sha256')
            try:
                report['current_scene_sha256'] = digest(Path(external['path'])) if external.get('path') else None
            except OSError:
                report['current_scene_sha256'] = None
        report['stale'] = state['version'] != report['verified_version']
        report['stale'] = report['stale'] or state.get('graph_version', 0) != task.get('graph_version', 0)
        if task.get('snapshot_refs'):
            from native3d.verifier.reporting.issue_protocol import snapshot_identity
            from native3d.modeling.external_scene import freshness
            from native3d.modeling.shared_snapshots import current
            current().check_all()
            try:
                now=snapshot_identity(state)
                report['stale_dimensions']=[k for k,v in now.items() if task.get('snapshot',{}).get(k)!=v]
            except OSError:report['stale_dimensions']=['reference_unreadable']
            report['stale']=report['stale'] or bool(report['stale_dimensions'])
            if external:
                report['stale']=report['stale'] or not freshness({'external_scene':external})
            else:
                report['stale']=report['stale'] or digest(paths.scene)!=state['scene_sha256']
        if state.get('reference_image') and task.get('snapshot', {}).get('reference_sha256'):
            try:
                report['stale'] = report['stale'] or digest(Path(state['reference_image'])) != task['snapshot']['reference_sha256']
            except OSError: report['stale'] = True
        if external.get('path') and not task.get('snapshot_refs'):
            try: report['stale'] = report['stale'] or digest(Path(external['path'])) != external['sha256']
            except OSError: report['stale'] = True
        ledger = report.get('compact_verifier', {}).get('ledger')
        if ledger and not report['stale']:
            state['compact_verifier'] = deepcopy(ledger)
            state['verification_check_rechecks'] = {
                'verified_version':report['verified_version'],
                'items':deepcopy(report.get('positive_rechecks', []))}
            # Keep the established independent verifier-memory path usable.
            for row in report['issues']:
                old = state.setdefault('issues', {}).get(row['issue_id'], {})
                state['issues'][row['issue_id']] = {**old, **row, 'last_observed_version': state['version']}
        if report['stale']:
            report.setdefault('limitations', []).append('Snapshot is stale; do not certify current working-file quality.')
        state['latest_assessed_version'] = report['verified_version']
        if report['execution_status'] == 'completed' and not report['stale']:
            state['latest_verified'] = report['verified_version']
        if report['coverage_status'] == 'complete' and report['execution_status'] == 'completed' and not report['stale']:
            state['latest_full_verified'] = report['verified_version']
        else:
            state['latest_full_verified'] = None
        report['compact_commit'] = {'protocol': PROTOCOL, 'legacy_effect_vetoes': False,
                                    'extra_advice_model_calls': report.get('compact_verifier', {}).get('advisor_memory_requests', 0),
                                    'goal_identity_layers': 3 if ledger and ledger.get('advisor_mode') == 'mathes_v1' else 1}
        state.setdefault('reports', []).append(report)
        write(Path(folder)/'report.json', report)
        service._save(paths, state)
        write(paths.root/'memory/verifier/compact_experience.json', state.get('compact_verifier', {}))
        card = service._card(paths, state, ok=report['status'] == 'completed', report=report, artifacts=[])
        card['repair_outcomes'] = report.get('repair_outcomes', {})
        return card

def verify_candidate(service, run_id, gate, attempt_id, scene_path, **options):
    """Explicit host entry, idempotent delivery, no automatic unknown-send retry.

    Rendering and context binding are performed inside the verifier. A rejected
    candidate never becomes the displayed/next scene; its case still stays recorded.
    """
    if any(k in options for k in ('scene_path', 'revision_gate_request')):
        raise ValueError('Reserved compact snapshot options.')
    work = gate.root/'compact_checks'/attempt_id
    work.mkdir(parents=True, exist_ok=True)
    received = work/'verification.json'; handoff_file = work/'handoff.json'
    if handoff_file.exists():
        return read(handoff_file)
    if received.exists():
        result = read(received)
    else:
        # x-mode prevents concurrent duplicate submissions and preserves unknowns.
        with (work/'started.json').open('x', encoding='utf-8') as f:
            import json
            json.dump({'scene_path': str(scene_path), 'scene_sha256': digest(Path(scene_path)),
                       'automatic_retry': False}, f)
        result = service.verify_scene(run_id, scene_path=str(scene_path),
            revision_gate_request={'root': str(gate.root), 'attempt_id': attempt_id}, **options)
        write(received, result)
    gate_state = read(gate.state)
    context = gate_state.get('proposals', {}).get(attempt_id)
    if context is None:
        # No quality conclusion is fabricated when preparation failed.
        return {'candidate_feedback': result, 'candidate_saved': str(scene_path),
                'verification_status': 'incomplete', 'revision_handoff': None,
                'recovery': 'Recover original verification; no automatic resend or quality rollback.'}
    report = result['report']
    packet = gate.resolve(context, report, report_ref=str(received))
    recommendations = result.get('context', {}).get('recommendations', [])
    if packet['last_decision'] == 'reject':
        from .compact_policy import best_method, select, recent
        from native3d.verifier.geometry.collision import workset, recommendations as ranked_recommendations
        accepted = read(Path(packet['accepted_report_ref'])) if packet.get('accepted_report_ref') else {}
        accepted_report = accepted.get('report', accepted)
        with locked(service.paths(run_id).lock):
            paths = service.paths(run_id); state = service._load(paths)
            ledger = state['compact_verifier']
            rows = accepted_report.get('issues', [])
            bounds = accepted_report.get('compact_verifier', {}).get('ledger', {}).get('asset_bounds', {})
            if ledger.get('advisor_mode') == 'mathes_v1':
                from native3d.advisor.bank import rank, recent as advisor_recent
                # Restore retained-scene facts, preserving candidate attempt evidence.
                accepted_ledger=accepted_report.get('compact_verifier',{}).get('ledger',{})
                rows=deepcopy(list(accepted_ledger.get('issues',{}).values()) or rows)
                pool=rank(ledger,rows);pool_info={'mode':'mathes_v1','top_k':6,'retained_scene':True}
                recommendations=deepcopy(pool)
                for row in recommendations:
                    row['recommended_method']={'status':'unavailable','reason':'Candidate rolled back; refresh advice on retained scene.'}
                    row['recent_repairs']=advisor_recent(ledger,row)
            else:
                pool, pool_info = workset(ledger,
                    [r for r in rows if r.get('kind', '').startswith('visual')],
                    [r for r in rows if not r.get('kind', '').startswith('visual')], bounds,
                    service.specialists.config.get('verification', {}))
                limits=service.specialists.config.get('verification',{}).get('compact',{})
                recommendations = ranked_recommendations(ledger, pool,int(limits.get('visual_candidates',3)),int(limits.get('numeric_candidates',2)))
                for row in recommendations:
                    method = best_method(ledger, row)
                    row['recommended_method'] = ({'status': 'historical_evidence', **method} if method else
                        {'status': 'unavailable', 'reason': 'Candidate rolled back; its suggestion is not reused on the retained scene.'})
                    row['recent_repairs'] = recent(ledger, row)
            ledger['issues'] = {r['issue_id']: r for r in rows}
            ledger['selected'] = recommendations[0] if recommendations else None
            ledger['recommendations'] = recommendations
            ledger.update(candidate_pool=pool, candidate_workset=pool_info, asset_bounds=bounds)
            service._save(paths, state)
    public = {'revision_handoff': packet, 'recommendations': recommendations,
              'repair_outcomes': report.get('repair_outcomes', {}), 'candidate_feedback': result,
              'verification_status': report.get('coverage_status', 'partial'),
              'candidate_report_role': 'candidate evidence; revision_handoff selects the displayed/next scene'}
    write(handoff_file, public)
    return public
