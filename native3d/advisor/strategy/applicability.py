"""One short, cached semantic filter before any utility/probability calculation."""
from copy import deepcopy
from pathlib import Path
from native3d.advisor.bank import bank
from native3d.verifier.compact_policy import key
from native3d.verifier.ranking.candidates import obj_schema
from native3d.advisor.strategy.context import VERSION, APPLICABILITY, REGEN_ID
from native3d.advisor.strategy.taxonomy import active
from native3d.runtime.storage import write


def schema():
    return obj_schema({'v': {'type': 'array', 'items': {'type': 'array', 'minItems': 4, 'maxItems': 4,
        'prefixItems': [{'type': 'integer', 'minimum': 0}, {'type': 'integer', 'minimum': 0},
                       {'type': 'integer', 'enum': [0, 1, 2]}, {'type': 'string', 'maxLength': 180}], 'items': False}}})


def run(ledger, rows, task, probe, protected, folder, request, api, policy='unified_v3'):
    if policy != 'unified_v3':
        raise ValueError('strategy_applicability only supports unified_v3; got '+str(policy))
    version, prompt, is_active = VERSION, APPLICABILITY, active
    from native3d.advisor.recommendation.advice import allowed_for
    b = bank(ledger)
    from native3d.advisor.policy import enabled
    autonomous=enabled(ledger) or enabled(task)
    questions, cards, pairs, blocked = [], {}, [], []
    bindings = {r['instance_id']: r for r in task.get('asset_bindings', [])}
    for i, row in enumerate(rows):
        allowed, note = allowed_for(ledger, row, task, probe, protected)
        pid = row.get('problem_type_id')
        asset_ids=set(row['objects'])
        actual_edits={}
        for case in b['attempts'].values():
            inst=b['instances'].get(case['issue_instance_id'],{})
            if case.get('executed') and case.get('execution_ref') and case.get('classification_status')!='invalid' and asset_ids.intersection(inst.get('objects',[])):
                actual_edits[case['attempt_id']]={k:deepcopy(case.get(k)) for k in
                    ('actual_operation','mechanism','execution_ref','execution_status')}
        questions.append({'i': i, 'issue': row['description'], 'family': row['family'],
            'allowed': allowed, 'constraints': note,
            'capabilities':{'root_transform':'root_pose' in allowed,'local_geometry_edit':'geometry_edit' in allowed,
                            'material_edit':'material_edit' in allowed,'whole_replacement':'quality_replacement' in allowed},
            'actual_edit_evidence':list(actual_edits.values()), 'assets': [
                {'id': oid, **{k: bindings.get(oid, {}).get(k) for k in
                 ('representation', 'represented_by', 'source_asset_id', 'measurement_scope')}} for oid in row['objects']],
            'generation_contract':{
                'replacement_permission_and_budget':'available' if 'quality_replacement' in allowed else 'not_allowed',
                'provider_configuration_check':'Creator checks before executing the chosen variant; not a prerequisite to selecting its method type'}})
        if ledger.get('problem_policy')=='hierarchical_v1':
            questions[-1].update(subtype=row.get('subtype'),member_ref=row.get('member_ref'),
                condition_rule='Past execution proves capability only, never that the currently preserved base is correct. Unknown required premise must be unknown.')
        for sid, card in sorted(b['strategy_types'].items()):
            universal_regeneration=sid==REGEN_ID
            if not is_active(card) or (not autonomous and not universal_regeneration and pid not in card.get('problem_type_ids', [card.get('problem_type_id')])):
                continue
            ops = card.get('operation_kinds', [card['operation_kind']])
            if not set(ops).intersection(allowed) or card['operation_kind'] == 'unknown':
                blocked.append({'q': i, 'strategy': sid, 'reason': 'OPERATION_NOT_ALLOWED'}); continue
            cases = [c for c in b['attempts'].values() if c.get('strategy_type_id') == sid and c.get('executed')
                     and c.get('classification_status') == 'classified' and c.get('strategy_policy_version') == version
                     and c.get('effect_score') is not None and not c.get('identity_effect_conflict')
                     and (autonomous or universal_regeneration or b['instances'][c['issue_instance_id']].get('problem_type_id') == pid)]
            if not cases:
                continue
            if sid not in cards:
                cards[sid] = {'s': len(cards), **{k: deepcopy(card.get(k)) for k in
                    ('label', 'basis', 'rule', 'action', 'requires', 'exclude', 'operation_kind', 'variants')}}
            pairs.append([i, cards[sid]['s']])
    packet = {'version': version, 'q': questions, 's': list(cards.values()), 'pairs': pairs}
    # Scores/counts never reach this classifier and do not invalidate this cache.
    signature = key([version, prompt, packet, {k: api.get(k) for k in
                     ('base_url', 'model', 'reasoning_effort', 'max_output_tokens')}])
    cache = ledger.setdefault('strategy_applicability_cache', {})
    hit = signature in cache
    result, error = {'v': []}, None
    if pairs:
        if hit:
            result = deepcopy(cache[signature])
        else:
            try:
                response = request('strategy_applicability', prompt, packet, schema(), [], folder, 'taxonomy', row_fields=['v'])
                result = response['result']
                if not response.get('section_validation_errors'):
                    cache[signature] = deepcopy(result)
            except Exception as exc:
                error = str(exc)[:240]
    ids = {c['s']: sid for sid, c in cards.items()}
    expected = {tuple(p) for p in pairs}
    votes, duplicates = {}, set()
    for q, s, verdict, why in result.get('v', []):
        pair = (q, s)
        if pair not in expected:
            continue
        if pair in votes:
            duplicates.add(pair)
        votes[pair] = (verdict, why)
    accepted, audit = {}, list(blocked)
    for q, s in pairs:
        verdict, why = votes.get((q, s), (2, 'FILTER_UNAVAILABLE' if error else 'MISSING_FILTER_DECISION'))
        if (q, s) in duplicates:
            verdict, why = 2, 'DUPLICATE_FILTER_DECISION'
        if verdict == 1:
            accepted.setdefault(q, []).append(ids[s])
        audit.append({'q': q, 'strategy': ids[s], 'decision': ['inapplicable', 'applicable', 'unknown'][verdict], 'reason': why})
    for i, row in enumerate(rows):
        row['strategy_applicability'] = {'version': version, 'cache_key': signature,
            'eligible_strategy_ids': sorted(accepted.get(i, [])),
            'decisions': [a for a in audit if a['q'] == i], 'status': 'failed_closed' if error else 'completed'}
    report = {'version': version, 'model_requests': int(bool(pairs) and not hit), 'cache_hit': hit,
              'candidate_pairs': len(pairs), 'accepted_pairs': sum(len(v) for v in accepted.values()),
              'blocked_by_permissions': len(blocked), 'decisions': audit, 'error': error}
    write(Path(folder) / 'filter.json', report)
    return report
