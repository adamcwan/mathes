"""Identity checks on existing calls; no inference, edits, or effect fabrication."""
from copy import deepcopy
import json
from native3d.verifier.compact_policy import key
from native3d.advisor.strategy.context import VERSION, REGEN_ID


def regeneration_request(attempt):
    """Primary operation detection for whole-asset replacement (allows accompanying placement/scale)."""
    steps = attempt.get('steps') or []
    ops = [s.get('op') or s.get('operation') for s in steps if isinstance(s, dict)]
    if attempt.get('asset_replaced') is True:
        return True
    if attempt.get('actual_operation') == 'quality_replacement':
        return True
    return 'quality_replacement' in ops


def variant_record(attempt, row=None):
    provider, focus, change = (row[1:] if row else ['unknown', 'unknown', ''])
    # Provider names must be present in the original evidence, never guessed.
    source = json.dumps({k: attempt.get(k) for k in
        ('motivation', 'mechanism', 'actual_operation', 'steps', 'parameters')}, ensure_ascii=False)
    if not provider or provider.casefold() not in source.casefold():
        provider = 'unknown'
    if focus not in ('geometry', 'material', 'color', 'texture', 'mixed', 'other', 'unknown'):
        focus = 'unknown'
    # Unknown extraction is kept distinct per attempt, not pooled as one tested variant.
    vid = 'V' + key([provider, focus, change, attempt['attempt_id'] if not change else None])
    return dict(variant_id=vid, provider=provider, constraint_focus=focus,
                change=change, source_attempt_id=attempt['attempt_id'],
                target_scope=deepcopy(attempt.get('target_scope', {})))


def catalog_for(b, row):
    """Include rejected types so ALT cannot silently rename one of them."""
    from native3d.advisor.strategy.taxonomy import active
    pid = row.get('problem_type_id')
    return {sid: {k: deepcopy(c.get(k)) for k in
                    ('label', 'basis', 'rule', 'action', 'requires', 'exclude', 'operation_kind', 'operation_kinds')}
            for sid, c in sorted(b['strategy_types'].items()) if active(c) and
            (b.get('advice_policy')=='reference_only_v1' or sid == REGEN_ID or pid in c.get('problem_type_ids', [c.get('problem_type_id')]))}


def add_catalog(payload, ledger, rows):
    from native3d.advisor.bank import bank
    b = bank(ledger); union = {}; per_issue = []
    from native3d.advisor.policy import enabled
    if enabled(ledger):b['advice_policy']='reference_only_v1'
    for row in rows:
        entries = catalog_for(b, row)
        per_issue.append(list(entries)); union.update(entries)
    refs = {sid: 'T'+str(i) for i, sid in enumerate(union)}
    payload['identity_catalog'] = {refs[sid]: c for sid, c in union.items()}
    payload['_identity_registry'] = {refs[sid]: sid for sid in union}
    payload['_identity_policy'] = VERSION
    for row, sids in zip(payload['issues'], per_issue):
        row['identity_candidates'] = [refs[sid] for sid in sids]
    # Original attempt records and all outcomes remain available, not just successful variants.
    for ref, cid in payload['_history_map'].items():
        case = b['attempts'][cid]
        payload['history'][ref]['strategy_variant'] = deepcopy(case.get('strategy_variant'))


def hold(card, reason):
    original = deepcopy(card)
    card.update(kind='needs_probe', operation_kind='unknown', strategy=None,
        basis='Proposal strategy identity or applicability has not yet been verified.',
        rule='Verify the candidate strategy mechanism, exclusion reasons, and current operation permissions.',
        action='Do not execute this proposal before verification; do not bypass prior screening.',
        parameters='Check current target subtype, allowed operations, and replacement allowance.',
        conditions='Preserve current scene; unverified proposals are not executed experience.',
        check='Resolve conflicts from actual records before choosing a repair path.',
        identity_check={'status': 'held_for_probe', 'reason': reason, 'original_card': original})


def reconcile(card, context, payload, identity):
    if context.get('advice_authority')=='reference_only':
        # Reuse declarations are checked without replacing a candidate action by a veto.
        candidate=deepcopy(card)
        _reconcile(candidate,context,payload,identity)
        if candidate.get('identity_check',{}).get('status')=='held_for_probe':
            card.update(strategy=None,kind='explore',identity_check={
                **candidate['identity_check'],'status':'unattributed_candidate','blocks_action':False})
        else:card.update(candidate)
        return
    return _reconcile(card,context,payload,identity)


def _reconcile(card, context, payload, identity):
    """Normalize a proposed identity, but never turn a rejected type into reuse."""
    if card['kind'] in ('needs_probe', 'inapplicable', 'constraints_exhausted'):
        return
    registry = payload['_identity_registry']
    if identity is None:
        hold(card, 'MISSING_OR_DUPLICATE_IDENTITY'); return
    _, ref, change = identity
    matched = registry.get(ref)
    if matched and ref not in context['identity_candidates']:
        hold(card, 'IDENTITY_NOT_IN_ISSUE_CATALOG'); return
    if ref not in registry and ref not in ('new', 'unknown'):
        hold(card, 'UNKNOWN_STRATEGY_REFERENCE'); return
    if ref == 'unknown' or change == 'unknown':
        hold(card, 'IDENTITY_UNCONFIRMED'); return
    if card['operation_kind'] == 'quality_replacement':
        # The operation is the Creator generation-replacement contract (cache transparent).
        matched = REGEN_ID if REGEN_ID in registry.values() and any(
            registry[r] == REGEN_ID for r in context['identity_candidates']) else None
        card['method_key'] = REGEN_ID
    elif matched == REGEN_ID:
        if card['operation_kind'] in ('camera', 'lighting'):
            hold(card, 'REGEN_OPERATION_MISMATCH'); return
        card['_normalized_from_operation'] = card['operation_kind']
        card['operation_kind'] = 'quality_replacement'
        card['method_key'] = REGEN_ID
    selected=context.get('sampled',{})
    if context.get('advice_authority')!='reference_only' and selected.get('kind')=='historical' and matched!=selected.get('strategy_type_id'):
        hold(card, 'SAMPLED_STRATEGY_IDENTITY_MISMATCH'); return
    if matched:
        eligible = context.get('_eligible_strategy_ids', [])
        if matched not in eligible:
            hold(card, 'MATCHED_STRATEGY_FILTERED_OR_UNKNOWN'); return
        reference = next(r for r, sid in registry.items() if sid == matched)
        cat_entry = payload['identity_catalog'][reference]
        expected_op = cat_entry['operation_kind']
        allowed_ops = set(cat_entry.get('operation_kinds') or [expected_op])
        raw_op = card.pop('_normalized_from_operation', None)
        if card['operation_kind'] not in allowed_ops:
            global_ops = ('camera', 'lighting')
            if (expected_op in global_ops and card['operation_kind'] not in (*global_ops, 'combined')) or (
                card['operation_kind'] in global_ops and expected_op not in (*global_ops, 'combined')):
                hold(card, 'MATCHED_STRATEGY_OPERATION_MISMATCH'); return
            raw_op = raw_op or card['operation_kind']
            card['operation_kind'] = expected_op
        # A sampled ALT can legitimately instantiate an already-known variant.
        prior = card['kind']
        card['kind'] = {'same': 'reuse', 'parameters': 'parameter_retry'}.get(change, 'variant_retry')
        card['strategy'] = matched
        check = dict(status='matched_existing', strategy_type_id=matched,
                     proposal_kind=prior, change=change)
        if raw_op is not None and raw_op != card['operation_kind']:
            check.update(raw_operation_kind=raw_op, normalized_to_primary=True)
        card['identity_check'] = check
    else:
        if ref != 'new' or change != 'new':
            hold(card, 'NEW_IDENTITY_DECLARATION_INCONSISTENT'); return
        card['strategy'] = None
        card['kind'] = 'explore'
        card['identity_check'] = dict(status='new_candidate', change=change)


def variant_statistics(cases):
    """Summarize independent effects by subtype and variant, including unknown counts."""
    groups = {}
    for c in cases:
        v = c.get('strategy_variant') or {}
        subtype = c.get('target_scope', {}).get('subtype') or 'unknown'
        group = (subtype, v.get('variant_id') or 'unclassified:'+c['attempt_id'])
        out = groups.setdefault(group, dict(subtype=subtype, variant_id=group[1],
            provider=v.get('provider', 'unknown'), constraint_focus=v.get('constraint_focus', 'unknown'),
            count=0, unknown_count=0, effect_sum=0., source_case_ids=[]))
        out['source_case_ids'].append(c['case_id'])
        value = c.get('effect_score')
        if c.get('executed') and value is not None and not c.get('identity_effect_conflict') and c.get('effect_scope_status') == 'scoped':
            out['count'] += 1; out['effect_sum'] += value
        else:
            out['unknown_count'] += 1
    for out in groups.values():
        out['mean_effect'] = out.pop('effect_sum') / out['count'] if out['count'] else None
    return list(groups.values())
