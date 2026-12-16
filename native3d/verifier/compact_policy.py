"""Candidate-only compact verifier policy. No network, scene edits or legacy vetoes.

Effect observation, recommendation priority and scene selection are independent.
Unknown evidence never certifies quality and never authorizes quality rollback.
"""
from copy import deepcopy
from native3d.advisor.recommendation.goals import tier
import hashlib
import json
import math
import random

PROTOCOL = 'compact_verifier_v1'
VALUES = {'resolved': 1.0, 'improved': .5, 'unchanged': 0.0, 'regressed': -1.0, 'unknown': None, 'not_executed': None}

def enabled(config):
    return config.get('compact', {}).get('enabled') is True

def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]

def initial():
    return {'protocol': PROTOCOL, 'enabled': True, 'goals': {}, 'aliases': {},
            'cases': {}, 'history': [], 'selected': None, 'issues': {}, 'reports': {}}


def visual_decay_key(row):
    """One recommendation budget per asset/category, independent of wording/aspect."""
    measurement = row.get('measurement', {})
    explicit = row.get('visual_decay_group_key') or measurement.get('visual_decay_group_key')
    if explicit: return explicit
    if not row.get('kind', '').startswith('visual'): return None
    grouped = row.get('group_key') or measurement.get('group_key')
    if grouped: return grouped
    from native3d.verifier.ranking.issue_groups import classify
    category, aspect = classify({'predicate': row.get('kind', '')[7:], 'objects': row.get('objects', []),
        'category': row.get('category', measurement.get('category')),
        'aspect': row.get('aspect', measurement.get('aspect'))}, {})
    objects = row.get('objects', [])
    subject = row.get('subject_id') or ('global' if category == 'global' else objects[0] if len(objects) == 1 else None)
    if subject is None: return None  # Ambiguous historical multi-asset identity is not guessed.
    return subject+':'+category+(':'+aspect if category == 'global' else '')


def prime_decay_groups(ledger):
    """Upgrade saved category metadata without rewriting methods or effect votes."""
    rows = list(ledger.get('issues', {}).values())
    if ledger.get('selected'): rows.append(ledger['selected'])
    for row in rows: canonical(ledger, row)
    return ledger

def migrate(state):
    """Read old budgets once, never change or import an old scene selection."""
    if state.get('compact_verifier', {}).get('protocol') == PROTOCOL:
        return prime_decay_groups(deepcopy(state['compact_verifier']))
    out = initial()
    from native3d.advisor.recommendation.budget import counts
    ix = state.get('repair_goal_index', {})
    for iid, issue in state.get('issues', {}).items():
        gid = ix.get('issue_to_goal', {}).get(iid) or issue.get('repair_budget_id') or issue.get('repair_goal_id') or iid
        definition = ix.get('goals', {}).get(gid, {})
        from native3d.advisor.recommendation.goals import budget_root
        gid = budget_root(ix, gid) or gid
        t, f = counts(state, issue)
        out['aliases'][iid] = gid
        goal = out['goals'].setdefault(gid, {'objects': issue.get('objects', []),
                'condition': issue.get('description', ''), 'seed_t': 0, 'seed_f': 0})
        goal['seed_t'] = max(goal['seed_t'], t)
        goal['seed_f'] = max(goal['seed_f'], f)
        out['issues'][iid] = deepcopy(issue)
    out['migration'] = {'source': 'existing_run_ledger', 'history_reset': False,
                        'legacy_type_catalog_required': False}
    old_ledger = state.get('repair_attempt_ledger', {})
    for cid, c in state.get('repair_experience', {}).get('cases', {}).items():
        iid = c['issue_id']; gid = out['aliases'].get(iid, iid)
        attempt = old_ledger.get(c.get('attempt_id'), {})
        method = '; '.join(m.get('method', '') for m in attempt.get('methods', []))
        if not method: method = c.get('actual_method', '')
        outcome = c.get('outcome', 'unknown')
        effect = VALUES.get(outcome) if c.get('weight', 0) > 0 else None
        out['cases'][cid] = {'case_id': cid, 'goal_id': gid, 'issue_id': iid,
            'method': method, 'method_family': c.get('method_type_id'), 'outcome': outcome,
            'effect_value': effect, 'effect_eligible': effect is not None, 'executed': bool(method),
            'migrated': True, 'legacy_record': deepcopy(c)}
        out['history'].append(cid)
    return prime_decay_groups(out)

def canonical(ledger, row):
    iid = row['issue_id']
    same = row.get('same_as') or row.get('repair_goal_id')
    gid = ledger['aliases'].get(iid)
    if gid is None and same in ledger['aliases']:
        gid = ledger['aliases'][same]
    if gid is None and same in ledger['goals']:
        gid = same
    gid = gid or ('G' + key([row.get('kind'), sorted(row.get('objects', [])),
                          row.get('measurement', {}).get('finding_key') or iid]))
    ledger['aliases'][iid] = gid
    ledger['goals'].setdefault(gid, {'objects': row.get('objects', []),
        'condition': row.get('description', ''), 'seed_t': 0, 'seed_f': 0})
    identity = {**ledger.get('issues', {}).get(iid, {}), **row}
    decay_key = visual_decay_key(identity)
    if decay_key:
        ledger['goals'][gid].update(decay_group_key=decay_key,
            decay_group_id='D'+key(['visual_asset_category_v1', decay_key]))
    return gid


def decay_counts(ledger, gid):
    """Share attempt decay, not positive-method reuse. Count one interval once."""
    goal = ledger['goals'][gid]; did = goal.get('decay_group_id')
    related = {k: g for k, g in ledger['goals'].items()
        if k == gid or (did and g.get('decay_group_id') == did)}
    # Old seed counters lack interval provenance; max avoids inventing duplicate
    # attempts. Explicit interval records below retain the exact shared total.
    seed_t = max((g.get('seed_t', 0) for g in related.values()), default=0)
    seed_f = max((g.get('seed_f', 0) for g in related.values()), default=0)
    intervals = {}
    for cid, case in ledger['cases'].items():
        if case['goal_id'] not in related or case.get('migrated') or not case.get('executed'): continue
        interval = case.get('interval') or cid
        intervals[interval] = intervals.get(interval, False) or case['outcome'] in ('unchanged', 'regressed')
    return seed_t+len(intervals), seed_f+sum(intervals.values()), did, len(related)

def record_effects(ledger, interval, attempts, observations):
    """A clear observation is authoritative; current issue uncertainty is irrelevant.

    Registration/citations/classification are service bookkeeping, not a second
    vote judge. Duplicate deliveries of the same interval cannot add a second vote.
    """
    result = []
    observed = {r['issue_id']: r for r in observations}
    for attempt in attempts:
        for iid in attempt.get('issue_ids', [attempt.get('issue_id')]):
            if not iid:
                continue
            method = attempt.get('method') or '; '.join(m.get('method', '') for m in attempt.get('methods', []))
            gid = canonical(ledger, {'issue_id': iid})
            cid = 'E' + key([interval, gid])
            observation = observed.get(iid, {})
            outcome = observation.get('outcome', 'unknown')
            if outcome not in VALUES:
                outcome = 'unknown'
            existing = ledger['cases'].get(cid)
            if existing and not (existing['outcome'] == 'unknown' and outcome != 'unknown'):
                result.append(deepcopy(existing))
                continue
            # Execution failure is a technical record, not a repair attempt/vote.
            executed = attempt.get('execution_failed') is not True and bool(method.strip())
            effect = VALUES[outcome] if executed else None
            case = {'case_id': cid, 'goal_id': gid, 'issue_id': iid, 'interval': interval,
                    'decay_group_id': ledger['goals'][gid].get('decay_group_id'),
                    'method': method, 'method_family': observation.get('method_family'),
                    'outcome': outcome, 'observed_outcome': outcome,
                    'validated_outcome': outcome, 'effect_value': effect,
                    'effect_eligible': effect is not None, 'executed': executed,
                    'reason': observation.get('reason', observation.get('explanation', 'No effect observation available.')),
                    'classification_status': 'classified' if observation.get('method_family') else 'pending',
                    'vote_status': 'counted' if effect is not None else 'unknown_no_vote',
                    'quality_disposition_independent': True}
            ledger['cases'][cid] = case
            if cid not in ledger['history']: ledger['history'].append(cid)
            result.append(deepcopy(case))
    return result

def priority(ledger, row):
    gid = canonical(ledger, row)
    g = ledger['goals'][gid]
    t, f, did, related_count = decay_counts(ledger, gid)
    impact = row.get('impact_score', row.get('measurement', {}).get('current_impact_score'))
    if type(impact) not in (int, float) or not math.isfinite(impact):
        impact = {'critical': 100, 'major': 60, 'minor': 25, 'info': 5}.get(row.get('severity'), 25)
    impact = min(100, max(0, float(impact)))
    # Evidence calibration is private harness policy, never an observer instruction.
    rank_impact = row.get('ranking_impact', impact)
    if type(rank_impact) not in (int, float) or not math.isfinite(rank_impact): rank_impact = impact
    raw = max(0., min(125., float(rank_impact))) + 20 - 4*t - 8*f
    # Executed repairs, not repeated observations, trigger this private discount.
    category = row.get('category', row.get('measurement', {}).get('category'))
    repeat_factor = .5 ** t if row.get('kind', '').startswith('visual') and category in (
        'global', 'background_appearance') else 1.
    raw *= repeat_factor
    return {'repair_goal_id': gid, 'repair_budget_id': gid, 'impact_score': impact,
            'decay_group_id': did, 'decay_group_key': g.get('decay_group_key'),
            'decay_group_goal_count': related_count,
            'repair_attempt_count': t, 'qualified_failures': f,
            'global_repeat_factor': repeat_factor,
            'raw_priority_score': raw, 'priority_score': 0 if t >= 3 or row.get('repair_class') == 'cosmetic_detail' else max(0, raw),
            'goal_attempt_exhausted': t >= 3, 'goal_attempt_limit': 3}

def select(ledger, rows):
    grouped = {}
    for raw in rows:
        row = deepcopy(raw)
        row.update(priority(ledger, row))
        if row.get('status', 'open') != 'open' or row.get('actionability', 'repair') != 'repair' or row['priority_score'] <= 0:
            continue
        gid = row['repair_goal_id']
        if gid not in grouped or row['priority_score'] > grouped[gid]['priority_score']:
            grouped[gid] = row
    return sorted(grouped.values(), key=lambda r: (tier(r), -r['priority_score'],
        -float(r.get('measurement', {}).get('bbox_overlap_volume_m3', 0) or 0), r['issue_id']))[:1]

def recent(ledger, row, limit=10):
    gid = canonical(ledger, row)
    fields = ('case_id', 'issue_id', 'goal_id', 'method', 'method_family', 'outcome',
              'observed_outcome', 'validated_outcome', 'effect_value', 'effect_eligible',
              'reason', 'vote_status', 'classification_status', 'check_status', 'check_results')
    return [{k: deepcopy(c[k]) for k in fields if k in c}
            for c in (ledger['cases'][cid] for cid in ledger['history']) if c['goal_id'] == gid][-limit:]

def best_method(ledger, row):
    groups = {}
    for c in recent(ledger, row, len(ledger['history'])):
        if not c['effect_eligible'] or not c.get('method', '').strip():
            continue
        # Unclassified methods still accumulate a score under their actual text.
        name = c.get('method_family') or c['method']
        g = groups.setdefault(name, {'method': c['method'], 'sum': 0., 'count': 0})
        g['sum'] += c['effect_value']; g['count'] += 1
    values = [{**v, 'score': v['sum']/(2+v['count'])} for v in groups.values()]
    values.sort(key=lambda v: (-v['score'], -v['count'], v['method']))
    return values[0] if values and values[0]['score'] > 0 else None


def sample_strategy(ledger, row, interval, temperature=.5):
    """Sample same-goal strategy utilities once per verification; never run inference.

    Keep best_method independent: legacy mode and failure/rollback recovery still
    use its original positive-history policy. Unknown effects are not zero votes.
    """
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('strategy_temperature must be a finite positive number')
    gid = canonical(ledger, row)
    sample_key = key(['sample_strategy_v1', interval, gid, temperature])
    samples = ledger.setdefault('strategy_samples', {})
    if sample_key in samples:
        return deepcopy(samples[sample_key])
    groups = {}
    for c in recent(ledger, row, len(ledger['history'])):
        if not c['effect_eligible'] or not c.get('method', '').strip():
            continue
        name = c.get('method_family') or c['method']
        g = groups.setdefault(name, {'method_family': name, 'method': c['method'], 'sum': 0., 'count': 0})
        g['sum'] += c['effect_value']; g['count'] += 1
    candidates = [{'kind': 'historical', **g, 'utility': g['sum']/g['count']}
                  for _, g in sorted(groups.items())]
    candidates.append({'kind': 'explore', 'utility': 0.})
    # Subtract the maximum before division so even very low temperatures are stable.
    maximum = max(c['utility'] for c in candidates)
    weights = [math.exp((c['utility']-maximum)/temperature) for c in candidates]
    total = sum(weights)
    for c, weight in zip(candidates, weights): c['probability'] = weight/total
    draw = random.Random(sample_key).random()
    cumulative = 0.; selected = candidates[-1]
    for c in candidates:
        cumulative += c['probability']
        if draw < cumulative:
            selected = c; break
    result = {'protocol': 'sample_strategy_v1', 'sample_key': sample_key,
              'temperature': temperature, 'draw': draw, 'selected': deepcopy(selected),
              'candidates': candidates}
    samples[sample_key] = deepcopy(result)
    return result

def disposition(raw, *, stale=False):
    """Only an explicit concrete regression authorizes rollback. No quality hold."""
    if not isinstance(raw, dict) or raw.get('protocol') != PROTOCOL:
        return 'accept', 'Candidate retained provisionally: compact assessment unavailable; not verified.'
    rows = raw.get('regressions', [])
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict): continue
        if r.get('confirmed') is True and all(isinstance(r.get(k), str) and r[k].strip()
                for k in ('subject', 'before', 'candidate', 'reason')):
            if not stale:
                return 'reject', 'Explicit regression: '+r['subject']+'; '+r['reason']
    if stale or raw.get('verification_available') is not True:
        return 'accept', 'Candidate retained provisionally: verification incomplete; not verified.'
    return 'accept', 'No explicit new/worsened regression; retain candidate and disclose unknown evidence.'

def acceptance(focus=None, *, available=True):
    source = focus if isinstance(focus, dict) else {}
    rows = source.get('regressions', [])
    return {'protocol': PROTOCOL, 'verification_available': available,
            'regressions': deepcopy(rows) if isinstance(rows, list) else []}

def schema_findings(ids, goal_ids, repair_ids=()):
    from native3d.verifier.ranking.issue_groups import CATEGORIES, ASPECTS
    text = lambda n: {'type': 'string', 'maxLength': n}
    finding = {'type': 'object', 'properties': {
        'objects': {'type': 'array', 'items': {'type': 'string', **({'enum': ids} if ids else {})}, 'maxItems': 1},
        'category': {'enum': list(CATEGORIES)}, 'aspect': {'enum': list(ASPECTS)},
        'context_objects': {'type': 'array', 'items': {'type': 'string', **({'enum': ids} if ids else {})}, 'maxItems': 3},
        'evidence_refs': {'type': 'array', 'items': text(100), 'maxItems': 2},
        'predicate': {'type': 'string', 'maxLength': 80}, 'finding_key': text(90),
        'severity': {'enum': ['critical', 'major', 'minor']},
        'actionability': {'enum': ['repair', 'review', 'acceptable']},
        'reference_observation': text(220), 'current_observation': text(220),
        'impact_score': {'type': 'number', 'minimum': 0, 'maximum': 100},
        'same_as': {'type': ['string', 'null'], 'enum': [None]+goal_ids}},
        'additionalProperties': False}
    finding['required'] = list(finding['properties'])
    effect = {'type': 'object', 'properties': {'issue_id': {'type': 'string', **({'enum': list(repair_ids)} if repair_ids else {})},
        'outcome': {'enum': list(VALUES)}, 'reason': text(300), 'method_family': text(100)},
        'required': ['issue_id', 'outcome', 'reason'], 'additionalProperties': False}
    return {'type': 'object', 'properties': {'summary': text(400),
        'findings': {'type': 'array', 'maxItems': 6, 'items': finding},
        'repair_effects': {'type': 'array', 'maxItems': len(repair_ids), 'items': effect},
        'limitations': {'type': 'array', 'maxItems': 4, 'items': text(180)}},
        'required': ['summary', 'findings', 'repair_effects', 'limitations'], 'additionalProperties': False}

def schema_focus(selected_id):
    text = lambda n: {'type': 'string', 'maxLength': n}
    regression = {'type': 'object', 'properties': {k: text(260) for k in ('subject', 'before', 'candidate', 'reason')},
                  'required': ['subject', 'before', 'candidate', 'reason', 'confirmed'], 'additionalProperties': False}
    regression['properties']['confirmed'] = {'type': 'boolean'}
    return {'type': 'object', 'properties': {
        'selected_issue_id': {'enum': [selected_id]}, 'method': text(360),
        'reason': text(240), 'diff_from_recent_failures': text(240),
        'regressions': {'type': 'array', 'maxItems': 4, 'items': regression},
        'limitations': {'type': 'array', 'maxItems': 4, 'items': text(180)}},
        'required': ['selected_issue_id', 'method', 'reason', 'diff_from_recent_failures', 'regressions', 'limitations'],
        'additionalProperties': False}
