"""Run-local attempt decay and independent repair-result delivery. No inference."""
import json
from native3d.advisor.recommendation.closure import related_ids

VERSION = 'attempt_decay_v1'


def enabled(state):
    return state.get('repair_recommendation_config', {}).get('attempt_decay', {}).get('enabled') is True


def counts(state, issue):
    ids = related_ids(state, issue)
    ledger = state.get('repair_attempt_ledger', {})
    attempts, failed = set(), set()

    def key(row, fallback):
        iv = row.get('interval') or row
        if iv.get('before_sha256') and iv.get('after_sha256') and iv.get('event_ids'):
            return json.dumps([iv['before_sha256'], iv['after_sha256'], sorted(set(iv['event_ids']))])
        return str(row.get('attempt_id') or fallback)

    for aid, a in ledger.items():
        if a.get('issue_id') not in ids or a.get('duplicate_of'):
            continue
        # Count executed/submitted repair intervals, never proposed methods,
        # passive observations, API polls, or one count per component edit.
        if a.get('record_status') == 'recorded' and a.get('methods'):
            attempts.add(key(a, aid))
    for cid, c in state.get('repair_experience', {}).get('cases', {}).items():
        a = ledger.get(c.get('attempt_id'), {})
        if c.get('issue_id') not in ids or a.get('duplicate_of'):
            continue
        k = key(a or c, cid)
        if a.get('methods') or c.get('actual_methods') or c.get('weight', 0) > 0:
            attempts.add(k)
            if c.get('weight', 0) > 0 and c.get('outcome') in ('unchanged', 'regressed'):
                failed.add(k)
    return len(attempts), len(failed)


def score(state, issue, importance):
    t, f = counts(state, issue)
    cfg = state.get('repair_recommendation_config', {}).get('attempt_decay', {})
    # Read the weighting coefficients from the configuration.
    costs = [cfg.get('attempt_cost', 4), cfg.get('failure_extra_cost', 8)]
    if any(isinstance(v, bool) or not isinstance(v, (int,float)) or not 0 < v <= 100 for v in costs):
        raise ValueError('E_ATTEMPT_DECAY_COST: finite positive coefficients <=100 required')
    penalty = costs[0] * t + costs[1] * f
    raw = importance + 20 - penalty
    suspended = any(i in state.get('repair_suspensions', {}) for i in related_ids(state, issue))
    from native3d.advisor.recommendation.goals import goal_id,budget_root
    gid=goal_id(state,issue)
    identity_pending=bool(gid and not budget_root(state,gid))
    capped=bool(gid and t>=state.get('repair_goal_index',{}).get('max_attempts',3))
    return {'repair_goal_id':gid,'repair_budget_id':budget_root(state,gid),'goal_attempt_limit':3 if gid else None,'goal_attempt_exhausted':capped,
        'impact_score':importance, 'repairability_bonus':20-penalty,
        'priority_score':0. if suspended or capped or identity_pending else max(0., raw), 'raw_priority_score':raw,
        'repair_attempt_count':t, 'qualified_failures':f, 'attempt_penalty':costs[0]*t,
        'failure_extra_penalty':costs[1]*f, 'ranking_version':VERSION,
        'repair_selection_status':'needs_goal_identity_review' if identity_pending else 'suspended_goal_attempt_limit' if capped else 'suspended_attempt_budget' if suspended or raw <= 0 else 'eligible',
        'formula':f'max(0,I+20-{costs[0]}*t-{costs[1]}*f); exhausted issues remain suspended'}


def persist_suspensions(state):
    if not enabled(state):
        return
    from native3d.advisor.recommendation.packets import priority
    for iid, issue in state.get('issues', {}).items():
        if issue.get('status') in ('resolved','dismissed'):
            continue
        p = priority(state, issue)
        if p['raw_priority_score'] <= 0 or p.get('goal_attempt_exhausted'):
            state.setdefault('repair_suspensions', {}).setdefault(iid, {
                'issue_id':iid, 'version':state['version'], 'reason':'attempt_budget_exhausted',
                'repair_goal_id':p.get('repair_goal_id'),'goal_attempt_limit':p.get('goal_attempt_limit'),
                'raw_priority_score':p['raw_priority_score'], 'attempts':p['repair_attempt_count'],
                'qualified_failures':p['qualified_failures'], 'ranking_version':VERSION})


def suspended_alerts(state):
    if not enabled(state):
        return []
    from native3d.advisor.recommendation.packets import priority
    rows = []
    for iid, i in state.get('issues', {}).items():
        if i.get('status') in ('resolved','dismissed'):
            continue
        p = priority(state, i)
        if p['priority_score'] <= 0:
            rows.append({'issue_id':iid, 'severity':i.get('severity'), 'status':i.get('status','open'),
                'priority_score':0, 'actionability':'disclose_only',
                'repair_selection_status':p['repair_selection_status'],
                'repair_goal_id':p.get('repair_goal_id'),'repair_budget_id':p.get('repair_budget_id'),'goal_attempt_limit':p.get('goal_attempt_limit'),
                'repair_attempt_count':p['repair_attempt_count'], 'qualified_failures':p['qualified_failures'],
                'instruction':'Unresolved, not repaired. Stop autonomous retries for this issue; disclose it. Do not reset history by renaming the issue.'})
    return rows


def repair_outcomes(state, verification_id):
    """Every reviewed attempt is returned, even if not a current recommendation."""
    cases = state.get('repair_experience', {}).get('cases', {})
    out = []
    for aid, a in state.get('repair_attempt_ledger', {}).items():
        if a.get('duplicate_of') or a.get('last_review_verification_id') != verification_id:
            continue
        c = cases.get(a.get('case_id'), {})
        outcome = c.get('outcome', a.get('effect_status','unknown'))
        valid = c.get('weight',0)>0 and outcome in ('solved','resolved','improved','unchanged','regressed')
        if valid and outcome == 'regressed': instruction='This repair worsened the issue. Do not repeat the same operation unchanged. Follow revision_handoff for the accepted scene; this local judgment alone does not roll back the whole scene.'
        elif valid and outcome == 'unchanged': instruction='This repair produced no confirmed improvement. Do not repeat the same operation unchanged; use a materially different justified approach if this issue is selected again.'
        elif valid: instruction='Use the measured effect and current recommendation; an improvement is not proof the issue is fully resolved.'
        else: instruction='Effect not established. Do not interpret missing or excluded evidence as success or as a confirmed failure.'
        out.append({'attempt_id':aid,'issue_id':a['issue_id'],
            'method':'; '.join(m.get('method','') for m in a.get('methods',[])),
            'observed_outcome':c.get('reported_outcome',a.get('observed_effect','unknown')),
            'validated_outcome':outcome if valid else 'unknown','effect_eligible':valid,
            'reason':c.get('reason', a.get('reason','')),'limitations':c.get('excluded_reasons',[]),
            'evidence_ids':c.get('evidence_ids',[]),'instruction':instruction})
    return {'verification_id':verification_id,'count':len(out),'items':out,
        'scope':'all explicitly reviewed repair attempts, independent of next-round selection'}
