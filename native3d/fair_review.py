"""Source-neutral bounded review. Scores concern defects, never observer labels.

Preliminary observer scores order evidence; only independent adjudication can
make a finding actionable. No observation, queue wait or rotation earns a vote.
"""
from collections import Counter
import math

VERSION = 'fair_review_v1'
RUBRIC = ''' Score every visible discrepancy on the SAME current_impact_score
scale (0..100): 0=no established mismatch, 1..29=small localized deviation,
30..59=clear limited mismatch, 60..84=substantial reconstruction mismatch,
85..100=severe loss of structure, function or reference fidelity. Judge actual
extent, magnitude, recognizable identity/function and evidence; confidence is
separate from impact. Global/camera/lighting findings have NO reserved places or
type bonus. A local penetration, wrong functional face or displaced major object
can outrank a mild whole-image difference. Do not inflate scores to enter a
quota. Identical evidence has identical severity/impact regardless of region,
observer, object category or finding_key. Zero for consistent audit rows; retain
uncertainty instead of inventing severity. Scores are preliminary, not verdicts.
'''


def enabled(config):
    return config.get('fair_review', {}).get('enabled') is True


def context(state):
    """Internal queue facts; do not send the whole state/history to a VLM."""
    from .attempt_budget import counts
    reviewed = Counter(); seen=set()
    for report in state.get('reports', []):
        vid=report.get('verification_id')
        if vid and vid in seen:continue
        if vid:seen.add(vid)
        # One review per issue per check, even when a branch repeats an ID.
        reviewed.update({r['issue_id'] for r in report.get('candidate_decisions', [])
                         if r.get('issue_id')})
    from .measurement_priority_cache import current_impacts
    from .repair_goals import task_context,active as goals_active
    return {'measurement_impacts':current_impacts(state),'goal_context':task_context(state) if goals_active(state) else {},'review_counts':dict(reviewed),
            'attempts':{iid:dict(zip(('t','f'), counts(state, row)))
                        for iid,row in state.get('issues', {}).items()},
            'attempt_cost':state.get('repair_recommendation_config', {}).get('attempt_decay', {}).get('attempt_cost',4),
            'failure_cost':state.get('repair_recommendation_config', {}).get('attempt_decay', {}).get('failure_extra_cost',8)}


def preliminary(row, history=None):
    history = history or {}
    m = row.get('measurement') or {}
    value = row.get('current_impact_score', m.get('current_impact_score'))
    cached=history.get('measurement_impacts',{}).get(row['issue_id'])
    if value is None and cached:value=cached['score']
    valid = (type(value) in (int,float) and math.isfinite(value) and 0 <= value <= 100)
    impact = float(value) if valid else {'critical':100,'major':60,'minor':25,'info':5}.get(row.get('severity'),25)
    from .repair_goals import goal_id,budget_root
    gc=history.get('goal_context',{});gid=goal_id(gc.get('index',{}),row)
    a = gc.get('goal_counts',{}).get(gid,{}) if gid else history.get('attempts', {}).get(row['issue_id'], {})
    score = impact + 20 - history.get('attempt_cost',4)*a.get('t',0) - history.get('failure_cost',8)*a.get('f',0)
    capped=bool(gid and a.get('t',0)>=gc.get('index',{}).get('max_attempts',3))
    return {'score':0 if capped or (gid and not budget_root(gc.get('index',{}),gid)) else score,'goal_attempt_exhausted':capped,'repair_goal_id':gid, 'impact':impact, 'impact_source':'dependency_matched_adjudication' if cached and valid else 'observer_preliminary' if valid else 'severity_fallback_unrated',
            'review_count':history.get('review_counts', {}).get(row['issue_id'],0)}


def rank(row, history=None):
    p = preliminary(row, history)
    m = row.get('measurement') or {}
    # Direct physical evidence is separated from an uncertain contact. No
    # ratio-only bonus: a tiny pen cannot dominate by a huge normalized depth.
    extent = max((float(m.get(k) or 0) for k in
                  ('penetration_lower_bound_m','gap_lower_bound_m','component_gap_lower_bound_m')), default=0)
    confirmed = bool(m.get('witnesses') and m.get('penetration_lower_bound_m',0) > .005) or m.get('support_absence_confirmed') is True
    conditional = row.get('evidence_class','').startswith('conditional') or row.get('actionability')=='diagnostic'
    # Review coverage is only a tie-break, never an impact/recommendation bonus.
    return ({'critical':0,'major':1,'minor':2,'info':3}.get(row.get('severity'),3),
            -p['score'], conditional, 0 if confirmed else 1,
            p['review_count'], -extent, -float(row.get('confidence',0)), row['issue_id'])


def select(rows, cap, history=None):
    if type(cap) is not int or cap < 0:
        raise ValueError('E_REVIEW_CAP')
    from .repair_goals import coalesce
    rows=coalesce(rows,(history or {}).get('goal_context',{}),lambda r:rank(r,history))
    return sorted((r for r in rows if preliminary(r,history)['score']>0),key=lambda r:rank(r,history))[:cap]
