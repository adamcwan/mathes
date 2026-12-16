"""Opt-in four-candidate adjudication, one actual repair, and lazy advice.

No observation is deleted. Deferred rows remain evidence, never implicit passes.
Taxonomy/votes concern the actually attempted issue, not hypothetical solutions.
"""
from copy import deepcopy
import time

PROTOCOL = 'single_issue_eval_v1'


def enabled(config):
    return config.get('single_issue_eval', {}).get('enabled', False) is True


def active(state):
    return state.get('single_issue_eval', {}).get('enabled', False) is True


REVIEW_PROMPT = '''
Adjudicate the supplied at-most-three visual and one numerical candidates.
For each kept actionable candidate return one current impact score (0..100).
Score current discrepancy, extent and importance, not observation count or repair
history. Global/camera/lighting labels carry no bonus or reserved slots; evaluate
local collisions, facing, shape and layout on exactly the same impact scale. The service applies the attempt penalty and selects ONE repair later.
Assess the one supplied ACTUAL repair interval independently using before/current
evidence. Classify only that attempted issue and actual method: reuse a catalog
type where appropriate, otherwise at most one new problem type and one method
type. Different numeric parameters are not different mechanisms. Missing evidence
means unknown; no attempt means no experience/type update. Do not classify other
new candidates. Do not write method proposals or evaluate historical method
applicability here. The selected problem obtains advice AFTER scores are updated.
Preserve the whole-scene acceptance/rejection judgment and all evidence limits.
'''


def focus_attempt(context, state):
    """Select one interval; preserve excess submissions in the original ledger.

    Multiple raw IDs in a delivered repair group are not automatically identical
    defects. Review the selected representative, never manufacture votes for its
    siblings. Unexpected extra repairs remain explicitly deferred.
    """
    if not context or not active(state):
        return context
    result = deepcopy(context)
    attempts = result.get('attempts', [])
    preferred = state.get('single_issue_selected', {}).get('issue_id')
    chosen = next((a for a in attempts if a['issue_id'] == preferred), None)
    chosen = chosen or next(iter(attempts), None)
    result['attempts'] = [chosen] if chosen else []
    ids = {chosen['issue_id']} if chosen else set()
    result['history'] = [x for x in result.get('history', []) if x['issue_id'] in ids]
    result['cached_frames'] = {k:v for k,v in result.get('cached_frames', {}).items() if k in ids}
    result['deferred_attempts'] = [
        {'attempt_id':a['attempt_id'], 'issue_id':a['issue_id'], 'reason':'outside_single_repair_review'}
        for a in attempts if a is not chosen]
    result['single_issue_eval'] = PROTOCOL
    result['recent_attempts'] = []
    result['method_scores'] = []
    return result


def prepare_review(payload, schema, context):
    """Remove advice/history fan-out from both payload and model contract."""
    payload, schema = deepcopy(payload), deepcopy(schema)
    ids = [a['issue_id'] for a in (context or {}).get('attempts', [])][:1]
    learned = payload.get('experience_context', {})
    learned.pop('recent_attempts', None)
    learned.pop('method_scores', None)
    learned['history'] = [r for r in learned.get('history', []) if r['issue_id'] in ids]
    for key in ('attempts', 'comparisons', 'visual_rechecks'):
        learned[key] = [r for r in learned.get(key, []) if r.get('issue_id') in ids]
    props = schema['properties']
    for key in ('method_proposals', 'method_applicability'):
        props.pop(key, None)
        schema['required'] = [x for x in schema['required'] if x != key]
    props.setdefault('priority_assessments', {'type':'array','items':{'type':'object',
        'properties':{'issue_id':{'type':'string'},'score':{'type':'number','minimum':0,'maximum':100},
                      'reason':{'type':'string','maxLength':240}},
        'required':['issue_id','score','reason'],'additionalProperties':False}})['maxItems'] = 4
    if 'priority_assessments' not in schema['required']:schema['required'].append('priority_assessments')
    exp = props['experience']['properties']
    for key in ('new_problem_types', 'new_method_types'):
        exp[key]['maxItems'] = 1 if ids else 0
    for key in ('problem_assignments', 'repair_assessments'):
        exp[key]['maxItems'] = len(ids)
        if ids:
            exp[key]['items']['properties']['issue_id']['enum'] = ids
    exp['problem_assignment_groups']['maxItems'] = 0
    payload['single_issue_contract'] = {
        'candidate_limits':{'visual':3,'numeric_total':1},
        'actual_repair_issue_ids':ids,'advice_phase':'after_service_selection',
        'deferred_attempts':(context or {}).get('deferred_attempts', [])}
    return payload, schema


def sanitize_review(raw, context):
    """An over-eager reply cannot silently grow taxonomy or create extra votes."""
    raw = deepcopy(raw)
    raw['method_proposals'] = []
    raw['method_applicability'] = []
    ids = {a['issue_id'] for a in (context or {}).get('attempts', [])}
    exp = raw.get('experience')
    if isinstance(exp, dict):
        for k in ('problem_assignments', 'repair_assessments'):
            exp[k] = [r for r in exp.get(k, []) if r.get('issue_id') in ids]
            if len(exp[k]) > 1: exp[k] = []
        exp['problem_assignment_groups'] = []
        for k in ('new_problem_types', 'new_method_types'):
            if not ids or len(exp.get(k, [])) > 1: exp[k] = []
    return raw


def select_one(state, rows):
    """Same priority policy, one actionable target; alerts are separate."""
    if not active(state): return rows
    return [r for r in rows if r.get('status') == 'open'
            and r.get('actionability', 'repair') == 'repair'
            and r.get('priority_score', 0) > 0][:1]


def advice(state, report, rows, config, folder, request=None):
    """Post-commit selection: zero calls for good history, <=1 for a new draft.

    Draft receipts bind to verification + actual scene hash + selected issue.
    Retrying delivery reuses the receipt, including a failed/unknown response.
    """
    from native3d.advisor.recommendation.packets import attach_advice, recent_history
    from native3d.runtime.storage import read, write
    from native3d.runtime.fixed_api import structured_request
    from native3d.advisor.recommendation.revision_gate import disposition
    rows = select_one(state, rows)
    if not rows or report.get('stale'):
        return rows, {'status':'not_needed', 'model_requests':0}
    gate = report.get('candidate_acceptance')
    if gate is not None and disposition(gate, stale=False)[0] != 'accept':
        return rows, {'status':'candidate_not_accepted', 'model_requests':0,
                      'reason':'Retain the accepted scene and its advice.'}
    row = attach_advice(state, rows)[0]
    iid = row['issue_id']
    state['single_issue_selected'] = {'issue_id':iid, 'verification_id':report['verification_id']}
    current = row.get('recommended_method', {})
    if current.get('status') in ('historical_evidence', 'proposed_unverified'):
        return [row], {'status':'history_reused' if current['status']=='historical_evidence' else 'draft_reused', 'model_requests':0}
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder/'receipt.json'
    identity = {'verification_id':report['verification_id'], 'scene_sha256':state.get('scene_sha256'), 'issue_id':iid}
    previous = read(receipt, {})
    if previous.get('identity') == identity:
        if previous.get('proposal'):
            state['repair_experience'].setdefault('proposals', {})[iid] = previous['proposal']
            row = attach_advice(state, [row])[0]
        return [row], {**previous.get('status', {}), 'model_requests':0, 'receipt_reused':True}
    # Keep a crashed/unknown request pending; never resubmit a paid request.
    write(receipt, {'identity':identity, 'status':{'status':'pending_unknown','model_requests':0}})
    hist = recent_history(state, row, 10)
    from native3d.advisor.recommendation.goals import related_attempts,goal_id
    related=related_attempts(state,row)
    payload = {
        'repair_goal_id':goal_id(state,row),'related_scope_attempts':related,
        'history_scope_note':'Exact-goal history and related-scope history are distinct. Related records do not transfer counts or votes, but must not be described as no prior work.',
        'issue':{k:row[k] for k in ('issue_id','kind','objects','description','severity','measurement') if k in row},
        'recent_repairs':[{k:r.get(k) for k in ('method','outcome','observed_outcome','observation_reason','effect_value')}
                          for r in hist['records']],
        'history_count':hist['total_attempts'],
        'limitation':'No verified positive applicable method meets the threshold; proposal is not proven.'}
    fields = {k:{'type':'string','minLength':1,'maxLength':240} for k in ('method','reason','diff_from_recent_failures')}
    schema = {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}
    api = {**config.get('api', {}), 'max_output_tokens':900, 'max_retries':0,
           'timeout_seconds':min(float(config.get('api',{}).get('timeout_seconds',150)),60)}
    deadline = report.get('_advice_deadline_epoch')
    if deadline is not None:
        left = deadline-time.time()
        if left < 5:
            status = {'status':'unavailable_budget','model_requests':0}
            write(receipt, {'identity':identity,'status':status})
            return [row], status
        api['timeout_seconds'] = min(float(api.get('timeout_seconds',150)),left)
    start = time.monotonic()
    try:
        record = (request or structured_request)(
            'Suggest ONE concise unverified repair for the selected problem. Use the supplied actual repair history; '
            'avoid repeating a failed mechanism without a specific change. Explain the difference. '
            'Do not invent hidden geometry, exact successful parameters, new taxonomy, outcomes or votes. '
            'Related-scope operations are not proven failures for this goal, but explain how this proposal differs if they exist.',
            payload, schema, [], folder/'api', api)
        result = record['result']
        if not all(isinstance(result.get(k),str) and 0<len(result[k])<=240 for k in fields):
            raise ValueError('Invalid single-issue suggestion')
        proposal = {**result, 'issue_id':iid,'status':'proposed_unverified',
                    'version':state['version'],'scene_sha256':state.get('scene_sha256'),
                    'verification_id':report['verification_id']}
        state['repair_experience'].setdefault('proposals', {})[iid] = proposal
        row = attach_advice(state, [row])[0]
        status = {'status':'new_draft','model_requests':record.get('model_requests',1),
                  'usage':record.get('usage'), 'elapsed_seconds':time.monotonic()-start}
        write(receipt, {'identity':identity,'proposal':proposal,'status':status})
    except Exception as exc:
        status = {'status':'unavailable','reason':str(exc)[:240],'model_requests':1,'elapsed_seconds':time.monotonic()-start}
        write(receipt, {'identity':identity,'status':status})
    return [row], status
