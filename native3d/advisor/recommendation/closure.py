"""Optional run-local continuity and recommendation handoff; never a scene writer.

Candidate retrieval is deterministic. Identity, intervention groups and meaning
are explicitly adjudicated in the existing unified model call, never keywords.
"""
from copy import deepcopy
from pathlib import Path
from native3d.verifier.reporting.issue_protocol import fingerprint

PROTOCOL = 'recommendation_closure_v1'


def records(value):
    return [x for x in value if isinstance(x,dict)] if isinstance(value,list) else []


def failure_key(state, case):
    interval=case.get('interval') or {}
    if enabled(state) and interval.get('before_sha256') and interval.get('after_sha256') and interval.get('event_ids'):
        return fingerprint([interval['before_sha256'],interval['after_sha256'],interval['event_ids']])
    return case.get('attempt_id',case['case_id'])


def enabled(state):
    return bool(state.get('recommendation_closure', {}).get('enabled'))


def related_ids(state, row):
    seeds = {row['issue_id'], *row.get('aliases', []), *row.get('member_issue_ids', [])}
    from native3d.advisor.recommendation.goals import members as goal_members
    seeds.update(goal_members(state,row))
    if not enabled(state): return seeds
    links = state.get('issue_continuity_links', {})
    out = set(seeds)
    # Links are bounded to this run and its reference, not a type-wide union.
    ref = state.get('recommendation_closure', {}).get('reference_sha256')
    for _ in range(len(links) + 1):
        before = len(out)
        for link in links.values():
            if link.get('reference_sha256') != ref: continue
            if link.get('graph_version') is not None and state.get('graph_version') is not None and link['graph_version']!=state['graph_version']:continue
            pair = {link['issue_id'], link['prior_issue_id']}
            from native3d.advisor.recommendation.goals import goal_id,budget_root
            goals={budget_root(state,goal_id(state,{'issue_id':iid})) for iid in pair}-{None}
            if len(goals)>1:continue  # Explicit distinct target definitions override a legacy ambiguous link.
            if pair & out: out.update(pair)
        for iid, issue in state.get('issues', {}).items():
            group = {iid, *issue.get('aliases', [])}
            if group & out: out.update(group)
        for iid in list(out):out.update(goal_members(state,{'issue_id':iid}))
        if len(out) == before: break
    return out


def candidate_pair(a, b, allow_cross_predicate=False):
    """Retrieve plausible links, not a semantic same-problem judgment."""
    ma, mb = a.get('measurement') or {}, b.get('measurement') or {}
    pa, pb = ma.get('predicate', a.get('kind')), mb.get('predicate', b.get('kind'))
    if not pa:return False
    if pa!=pb and not (allow_cross_predicate and a.get('kind','').startswith('visual') and b.get('kind','').startswith('visual')):return False
    aa, bb = set(a.get('objects', [])), set(b.get('objects', []))
    if aa and bb: return len(aa & bb) >= min(2, len(aa), len(bb))
    if not aa and not bb:
        # Global camera/light descriptions frequently receive a new free-text
        # component key. Retrieve possible history by their scoped predicate;
        # the VLM must still explicitly establish identity of the target.
        if pa in ('camera_projection','lighting'): return True
        return bool(ma.get('finding_key')) and ma.get('finding_key') == mb.get('finding_key')
    return False


def review_context(history, current, context, reference_sha256):
    old = {i['issue_id']:i for i in history}
    links = []; previous = {}
    attempted={h['issue_id'] for h in context.get('recent_attempts',[]) if h.get('recent_repairs',{}).get('returned_count')}
    for row in current:
        candidates = [i for i in old.values() if i['issue_id'] != row['issue_id'] and candidate_pair(row,i,context.get('goal_identity_enabled',False))]
        candidates.sort(key=lambda i:(i['issue_id'] not in attempted,-len(set(i.get('objects', [])) & set(row.get('objects', []))), i['issue_id']))
        for prior in candidates[:2]:
            if len(links)>=20:break
            links.append({'issue_id':row['issue_id'], 'prior_issue_id':prior['issue_id']})
            previous[prior['issue_id']]={'objects':prior.get('objects', []),'predicate':prior.get('measurement',{}).get('predicate'),
                'description':prior.get('description','')[:240]}
    return {'protocol':PROTOCOL, 'reference_sha256':reference_sha256, 'identity_candidates':links,'prior_issues':previous,
            'contract':'Candidates are NOT identity facts. Explicitly approve only the same defect/predicate; shared objects or type alone are insufficient.'}


def add_schema(schema, issue_ids, prior_ids):
    text = {'type':'string','minLength':1,'maxLength':240}
    ident = {'type':'string', **({'enum':sorted(set(issue_ids))} if issue_ids else {})}
    schema['properties']['issue_continuity'] = {'type':'array','maxItems':20,'items':{'type':'object','properties':{
        'issue_id':ident, 'prior_issue_id':{'type':'string', **({'enum':sorted(set(prior_ids))} if prior_ids else {})},
        'same_problem':{'type':'boolean'}, 'reason':text},'required':['issue_id','prior_issue_id','same_problem','reason'],'additionalProperties':False}}
    schema['properties']['repair_action_groups'] = {'type':'array','maxItems':10,'items':{'type':'object','properties':{
        'issue_ids':{'type':'array','minItems':2,'maxItems':10,'uniqueItems':True,'items':ident},
        'shared_action':text,'reason':text},'required':['issue_ids','shared_action','reason'],'additionalProperties':False}}
    props = schema['properties']['method_proposals']['items']['properties']
    props.update(desired_condition=text, dependency={'enum':['required','local_test_possible','uncertain']})
    return schema


REVIEW_PROMPT = '''
Recommendation closure: distinguish observed discrepancy, uncertain cause, and
proposed intervention. Desired_condition states a visible/measurable predicate,
not an assumed repair actor. Do not universally block local placement behind a
perfect camera. dependency=required needs concrete confounding evidence;
local_test_possible permits fixed-camera candidates; uncertain preserves review.
Use issue_continuity only for supplied identity_candidates: same defect across
versions, NOT merely the same problem type, nearby objects or a presumed cause.
Compare the underlying reference-relative target, not the wording of symptoms.
Overshooting from too far left to too far right can remain the same alignment
problem when the subject, target and measured condition are unchanged. A changed
direction alone does not reset its history. Distinct target conditions remain
distinct; do not equate all camera or lighting defects merely by category.
Never change old issue lifecycle or claim omitted defects resolved. Group current
issues only if one practical intervention jointly addresses them; include a reason.
Do not collapse different facing, placement or contact defects just because their
objects overlap. Method types describe intervention mechanism and applicability;
offset/power values are parameters, not automatically new types.
Every actual repair needs an independent outcome. Use required_visual_evidence
or required_measurement_evidence in its comparison, citing provided evidence only.
Negative/unknown history remains informative even without votes. Every retry must
state what differs from the recent unsuccessful attempt; if nothing differs,
propose a small diagnostic instead of an unexplained repeated operation.
For an explicitly confirmed same problem, reuse its existing problem type when
the boundary still applies; do not open a new type just because wording changed.
registered_composite_evidence is an explicit alias for that comparison's listed
required_visual_evidence, not permission to cite an unavailable image.
'''


def apply(state, report, context):
    if not enabled(state) or report.get('stale') or report.get('verified_version') != state.get('version'): return
    current = {i['issue_id']:i for i in report.get('issues', [])}
    prior = {i['issue_id']:i for i in context.get('continuity_history', [])}
    ref = report.get('snapshot', {}).get('reference_sha256')
    if not ref: return
    state['recommendation_closure']['reference_sha256'] = ref
    data = report.get('repair_experience', {})
    offered = {(i.get('issue_id'), i.get('prior_issue_id')) for i in records(data.get('continuity_candidates'))}
    links = state.setdefault('issue_continuity_links', {})
    warnings = []
    for row in records(data.get('issue_continuity')):
        if not isinstance(row, dict) or row.get('same_problem') is not True: continue
        a,b = row.get('issue_id'), row.get('prior_issue_id')
        reason = row.get('reason')
        if ((a,b) not in offered or a not in current or b not in prior or a == b
            or not candidate_pair(current[a],prior[b],state.get('repair_goal_index',{}).get('enabled',False)) or not isinstance(reason, str) or not reason.strip()
            or (prior[b].get('graph_version') is not None and report.get('snapshot',{}).get('graph_version') is not None
                and prior[b]['graph_version']!=report['snapshot']['graph_version'])):
            warnings.append('invalid_continuity'); continue
        key = fingerprint(sorted([a,b]))[:24]
        links[key] = {'issue_id':a,'prior_issue_id':b,'reason':reason[:240],
                      'reference_sha256':ref,'graph_version':report.get('snapshot',{}).get('graph_version'),
                      'verification_id':report['verification_id'],'version':state['version']}
    used=set()
    for row in records(data.get('repair_action_groups')):
        if not isinstance(row,dict): continue
        ids=row.get('issue_ids',[])
        if (not isinstance(ids,list) or len(ids)<2 or len(set(ids))!=len(ids) or used.intersection(ids)
            or any(i not in current or current[i].get('status')!='open' or current[i].get('actionability','repair')!='repair' for i in ids)
            or not all(isinstance(row.get(k),str) and row[k].strip() for k in ('shared_action','reason'))):
            warnings.append('invalid_action_group'); continue
        # Preserve compatible members of an explicit VLM grouping proposal.
        # A different predicate is not evidence for merging identities, but it
        # must not discard a valid same-predicate subset in the same proposal.
        buckets={}
        for iid in ids:
            key=(current[iid].get('kind'),current[iid].get('measurement',{}).get('predicate'))
            buckets.setdefault(key,[]).append(iid)
        if len(buckets)!=1: warnings.append('incompatible_action_group')
        subsets=[members for members in buckets.values() if len(members)>=2]
        if len(buckets)!=1 and subsets: warnings.append('action_group_partially_applied')
        for members in subsets:
            gid='closure_action_'+fingerprint(sorted(members))[:20]
            for iid in members:
                current[iid]['repair_group_id']=gid
                if iid in state.get('issues',{}):
                    state['issues'][iid].setdefault('closure_original_repair_group_id',state['issues'][iid].get('repair_group_id'))
                    state['issues'][iid]['repair_group_id']=gid
            used.update(members)
    report['recommendation_closure_status']={'protocol':PROTOCOL,'status':'recorded','link_count':len(links),
        'grouped_issue_count':len(used),'warnings':warnings}


def normalize_evidence(report):
    """Only canonicalize identifiers that the receipt actually registers.

    Never silently supply missing reference/current citations. Explicit composite
    repair evidence can expand only to the exact registered evidence IDs.
    """
    exp=report.get('repair_experience',{})
    allowed={e['evidence_id'] for e in report.get('evidence',[]) if e.get('evidence_id')}
    comparisons={c['issue_id']:c for c in records(exp.get('comparisons')) if c.get('issue_id')}
    assessment=exp.get('assessment')
    if not isinstance(assessment,dict):return
    for row in records(assessment.get('repair_assessments')):
        if (not isinstance(row.get('evidence_ids'),list) or not isinstance(row.get('issue_id'),str)
            or any(not isinstance(e,str) for e in row['evidence_ids'])):continue
        before=list(row['evidence_ids']); after=[]
        for eid in before:
            if eid in allowed: after.append(eid)
            elif eid=='repair_pair:'+row['issue_id']:
                ids=comparisons.get(row['issue_id'],{}).get('required_visual_evidence',[])
                if ids and set(ids)<=allowed: after.extend(ids)
                else: after.append(eid)
            else: after.append(eid)
        row['evidence_ids']=sorted(set(after))
        if set(after)!={e for e in before if isinstance(e,str)}:
            row['reason']=(str(row.get('reason',''))+' [Registered composite evidence expanded.]')[:240]


def register_dispositions(state, rows):
    if not enabled(state): return {'status':'off'}
    errors=[]; accepted=[]
    relaxed=bool(state.get('validation_plumbing',{}).get('enabled'))
    latest=next((h for h in reversed(state.get('recommendation_history',[])) if not h.get('stale') and (h.get('recommendations') or not relaxed)),{})
    expected={i['issue_id'] for i in latest.get('recommendations',[])}
    if rows is None: rows=[]
    if not isinstance(rows,list): errors.append('dispositions must be a list'); rows=[]
    if relaxed:
        from native3d.runtime.storage import read
        submitted={iid
            for sub in state.get('repair_submissions',{}).values() if sub.get('after_sha256')==state.get('scene_sha256')
            for record in read(Path(sub['native_save_record_path']),{}).get('records',[])
            for attempt in record.get('repair_attempts',[]) for iid in attempt.get('issue_ids',[])
            if iid in expected}
        rows=list(rows)+[{'issue_id':iid,'disposition':'attempted','reason':'Actual method submitted; effect independently assessed.'}
            for iid in sorted(submitted) if not any(isinstance(x,dict) and x.get('issue_id')==iid for x in rows)]
    seen=set()
    for row in rows:
        if (not isinstance(row,dict) or row.get('issue_id') not in expected or row.get('issue_id') in seen
            or row.get('disposition') not in ('attempted','deferred','not_adopted')
            or not isinstance(row.get('reason'),str) or not 0<len(row['reason'])<=300):
            errors.append('invalid disposition row'); continue
        iid=row['issue_id'];seen.add(iid)
        entry={'issue_id':iid,'disposition':row['disposition'],'reason':row['reason'],
               'version':state['version'],'baseline_verification_id':latest.get('verification_id')}
        key=fingerprint([entry,state.get('scene_sha256')])[:24]
        state.setdefault('recommendation_dispositions',{})[key]=entry;accepted.append(iid)
    result={'status':'recorded' if not errors and (relaxed or expected<=seen) else 'incomplete',
            'accepted_count':len(accepted),'unaccounted_issue_ids':sorted(expected-seen),'warnings':errors}
    state['recommendation_handoff']=result
    return result


def attach(state, row):
    if not enabled(state): return row
    method=row.get('recommended_method') or {}
    m=row.get('measurement',{})
    row['repair_goal']={'desired_condition':method.get('desired_condition') or row.get('description','')[:300],
        'reference_observation':m.get('reference_observation','')[:240],
        'current_observation':m.get('current_observation','')[:240],
        'dependency':method.get('dependency','uncertain'), 'evidence_ids':row.get('evidence_ids',[])}
    return row
