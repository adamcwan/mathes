"""Explicit, run-local repair intervals and additive priorities. No model/network calls.

Raw attempts survive incomplete reviews. Classification, effect votes and issue
closure are deliberately separate transactions. Legacy evidence gates remain in
repair_experience; this module never treats a declared repair as a success.
"""
from copy import deepcopy
from pathlib import Path
import math
from native3d.runtime.storage import read, write, digest

POLICY = 'additive_v1'
PROTOCOL = 'explicit_repair_v2'
DEFAULT_LIMIT = 6


def activate(state, config):
    if config.get("verification", {}).get("compact", {}).get("enabled"):
        return
    if config.get('recommendation_policy') != POLICY:
        if enabled(state):
            state['recommendation_policy']=config.get('recommendation_policy','native_v2')
            state.pop('repair_packet_protocol',None)
            state.get('repair_experience',{})['mode']=config.get('verification',{}).get('repair_experience',{}).get('mode','off')
        return
    from native3d.advisor.experience.history import initial
    state['recommendation_policy'] = POLICY
    state['repair_packet_protocol'] = PROTOCOL
    state.setdefault('repair_experience', initial('suggest'))['mode'] = config.get('verification', {}).get('repair_experience', {}).get('mode', 'suggest')
    state['single_issue_eval'] = dict(config.get('verification', {}).get('single_issue_eval', {}))
    state['repair_recommendation_config'] = {'minimum_score': .10, 'history_limit': 10,
        **config.get('verification', {}).get('repair_recommendations', {})}
    state['recommendation_closure'] = {**state.get('recommendation_closure',{}),
        'enabled':config.get('verification',{}).get('recommendation_closure',{}).get('enabled',False)}


def enabled(state):
    return state.get('repair_packet_protocol') == PROTOCOL


def finite(value, lo, hi):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and lo <= value <= hi


def priority(state, issue):
    ids = {issue['issue_id'], *issue.get('aliases', [])}
    from native3d.advisor.recommendation.closure import related_ids
    ids = related_ids(state, issue)
    rating = state.get('priority_impacts', {}).get(issue['issue_id'], {})
    # An old impact judgment cannot silently become a current measurement.
    rated = rating.get('version') == state.get('version') and finite(rating.get('score'), 0, 100)
    importance = float(rating['score']) if rated else {'critical':100, 'major':60, 'minor':25, 'info':5}.get(issue.get('severity'), 60)
    from native3d.advisor.recommendation.budget import enabled as decay_enabled, score as decay_score
    if decay_enabled(state):
        return {**decay_score(state,issue,importance),
            'impact_source':'current_vlm_assessment' if rated else 'severity_fallback_unrated',
            'impact_reason':rating.get('reason','') if rated else 'Current impact unavailable; severity fallback.'}
    cases = state.get('repair_experience', {}).get('cases', {}).values()
    from native3d.advisor.recommendation.closure import failure_key
    failures = {failure_key(state,c) for c in cases
        if c.get('issue_id') in ids and c.get('weight', 0) > 0
        and c.get('outcome') in ('unchanged', 'regressed')}
    bonus = max(0., 20. - 4.*len(failures))
    return {'impact_score': importance, 'repairability_bonus': bonus,
        'priority_score': importance + bonus, 'qualified_failures': len(failures),
        'impact_source': 'current_vlm_assessment' if rated else 'severity_fallback_unrated',
        'impact_reason': rating.get('reason', '') if rated else 'Current impact was not scored; conservative severity baseline, not a measured quality gain.',
        'formula': 'I + max(0,20-4*qualified_no_improvement_cases)'}


def _report(state, ref):
    if isinstance(ref, dict):
        ref = ref.get('verification_id') or ref.get('baseline_ref')
    return next((r for r in reversed(state.get('reports', [])) if r.get('verification_id') == ref), None)


def _frame(root, report, state=None):
    if not report:
        return None
    for row in report.get('evidence', []):
        if row.get('evidence_id') != 'visual_current' or not row.get('path'):
            continue
        path = Path(row['path']).resolve()
        try:
            path.relative_to(root)
            if path.is_file():
                actual=digest(path)
                known=next((a.get('sha256') for a in (state or {}).get('artifacts',{}).values() if a.get('path') and Path(a['path']).resolve()==path),None)
                if known is not None and actual!=known:return None
                return {'path':str(path), 'sha256':actual, 'before_version':report['verified_version']}
        except (ValueError, OSError):
            pass
    return None


def submit_methods(root, state, rows):
    """Direct verify input for hosts using ordinary bpy saves, without an extra call."""
    from native3d.advisor.experience.history import clean_attempts, fingerprint
    relaxed=bool(state.get('validation_plumbing',{}).get('enabled'))
    clean, errors=clean_attempts(rows,max_chars=16000 if relaxed else 500)
    if relaxed:state['repair_submission_warnings']=errors
    if errors and not relaxed: raise ValueError('E_REPAIR_METHODS: '+'; '.join(errors))
    if not clean:return
    latest=next((r for r in reversed(state.get('reports',[])) if not r.get('stale') and r.get('status') in ('completed','partial')), {})
    for row in clean:
        if 'baseline_ref' not in row and latest.get('verification_id'):
            # Preserve an explicit source; default only to an existing report.
            row['baseline_ref']=latest['verification_id']
    sid='S'+fingerprint([clean,state.get('scene_sha256')])[:20]
    path=Path(root)/'state/native_saves'/(sid+'.json')
    write(path,{'records':[{'repair_attempts':clean}],'source':'verify_scene_explicit_methods'})
    state.setdefault('repair_submissions',{})[sid]={'action_id':sid,'after_version':state['version'],
        'after_sha256':state.get('scene_sha256'),'ok':True,'kind':'repair_submission','native_save_record_path':str(path)}


def seed_history(root, state):
    """Index existing run-local method journals without retroactive votes/rechecks."""
    from native3d.advisor.experience.history import clean_attempts, fingerprint
    root=Path(root).resolve();ledger=state.setdefault('repair_attempt_ledger',{})
    latest=max((r.get('verified_version',-1) for r in state.get('reports',[]) if not r.get('stale')),default=-1)
    marker=[len(state.get('events',[])),latest]
    if state.get('repair_history_seed')==marker:return
    for event in state.get('events',[]):
        av=event.get('after_version',-1)
        if not event.get('ok') or av>latest or not event.get('native_save_record_path'):continue
        try:
            path=Path(event['native_save_record_path']).resolve();path.relative_to(root/'state/native_saves')
            records=read(path,{}).get('records',[])
        except (OSError,ValueError):continue
        byissue={}
        for record in records:
            rows,_=clean_attempts(record.get('repair_attempts'))
            for row in rows:
                for raw in row['issue_ids']:
                    iid=next((k for k,v in state.get('issues',{}).items() if raw in [k,*v.get('aliases',[])]),raw)
                    if row not in byissue.setdefault(iid,[]):byissue[iid].append(row)
        for iid,methods in byissue.items():
            if any(a.get('issue_id')==iid and a.get('after_version')==av for a in ledger.values()):continue
            prior=next((r for r in reversed(state.get('reports',[])) if r.get('verified_version',av)>=0 and r.get('verified_version',av)<av and not r.get('stale')), {})
            bv=prior.get('verified_version',event.get('before_version',av-1))
            before=state.get('versions',{}).get(str(bv),{});after=state.get('versions',{}).get(str(av),{})
            aid='H'+fingerprint([iid,before.get('sha256'),after.get('sha256'),event['action_id']])[:20]
            ledger[aid]={'attempt_id':aid,'issue_id':iid,'before_version':bv,'after_version':av,
                'before_sha256':before.get('sha256'),'after_sha256':after.get('sha256'),'event_ids':[event['action_id']],
                'methods':methods,'record_status':'recorded','effect_status':'unknown','vote_status':'not_voted',
                'classification_status':'pending','historical_only':True,
                'reason':'Existing method journal; no retrospective per-issue effect assessment. No vote inferred.'}
    state['repair_history_seed']=marker


def prepare(root, state, targets=None):
    """The explicit method records, never the old issue ranking, define R.

    Already registered pending intervals are retried without losing their old
    baseline when last_observed_version advances. No [:10] or image-count gate.
    """
    from native3d.advisor.experience.history import clean_attempts, fingerprint, _facts
    root = Path(root).resolve()
    seed_history(root,state)
    index = state['repair_experience']
    ledger = state.setdefault('repair_attempt_ledger', {})
    latest = next((r for r in reversed(state.get('reports', [])) if not r.get('stale') and r.get('status') in ('completed','partial')), None)
    latest_version = latest.get('verified_version', -1) if latest else -1
    packets = {}
    warnings = []
    for event in list(state.get('events', []))+list(state.get('repair_submissions',{}).values()):
        if event.get('kind')=='repair_submission' and event.get('after_sha256')!=state.get('scene_sha256'):continue
        if not event.get('ok') or (event.get('after_version', -1) <= latest_version and event.get('kind')!='repair_submission'):
            continue
        path = event.get('native_save_record_path')
        records = []
        if path:
            try:
                p = Path(path).resolve(); p.relative_to(root/'state/native_saves')
                records = read(p, {}).get('records', [])
            except (ValueError, OSError):
                warnings.append('Invalid native save journal: '+str(event.get('action_id')))
        if not records and event.get('kind') != 'external_snapshot' and event.get('intent'):
            records = [{'repair_attempts':[{'issue_ids':event.get('addresses_issue_ids', []), 'method':event['intent']}]}]
        for record in records:
            rows, errors = clean_attempts(record.get('repair_attempts'),max_chars=16000 if state.get('validation_plumbing',{}).get('enabled') else 500)
            warnings.extend(errors)
            for row in rows:
                # One issue/interval is one evaluation; multiple inseparable
                # methods remain a combined method instead of multiple votes.
                explicit = row.get('baseline_ref')
                before_report = _report(state, explicit) if explicit else latest
                for raw_id in row['issue_ids']:
                    iid = next((k for k,v in state.get('issues', {}).items() if raw_id in [k,*v.get('aliases',[])]), raw_id)
                    key = (iid, before_report.get('verification_id') if before_report else str(explicit))
                    packet = packets.setdefault(key, {'rows':[], 'events':[], 'before_report':before_report, 'before_ref':explicit})
                    if row not in packet['rows']: packet['rows'].append(row)
                    if event['action_id'] not in packet['events']: packet['events'].append(event['action_id'])
    for (iid, _), packet in packets.items():
        before_report = packet['before_report'] or {}
        bv = before_report.get('verified_version', latest_version)
        before = state.get('versions', {}).get(str(bv), {})
        bm = before.get('manifest', {})
        now = state.get('manifest', {})
        issue = state.get('issues', {}).get(iid, {'issue_id':iid, 'kind':'unavailable_issue','objects':[], 'measurement':{},'description':'Submitted repair; original issue unavailable'})
        objects = issue.get('objects', [])
        parts = {n for b in state.get('asset_bindings', []) if b.get('instance_id') in objects for n in b.get('objects', [])} | set(objects)
        changed = {n for n in set(bm.get('objects', {})) | set(now.get('objects', {})) if bm.get('objects', {}).get(n) != now.get('objects', {}).get(n)}
        camera_changed = any(bm.get(k) != now.get(k) for k in ('active_camera','cameras'))
        lighting_changed = any(bm.get(k) != now.get(k) for k in ('world','render_settings')) or any(
            (bm.get('objects', {}).get(n, {}).get('type') == 'LIGHT' or now.get('objects', {}).get(n, {}).get('type') == 'LIGHT') for n in changed)
        kind = issue.get('kind', '')
        relaxed=bool(state.get('validation_plumbing',{}).get('enabled'))
        relevant = bool(changed & parts) or (kind == 'visual_camera_projection' and camera_changed) or (kind == 'visual_lighting' and lighting_changed)
        if relaxed:relevant=bool(changed or camera_changed or lighting_changed or any(
            bm.get(k)!=now.get(k) for k in ('materials','collections')))
        before_sha = before.get('sha256')
        aid = 'A'+fingerprint([iid,before_sha,state.get('scene_sha256'),packet['events'],packet['rows']])[:20]
        old = ledger.get(aid)
        if old and old.get('effect_status') not in ('unknown','pending'): continue
        frame = _frame(root, before_report, state)
        attempt = {'attempt_id':aid,'issue_id':iid,'before_version':bv,'after_version':state['version'],
            'before_sha256':before_sha,'after_sha256':state.get('scene_sha256'),'event_ids':packet['events'],
            'methods':packet['rows'],'actual_changed_objects':sorted(changed & parts),
            'actual_change_confirmed':relevant,'method_scope_consistent':True if relaxed else all(not r.get('instance_ids') or bool(set(r['instance_ids']) & set(objects)) for r in packet['rows']),
            'graph_comparable':before_report.get('snapshot',{}).get('graph_version') == state.get('graph_version'),
            'camera_changed':camera_changed,'lighting_changed':lighting_changed,
            'before_reference_sha256':before_report.get('snapshot',{}).get('reference_sha256'),
            'baseline_ref':before_report.get('verification_id') or packet['before_ref'],
            'facts':_facts(state, objects),'after_facts':_facts(state, objects),
            'record_status':'recorded','classification_status':'pending','effect_status':'pending','vote_status':'not_voted',
            'before_frame':frame,'issue':deepcopy(issue)}
        from native3d.advisor.recommendation.goals import goal_id
        attempt['repair_goal_id']=goal_id(state,issue)
        ledger[aid] = attempt
    attempts = [deepcopy(a) for a in ledger.values() if not a.get('historical_only') and a.get('effect_status') in ('pending','unknown') and a.get('after_sha256') == state.get('scene_sha256')]
    if state.get('validation_plumbing',{}).get('enabled'):
        from native3d.verifier.evidence import coalesce_intervals
        attempts=coalesce_intervals(attempts,ledger)
    history = []
    frames = {}
    for a in attempts:
        old = a['issue']
        history.append({'issue_id':a['issue_id'],'kind':old.get('kind'), 'objects':old.get('objects', []),
            'description':old.get('description','')[:300],'measurement':old.get('measurement',{}), 'before_version':a['before_version'],'facts':a['facts']})
        if a.get('before_frame'):
            frames[a['issue_id']] = {**a['before_frame'],'evidence_id':'repair_visual_before_'+a['before_frame']['sha256'][:16]}
    return {'protocol':PROTOCOL,'mode':index['mode'],'catalog_revision':index['revision'],
        'validation_protocol':'verification_evidence_v1' if state.get('validation_plumbing',{}).get('enabled') else None,
        'goal_identity_enabled':bool(state.get('repair_goal_index',{}).get('enabled')),
        'closure_enabled':bool(state.get('recommendation_closure',{}).get('enabled')),
        'continuity_history':[{k:i[k] for k in ('issue_id','objects','kind','description','measurement','graph_version') if k in i}
                              for i in state.get('issues',{}).values()] if state.get('recommendation_closure',{}).get('enabled') else [],
        'catalog':{k:[{f:v[f] for f in ('type_id','name','boundary')} for v in rows.values()] for k,rows in index['catalog'].items()},
        'history':history,'attempts':attempts,'cached_frames':frames,'warnings':warnings}


def register(root, state, context):
    """Called under the service lock before inference, so interruption loses no R."""
    if not context or context.get('protocol') != PROTOCOL: return
    folder = Path(root)/'memory/verifier/repair_packets'
    from native3d.advisor.experience.history import fingerprint
    ids = [a['attempt_id'] for a in context['attempts']]
    packet_id = 'R'+fingerprint(ids)[:20]
    context['packet_id'] = packet_id
    write(folder/(packet_id+'.json'), {'protocol':PROTOCOL,'packet_id':packet_id,'attempts':context['attempts'],'status':'registered_before_inference'})


def add_schema(schema, issue_ids):
    """Independent sections: malformed optional advice cannot erase core verdicts."""
    text = {'type':'string','minLength':1,'maxLength':240}
    iid = {'type':'string', **({'enum':sorted(set(issue_ids))} if issue_ids else {})}
    schema['properties']['priority_assessments'] = {'type':'array','items':{'type':'object',
        'properties':{'issue_id':iid,'score':{'type':'number','minimum':0,'maximum':100},'reason':text},
        'required':['issue_id','score','reason'],'additionalProperties':False}}
    fields = {'issue_id':iid, **{k:text for k in ('method','reason','scope','preconditions','expected_change','check','diff_from_recent_failures')}}
    schema['properties']['method_proposals'] = {'type':'array','items':{'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}}
    schema['properties']['method_applicability']={'type':'array','items':{'type':'object','properties':{
        'issue_id':iid,'method_type_id':{'type':'string'},'applicable':{'type':'boolean'},'reason':text,
        'condition_keys':{'type':'array','items':{'enum':['asset_origin','front_confirmed','root_available','target_relation_available']}}},
        'required':['issue_id','method_type_id','applicable','reason','condition_keys'],'additionalProperties':False}}
    schema['required'] += ['priority_assessments','method_proposals','method_applicability']
    return schema


REVIEW_PROMPT = '''
The explicit repair packet defines the entire recheck set R. Assess EVERY supplied
repair interval, not a top-N sample; never discard it because a numerical issue
was outside the new-defect workset. Unknown outcomes still require an assessment
and a method classification when the actual method is clear. Keep problem types
and method types separate; camera projection, illumination, identity and physical
contact are not one catch-all visual type. Define applicability boundaries.
For EVERY currently kept actionable finding return priority_assessments:
This includes BOTH numerical decisions and visual_decisions. Numerical decisions
use a workset integer index; use candidate_issue_ids[index] as their issue_id in
priority_assessments and method_proposals. Visual decisions use the supplied
visual finding issue_id. Do not omit numerical findings from these metadata.
score 0..100 is CURRENT defect impact / value of correcting it, not repair ease.
Consider discrepancy magnitude, image extent and structural/primary importance:
0..20 slight,21..40 local,41..60 obvious local,61..80 major primary/layout,
81..100 severe whole-scene mismatch. A category name alone never justifies a high
score. Do not reward observation frequency or penalize past attempts in score.
For EVERY currently kept actionable finding provide a compact method_proposals
draft, including those with positive prior experience. Supplied method scores
are provisional BEFORE this review: current outcomes and applicability decisions
can lower them or remove their eligibility. The service uses qualifying history
first and only uses the fresh draft if no qualifying method remains. Use the
recent actual attempts; explain a different mechanism/parameter/precondition if
retrying a failed approach. State a practical operation (or diagnostic step) and
its reason concisely; add prerequisites or checks only when material. Do not fabricate exact
angles, hidden occluders or guaranteed improvements. Suggestions are UNEXECUTED,
UNVERIFIED proposals: never award them a vote or infer successful execution.
The service selects six problems; return drafts for the supplied actionable
candidate pool, so a selected problem need not trigger a new summary model.
Before returning, check that each kept actionable numerical and visual issue has
one impact assessment and one concise draft. Rejected or uncertain items do not
need a repair draft. A numerical warning's severity alone does not establish its
whole-image importance: inspect affected extent, depth, and functional impact.
For each kept actionable issue, assess each supplied historical method candidate
in method_scores, INCLUDING reuse on the same issue, using method_applicability.
A positive past score is not proof of suitability for the CURRENT residual.
If current evidence contradicts repeating that mechanism, explicitly mark it
inapplicable and explain why; do not veto solely because any past attempt failed.
If it still fits, mark it applicable. Return exact issue_id/method_type_id,
fact-based conditions and a brief reason. Cross-issue reuse still needs explicit
approval. A current inapplicability judgment can select the fresh draft instead;
it does not erase the method, its old votes, or the issue.
An old broad problem-type label alone is NOT proof that a camera intervention
applies to illumination, shape or missing objects. Prefer a narrower model-defined
type when boundaries differ. The service blocks unapproved cross-issue transfers.
Before creating a method type, compare its intervention mechanism with existing
definitions. Translate an assembly by 2 cm versus 10 cm normally reuses a type;
changing light power versus moving the light are different mechanisms. A joint
fixed-lens camera-pose and furniture-relocation intervention does not become a
new type merely because it moves different named furniture or fewer roots.
When a genuinely new mechanism is needed, state the distinction in its boundary.
Do not merge old types or rewrite old cases; uncertain classification may remain
unknown while the actual method and independently observed effect are retained.
'''


def apply_review_metadata(state, report):
    if report.get('stale') or report.get('verified_version') != state.get('version'): return
    data = report.get('repair_experience', {})
    current = {i['issue_id']:i for i in report.get('issues', []) if i.get('status')=='open' and i.get('actionability','repair')=='repair'}
    def canonical(iid):
        return next((key for key,value in state.get('issues',{}).items() if iid in [key,*value.get('aliases',[])]),iid)
    for row in data.get('priority_assessments', []):
        if row.get('issue_id') in current and finite(row.get('score'),0,100) and isinstance(row.get('reason'),str) and row['reason']:
            state.setdefault('priority_impacts', {})[canonical(row['issue_id'])] = {**row,'version':state['version'],'verification_id':report['verification_id']}
    proposals = state['repair_experience'].setdefault('proposals', {})
    for row in data.get('method_applicability',[]):
        if row.get('issue_id') not in current or row.get('method_type_id') not in state['repair_experience']['catalog']['method']:continue
        if not isinstance(row.get('applicable'),bool) or not isinstance(row.get('reason'),str) or not row['reason']:continue
        from native3d.advisor.experience.history import _facts
        facts=_facts(state,current[row['issue_id']].get('objects',[]))
        keys=row.get('condition_keys',[])
        if not isinstance(keys,list) or any(k not in facts for k in keys):continue
        # Missing facts can justify a current veto, never positive approval.
        if row['applicable'] and any(facts[k] is None for k in keys):continue
        state.setdefault('method_applicability',{}).setdefault(canonical(row['issue_id']),{})[row['method_type_id']]={
            **row,'version':state['version'],'scene_sha256':state.get('scene_sha256')}
    required = ('method','reason') if state.get('validation_plumbing',{}).get('enabled') else ('method','reason','scope','preconditions','expected_change','check','diff_from_recent_failures')
    for row in data.get('method_proposals', []):
        if row.get('issue_id') not in current or not all(isinstance(row.get(k),str) and 0<len(row[k])<=240 for k in required): continue
        proposals[canonical(row['issue_id'])] = {**row,'issue_id':canonical(row['issue_id']),'status':'proposed_unverified','version':state['version'],
            'scene_sha256':state.get('scene_sha256'),'verification_id':report['verification_id']}


def recent_history(state, row, limit=10):
    ids = set(row.get('member_issue_ids') or [row['issue_id']]) | set(row.get('aliases', []))
    from native3d.advisor.recommendation.closure import related_ids
    ids = related_ids(state,row)
    attempts = {a['attempt_id']:a for a in state.get('repair_attempt_ledger', {}).values() if a['issue_id'] in ids and not a.get('duplicate_of')}
    cases={}
    for c in state.get('repair_experience',{}).get('cases',{}).values():
        if c.get('issue_id') not in ids:continue
        if state.get('repair_attempt_ledger',{}).get(c.get('attempt_id'),{}).get('duplicate_of'):continue
        key=next((key for key,a in attempts.items() if a.get('issue_id')==c.get('issue_id')
            and a.get('after_sha256')==c.get('interval',{}).get('after_sha256')
            and a.get('event_ids')==c.get('interval',{}).get('event_ids')),c.get('attempt_id',c['case_id']))
        cases[key]=c
    for key,c in cases.items():
        attempts.setdefault(key, {'attempt_id':key,'issue_id':c['issue_id'],'before_version':c.get('interval',{}).get('before_version'),
            'after_version':c.get('after_version',-1),'methods':c.get('actual_methods', []),'effect_status':c.get('outcome','unknown')})
    rows = sorted(attempts.values(),key=lambda a:(a.get('after_version',-1),a['attempt_id']),reverse=True)
    out = []
    from native3d.advisor.experience.history import VALUES
    for a in rows[:limit]:
        c = cases.get(a['attempt_id'], {})
        effect_valid = c.get('weight',0)>0 and c.get('outcome') in VALUES
        valid = effect_valid and bool(c.get('problem_type_id') and c.get('method_type_id'))
        out.append({'attempt_id':a['attempt_id'],'issue_id':a['issue_id'], 'before_version':a.get('before_version'),'after_version':a.get('after_version'),
            'method_type_id':c.get('method_type_id'),'method':'; '.join(m.get('method','') for m in a.get('methods',[])),
            'outcome':c.get('outcome', a.get('effect_status','unknown')),
            'observed_outcome':c.get('reported_outcome',a.get('observed_effect','unknown')),
            'observation_reason':c.get('reason','')[:240],
            'effect_eligible':effect_valid,'vote_eligible':valid,'effect_value':c.get('effect_value',VALUES[c['outcome']]) if effect_valid else None,
            'reliability':c.get('weight',0),'weighted_contribution':c['weight']*c.get('effect_value',VALUES[c['outcome']]) if valid else None,
            'no_vote_reason':c.get('excluded_reasons',[a.get('reason','Awaiting a supported outcome review.')]) if not valid else [],'evidence_ids':c.get('evidence_ids',[]),
            'association':'same_issue' if a['issue_id']==row['issue_id'] else 'confirmed_continuity_or_group'})
    return {'limit':limit,'returned_count':len(out),'total_attempts':len(rows),'older_omitted_count':max(0,len(rows)-limit),
        'scope':'this_issue_or_repair_group_current_run','records':out}


def attach_advice(state, rows):
    if state.get('repair_experience',{}).get('mode')!='suggest':return rows
    from native3d.advisor.experience.history import _recommendations_v1
    # All history, not just the displayed ten rows, contributes to method scores.
    from native3d.verifier.ranking.single_issue_eval import select_one
    rows = _recommendations_v1(state, select_one(state, rows))
    cfg = state.get('repair_recommendation_config', {})
    threshold = cfg.get('minimum_score', .1)
    for row in rows:
        solution = row.get('solution_experience', {})
        preferred = solution.get('preferred') or {}
        if preferred and preferred.get('score',-1) >= threshold:
            row['recommended_method'] = {**preferred,'status':'historical_evidence','minimum_score':threshold}
        else:
            proposals = state.get('repair_experience',{}).get('proposals',{})
            members=row.get('member_issue_ids',[row['issue_id']])
            drafts=[deepcopy(proposals[i]) for i in members if i in proposals and proposals[i].get('version')==state.get('version')
                    and proposals[i].get('scene_sha256')==state.get('scene_sha256')]
            if len(members)==1 and drafts:row['recommended_method']=drafts[0]
            elif drafts:
                missing=[i for i in members if i not in {d['issue_id'] for d in drafts}]
                row['recommended_method']={'status':'proposed_unverified' if not missing else 'proposal_partial',
                    'member_methods':drafts,'missing_member_issue_ids':missing,'scope':'All listed group members require their own applicable operation.'}
            else:row['recommended_method']={'status':'proposal_unavailable','reason':'No current valid VLM draft. Resume advice assessment; do not invent a method locally.'}
            if preferred: row['recommended_method']['low_score_history_alternative'] = preferred
        row['recent_repairs'] = recent_history(state,row,int(cfg.get('history_limit',10)))
        from native3d.verifier.ranking.single_issue_eval import active as single_active
        if single_active(state):
            row.get('solution_experience',{}).pop('alternative',None)
            row.get('recommended_method',{}).pop('low_score_history_alternative',None)
        from native3d.advisor.recommendation.closure import attach
        attach(state,row)
    return rows


def cross_issue_allowed(state, case, member_ids):
    """Current model veto applies even to own history; transfers need approval."""
    for iid in member_ids:
        canonical=next((k for k,v in state.get('issues',{}).items() if iid in [k,*v.get('aliases',[])]),iid)
        row=state.get('method_applicability',{}).get(canonical,{}).get(case.get('method_type_id'),{})
        current=row.get('version')==state.get('version') and row.get('scene_sha256')==state.get('scene_sha256')
        if current and row.get('applicable') is False:return False
        own={iid,*state.get('issues',{}).get(iid,{}).get('aliases',[])}
        from native3d.advisor.recommendation.closure import related_ids
        own=related_ids(state,{'issue_id':iid,'aliases':list(own)})
        if case.get('issue_id') in own:continue
        if not (row.get('applicable') is True and current):return False
    return True


def review_hints(state):
    """Short factual history for the second reviewer only, never the blind observer."""
    rows=[]
    for iid,i in state.get('issues',{}).items():
        if i.get('status') in ('resolved','dismissed'): continue
        history=recent_history(state,i,25)
        if history['returned_count']: rows.append({'issue_id':iid,'recent_repairs':history})
    return rows


def method_hints(state):
    """Provisional signed scores using the same eligibility and votes as delivery."""
    from native3d.advisor.experience.history import _recommendations_v1
    index=state.get('repair_experience',{});out=[]
    for iid in index.get('issue_profiles',{}):
        if state.get('issues',{}).get(iid,{}).get('status') in ('resolved','dismissed'):continue
        scored=_recommendations_v1(state,[{'issue_id':iid}],include_nonpositive=True)[0]
        methods=scored.get('solution_experience',{}).get('methods',[])
        if methods:
            out.append({'issue_id':iid,'score_basis':'before_current_review; eligible_deduplicated_intervals',
                'methods':[{k:m[k] for k in ('method_type_id','score','valid_cases','outcomes','conditions','conflicting_intervals_excluded')}
                    for m in methods]})
    return out


def commit(state, report, context, legacy_commit):
    """Always retain R; existing conservative evidence checks own voting."""
    from native3d.advisor.experience.history import fingerprint
    if report.get('stale') or report.get('verified_version') != state.get('version'):
        return {'status':'skipped','reason':'stale_or_failed','submitted_count':len(context['attempts'])}
    from native3d.advisor.recommendation.closure import enabled as closure_enabled, apply as apply_closure, normalize_evidence
    if closure_enabled(state):
        apply_closure(state,report,context)
        normalize_evidence(report)
    result = deepcopy(report.get('repair_experience',{}).get('assessment'))
    if not isinstance(result,dict): result = {}
    for key in ('new_problem_types','new_method_types','problem_assignments','repair_assessments'):
        if not isinstance(result.get(key),list): result[key]=[]
    # Sanitize local references independently: one malformed classification must
    # not suppress every other interval. Unknown refs become pending, not types
    # invented by the harness.
    ps={r.get('ref') for r in result['new_problem_types'] if isinstance(r,dict)} | set(state['repair_experience']['catalog']['problem'])
    ms={r.get('ref') for r in result['new_method_types'] if isinstance(r,dict)} | set(state['repair_experience']['catalog']['method'])
    for key,valid in [('problem_assignments',ps),('problem_assignment_groups',ps),('repair_assessments',ms)]:
        for row in result.get(key,[]):
            if not isinstance(row,dict):continue
            field='method_ref' if key=='repair_assessments' else 'type_ref'
            if row.get(field) is not None and row[field] not in valid:row[field]=None
    # Old schema is retained for taxonomy/evidence validation. Missing rows are
    # explicit unknown cases instead of an early return with an empty archive.
    if context.get('validation_protocol')=='verification_evidence_v1':
        from native3d.runtime.public_json import unique_rows
        result['repair_assessments'],conflicts=unique_rows(result['repair_assessments'])
        if conflicts:report['repair_experience']['row_conflicts']=conflicts
    byid = {}
    for row in result['repair_assessments']:
        if isinstance(row,dict) and row.get('issue_id') not in byid: byid[row.get('issue_id')]=row
    for a in context['attempts']:
        byid.setdefault(a['issue_id'], {'issue_id':a['issue_id'],'method_ref':None,'outcome':'unknown','evidence_level':'insufficient',
            'evidence_ids':[],'condition_keys':[],'combined_method':len(a['methods'])>1,'reason':'Review missing/unavailable; actual method retained for recovery.'})
    result['repair_assessments'] = [byid[a['issue_id']] for a in context['attempts']]
    reviewed={**report,'repair_experience':{**report.get('repair_experience',{}),'assessment':result}}
    # A failed core run still archives attempts, but never supplies valid votes.
    if reviewed.get('status') not in ('completed','partial'): reviewed['status']='partial'
    try:
        from native3d.verifier.evidence import enabled as plumbing,attach,localize_effects
        if plumbing(context):
            reviewed['repair_experience']['assessment']=attach(reviewed,context,result)
            reviewed['repair_experience']['assessment'].pop('_row_errors',None)
            status=localize_effects(state,reviewed,context,legacy_commit)
        else:status=legacy_commit(state, reviewed, context)
    except Exception as exc: status={'status':'partial','reason':'Experience validation: '+str(exc)[:240]}
    index=state['repair_experience']; cases=index.setdefault('cases',{})
    receipts=[]
    for a in context['attempts']:
        matches=[c for c in cases.values() if c.get('issue_id')==a['issue_id'] and c.get('interval',{}).get('before_sha256')==a['before_sha256']
                 and c.get('interval',{}).get('after_sha256')==a['after_sha256'] and c.get('interval',{}).get('event_ids')==a['event_ids']]
        if matches:
            case=max(matches,key=lambda c:c.get('weight',0))
        else:
            cid='E'+fingerprint(a['attempt_id'])[:20]
            case=cases.setdefault(cid,{'case_id':cid,'issue_id':a['issue_id'],'problem_type_id':None,'method_type_id':None,
                'outcome':'unknown','reported_outcome':'unknown','weight':0.,'excluded_reasons':['assessment_unavailable'],
                'evidence_ids':[],'conditions':{},'interval':{k:a[k] for k in ('before_version','before_sha256','after_sha256','event_ids')}})
        # Version the new vote rule; never reinterpret an old archived vote.
        from native3d.advisor.experience.history import effect_values
        case.update(attempt_id=a['attempt_id'],actual_methods=deepcopy(a['methods']),after_version=a['after_version'],
            vote_protocol=PROTOCOL,effect_value=effect_values(PROTOCOL).get(case.get('outcome')) if case.get('weight',0)>0 else None)
        entry=state.setdefault('repair_attempt_ledger',{}).setdefault(a['attempt_id'],deepcopy(a))
        classified=bool(case.get('problem_type_id') and case.get('method_type_id'))
        entry.update(effect_status=case['outcome'],classification_status='classified' if classified else 'pending',
            observed_effect=case.get('reported_outcome','unknown'),vote_exclusions=case.get('excluded_reasons',[]),
            vote_status=('counted' if classified else 'effect_valid_classification_pending') if case.get('weight',0)>0 else 'not_voted',case_id=case['case_id'],
            last_review_verification_id=report['verification_id'])
        receipts.append({k:entry[k] for k in ('attempt_id','issue_id','record_status','classification_status','effect_status','observed_effect','vote_status','case_id')})
    apply_review_metadata(state, report)
    from native3d.advisor.recommendation.budget import persist_suspensions, repair_outcomes
    persist_suspensions(state)
    report['repair_outcomes'] = repair_outcomes(state, report['verification_id'])
    return {**status,'protocol':PROTOCOL,'submitted_count':len(context['attempts']), 'returned_count':len(receipts),
        'pending_count':sum(r['effect_status'] in ('unknown','pending') for r in receipts),'repair_receipts':receipts,
        'mode':index['mode']}


def resume_review(service, run_id, verification_id):
    """Explicit review-only recovery. Never renders, edits or regenerates assets.

    Unknown original network outcomes are fetched GET-only first. Only a known
    incomplete/failed review can be explicitly resubmitted, one call per request.
    """
    import re as regex, time, uuid
    from native3d.runtime.storage import locked
    from native3d.verifier.reporting.issue_protocol import snapshot_identity
    from native3d.modeling.external_scene import freshness
    from native3d.runtime.fixed_api import recover_request, structured_request
    from native3d.advisor.experience.history import commit as commit_experience, recommendations as advice
    p=service.paths(run_id)
    if not regex.fullmatch(r'V[A-Za-z0-9_-]+',verification_id):raise ValueError('E_REVIEW_ID')
    folder=p.root/'verifications'/verification_id
    with locked(p.lock):
        state=service._load(p);report=read(folder/'report.json')
        if not report or report.get('stale') or report.get('snapshot')!=snapshot_identity(state) or not freshness(state):
            raise ValueError('E_REVIEW_STALE: saved evidence is not current')
        context=read(folder/'repair_context.json')
        request=read(folder/'unified_api/request.json')
        if not context or context.get('protocol')!=PROTOCOL or not request:
            raise ValueError('E_REVIEW_NOT_PREPARED: no explicit packet/unified request to resume')
        cfg=service.specialists.config['verification']
        api={**cfg['api'],'independent_array_fields':['decisions','visual_decisions'],
             'soft_validation_fields':['experience','priority_assessments','method_proposals','method_applicability'],
             'max_output_tokens':cfg.get('repair_experience',{}).get('max_output_tokens',6000)}
        if context.get('closure_enabled'):api['soft_validation_fields']+=['issue_continuity','repair_action_groups']
        original=read(folder/'unified_api/result.json',{})
        key='review_'+uuid.uuid4().hex
        # Persist before releasing the lock. A crashed/in-flight recovery must
        # not be turned into an accidental second POST.
        pending=read(folder/'pending_repair_review.json')
        if pending and read(Path(pending['folder'])/'review_report.json'):
            saved=read(Path(pending['folder'])/'review_report.json')
            card=service._card(p,state,report={**saved,'full_report_path':str(Path(pending['folder'])/'review_report.json')})
            card['context']['recommendations']=advice(state,card['context']['recommendations'])
            card.update(resumed=True,reused_review=True)
            return card
        if pending and not read(Path(pending['folder'])/'result.json'):
            return service._card(p,state,ok=False,error_code='E_REVIEW_RECOVERY_IN_FLIGHT',recovery_path=pending['folder'])
        original_folder=folder/'unified_api'
        if pending:
            previous_result=read(Path(pending['folder'])/'result.json',{})
            if previous_result.get('unknown_outcome'):
                original_folder=Path(pending['folder']);original=previous_result
        recovery_folder=folder/key
        write(folder/'pending_repair_review.json',{'folder':str(recovery_folder),'state':'started'})
    if original.get('unknown_outcome') or not original:
        response=recover_request(original_folder,api)
        if response.get('state') not in ('completed','partial'):
            write(recovery_folder/'result.json',{'state':'blocked','reason':'Original result still unknown','model_requests':0})
            return service._card(p,state,ok=False,error_code='E_REVIEW_OUTCOME_UNKNOWN',recovery_path=str(folder/'unified_api'))
    else:
        response=structured_request(request['system_prompt'],request['payload'],request['schema'],request['image_paths'],recovery_folder,api)
    write(recovery_folder/'result.json',response)
    raw=response['result']
    with locked(p.lock):
        state=service._load(p)
        if report['snapshot']!=snapshot_identity(state) or not freshness(state):
            return service._card(p,state,ok=False,error_code='E_REVIEW_STALE',recovery_path=str(recovery_folder))
        revised={**report,'repair_experience':{**report.get('repair_experience',{}),
            'assessment':raw.get('experience'),'priority_assessments':raw.get('priority_assessments',[]),
            'method_proposals':raw.get('method_proposals',[]),'method_applicability':raw.get('method_applicability',[]),
            'issue_continuity':raw.get('issue_continuity',[]),'repair_action_groups':raw.get('repair_action_groups',[])}}
        context['catalog_revision']=state['repair_experience']['revision']
        result=commit_experience(state,revised,context)
        revised['repair_experience_status']=result
        revised.setdefault('usage',{}).setdefault('explicit_review_recoveries',[]).append({
            'folder':str(recovery_folder),'model_requests':response.get('model_requests',0),'usage':response.get('usage',{}),
            'elapsed_seconds':response.get('elapsed_seconds'),'core_verdicts_replayed':False})
        # The original evidence/verdict report is immutable. A sidecar contains
        # only the recovered optional review; core lifecycle is not reapplied.
        write(recovery_folder/'review_report.json',revised)
        state['reports']=[revised if r.get('verification_id')==verification_id else r for r in state['reports']]
        service._save(p,state)
        card=service._card(p,state,report={**revised,'full_report_path':str(recovery_folder/'review_report.json')})
        card['context']['recommendations']=advice(state,card['context']['recommendations'])
        return card
