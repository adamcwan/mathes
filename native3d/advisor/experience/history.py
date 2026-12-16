"""Run-local repair evidence. Models own taxonomy; this module never clusters prose.

The run state is authoritative. This optional projection never closes an issue,
changes native_v2 scores, launches inference, or reads another run's history.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from native3d.runtime.storage import read, digest

VERSION = 'repair_experience_v1'
OUTCOMES = ('resolved', 'improved', 'unchanged', 'regressed', 'unknown')
VALUES = dict(resolved=1., improved=.5, unchanged=0., regressed=-1.)
WEIGHTS = dict(measurement=1., visual=.5)
CONDITIONS = ('asset_origin', 'front_confirmed', 'root_available', 'target_relation_available')


def effect_values(protocol=None):
    """Versioned values; historical base scores and explicit intervals stay intact."""
    return dict(resolved=1., improved=.5, unchanged=-.5, regressed=-1.) if protocol=='explicit_repair_v2' else dict(VALUES)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def initial(mode='off'):
    if mode not in ('off', 'observe', 'suggest'):raise ValueError('Invalid repair experience mode')
    return {'protocol': VERSION, 'mode': mode, 'revision': 0, 'catalog': {'problem': {}, 'method': {}},
            'issue_profiles': {}, 'cases': {}, 'processed': {}}


def enabled(state):
    return state.get('repair_experience', {}).get('mode', 'off') in ('observe', 'suggest')


def clean_attempts(rows,max_chars=500):
    """Optional save annotations must not prevent an ordinary Blender save."""
    if rows is None:return [], []
    if not isinstance(rows, list):return [], ['repair_attempts must be a list']
    good, errors = [], []
    for j, row in enumerate(rows):
        try:
            from native3d.advisor.experience.records import EXTRA, VERSION, clean
            if isinstance(row, dict) and (row.get('protocol') == VERSION or EXTRA.intersection(row)):
                good.append(clean(row))
                continue
            if not isinstance(row, dict):raise ValueError('expected object')
            ids = row.get('issue_ids'); instances = row.get('instance_ids', [])
            description = row.get('method', row.get('strategy_summary', ''))
            if not isinstance(ids, list) or not ids or len(ids) > 30 or any(not isinstance(x, str) or not 0 < len(x) <= 100 for x in ids):raise ValueError('invalid issue_ids')
            if not isinstance(instances, list) or len(instances) > 100 or any(not isinstance(x, str) or not 0 < len(x) <= 100 for x in instances):raise ValueError('invalid instance_ids')
            if not isinstance(description, str) or not description.strip() or len(description) > max_chars:raise ValueError('method must contain 1..'+str(max_chars)+' characters')
            value={'issue_ids': sorted(set(ids)), 'instance_ids': sorted(set(instances)), 'method': description.strip()}
            if row.get('baseline_ref') is not None:
                if not isinstance(row['baseline_ref'],str) or not 0<len(row['baseline_ref'])<=100:raise ValueError('invalid baseline_ref')
                value['baseline_ref']=row['baseline_ref']
            good.append(value)
        except (ValueError, TypeError) as exc:errors.append(f'repair_attempts[{j}]: {exc}')
    return good, errors


def _facts(state, objects):
    bindings = {b['instance_id']: b for b in state.get('asset_bindings', [])}
    manifest = state.get('manifest', {}).get('objects', {})
    inventory = {n['instance_id']: n for n in (state.get('target_graph') or {}).get('inventory', [])}
    selected = [bindings.get(x, {}) for x in objects]
    origins = set()
    fronts, roots = [], []
    for iid, binding in zip(objects, selected):
        parts = [manifest[n] for n in binding.get('objects', []) if n in manifest]
        # Only actual persisted tags establish origin/front/root, not a target label.
        sources = [p.get('native3d_source_asset_id') or p.get('source_asset_id') for p in parts]
        if binding.get('source_asset_id') or (sources and all(sources)):origins.add('generated')
        elif parts and all(p.get('native3d_asset_origin') == 'procedural' for p in parts):origins.add('procedural')
        else:origins.add('unknown')
        front = binding.get('semantic_front') or binding.get('front_local')
        fronts.append(True if front and (binding.get('front_evidence') or binding.get('semantic_front_evidence')) else None)
        roots.append(True if binding.get('root_object') or binding.get('front_object') or any(p.get('native3d_is_root') for p in parts) else None)
    return {'asset_origin': next(iter(origins)) if len(origins) == 1 and 'unknown' not in origins else 'mixed' if len(origins) > 1 and 'unknown' not in origins else None,
            'front_confirmed': True if fronts and all(x is True for x in fronts) else None,
            'root_available': True if roots and all(x is True for x in roots) else None,
            'target_relation_available': True if any(e.get('subject') in objects or e.get('target') in objects
                for e in (state.get('target_graph') or {}).get('relations', [])) else None}


def prepare(root, state, targets=None):
    """Bound repair intervals by each issue's last observation, not a full-pass gate."""
    if not enabled(state):return None
    from native3d.advisor.recommendation.packets import enabled as packets_enabled,prepare as prepare_packets
    if packets_enabled(state):return prepare_packets(root,state,targets)
    root = Path(root).resolve(); index = state['repair_experience']; wanted = set(targets or [])
    issues = [i for i in state.get('issues', {}).values() if i.get('status') not in ('resolved', 'dismissed')
              and (not wanted or set(i.get('objects', [])).issubset(wanted))]
    attempts = []; history = []; frames = {}
    for old in issues:
        iid = old['issue_id']; aliases = {iid, *old.get('aliases', [])}
        before_version = old.get('last_observed_version', -1); rows = []; actual = set(); event_ids = []
        before = state.get('versions', {}).get(str(before_version), {})
        for event in state.get('events', []):
            if event.get('after_version', -1) <= before_version or not aliases.intersection(event.get('addresses_issue_ids', [])):continue
            if not event.get('ok'):continue
            event_ids.append(event['action_id'])
            for names in event.get('diff', {}).values():actual.update(names)
            record_path = event.get('native_save_record_path')
            records = []
            if record_path:
                path = Path(record_path).resolve()
                try:path.relative_to(root / 'state' / 'native_saves')
                except ValueError:continue
                records = read(path, {}).get('records', [])
            for record in records:
                clean, _ = clean_attempts(record.get('repair_attempts'))
                rows.extend(r for r in clean if aliases.intersection(r['issue_ids']))
            if not records and event.get('intent') and event.get('kind') != 'external_snapshot':
                rows.append({'issue_ids': [iid], 'instance_ids': old.get('objects', []), 'method': str(event['intent'])[:500]})
        objects = old.get('objects', [])
        bindings = state.get('asset_bindings', []) + before.get('asset_bindings', [])
        member_names = {n for b in bindings if b['instance_id'] in objects for n in b.get('objects', [])}
        member_names.update(objects)
        previous_manifest = before.get('manifest', {})
        camera_changed = any(previous_manifest.get(k) != state.get('manifest', {}).get(k) for k in ('active_camera', 'cameras', 'render_settings', 'world')) if before else False
        changed = bool(actual.intersection(member_names))
        graph_same = old.get('graph_version') == state.get('graph_version', 0)
        observation = next((r for r in reversed(state.get('reports', [])) if r['verification_id'] == old.get('verification_id')), {})
        snapshot = observation.get('snapshot', {})
        history.append({'issue_id': iid, 'kind': old.get('kind'), 'objects': objects, 'description': old.get('description', '')[:300],
                        'measurement': old.get('measurement', {}), 'before_version': before_version, 'facts': _facts(state, objects)})
        if rows and event_ids:
            prior_state={**state,'manifest':previous_manifest,'asset_bindings':before.get('asset_bindings',[])}
            # A whole interval is ONE case, even when several saves/methods occurred.
            attempts.append({'issue_id': iid, 'before_version': before_version, 'before_sha256': before.get('sha256'),
                'after_sha256': state.get('scene_sha256'), 'event_ids': event_ids, 'methods': rows,
                'actual_changed_objects': sorted(actual.intersection(member_names)), 'actual_change_confirmed': changed,
                'method_scope_consistent':all(not r['instance_ids'] or bool(set(r['instance_ids']).intersection(objects)) for r in rows),
                'graph_comparable': graph_same, 'camera_changed': camera_changed, 'before_reference_sha256': snapshot.get('reference_sha256'),
                'facts': _facts(prior_state, objects),'after_facts':_facts(state,objects)})
            if graph_same and before and not camera_changed:
                image = next((e.get('path') for e in observation.get('evidence', []) if e.get('evidence_id') == 'visual_current'), None)
                if image:
                    path=Path(image).resolve()
                    try:
                        path.relative_to(root)
                        artifact=next((a for a in state.get('artifacts', {}).values() if Path(a['path']).resolve()==path),None)
                        if artifact and path.is_file() and digest(path)==artifact['sha256']:
                            frames[iid]={'path':str(path),'before_version':before_version,'evidence_id':'repair_visual_before_'+iid}
                    except (OSError,ValueError):pass
    return {'protocol': VERSION, 'mode': index['mode'], 'catalog_revision': index['revision'],
            'catalog': {kind: [{k: v[k] for k in ('type_id', 'name', 'boundary')} for v in rows.values()]
                        for kind, rows in index['catalog'].items()},
            'history': history, 'attempts': attempts, 'cached_frames': frames}


def visual_recheck_schema():
    return {'type': 'array', 'items': {'type': 'object', 'properties': {
        'issue_id': {'type': 'string'}, 'outcome': {'enum': list(OUTCOMES)},
        'evidence_ids': {'type': 'array', 'items': {'type': 'string'}}, 'explanation': {'type': 'string', 'minLength': 1, 'maxLength': 240}},
        'required': ['issue_id', 'outcome', 'evidence_ids', 'explanation'], 'additionalProperties': False}}


def experience_schema():
    text = {'type': 'string', 'minLength': 1, 'maxLength': 240}
    ref = {'type': ['string', 'null'], 'maxLength': 100}
    definition = {'type': 'object', 'properties': {'ref': {'type': 'string', 'pattern': '^new:[A-Za-z0-9_-]{1,40}$'},
        'name': {'type': 'string', 'minLength': 1, 'maxLength': 80}, 'boundary': text},
        'required': ['ref', 'name', 'boundary'], 'additionalProperties': False}
    conditions = {'type': 'array', 'uniqueItems': True, 'items': {'enum': list(CONDITIONS)}}
    assignment = {'type': 'object', 'properties': {'issue_id': {'type': 'string'}, 'type_ref': ref,
        'condition_keys': conditions, 'reason': text}, 'required': ['issue_id', 'type_ref', 'condition_keys', 'reason'], 'additionalProperties': False}
    review = {'type': 'object', 'properties': {'issue_id': {'type': 'string'}, 'method_ref': ref,
        'outcome': {'enum': list(OUTCOMES)}, 'evidence_level': {'enum': ['measurement', 'visual', 'insufficient']},
        'evidence_ids': {'type': 'array', 'items': {'type': 'string'}, 'uniqueItems': True},
        'condition_keys': conditions, 'combined_method': {'type': 'boolean'}, 'reason': text},
        'required': ['issue_id', 'method_ref', 'outcome', 'evidence_level', 'evidence_ids', 'condition_keys', 'combined_method', 'reason'], 'additionalProperties': False}
    group={'type':'object','properties':{'issue_ids':{'type':'array','minItems':1,'uniqueItems':True,'items':{'type':'string'}},
        'type_ref':ref,'condition_keys':conditions,'reason':text},'required':['issue_ids','type_ref','condition_keys','reason'],'additionalProperties':False}
    return {'type': 'object', 'properties': {'new_problem_types': {'type': 'array', 'items': definition},
        'new_method_types': {'type': 'array', 'items': definition}, 'problem_assignments': {'type': 'array', 'items': assignment},
        'problem_assignment_groups':{'type':'array','items':group},
        'repair_assessments': {'type': 'array', 'items': review}},
        'required': ['new_problem_types', 'new_method_types', 'problem_assignments', 'repair_assessments'], 'additionalProperties': False}


REVIEW_SYSTEM = '''Independently adjudicate the supplied four-branch evidence, then maintain run-local repair experience.
Return every numerical disposition using its indexed wire contract; never discard uncertain candidates. Sampled gaps are upper bounds, not contact-failure proof. Conditional registration is diagnostic, never an executable translation. Legal contact is not a defect.
Support stability measures base coverage and near-contact polygon using a bounds-centre proxy, not known mass. Retain sampled overhang/limited-contact risk for local review; no collision or relationship label proves stability. Finite all-hit rays do not certify stable balance.
Numerical row indices are NOT issue IDs. Use candidate_issue_ids[index] for problem_assignments; copy exact issue_id from visual_findings/history/attempts otherwise. Never invent identifiers such as candidate:0.
For each supplied visual finding return keep/reject/uncertain, using only the first visual observer's concrete evidence. Do not invent visual observations from labels or method claims. Unknown visual evidence stays uncertain.
Classify confirmed problems dynamically using the supplied problem-type catalog: reuse a matching type, create a new type with explicit boundary, or leave unclassified (null). Asset names and wire predicates are evidence, NOT a taxonomy to mechanically copy.
For identical VLM-chosen type/conditions/reason, prefer problem_assignment_groups with exact issue_ids instead of repeating one problem_assignments row per object. Do not assign any issue twice; distinct contexts retain distinct assignments. The service expands groups without inventing categories.
Classify ACTUAL attempted methods by intervention mechanism and applicability, not desired outcome. Different angle/offset/power parameters normally share one method; fixing semantic-front mapping and rotating a correctly mapped instance are distinct. Increasing light energy, moving a wall-occluded light into an unobstructed position, changing light direction/size, and changing exposure are DISTINCT mechanisms. Fixed-lens pose fitting differs from coupled focal-length/distance fitting. Broad legacy labels like lighting retune or camera refit are families, not evidence all these interventions share one effect score: create a narrowly bounded mechanism type when needed without renaming old types. A record merely saying adjusted lighting cannot identify a mechanism: method_ref=null, explain missing evidence. If multiple approaches cannot be separated, assign ONE combined-method type and mark combined_method=true; never award each constituent a separate success.
Use refs new:p1/new:m1 for new definitions. Never rename or merge existing types. Return one problem assignment per confirmed/rechecked issue, and one repair assessment per supplied repair interval. Missing method evidence means method_ref=null. condition_keys select only necessary facts already supplied; unknown conditions are not satisfied.
Assess exact per-issue outcomes resolved/improved/unchanged/regressed/unknown independently of the agent's intent. A missing finding is not resolution. Current positive evidence can prove satisfaction; improvement needs comparable before/after evidence. Failed/no actual edit, false positives, changed reference/target, untrustworthy registration or inseparable unrelated changes cannot vote. A resolved predicate may remain formally open under partial coverage; do not change lifecycle rules.
Only cite provided evidence IDs. Visual outcome must be supported by the independent visual recheck, never upgraded from it. Numerical effect needs reliable comparable before/current measurements or explicit positive predicate recheck. Unknown => insufficient. Cases are observational, not proof of causality. No scene edits, planning/tool loop, or additional model calls.'''


def review_payload(context, candidates, visual_issues, branches, visual_rechecks, evidence_ids):
    """Only the current work set and compact catalog cross the model boundary."""
    from native3d.verifier.verification import measured_card
    from native3d.advisor.memory import resolution_evidence
    ctx = deepcopy(context); history = ctx.pop('history', []);ctx.pop('cached_frames',None)
    ctx.pop('continuity_history',None)
    attempted={a['issue_id'] for a in ctx['attempts']}
    history=[i for i in history if i['issue_id'] in attempted]
    # Keep the full actual diff in external records, not the model work packet.
    ctx['attempts']=[{k:v for k,v in a.items() if k not in ('actual_changed_objects','issue','before_frame')} |
        {'actual_changed_object_count':len(a.get('actual_changed_objects',[]))} for a in ctx['attempts']]
    comparisons = []
    for old in history:
        current = next((i for i in candidates + visual_issues if i['issue_id'] == old['issue_id'] or old['issue_id'] in i.get('aliases',[])), None)
        claim = {'evidence_ids': list(branches) + ['visual_current', 'visual_reference']}
        proof = resolution_evidence(old, claim, branches)
        previous=measured_card(old.get('measurement', {}));now=measured_card(current.get('measurement', {})) if current else None
        branch=('physics' if str(old.get('kind','')).startswith('physics') else 'semantic' if str(old.get('kind','')).startswith('semantic') else
                'geometry3d' if str(old.get('kind','')).startswith('3d_') else 'visual')
        # These gates establish comparability, not problem/method categories.
        pair=bool(now and previous and not str((current or old).get('evidence_class','')).startswith('conditional') and
            branches.get(branch,{}).get('status') in ('completed','partial') and
            previous.get('measurement_basis')==now.get('measurement_basis') and
            any(k in previous and k in now for k in ('gap_lower_bound_m','min_sampled_support_gap_m','penetration_lower_bound_m','facing_angle_deg','expected_count','current_count')))
        comparisons.append({'issue_id': old['issue_id'], 'before': previous, 'current': now, 'positive_predicate': proof,
            'numerical_pair_comparable':pair,'visual_pair_comparable':False,'branch':branch})
    ctx['history'] = [{k: v for k, v in old.items() if k != 'measurement'} for old in history]
    ctx['comparisons'] = comparisons
    if context.get('closure_enabled'):
        for pair in comparisons:
            before=context.get('cached_frames',{}).get(pair['issue_id'],{}).get('evidence_id')
            pair['required_visual_evidence']=['visual_reference','visual_current']+([before] if before else [])
            pair['required_measurement_evidence']=[pair['branch'],'repair_measurements']
            pair['registered_composite_evidence']='repair_pair:'+pair['issue_id']
    if context.get('protocol')=='explicit_repair_v2':
        ctx['recent_attempts']=context.get('recent_attempts',[])
        ctx['record_contract']='Return every supplied repair interval, not ranked history.'
    ctx['visual_rechecks'] = visual_rechecks
    ctx['evidence_ids'] = list(evidence_ids)
    return ctx


def _commit_v1(state, report, context):
    """Transactional in-memory update; caller persists state after core report succeeds."""
    if not context or not enabled(state):return {'status': 'off'}
    if report.get('stale') or report.get('status') not in ('completed', 'partial') or report.get('verified_version') != state['version']:
        return {'status': 'skipped', 'reason': 'stale_or_failed'}
    result = report.get('repair_experience', {}).get('assessment')
    if not result:return {'status': 'unavailable', 'reason': report.get('repair_experience', {}).get('error', 'No unified experience assessment')}
    import jsonschema
    jsonschema.validate(result, experience_schema())
    plumbing=context.get('validation_protocol')=='verification_evidence_v1'
    index = deepcopy(state['repair_experience'])
    report_key = fingerprint([report['snapshot'], [(a['issue_id'], a['event_ids']) for a in context['attempts']]])
    if context.get('protocol')=='explicit_repair_v2':
        report_key=fingerprint([report_key,result])
    if report_key in index['processed']:return {'status': 'unchanged', **index['processed'][report_key]}
    if context['catalog_revision'] != index['revision']:return {'status': 'skipped', 'reason': 'catalog_revision_changed'}
    definitions = {}; errors = []
    for kind, field in [('problem', 'new_problem_types'), ('method', 'new_method_types')]:
        refs = set()
        for row in result[field]:
            if row['ref'] in refs:raise ValueError('Duplicate proposed type reference')
            refs.add(row['ref'])
            tid = ('P' if kind == 'problem' else 'M') + fingerprint([state.get('run_id'), report_key, kind, row['ref']])[:16]
            definitions[(kind, row['ref'])] = tid
            index['catalog'][kind][tid] = {'type_id': tid, 'name': row['name'], 'boundary': row['boundary'],
                'created_verification_id': report['verification_id'], 'revision': index['revision'] + 1}
    def resolve(kind, ref):
        if ref is None:return None
        resolved = definitions.get((kind, ref), ref)
        if resolved not in index['catalog'][kind]:raise ValueError('Unknown '+kind+' type reference: '+ref)
        return resolved
    history = {i['issue_id']: i for i in context['history']}
    current = {i['issue_id']: i for i in report.get('issues', [])}
    eligible = {**history, **current}
    assignments = {}; seen = set()
    assignment_rows=list(result['problem_assignments'])
    for group in result.get('problem_assignment_groups',[]):
        assignment_rows.extend({'issue_id':iid,**{k:v for k,v in group.items() if k!='issue_ids'}} for iid in group['issue_ids'])
    for row in assignment_rows:
        iid = row['issue_id']
        if iid in seen or iid not in eligible:raise ValueError('Invalid/duplicate problem assignment: '+iid)
        seen.add(iid)
        if current.get(iid, {}).get('status') == 'needs_review' or current.get(iid, {}).get('actionability', 'repair') != 'repair':continue
        if any(d.get('issue_id')==iid and d.get('decision')=='reject' for d in report.get('candidate_decisions',[])):continue
        if report.get('repair_experience',{}).get('visual_decisions',{}).get(iid,{}).get('decision')=='reject':continue
        facts = (history.get(iid) or {}).get('facts') or _facts(state, eligible[iid].get('objects', []))
        assignments[iid] = {'problem_type_id': resolve('problem', row['type_ref']), 'facts': facts,
            'condition_keys': row['condition_keys'], 'reason': row['reason'], 'verification_id': report['verification_id']}
        index['issue_profiles'][iid] = assignments[iid]
    attempts = {a['issue_id']: a for a in context['attempts']}
    rechecks = {r['issue_id']: r for r in report.get('repair_rechecks', [])}
    comparisons = {r['issue_id']: r for r in report.get('repair_experience', {}).get('comparisons', [])}
    evidence = {e['evidence_id'] for e in report.get('evidence', [])}
    seen = set(); added = 0; scored = 0
    for row in result['repair_assessments']:
        iid = row['issue_id']
        if iid in seen or iid not in attempts:raise ValueError('Invalid/duplicate repair assessment: '+iid)
        seen.add(iid); attempt = attempts[iid]; profile = assignments.get(iid)
        method_id = resolve('method', row['method_ref']); outcome = row['outcome']; reasons = []
        level = row['evidence_level']; cited = set(row['evidence_ids']); comparison = comparisons.get(iid, {})
        if (not profile or not profile.get('problem_type_id') or not method_id) and not plumbing:reasons.append('unclassified')
        if not attempt['actual_change_confirmed']:reasons.append('no_confirmed_relevant_change')
        if attempt.get('method_scope_consistent') is False:reasons.append('declared_instance_mismatch')
        if not attempt['graph_comparable']:reasons.append('target_changed')
        before_ref = attempt.get('before_reference_sha256')
        if not before_ref or before_ref != report.get('snapshot', {}).get('reference_sha256'):reasons.append('reference_not_comparable')
        if not cited or not cited.issubset(evidence):reasons.append('missing_or_invalid_evidence')
        if level == 'visual':
            recheck = rechecks.get(iid, {})
            if recheck.get('outcome') != outcome or not recheck.get('explanation'):reasons.append('independent_visual_recheck_missing')
            if outcome != 'resolved' and not comparison.get('visual_pair_comparable'):reasons.append('no_comparable_visual_pair')
            if not {'visual_reference', 'visual_current'}.issubset(cited):reasons.append('visual_evidence_missing')
        elif level == 'measurement':
            if comparison.get('branch') not in cited or 'repair_measurements' not in cited:reasons.append('numeric_evidence_missing')
            if attempt['camera_changed'] and not (context.get('protocol')=='explicit_repair_v2' and comparison.get('branch') in ('physics','semantic')):
                reasons.append('measurement_frame_changed')
            if outcome == 'resolved':
                if not comparison.get('positive_predicate'):reasons.append('no_positive_predicate')
            elif not comparison.get('numerical_pair_comparable'):reasons.append('no_comparable_numeric_pair')
        else:reasons.append('insufficient_evidence')
        if current.get(iid, {}).get('status') == 'needs_review':reasons.append('current_candidate_uncertain')
        if outcome=='resolved' and current.get(iid,{}).get('status')=='open':reasons.append('current_defect_still_present')
        if any(d.get('issue_id') == iid and d.get('decision') == 'reject' for d in report.get('candidate_decisions', [])):reasons.append('false_positive')
        if report.get('repair_experience',{}).get('visual_decisions',{}).get(iid,{}).get('decision')=='reject':reasons.append('false_positive')
        if outcome == 'unknown':reasons.append('unknown_outcome')
        if any(attempt['facts'].get(k) is None for k in row['condition_keys']):reasons.append('unknown_applicability')
        # Repeated reports/saves/branches within the same repair interval are one case.
        case_id = 'E' + fingerprint([iid, attempt['before_sha256'], attempt['after_sha256'], attempt['event_ids'], before_ref])[:20]
        case = {'case_id': case_id, 'issue_id': iid, 'verification_id': report['verification_id'],
            'evidence_protocol':context.get('validation_protocol'),
            'problem_type_id': profile.get('problem_type_id') if profile else None, 'method_type_id': method_id,
            'classification_status':'classified' if profile and profile.get('problem_type_id') and method_id else 'pending',
            'condition_keys': row['condition_keys'], 'conditions': {k: attempt['facts'].get(k) for k in row['condition_keys']},
            'combined_method': row['combined_method'], 'reported_outcome': outcome,
            'outcome': 'unknown' if reasons else outcome, 'weight': 0. if reasons else WEIGHTS.get(level, 0.),
            'reason': row['reason'], 'excluded_reasons': reasons, 'evidence_ids': row['evidence_ids'],
            'interval':{k:attempt.get(k) for k in ('before_version','before_sha256','after_sha256','event_ids','before_reference_sha256')},
            'actual_changed_object_count':len(attempt.get('actual_changed_objects',[]))}
        previous=index['cases'].get(case_id)
        if previous and (previous['weight']>0 or (case['weight']<=0 and context.get('protocol')!='explicit_repair_v2')):continue
        index['cases'][case_id] = case; added += int(previous is None); scored += int(case['weight'] > 0)
    # Omitted reviews are explicitly unreviewed, never successes or failures.
    missing = sorted(set(attempts) - seen)
    unclassified=[i['issue_id'] for i in report.get('issues',[]) if i.get('status')=='open' and i['issue_id'] not in assignments]
    summary = {'case_count': added, 'scored_case_count': scored, 'unreviewed_issue_ids': missing,
               'unclassified_issue_ids':unclassified,'problem_type_count':len(index['catalog']['problem']),
               'method_type_count':len(index['catalog']['method']),
               'mode': index['mode'], 'protocol': VERSION}
    index['processed'][report_key] = summary; index['revision'] += 1
    state['repair_experience'] = index
    return {'status': 'recorded', **summary}


def _recommendations_v1(state, rows, *, include_nonpositive=False):
    """Attach solutions without touching issue ordering, scores or membership."""
    if state.get('repair_experience', {}).get('mode') != 'suggest':return rows
    index = state['repair_experience']; out = deepcopy(rows)
    for row in out:
        members=row.get('member_issue_ids', [row['issue_id']])
        profiles = [index['issue_profiles'].get(i) for i in members]
        from native3d.verifier.ranking.single_issue_eval import active as single_active
        if single_active(state):
            # Removing per-candidate VLM applicability must not reuse stale facts.
            profiles=[{**p,'facts':_facts(state,state.get('issues',{}).get(i,{}).get('objects',[]))}
                      if p else None for i,p in zip(members,profiles)]
        profiles = [p for p in profiles if p and p.get('problem_type_id')]
        if not profiles or len({p['problem_type_id'] for p in profiles}) != 1:
            row['solution_experience'] = {'status': 'no_verified_solution'};continue
        pid = profiles[0]['problem_type_id']; groups = {}
        for case in index['cases'].values():
            if case['problem_type_id'] != pid or case['weight'] <= 0 or case.get('method_type_id') not in index['catalog']['method']:continue
            if state.get('repair_packet_protocol')=='explicit_repair_v2':
                from native3d.advisor.recommendation.packets import cross_issue_allowed
                if not cross_issue_allowed(state,case,row.get('member_issue_ids',[row['issue_id']])):continue
            conditions = case['conditions']
            if any(not all(p['facts'].get(k) is not None and p['facts'].get(k) == v for k, v in conditions.items()) for p in profiles):continue
            key = (case['method_type_id'], fingerprint(conditions))
            group = groups.setdefault(key, {'weighted': 0., 'weight': 0., 'cases': [], 'conditions': {}, 'outcomes': {}})
            if state.get('recommendation_closure',{}).get('enabled'):
                from native3d.advisor.recommendation.closure import related_ids, failure_key
                canonical=min(related_ids(state,{'issue_id':case['issue_id']}))
                vote_key=(canonical,failure_key(state,case))
                group.setdefault('observations',{}).setdefault(vote_key,[]).append(case)
                group['conditions'].update(conditions)
                continue
            group['weighted'] += case['weight'] * case.get('effect_value',VALUES[case['outcome']]);group['weight'] += case['weight']
            group['cases'].append(case['case_id']);group['conditions'].update(conditions)
            group['outcomes'][case['outcome']] = group['outcomes'].get(case['outcome'], 0) + 1
        choices = []
        for (mid,_), group in groups.items():
            for repeated in group.get('observations',{}).values():
                if len({(c['outcome'],c.get('effect_value',VALUES[c['outcome']])) for c in repeated})!=1:
                    group['conflicting_intervals']=group.get('conflicting_intervals',0)+1
                    continue
                c=sorted(repeated,key=lambda c:(-c['weight'],c['case_id']))[0]
                group['weighted']+=c['weight']*c.get('effect_value',VALUES[c['outcome']]);group['weight']+=c['weight']
                group['cases'].append(c['case_id']);group['outcomes'][c['outcome']]=group['outcomes'].get(c['outcome'],0)+1
            score = group['weighted'] / (2 + group['weight'])
            if not group['cases'] or (score <= 0 and not include_nonpositive):continue
            method = index['catalog']['method'][mid]
            choices.append({'method_type_id': mid, 'method': method['name'], 'boundary': method['boundary'],
                'score': round(score, 6), 'valid_cases': len(group['cases']), 'outcomes': group['outcomes'],
                'conditions': group['conditions'], 'case_refs': group['cases'][:2],
                'conflicting_intervals_excluded':group.get('conflicting_intervals',0),
                'limitation': 'Current run only; observational evidence, not a success probability.'})
        choices.sort(key=lambda x: (-x['score'], -x['valid_cases'], x['method_type_id'],fingerprint(x['conditions'])))
        unique=[]
        for choice in choices:
            if not any(c['method_type_id']==choice['method_type_id'] for c in unique):unique.append(choice)
        choices=unique
        row['solution_experience'] = {'status': 'available' if choices else 'no_verified_solution',
            'problem_type_id': pid, 'preferred': choices[0] if choices else None, 'alternative': choices[1] if len(choices) > 1 else None}
        if include_nonpositive:
            row['solution_experience']['methods'] = choices
    return out


def commit(state, report, context):
    if context and context.get('protocol')=='explicit_repair_v2':
        from native3d.advisor.recommendation.packets import commit as commit_packets
        return commit_packets(state,report,context,_commit_v1)
    return _commit_v1(state,report,context)


def recommendations(state, rows):
    from native3d.advisor.recommendation.packets import enabled as packets_enabled,attach_advice
    if packets_enabled(state) and state.get('repair_experience',{}).get('mode')=='suggest':
        return attach_advice(state,rows)
    return _recommendations_v1(state,rows)
