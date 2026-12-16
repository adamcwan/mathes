"""Run-local Mathes ledger. Instance identity, taxonomy and evidence are separate."""
from copy import deepcopy
import json
import math
import random
from native3d.verifier.compact_policy import key, VALUES

MODE = 'mathes_v1'


def enabled(config):
    mode = config.get('compact', {}).get('advisor_mode', 'legacy')
    if mode not in ('legacy', MODE):
        raise ValueError('Unknown advisor_mode: '+str(mode))
    return mode == MODE


def effective_config(config):
    cfg = deepcopy(config)
    if enabled(cfg):
        # Scope is independent of appendix ranking, and opt-in in the new mode.
        cfg['compact']['repair_scope'] = cfg['compact'].get('advisor_scope', 'all_errors')
    return cfg


def bank(ledger):
    return ledger.setdefault('advisor_bank', {'protocol': MODE, 'catalog_version': 0,
        'instances': {}, 'aliases': {}, 'attempts': {}, 'problem_types': {},
        'strategy_types': {}, 'embeddings': {}, 'reviews': {}, 'samples': {}, 'conflicts': []})


def signature(row):
    m = row.get('measurement', {})
    return [sorted(row.get('objects', [])), sorted(row.get('context_objects', [])),
            row.get('category'), row.get('aspect'), row.get('kind'),
            m.get('condition_key') or m.get('finding_key') or row['issue_id']]


def identify(ledger, row):
    if ledger.get('problem_policy')=='hierarchical_v1':
        from native3d.verifier.ranking.hierarchical_issues import bind
        return bind(ledger,row)
    b = bank(ledger); sig = signature(row)
    proposed = 'I'+key(sig)
    alias = row.get('same_as')
    alias = b['aliases'].get(alias, alias)
    prior = b['instances'].get(alias, {})
    # Global may resolve wording changes, but cannot alias another asset/relation.
    confirmed_alias = prior and prior['signature'][:5] == sig[:5]
    if prior and row.get('_inline_identity') and sig[2]=='asset_appearance':
        # Explicit global same-condition review may ignore incidental backdrop
        # for one asset's appearance; relational/physical pair identity cannot.
        confirmed_alias=(prior['signature'][0]==sig[0] and prior['signature'][2:5]==sig[2:5])
    if confirmed_alias:
        proposed = alias
    existing = b['aliases'].get(row['issue_id'])
    if existing and not confirmed_alias and b['instances'][existing]['signature'] == sig:
        proposed = existing
    if confirmed_alias and existing and existing != proposed:
        merge_instance(b,existing,proposed)
    instance = b['instances'].setdefault(proposed, {'issue_instance_id': proposed,
        'signature': sig, 'problem_type_id': None, 'classification_status': 'pending'})
    if not instance.get('type_description') and row.get('description'):
        instance['type_description']=row['description']
    instance.update(issue_id=row['issue_id'], objects=row.get('objects', []),
        category=row.get('category'), aspect=row.get('aspect'),
        condition=row.get('description', ''), condition_key=sig[-1],
        reference=row.get('measurement', {}).get('reference_observation', ''))
    b['aliases'][row['issue_id']] = proposed
    row.update(issue_instance_id=proposed, problem_type_id=instance['problem_type_id'])
    return proposed


def merge_instance(b,source,target):
    """Only an explicit global same-condition link merges counts, never types."""
    b.setdefault('identity_merges',[]).append({'from':source,'to':target})
    b['instances'][source]['redirect_to']=target
    for alias,value in list(b['aliases'].items()):
        if value==source:b['aliases'][alias]=target
    b['aliases'][source]=target
    for cid,case in list(b['attempts'].items()):
        if case['issue_instance_id'] != source:continue
        b.setdefault('identity_history',{})[cid]=deepcopy(case)
        case=deepcopy(case);case['issue_instance_id']=target
        new_id='C'+key([case['attempt_id'],target]);case['case_id']=new_id
        old=b['attempts'].get(new_id)
        if old and (old['effect_score'],old['outcome']) != (case['effect_score'],case['outcome']):
            old['identity_effect_conflict']=True
            b['conflicts'].append({'case_id':new_id,'source_case_id':cid,'reason':'Merged identity has conflicting effects'})
        if not old:b['attempts'][new_id]=case
        del b['attempts'][cid]


def identify_many(ledger, rows):
    by_id={r['issue_id']:r for r in rows};done=set()
    def visit(row,active):
        iid=row['issue_id']
        if iid in done:return
        target=row.get('same_as')
        if target in by_id and target not in active:visit(by_id[target],active|{iid})
        identify(ledger,row);done.add(iid)
    for row in rows:visit(row,set())
    for row in rows:row['issue_instance_id']=bank(ledger)['aliases'][row['issue_id']]


def attempt_id(attempt, interval):
    return str(attempt.get('attempt_id') or ('A'+key([
        attempt.get('event_ids') or interval, attempt.get('before_sha256'),
        attempt.get('after_sha256'), attempt.get('issue_ids') or [attempt.get('issue_id')],
        attempt.get('actual_operation') or attempt.get('method') or attempt.get('methods')])) )


def record(ledger, interval, attempts, effects, history=()):
    b = bank(ledger)
    for row in history:
        if row['issue_id'] not in b['aliases']:
            identify(ledger, deepcopy(row))
    results = []
    for attempt in attempts:
        aid = attempt_id(attempt, interval)
        ids = attempt.get('issue_ids') or [attempt.get('issue_id')]
        operation = attempt.get('actual_operation') or attempt.get('method') or '; '.join(
            m.get('method', '') for m in attempt.get('methods', []))
        status = attempt.get('execution_status', 'executed' if operation else 'unknown')
        if attempt.get('execution_failed'): status = 'failed'
        executed = status in ('executed', 'completed', 'succeeded', 'partial') and bool(operation)
        for iid in filter(None, ids):
            instance = b['aliases'].get(iid)
            if instance is None:
                instance = identify(ledger, {'issue_id': iid, 'description': '', 'objects': []})
            cid = 'C'+key([aid, instance])
            matches = [e for e in effects if e.get('issue_id') == iid and
                       e.get('attempt_id', aid) == aid]
            # An interval-only vote cannot be credited separately to several edits.
            ambiguous = sum(iid in (a.get('issue_ids') or [a.get('issue_id')]) for a in attempts) > 1
            matches = [e for e in matches if not ambiguous or e.get('attempt_id') == aid]
            observation = matches[0] if len(matches) == 1 else {}
            outcome = observation.get('outcome', 'unknown')
            if outcome not in VALUES: outcome = 'unknown'
            score = observation.get('effect_score', VALUES[outcome])
            if type(score) not in (int, float) or not math.isfinite(score) or not -1 <= score <= 1:
                score = None
            if outcome == 'unknown' or outcome == 'not_executed' or not executed: score = None
            if b.get('mechanism_protocol') == 'mechanism_v2':
                # New history requires an explicit continuous model assessment;
                # legacy categorical votes cannot silently become new evidence.
                if status == 'not_executed' or observation.get('reason') == 'NOT_EXECUTED':
                    score = None; outcome = 'not_executed'
                elif ('effect_score' not in observation or not observation.get('evidence_refs') or
                    (outcome in ('resolved','improved') and (score is None or score <= 0)) or
                    (outcome == 'unchanged' and score != 0) or
                    (outcome == 'regressed' and (score is None or score >= 0)) or not executed or
                    attempt.get('assessment_blocker')):
                    score = None; outcome = 'unknown'
            case = dict(case_id=cid, attempt_id=aid, issue_id=iid, issue_instance_id=instance,
                interval=interval, motivation=attempt.get('motivation'), actual_operation=deepcopy(operation),
                parameters=deepcopy(attempt.get('parameters', {})), execution_status=status,
                executed=executed, outcome=outcome, effect_score=score,
                score_source='global_continuous' if 'effect_score' in observation else 'legacy_discrete',
                reason=observation.get('reason', 'No unambiguous global assessment.'),
                evidence_refs=deepcopy(observation.get('evidence_refs', [])),
                before=attempt.get('before') or attempt.get('before_sha256'),
                after=attempt.get('after') or attempt.get('after_sha256'),
                event_ids=deepcopy(attempt.get('event_ids', [])),
                combined_method=len(attempt.get('methods', [])) > 1,
                strategy_type_id=None, classification_status='pending')
            if ledger.get('problem_policy')=='hierarchical_v1':
                case['target_scope']=deepcopy(attempt.get('target_scope',{}))
                case['effect_scope']=deepcopy(observation.get('target_scope') or case['target_scope'])
                case['effect_scope_status']='scoped' if case['target_scope'].get('subtype') not in (None,'legacy_unresolved') else 'unknown'
            if b.get('mechanism_protocol') == 'mechanism_v2':
                for field in ('mechanism','steps','preserve','source_refs','execution_ref','execution_provenance','record_source','proposal_ref','instance_ids','failure_reason','basis_refs','asset_replaced'):
                    if field in attempt: case[field] = deepcopy(attempt[field])
                case['combined_method'] = bool(attempt.get('combined') or case['combined_method'])
                if attempt.get('assessment_blocker'):
                    case['reason'] = attempt['assessment_blocker']
            old = b['attempts'].get(cid)
            if old:
                immutable = ('actual_operation', 'parameters', 'execution_status', 'before', 'after')
                if any(old.get(k) != case.get(k) for k in immutable):
                    conflict = {'case_id': cid, 'reason': 'attempt_id reused with different actual edit'}
                    if conflict not in b['conflicts']: b['conflicts'].append(conflict)
                elif old['outcome'] == 'unknown' and outcome != 'unknown':
                    for field in ('outcome','effect_score','score_source','reason','evidence_refs'):
                        old[field] = case[field]
                if not any(old.get(k) != case.get(k) for k in immutable) and not old.get('execution_ref') and case.get('execution_ref'):
                    for field in ('execution_ref', 'execution_provenance', 'source_refs'):
                        if field in case:
                            old[field] = deepcopy(case[field])
                    if old.get('classification_reason') == 'EXECUTION_UNCONFIRMED' and old.get('executed'):
                        old.update(classification_status='pending', classification_reason=None)
                case = old
            else: b['attempts'][cid] = case
            results.append(deepcopy(case))
    return results


def priority(ledger, row, *, attempt_weight=8):
    b = bank(ledger); iid = row.get('issue_instance_id') or identify(ledger, row)
    while b['instances'][iid].get('redirect_to'):iid=b['instances'][iid]['redirect_to']
    t = len({c['attempt_id'] for c in b['attempts'].values()
             if c['issue_instance_id'] == iid and c['executed']})
    s = row.get('impact_score', row.get('measurement', {}).get('current_impact_score',
        {'critical':100, 'major':60, 'minor':25, 'info':5}.get(row.get('severity'), 0)))
    s = float(s) if type(s) in (int, float) and math.isfinite(s) else 0.
    s = min(100., max(0., s))
    return dict(issue_instance_id=iid, problem_type_id=b['instances'][iid]['problem_type_id'],
                impact_score=s, attempt_count=t, priority_score=max(0., s-attempt_weight*t), ranking_version=MODE)


def rank(ledger, rows):
    for r in rows:
        r.update(priority(ledger, r))
        if r.get('advisor_rating_status')=='unassessable':
            r.update(impact_score=None,priority_score=None)
            r.setdefault('measurement',{})['current_impact_score']=None
    eligible = [r for r in rows if r.get('actionability', 'repair') == 'repair'
                and r.get('advisor_rating_status')!='unassessable'
                and r.get('status', 'open') == 'open' and r['priority_score'] > 0]
    ordered = sorted(eligible, key=lambda r: (-r['priority_score'], r['issue_instance_id'], r['issue_id']))
    unique = {}
    for row in ordered: unique.setdefault(row['issue_instance_id'], row)
    return list(unique.values())[:6]


def import_legacy(ledger):
    """Import new/updated actual cases, never turn aggregate seed counters into edits."""
    b=bank(ledger)
    imported=b.setdefault('legacy_imports',{})
    for row in ledger.get('issues',{}).values():identify(ledger,deepcopy(row))
    for cid,c in ledger.get('cases',{}).items():
        if c.get('migrated') or not c.get('method'):continue
        fingerprint=key(c)
        if imported.get(cid)==fingerprint:continue
        iid=c.get('issue_id')
        if not iid:continue
        aid='legacy:'+cid
        records=record(ledger,c.get('interval',cid),[{'attempt_id':aid,'issue_ids':[iid],
            'method':c['method'],'execution_status':'executed' if c.get('executed') else 'failed'}],
            [{'attempt_id':aid,'issue_id':iid,'outcome':c.get('outcome','unknown'),
              'effect_score':c.get('effect_value'),'reason':c.get('reason','Imported global assessment')}])
        for item in records:
            saved=b['attempts'][item['case_id']]
            saved.update(source_case_id=cid,score_source='legacy_import',
                         identity_provenance='exact_recorded_issue_only; no category-wide attempt inheritance')
        imported[cid]=fingerprint
    b['legacy_imported']=True


def recent(ledger, row):
    fields=('case_id','attempt_id','issue_id','actual_operation','parameters','executed',
            'execution_status','outcome','effect_score','reason','evidence_refs','strategy_type_id')
    return [{k:deepcopy(c[k]) for k in fields if k in c} for c in bank(ledger)['attempts'].values()
            if c['issue_instance_id'] == row['issue_instance_id']][-4:]


def sample(ledger, row, interval, allowed_kinds=None, eligible_strategy_ids=None, selection_context=None):
    if not row.get('issue_instance_id'): identify(ledger,row)
    b = bank(ledger); sid = key([interval, row['issue_instance_id']])
    mechanism = b.get('mechanism_protocol') == 'mechanism_v2'
    if not mechanism and sid in b['samples']: return deepcopy(b['samples'][sid])
    pid = b['instances'][row['issue_instance_id']]['problem_type_id']
    options = []
    if pid:
        for tid, definition in sorted(b['strategy_types'].items()):
            unified_regeneration=tid=='S_whole_asset_regeneration_v3' and definition.get('version')=='strategy_unified_v3'
            if eligible_strategy_ids is not None and tid not in eligible_strategy_ids: continue
            if definition.get('merged_into'): continue
            from native3d.advisor.policy import enabled
            autonomous=enabled(ledger)
            if not autonomous and not unified_regeneration and pid not in definition.get('problem_type_ids',[definition['problem_type_id']]): continue
            if mechanism and definition.get('protocol') != 'mechanism_v2': continue
            if definition['operation_kind'] == 'unknown': continue
            available_ops=definition.get('operation_kinds',[definition['operation_kind']])
            if allowed_kinds is not None and not set(available_ops).intersection(allowed_kinds): continue
            cases = [c for c in b['attempts'].values() if c.get('strategy_type_id') == tid
                     and c['executed'] and c['effect_score'] is not None
                     and not c.get('identity_effect_conflict')
                     and (eligible_strategy_ids is None or (c.get('classification_status')=='classified' and
                          c.get('strategy_policy_version')==definition.get('version')))
                     and (autonomous or unified_regeneration or b['instances'][c['issue_instance_id']]['problem_type_id'] == pid)]
            from native3d.advisor.experience.feedback import scores
            failure_scores=scores(ledger,row,tid,cases) if autonomous else []
            if not cases and not failure_scores: continue
            transfer_count=None
            if ledger.get('problem_policy')=='hierarchical_v1' or unified_regeneration:
                matching=[c for c in cases if c.get('effect_scope_status')=='scoped' and
                    b['instances'][c['issue_instance_id']]['problem_type_id']==pid and
                    c.get('target_scope',{}).get('subtype')==row.get('subtype')]
                transfer_count=len(cases)-len(matching)
                cases=matching
            if autonomous:
                from native3d.advisor.experience.feedback import utility_values
                values=utility_values(ledger,row,tid,cases)
            else:values=[c['effect_score'] for c in cases]
            options.append(dict(kind='historical', strategy_type_id=tid, label=definition['label'],
                operation_kind=next((op for op in available_ops if allowed_kinds is None or op in allowed_kinds),definition['operation_kind']), applicability=definition['boundary'],
                utility=sum(values)/len(values) if values else 0.,
                count=len(cases), examples=[{k:c[k] for k in ('case_id','actual_operation','parameters','effect_score')}
                                         for c in cases[-2:]]))
            if autonomous:options[-1].update(strategy_failure_samples=len(failure_scores),utility_sample_count=len(values))
            if transfer_count is not None:options[-1].update(transfer_sample_count=transfer_count,utility_scope=row.get('subtype'),utility_observed=bool(cases))
            if mechanism:
                options[-1]['template'] = {k: deepcopy(definition[k]) for k in
                    ('mechanism','requires','exclude','steps_template','slots','preserve','check','version')}
                options[-1]['template']['invariants_status'] = definition.get('invariants_status','recorded')
                if definition.get('variants'):
                    options[-1]['template']['variants']=deepcopy(definition['variants'])
                if definition.get('version') == 'strategy_unified_v3':
                    from native3d.advisor.strategy.identity import variant_statistics
                    sources=[c for c in b['attempts'].values() if c.get('strategy_type_id')==tid and
                        c.get('strategy_policy_version')==definition['version'] and c.get('classification_status')=='classified' and
                        (unified_regeneration or b['instances'][c['issue_instance_id']].get('problem_type_id')==pid)]
                    options[-1]['variant_statistics']=variant_statistics(sources)
    options.append(dict(kind='explore', strategy_type_id=None, utility=0., count=0))
    if mechanism:
        sid = key([interval, row['issue_instance_id'], b['catalog_version'], allowed_kinds, options]) if selection_context is None else key(
            [interval,row['issue_instance_id'],b['catalog_version'],allowed_kinds,options,selection_context])
        if sid in b['samples']: return deepcopy(b['samples'][sid])
    weights = [math.exp(o['utility']/.5) for o in options]; total = sum(weights)
    draw = random.Random(int(sid, 16)).random(); cumulative = 0.; chosen = options[-1]
    for option, weight in zip(options, weights):
        option['probability'] = weight/total
    for option in options:
        cumulative += option['probability']
        if draw < cumulative: chosen = option; break
    result = dict(sample_key=sid, catalog_version=b['catalog_version'], temperature=.5,
                  candidates=options, draw=draw, selected=deepcopy(chosen))
    if eligible_strategy_ids is not None:
        result['applicability_filtered']=True
        result['eligibility_context']=selection_context
    b['samples'][sid] = deepcopy(result)
    return result
