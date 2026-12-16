"""Issue priorities and repair utility estimates."""

from copy import deepcopy
import math
import time
from pathlib import Path

from native3d.runtime.storage import read, write
from native3d.advisor import bank as advisor_bank


PROTOCOL='expected_net_gain_v1'
SCALE='normalized_scene_quality_delta_v1'
ESTIMATE_FILE='memory/verifier/repair_priority_estimates.json'


def _number(value,minimum=None,maximum=None):
    return (not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
            and (minimum is None or value>=minimum) and (maximum is None or value<=maximum))


def initial(config=None):
    config=config or {}
    if not isinstance(config,dict) or config.get('mode','off') not in ('off','shadow'):
        return {'protocol':PROTOCOL,'mode':'off','error':'Unsupported optional priority mode; original ranking retained.'}
    result={'protocol':PROTOCOL,'mode':config.get('mode','off'),'quality_scale':SCALE,
            'time_price_per_second':config.get('time_price_per_second'),
            'credit_price':config.get('credit_price')}
    for k in ('time_price_per_second','credit_price'):
        if result[k] is not None and not _number(result[k],0):
            result.update(mode='off',error='Invalid resource price; original ranking retained.')
    return result


def _select(rows,baseline,limit):
    """Original severity, critical and branch-coverage gates, shadow order only."""
    if limit is None:return rows
    chosen=[r for r in rows if r.get('severity')=='critical']
    for tier in ('major','minor','info'):
        pool=[r for r in rows if r.get('severity')==tier]
        if len(chosen)>=limit:break
        covered={b for r in chosen for b in r.get('source_branches',[])}
        # Keep legacy branch allocation; utility must not invent a new quota.
        original=[r for r in baseline if r.get('severity')==tier]
        other=['geometry3d','physics','semantic']
        other.sort(key=lambda b:-max((r['priority_score'] for r in original if b in r.get('source_branches',[])),default=-1))
        for branch in ['visual']+other:
            if len(chosen)>=limit:break
            if branch in covered:continue
            candidate=next((r for r in pool if branch in r.get('source_branches',[]) and r not in chosen),None)
            if candidate:
                chosen.append(candidate);covered.update(candidate.get('source_branches',[]))
        for row in pool:
            if len(chosen)>=limit:break
            if row not in chosen:chosen.append(row)
    return chosen


def evaluate(state,report,baseline_rows,document=None,limit=3):
    """Pure calculation. baseline_rows and both authoritative memories are untouched.

    delta_Q includes improvement, failure, false-positive and regression effects.
    Utility = E[delta_Q] - time_price * E[seconds] - credit_price * E[credits].
    Prices are explicit preference parameters, NOT learned probabilities.
    """
    rows=deepcopy(baseline_rows);config=state.get('repair_priority',initial())
    base=_select(rows,rows,limit)
    output={'protocol':PROTOCOL,'mode':config.get('mode','off'),'applied':False,
        'actual_ranking_policy':state.get('recommendation_policy','native_v2'),
        'baseline_issue_ids':[r['issue_id'] for r in base],
        'shadow_issue_ids':[r['issue_id'] for r in base],'scored_issue_count':0,
        'formula':'E[delta_Q] - lambda_time*E[seconds] - lambda_credit*E[credits]',
        'prices':{k:config.get(k) for k in ('time_price_per_second','credit_price')},
        'quality_scale':SCALE,'issues':[],'input_errors':[]}
    if config.get('mode')!='shadow':output['status']='off';return output
    if (report.get('stale') or report.get('status') not in ('completed','partial') or
        report.get('verified_version')!=state.get('version')):
        output.update(status='skipped',reason='stale_or_failed_verification');return output
    if document is None:
        output.update(status='unscored',reason='missing_estimates');return output
    if (not isinstance(document,dict) or not isinstance(report.get('snapshot'),dict) or
        not report.get('snapshot') or not state.get('scene_sha256') or document.get('protocol')!=PROTOCOL or
        document.get('quality_scale')!=SCALE or document.get('snapshot')!=report.get('snapshot') or
        document.get('scene_sha256')!=state.get('scene_sha256')):
        output.update(status='unscored',reason='incompatible_or_stale_estimates');return output
    estimates=document.get('estimates')
    if not isinstance(estimates,list) or len(estimates)>256:
        output.update(status='unscored',reason='invalid_or_oversized_estimates');return output
    if any(config.get(k) is None for k in ('time_price_per_second','credit_price')):
        output.update(status='unscored',reason='resource_prices_not_configured');return output
    if any(not _number(config[k],0) for k in ('time_price_per_second','credit_price')):
        output.update(status='unscored',reason='invalid_resource_prices');return output
    allowed={'estimate_id','issue_ids','method_id','method','expected_quality_delta',
        'delta_includes_regression','expected_seconds','expected_credits','basis','basis_ref','conditions'}
    valid=[];seen=set()
    for n,e in enumerate(estimates):
        try:
            if not isinstance(e,dict) or set(e)-allowed:raise ValueError('Unsupported estimate fields')
            eid=e.get('estimate_id');method=e.get('method_id');ids=e.get('issue_ids')
            if not isinstance(eid,str) or not 0<len(eid)<=100 or eid in seen:raise ValueError('Invalid/duplicate estimate_id')
            seen.add(eid)
            if not isinstance(method,str) or not 0<len(method)<=100:raise ValueError('Missing method_id')
            if not isinstance(e.get('method'),str) or not 0<len(e['method'])<=240:raise ValueError('Missing short method description')
            if not isinstance(ids,list) or not 0<len(ids)<=100 or any(not isinstance(i,str) or not 0<len(i)<=100 for i in ids) or len(set(ids))!=len(ids):raise ValueError('Invalid issue_ids')
            if e.get('basis') not in ('prior','observed','calibrated_model') or not isinstance(e.get('basis_ref'),str) or not 0<len(e['basis_ref'])<=500:raise ValueError('Missing explicit estimate provenance')
            if e.get('delta_includes_regression') is not True:raise ValueError('Quality delta must include regression/false-positive risk')
            if not _number(e.get('expected_quality_delta'),-1,1):raise ValueError('Missing comparable signed quality delta')
            if not _number(e.get('expected_seconds'),0) or not _number(e.get('expected_credits'),0):raise ValueError('Missing explicit cost estimate; tokens are not credits')
            conditions=e.get('conditions',{})
            if not isinstance(conditions,dict):raise ValueError('Invalid applicability conditions')
            utility=e['expected_quality_delta']-config['time_price_per_second']*e['expected_seconds']-config['credit_price']*e['expected_credits']
            if not math.isfinite(utility):raise ValueError('Non-finite utility')
            valid.append({**e,'utility':utility})
        except ValueError as exc:output['input_errors'].append({'index':n,'reason':str(exc)})
    scores={}
    from native3d.advisor.experience.history import _facts
    for row in rows:
        members=set(row.get('member_issue_ids') or [row['issue_id']])
        facts=_facts(state,row.get('objects',[]))
        matches=[e for e in valid if set(e['issue_ids'])==members and
            all(k in facts and v is not None and facts[k] is not None and facts[k]==v for k,v in e.get('conditions',{}).items())]
        matches.sort(key=lambda e:(-e['utility'],e['method_id'],e['estimate_id']))
        if not matches:
            output['issues'].append({'issue_id':row['issue_id'],'status':'unknown','reason':'no_complete_applicable_group_estimate'});continue
        best=matches[0];scores[row['issue_id']]=best['utility']
        output['issues'].append({'issue_id':row['issue_id'],'status':'scored','member_issue_ids':sorted(members),
            'method_id':best['method_id'],'method':best['method'],'utility':best['utility'],
            'expected_quality_delta':best['expected_quality_delta'],'expected_seconds':best['expected_seconds'],
            'expected_credits':best['expected_credits'],'basis':best['basis'],'basis_ref':best['basis_ref'],
            'positive_net_value':best['utility']>0,'estimate_id':best['estimate_id'],
            'conditions':best.get('conditions',{}),'calibration':'not_established' if best['basis']=='prior' else 'source_claim_only'})
    # Conservative proposal: unknown positions and critical order remain fixed.
    # Reorder only scored slots with identical severity AND branch membership.
    groups={}
    for j,row in enumerate(rows):
        if row.get('severity')=='critical' or row['issue_id'] not in scores:continue
        groups.setdefault((row.get('severity'),tuple(sorted(row.get('source_branches',[])))),[]).append(j)
    for positions in groups.values():
        ordered=sorted((rows[j] for j in positions),key=lambda r:(-scores[r['issue_id']],r['issue_id']))
        for j,row in zip(positions,ordered):rows[j]=row
    output.update(status='computed' if scores else 'unscored',scored_issue_count=len(scores),
        shadow_issue_ids=[r['issue_id'] for r in _select(rows,baseline_rows,limit)])
    return output


def record(root,state,report):
    """Best-effort local sidecar only; caller never uses it to mutate selection."""
    if state.get('repair_priority',{}).get('mode')!='shadow':return None
    start=time.monotonic();root=Path(root).resolve()
    try:
        from native3d.advisor.recommendation.selection import recommendations
        attempts=lambda i:sum(bool({i['issue_id'],*i.get('aliases',[])}.intersection(e.get('addresses_issue_ids',[]))) for e in state.get('events',[]))
        rows=recommendations(state,list(state.get('issues',{}).values()),attempts,limit=None,basic=True)
        path=(root/ESTIMATE_FILE).resolve();path.relative_to(root)
        if path.exists() and path.stat().st_size>256*1024:raise ValueError('Optional estimate file exceeds 256 KiB')
        result=evaluate(state,report,rows,read(path))
        result.update(verification_id=report['verification_id'],verified_version=report['verified_version'],
                      local_seconds=time.monotonic()-start)
        target=root/'verifications'/report['verification_id']/'repair_priority_shadow.json'
        write(target,result)
        return {'status':result['status'],'path':str(target),'applied':False,'scored_issue_count':result['scored_issue_count']}
    except Exception as exc:
        return {'status':'unavailable','reason':str(exc)[:240],'applied':False}


FOCUS_KEY = 'verify-focus-geometry_pose'


def configure(ledger, verification):
    parallel=verification.get('parallel',{})
    value=parallel.get('recommendation_decay',{})
    weight=value.get('weight',10)
    if type(weight) not in (int,float) or not math.isfinite(weight) or weight<0:
        raise ValueError('recommendation_decay.weight must be finite and nonnegative')
    ledger['recommendation_decay']={'enabled':bool(value.get('enabled',False)),'weight':weight}
    focus=parallel.get(FOCUS_KEY,False)
    if type(focus) is not bool:
        raise ValueError(FOCUS_KEY+' must be a boolean')
    ledger[FOCUS_KEY]=focus


def enabled(ledger):
    return bool(ledger.get('recommendation_decay',{}).get('enabled',False))


def ranking_enabled(ledger):
    return enabled(ledger) or ledger.get(FOCUS_KEY,False)


def version(ledger):
    base='parallel_v1:severity_minus_attempts' if enabled(ledger) else 'parallel_v1:severity'
    return base+':'+FOCUS_KEY if ledger.get(FOCUS_KEY,False) else base


def focus_scope(row):
    objects=set(row.get('objects') or [])
    family=row.get('family')
    if not objects and (family in ('camera','lighting') or row.get('subtype')=='background_structure'
                        or (family=='appearance_geometry' and row.get('category')=='global')):
        return 'global'
    if len(objects)==1 and family=='appearance_geometry':
        return 'single_asset_appearance_geometry'
    return None


# Explicit impact classes replace the broad legacy focus discount for graded rows.
IMPACT_MULTIPLIERS = {'primary': 1.0, 'moderate': 0.8, 'secondary': 0.6, 'observe': 0.0}


def eligible(row):
    return row.get('global_decision') == 'keep' and row.get('repair_eligible', True) and row.get('impact_class') != 'observe'


def impact_multiplier(row, legacy_scope):
    grade = row.get('impact_class')
    if grade not in IMPACT_MULTIPLIERS:
        return 0.9 if legacy_scope else 1.0
    if grade == 'observe':
        return 0.0
    # A secondary part can have a real structural failure. The model has
    # already graded the extent of that failure in the severity score.
    if (row.get('family') != 'appearance_geometry'
            or row.get('subtype') in ('structure', 'background_structure')
            or row.get('structure_check') or row.get('relation_checks')
            or 'visual_plausibility' in row.get('source_modules', ())):
        return 1.0
    return IMPACT_MULTIPLIERS[grade]


def priority(ledger,row):
    severity=row.get('severity_score',row.get('measurement',{}).get('current_impact_score',0)) or 0
    weight=ledger.get('recommendation_decay',{}).get('weight',10) if enabled(ledger) else 0
    result=advisor_bank.priority(ledger,{**row,'impact_score':severity},attempt_weight=weight)
    scope=focus_scope(row) if ledger.get(FOCUS_KEY,False) else None
    grade = row.get('impact_class')
    multiplier = impact_multiplier(row, scope)
    if grade in IMPACT_MULTIPLIERS:
        scope = 'impact_class:' + grade
    before_focus=result['priority_score']
    result.update(severity_score=result['impact_score'],decay_weight=weight,
                  attempt_penalty=weight*result['attempt_count'],ranking_version=version(ledger) + (':graded' if grade in IMPACT_MULTIPLIERS else ''),
                  priority_before_focus=before_focus,focus_multiplier=multiplier,focus_scope=scope,
                  priority_score=before_focus*multiplier)
    return result


def rank(row):
    return (-row['priority_score'],-row['severity_score'],row['issue_id'])
