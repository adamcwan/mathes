"""One service-owned score for parallel selection and public context."""
import math
from . import advisor_bank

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
