"""Small, model-classified repair scope; never classify defects by keywords."""
from copy import deepcopy

VERSION = 'major_errors_only_v4'
CLASSES = ('structural_error', 'major_appearance_error', 'cosmetic_detail')
PROMPT = ''' Repair scope is major_errors_only. Report structural_error for clear
major geometry, pose, facing, missing/count/identity, shell or evidenced projection
errors; major_appearance_error for a wrong overall material/color or defining
pattern (e.g. absent blackboard equations, wrong rug color blocks, opaque glass).
Omit cosmetic_detail: finer wood grain, weathering, plaster relief, scratches,
roughness, minor color/reflection tweaks, individual formulas or stochastic leaves.
Regular versus irregular stone/brick joints, paving randomness, small chips and
surface relief are cosmetic even when implemented as mesh geometry. Do not label
them structural_error. Wrong floor material category or defining pattern identity
can be major; "stone paving should look less regular" cannot. Missing a tiny
attached accessory or slight internal prop rearrangement alone is not a major
identity/count error. Fused small props cannot be independently pose-repaired.
Judge recognizable form/function/layout/defining content, not a fixed area ratio;
Check principal hosts' relative size, tabletop extents and corner/wall junctions,
important support continuity and conspicuous missing prop groups before surface
details. Do not assume an empty corner is correct because all host IDs exist.
Report blackboard content on the blackboard, not bundled into a wall finding.
enlarged crops do not make a detail important. Never append polish to a real defect.
Unknown evidence stays review. No quota must be filled.'''

def enabled(config):
    return config.get('compact', {}).get('repair_scope') == 'major_errors_only'

def tier(row):
    return 1 if row.get('repair_class') == 'major_appearance_error' else 0

def schema(base):
    out = deepcopy(base)
    f = out['properties']['findings']['items']
    f['properties']['repair_class'] = {'enum': list(CLASSES)}
    if 'repair_class' not in f['required']: f['required'].append('repair_class')
    return out

def filter_result(result):
    out = deepcopy(result)
    out['findings'] = [f for f in out.get('findings', []) if f.get('repair_class') != 'cosmetic_detail']
    return out

def review_schema(ids):
    fields = {'candidate_id': {'enum': ids or ['none']}, 'repair_class': {'enum': list(CLASSES)},
              'repair_target': {'type': ['string', 'null'], 'maxLength': 180}}
    return {'type': 'array', 'maxItems': len(ids), 'items': {'type': 'object',
        'properties': fields, 'required': list(fields), 'additionalProperties': False}}

def adjudicate(observers, graph, *, binary=False):
    """Use existing global review, then filter BEFORE grouping or quota truncation."""
    from .issue_groups import classify
    out = deepcopy(observers)
    decisions = out.get('visual_global', {}).get('repair_scope_review', [])
    counts = {}
    for d in decisions: counts[d['candidate_id']] = counts.get(d['candidate_id'], 0) + 1
    by_id = {d['candidate_id']: d for d in decisions if counts[d['candidate_id']] == 1}
    for role, result in out.items():
        kept = []
        for f in result.get('findings', []):
            cat, aspect = classify(f, graph)
            subject = 'global' if cat == 'global' else next(iter(f.get('objects', [])), '')
            key = subject + ':' + cat + (':' + aspect if cat == 'global' else '')
            decision = by_id.get(key) if role != 'visual_global' else None
            if decision:
                f['repair_class'] = decision['repair_class']
                if decision.get('repair_target'):
                    f['reference_observation'] = 'Reference/current major discrepancy'
                    f['current_observation'] = decision['repair_target']
            elif role != 'visual_global':
                # Missing/duplicated scope review is uncertainty, never permission
                # to repair an unreviewed local claim.
                f['actionability'] = 'repair' if binary else 'review'
            if f.get('repair_class') in CLASSES[:2]: kept.append(f)
        result['findings'] = kept
    return out
