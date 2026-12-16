"""World-AABB intersection volume orders mesh-supported collision candidates.

The box volume is a priority proxy, never an exact mesh intersection volume or
proof of collision. Intent relations are not a collision exemption. No passive
observation count or review-rotation preference precedes collision magnitude.
"""
from copy import deepcopy
import math
from .compact_policy import priority
from .repair_scope import tier
from .issue_groups import numeric_magnitude

def overlap_metric(objects, assets):
    if len(objects) != 2: return None
    pair = [assets.get(i, {}) for i in objects]
    try:
        bounds = [[a['bbox_min'], a['bbox_max']] for a in pair]
        if any(len(v) != 3 or any(not math.isfinite(float(x)) for x in v) for b in bounds for v in b): return None
        if any(b[1][j] < b[0][j] for b in bounds for j in range(3)): return None
        dimensions = [max(0., min(b[1][j] for b in bounds)-max(b[0][j] for b in bounds)) for j in range(3)]
        return {'bbox_overlap_volume_m3': math.prod(dimensions), 'bbox_overlap_dimensions_m': dimensions,
                'bbox_priority_basis': 'world_aabb_intersection_not_mesh_volume'}
    except (KeyError, TypeError, ValueError): return None

def mesh_supported(row):
    m = row.get('measurement', {})
    return (row.get('kind') == 'physics_penetration' and m.get('penetration_lower_bound_m', 0) > 0
            and (bool(m.get('witnesses')) or m.get('status') == 'confirmed'))

def numeric_candidates(ledger, rows, assets, limit=2):
    eligible = []
    for raw in rows:
        if raw.get('status', 'open') != 'open' or raw.get('actionability', 'repair') != 'repair': continue
        row = deepcopy(raw); row.update(priority(ledger, row))
        if row['priority_score'] <= 0: continue
        metric = overlap_metric(row.get('objects', []), assets) if mesh_supported(row) else None
        if metric: row.setdefault('measurement', {}).update(metric)
        eligible.append(row)
    def rank(row):
        m = row.get('measurement', {}); volume = m.get('bbox_overlap_volume_m3')
        supported = mesh_supported(row) and volume is not None
        return (0 if row.get('severity') == 'critical' else 1,
                0 if supported else 1, -numeric_magnitude(row, assets) if supported else -row['priority_score'],
                -float(m.get('penetration_lower_bound_m', 0) or 0), row['issue_id'])
    grouped = {}
    for row in sorted(eligible, key=rank):
        grouped.setdefault(row['repair_goal_id'], row)
    ordered=list(grouped.values());chosen=ordered[:limit]
    # A supported orientation finding must reach the common impact judge.
    # Diagnostics never enter here; critical physics candidates keep precedence.
    geometry=next((r for r in ordered if r.get('kind','').startswith('geometry3d_')),None)
    if limit>=2 and geometry and not any(r.get('kind','').startswith('geometry3d_') for r in chosen):
        replace=next((i for i in range(len(chosen)-1,-1,-1) if chosen[i].get('severity')!='critical'),None)
        if replace is not None:chosen[replace]=geometry
    return chosen

def recommendations(ledger, rows, visual_limit=3, numeric_limit=2):
    """Distinct actionable recommendations with separate visual/numeric quotas."""
    eligible = []
    for raw in rows:
        if raw.get('status', 'open') != 'open' or raw.get('actionability', 'repair') != 'repair': continue
        row = deepcopy(raw); row.update(priority(ledger, row))
        if row['priority_score'] > 0: eligible.append(row)
    out = []; counts = {'visual': 0, 'numeric': 0}; seen = set()
    for row in sorted(eligible, key=lambda r: (tier(r), -r['priority_score'], r['issue_id'])):
        branch = 'visual' if row.get('kind', '').startswith('visual') else 'numeric'
        budget = visual_limit if branch == 'visual' else numeric_limit
        group = row.get('display_group_id') or row['repair_goal_id']
        if counts[branch] >= budget or group in seen: continue
        row['recommendation_branch'] = branch
        out.append(row); counts[branch] += 1; seen.add(group)
    return out


def workset(ledger, visual, numeric, assets, config):
    cfg = config.get('compact', {})
    nv, nn = int(cfg.get('visual_candidates', 3)), int(cfg.get('numeric_candidates', 2))
    if not 1 <= nv <= 12 or not 1 <= nn <= 12: raise ValueError('Invalid compact candidate budget')
    if any(r.get('display_group_id') for r in visual+numeric):
        # Group first, then truncate: repeated observers cannot crowd out another asset.
        pool = recommendations(ledger, visual+numeric, nv, nn)
        ids = {r['issue_id'] for r in pool}
        return pool, {'protocol': 'grouped_visual_numeric_quotas_v2', 'visual_budget': nv, 'numeric_budget': nn,
            'visual_ids': [r['issue_id'] for r in pool if r['kind'].startswith('visual')],
            'numeric_ids': [r['issue_id'] for r in pool if not r['kind'].startswith('visual')],
            'unselected_ids': [r['issue_id'] for r in visual+numeric if r['issue_id'] not in ids],
            'unselected_is_not_uncertain_or_passed': True}
    chosen_visual = {}
    for raw in visual:
        if raw.get('status', 'open') != 'open' or raw.get('actionability', 'repair') != 'repair': continue
        row = deepcopy(raw); row.update(priority(ledger, row))
        if row['priority_score'] <= 0: continue
        gid = row['repair_goal_id']
        if gid not in chosen_visual or row['priority_score'] > chosen_visual[gid]['priority_score']: chosen_visual[gid] = row
    vv = sorted(chosen_visual.values(), key=lambda r: (tier(r), -r['priority_score'], r['issue_id']))[:nv]
    nnrows = numeric_candidates(ledger, numeric, assets, nn)
    ids = {r['issue_id'] for r in vv+nnrows}
    return vv+nnrows, {'protocol': 'bbox_volume_4v2n_v1', 'visual_budget': nv, 'numeric_budget': nn,
        'visual_ids': [r['issue_id'] for r in vv], 'numeric_ids': [r['issue_id'] for r in nnrows],
        'numeric_priority': [{'issue_id': r['issue_id'], 'objects': r['objects'],
            'bbox_overlap_volume_m3': r.get('measurement', {}).get('bbox_overlap_volume_m3')} for r in nnrows],
        'unselected_ids': [r['issue_id'] for r in visual+numeric if r['issue_id'] not in ids],
        'unselected_is_not_uncertain_or_passed': True}
