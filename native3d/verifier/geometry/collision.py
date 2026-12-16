"""Refresh collision measurements and prioritize supported overlaps."""

from copy import deepcopy
import math

from native3d.verifier.reporting import report_groups
from native3d.verifier.geometry.contact_metrics import separated_contact_rechecks
from native3d.verifier.compact_policy import priority
from native3d.advisor.recommendation.goals import tier
from native3d.verifier.ranking.issue_groups import numeric_magnitude


def pair_of(facet):
    m=facet.get('measurement',{})
    if m.get('a') and m.get('b'):return tuple(sorted((m['a'],m['b'])))
    return None


def valid_bounds(a):
    try:
        lo,hi=a['bbox_min'],a['bbox_max']
        return isinstance(lo,(list,tuple)) and isinstance(hi,(list,tuple)) and len(lo)==len(hi)==3 and all(math.isfinite(float(x)) for x in lo+hi) and all(lo[k]<=hi[k] for k in range(3))
    except (KeyError,TypeError,ValueError):return False


def separation(probe,pair):
    assets=probe.get('assets',{})
    for iid in pair:
        a=assets.get(iid,{})
        if not valid_bounds(a) or any(not valid_bounds(p) for p in a.get('parts',[])):return None
    proofs=separated_contact_rechecks(probe,[dict(issue_id='pair',kind='physics_penetration',objects=list(pair))])
    return proofs[0] if proofs else None


def current_raw(raw,scene_sha):
    """Stamp only physical pair facts; other modalities/routing remain unchanged."""
    raw=deepcopy(raw)
    for rows in raw.values():
        for r in rows:
            if r.get('kind') not in ('physics_penetration','physics_surface_intersection'):continue
            if not pair_of(r):continue
            r.setdefault('measurement',{}).update(evidence_currency='current',evidence_scene_sha256=scene_sha)
    return raw


def refresh(backlog,raw,probe,scene_sha):
    """Return clean history and explicit rechecks; absence of witnesses never closes.

    Fresh pair facts replace the observation, not the parent identity or attempts.
    Historical measurements are archived outside the Global facets/prior packet.
    """
    measured={tuple(sorted((p['a'],p['b']))):p for p in probe.get('pairs',[]) if p.get('a') and p.get('b')}
    fresh={}
    for rows in raw.values():
        for r in rows:
            if r.get('kind') in ('physics_penetration','physics_surface_intersection') and pair_of(r):fresh[pair_of(r)]=r
    out=[];audit=[]
    for old in report_groups.expand(backlog):
        if old.get('family')!='collision':out.append(old);continue
        previous=report_groups.facets(old)
        archive={report_groups.facet_key(f):deepcopy(f) for f in old.get('historical_collision_evidence',[])}
        updated=[];changed=False
        for f in previous:
            pair=pair_of(f)
            if not pair:updated.append(deepcopy(f));continue
            m=f.get('measurement',{})
            if any(k in m for k in ('triangle_hits','contact_metrics','witnesses')):
                archive[report_groups.facet_key(f)]=deepcopy(f)
            proof=separation(probe,pair)
            if proof and pair in fresh:
                audit.append(dict(issue_id=old['issue_id'],pair=list(pair),status='current_evidence_conflict',
                    evidence_scene_sha256=scene_sha,proof=proof['measurement']))
                proof=None
            if proof:
                changed=True
                audit.append(dict(issue_id=old['issue_id'],pair=list(pair),status='resolved_by_separation',
                    evidence_scene_sha256=scene_sha,proof=proof['measurement']))
                continue
            if pair in fresh:
                r=fresh[pair]
                nf=dict(issue_id=r['issue_id'],description=r['description'],measurement=deepcopy(r['measurement']),
                    member_ref=f.get('member_ref','self'),presence=f.get('presence',0))
                changed=changed or report_groups.facet_key(nf)!=report_groups.facet_key(f)
            elif pair in measured:
                nf=deepcopy(f)
                nf['measurement']={**deepcopy(measured[pair]),'evidence_currency':'current','evidence_scene_sha256':scene_sha}
                nf['description']='Current pair measurements do not confirm the historical intrusion; this is not a general absence certificate.'
                changed=True
            else:
                # No stale count, depth or witness may occupy the current measurement slot.
                nf=deepcopy(f)
                nf['measurement']={'a':pair[0],'b':pair[1],'evidence_currency':'historical_unverified',
                    'evidence_scene_sha256':m.get('evidence_scene_sha256'),
                    'current_scene_sha256':scene_sha,'status':'current_measurement_unavailable'}
                nf['description']='Historical collision condition for '+pair[0]+' / '+pair[1]+': current measurement unavailable.'
            updated.append(nf)
        if not updated:continue
        unique={}
        for f in updated:unique.setdefault(report_groups.facet_key(f),f)
        row=deepcopy(old);row['facets']=list(unique.values())
        row['historical_collision_evidence']=list(archive.values())
        row['description']='; '.join(dict.fromkeys(f['description'] for f in row['facets']))
        row['measurement']=deepcopy(row['facets'][0].get('measurement',{}))
        row['context_objects']=sorted({i for f in row['facets'] for i in (pair_of(f) or ())}-set(row.get('objects',[])))
        row['collision_conditions_changed']=changed
        row['collision_evidence_currency']=sorted({f.get('measurement',{}).get('evidence_currency','unspecified') for f in row['facets']})
        out.append(row)
    return out,audit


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
