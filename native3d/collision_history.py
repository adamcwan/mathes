"""Refresh historical collision facets from this snapshot, outside model judgment."""
from copy import deepcopy
import math
from . import report_groups
from .contact_metrics import separated_contact_rechecks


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
