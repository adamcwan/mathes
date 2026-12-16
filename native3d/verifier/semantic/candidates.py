"""Bounded, current-snapshot evidence for relation and connectivity findings."""
from copy import deepcopy
import math

from native3d.verifier.ranking.candidates import compact_measurement

_RELATIONS = {
    'faces': 'orientation', 'facing': 'orientation', 'faces_towards': 'orientation',
    'towards': 'orientation', 'on': 'support', 'on_top_of': 'support',
    'supported_by': 'support', 'mounted_on': 'support', 'hang': 'support',
    'against': 'position', 'inside': 'position', 'left_of': 'position',
    'right_of': 'position', 'above': 'position', 'below': 'position',
    'behind': 'position', 'in_front_of': 'position',
}
_SUPPORT = ('on', 'on_top_of', 'supported_by')
_FIELDS = ('subject', 'target', 'relation', 'frame', 'threshold_deg', 'facing_angle_deg',
           'gap_m', 'gap_lower_bound_m', 'threshold_m', 'measurement_basis', 'projected_delta_px',
           'camera_depth_delta_m', 'horizontal_depth_delta_m', 'support_absence_confirmed',
           'measurement_scope', 'limitation', 'identity_uncertain', 'shared_support_evidence', 'wall_axis_comparison')


def add_wall_cues(result, task, probe):
    """Corroborate a failed facing test with an independent, unsigned wall angle.

    Only consume relative yaw from the pinned Perception hypothesis. It does
    not change the verdict, tolerance, severity, or world-space target.
    """
    import hashlib
    import json
    from pathlib import Path

    failed = [i['measurement'] for i in result.get('issues', [])
              if i.get('kind') == 'semantic_relation' and 'facing_angle_deg' in i.get('measurement', {})]
    source = (task.get('external_scene') or {}).get('reference_hypothesis') or {}
    if not failed or not source.get('path') or not source.get('sha256'):
        return
    try:
        data = Path(source['path']).read_bytes()
        if hashlib.sha256(data).hexdigest() != source['sha256']:
            return
        ref = json.loads(data.decode('utf-8-sig'))
    except (OSError, ValueError, TypeError):
        return
    if not isinstance(ref, dict) or ref.get('frame_convention') != 'camera0_zup':
        return
    layout = ref.get('layout') or {}
    if not isinstance(layout, dict):
        return
    assets = probe.get('assets', {})
    for m in failed:
        a = m.get('subject')
        actor = assets.get(a, {})
        front = actor.get('front_world')
        if m.get('identity_uncertain') or not front or not actor.get('front_evidence'):
            continue
        for edge in task['target_graph'].get('relations', []):
            if edge.get('subject') != a or edge.get('relation') != 'against' or edge.get('confidence', 1) < .5:
                continue
            b = edge.get('target')
            wall = assets.get(b, {})
            plane = wall.get('plane') or {}
            normal = plane.get('normal')
            if (wall.get('structural_role') != 'wall' or wall.get('target_status') != 'matched'
                    or not normal or abs(normal[2]) > .2 or plane.get('p95_residual', math.inf) > .05):
                continue
            try:
                delta = float(layout[a]['yaw_deg']) - float(layout[b]['yaw_deg'])
            except (TypeError, KeyError, ValueError):
                continue
            denom = math.hypot(*front[:2]) * math.hypot(*normal[:2])
            if denom < 1e-6 or not math.isfinite(delta):
                continue
            cosine = abs(front[0]*normal[0] + front[1]*normal[1]) / denom
            m['wall_axis_comparison'] = {
                'wall': b, 'angle': 'unsigned angle of front axis to wall normal, 0 perpendicular to wall surface',
                'reference_estimate_deg': round(abs((delta + 90) % 180 - 90), 2),
                'current_mesh_deg': round(math.degrees(math.acos(min(1., cosine))), 2),
                'basis': 'reference layout estimate and measured current front, check paired images',
            }
            break


def _support_key(m):
    gap = m.get('gap_m')
    if (m.get('relation') in _SUPPORT and m.get('subject') and m.get('target')
            and isinstance(gap, (int, float)) and math.isfinite(gap)):
        return (m['subject'], m['target'], m['relation'], round(gap, 6))


def prepare_relations(raw):
    """Keep the target as context. Never infer direction from sorted object IDs."""
    result = {name: list(rows) for name, rows in raw.items()}
    physical = {}
    for row in raw.get('physics', []):
        if row['kind'] == 'physics_support_gap':
            key = _support_key(row.get('measurement', {}))
            if key:
                physical[key] = row
    consumed = set()
    for idx, original in enumerate(raw.get('semantic', [])):
        if original['kind'] != 'semantic_relation':
            continue
        m = original.get('measurement', {})
        a, b = m.get('subject'), m.get('target')
        sub = _RELATIONS.get(m.get('relation'))
        if not sub or not a or not b or a == b or set(original['objects']) != {a, b}:
            continue
        row = deepcopy(original)
        row.update(objects=[a], context_objects=[b], repair_owner_source='relation_subject',
                   family='orientation' if sub == 'orientation' else 'pose', subtype=sub)
        other = physical.get(_support_key(m))
        if other:
            consumed.add(other['issue_id'])
            row['shared_evidence_id'] = other['issue_id']
            row['measurement']['shared_support_evidence'] = other['issue_id']
        result['semantic'][idx] = row
    if consumed:
        result['physics'] = [r for r in raw['physics'] if r['issue_id'] not in consumed]
    return result


def annotate_contacts(raw, task, current_bounds=None):
    """Route current, witnessed contacts independently of their owner's other pairs."""
    from native3d.verifier.visual.regions import current_raster_bounds
    bounds, _ = current_raster_bounds(current_bounds or {})
    bindings = {b['instance_id']: b for b in task.get('asset_bindings', [])}
    roles = {i for i, b in bindings.items() if b.get('structural_role')}
    supports = {frozenset((r.get('subject'), r.get('target')))
                for r in task.get('target_graph', {}).get('relations', [])
                if r.get('relation') in (*_SUPPORT, 'inside', 'in', 'mounted_on', 'attached_to', 'hang')}
    for idx, row in enumerate(raw.get('physics', [])):
        m = row.get('measurement', {})
        if (row.get('kind') != 'physics_penetration' or m.get('status') != 'confirmed'
                or m.get('evidence_currency') != 'current' or not m.get('witnesses')):
            continue
        pair = frozenset((m.get('a'), m.get('b')))
        if len(pair) != 2 or not pair <= bindings.keys():
            continue
        witnesses = [w for w in m['witnesses'] if frozenset((w.get('subject'), w.get('inside'))) == pair
                     and (w.get('depth_lower_bound_m') or 0) > 0]
        subjects = {w['subject'] for w in witnesses}
        if len(subjects) != 1:
            continue
        subject = next(iter(subjects))
        target = next(iter(pair - subjects))
        shared = bindings[subject].get('assembly_id')
        if pair in supports or (shared and shared == bindings[target].get('assembly_id')):
            context = 'declared_support_or_assembly'
        elif subject in roles:
            context = 'structural_subject'
        else:
            context = 'external_structure' if target in roles else 'external_peer'
        # Keep adaptive interior witnesses distinct from independent random samples.
        summary = dict(subject=subject, inside=target, retained_witnesses=len(witnesses),
                       depth_lower_bound_m=max(w['depth_lower_bound_m'] for w in witnesses),
                       context=context)
        if subject in bounds:
            x, y, right, bottom = bounds[subject]
            summary['projected_area_fraction'] = (right - x) * (bottom - y)
        raw['physics'][idx] = dict(row, measurement={**m, 'interior_evidence': summary})


def _contact_score(facet):
    m = facet.get('measurement', {})
    ev = m.get('interior_evidence', {})
    if m.get('evidence_currency') != 'current' or ev.get('context') not in ('external_structure', 'external_peer'):
        return 0.
    depth = ev.get('depth_lower_bound_m', 0)
    if depth <= 0 or not m.get('triangle_hits'):
        return 0.
    # Only a proxy for review salience. No claim of visible penetration or severity.
    return depth * ev.get('projected_area_fraction', .01)


def _external_priority(row):
    if row.get('family') != 'collision' or len(row.get('objects', [])) != 1:
        return 0.
    return max((_contact_score(f) for f in row.get('facets', [])), default=0.)


def _shell_priority(row):
    if row.get('subtype') == 'background_structure' and row.get('clear_error'):
        return row.get('provisional_severity', 0.)
    return 0.


def attach_evidence(row):
    """Aggregate before compact_facets drops all but one numeric observation."""
    relations, structure = [], None
    if row.get('family') == 'collision':
        row['facets'].sort(key=_contact_score, reverse=True)
    for f in row.get('facets', []):
        m = f.get('measurement', {})
        if m.get('detached_groups'):
            structure = compact_measurement(m)
        elif m.get('subject') and m.get('target') and m.get('relation') in _RELATIONS:
            fact = {k: m[k] for k in _FIELDS if k in m}
            if fact not in relations:
                relations.append(fact)
    if structure:
        row['structure_check'] = structure
    if relations and 'semantic' in row.get('source_modules', []):
        row['relation_checks'] = compact_measurement(relations[:4])
        row['relation_count'] = len(relations)


def compact_evidence(row):
    return {k: deepcopy(row[k]) for k in ('structure_check', 'relation_checks', 'relation_count')
            if row.get(k)}


def _semantic_priority(row):
    """Order independent, measured relations for review only, never set final severity."""
    for m in row.get('relation_checks', []):
        if m.get('shared_support_evidence') or m.get('identity_uncertain') or m.get('measurement_scope') == 'whole_host_centres':
            continue
        if m.get('facing_angle_deg', 0) > m.get('threshold_deg', 180):
            return 3
        if m.get('gap_lower_bound_m', 0) > m.get('threshold_m', math.inf) or m.get('support_absence_confirmed'):
            return 2
        if any(k in m for k in ('projected_delta_px', 'camera_depth_delta_m', 'horizontal_depth_delta_m')):
            return 1
    return 0


def _structure_priority(row):
    m = row.get('structure_check', {})
    if m.get('assembly_scope') or not m.get('detached_groups'):
        return 0.
    return max(g['gap_lower_bound_m'] for g in m['detached_groups'])


def _physical_priority(row):
    if 'visual_plausibility' in row.get('source_modules', ()):
        return row.get('provisional_severity', 0.)
    return 0.


def cover_measured(picked, ordered, protected):
    """Cover independent evidence within 2K. Final severity stays with adjudication."""
    changes, retained = [], set()
    for label, priority in (('semantic', _semantic_priority), ('internal_structure', _structure_priority),
                            ('external_contact', _external_priority), ('global_structure', _shell_priority),
                            ('physical_observation', _physical_priority)):
        present = next((r for r in picked if priority(r)), None)
        if present and label not in ('external_contact', 'physical_observation'):
            retained.add(present['issue_id'])
            continue
        best = max(ordered, key=priority, default=None)
        if not best or not priority(best):
            continue
        if best in picked:
            retained.add(best['issue_id'])
            continue
        # Seek the strongest independent physical observation even when another
        # regional facet already represents this source. Protect higher scores.
        options = [r for r in reversed(picked) if r['issue_id'] not in retained | protected
                   and (label != 'physical_observation' or r['provisional_severity'] <= priority(best))
                   and not r.get('clear_error') and r['provisional_severity'] < 85]
        if not options and label in ('external_contact', 'global_structure'):
            options = [r for r in reversed(picked) if r['issue_id'] not in retained | protected
                       and r['provisional_severity'] < 85 and not r.get('visual_subject')
                       and not _shell_priority(r) and not _external_priority(r)]
        if not options and label == 'physical_observation':
            # A more serious contact or shape concern may replace a lower
            # scoring cosmetic or scale deviation. Ties favor independent evidence.
            options = [r for r in picked if r['issue_id'] not in retained | protected
                       and r.get('subtype') in ('shape', 'scale', 'proportion', 'material_response',
                                                'pattern', 'base_color', 'geometric_detail')
                       and r['provisional_severity'] < 85 and r['provisional_severity'] <= priority(best)
                       and r.get('source_modules')
                       and all(m.startswith('visual_region_') for m in r['source_modules'])]
        if not options and label in ('semantic', 'external_contact'):
            # A crop marked clear must not crowd out all independent evidence.
            # Displace only a noncritical appearance observation, never history.
            options = [r for r in reversed(picked) if r['issue_id'] not in retained | protected
                       and r.get('family') == 'appearance_geometry'
                       and r.get('subtype') not in ('structure', 'background_structure')
                       and r['provisional_severity'] < 85
                       and all(m.startswith('visual_region_') for m in r.get('source_modules', ()))]
        if not options:
            continue
        old = (min(options, key=lambda r: r['provisional_severity']) if label == 'physical_observation'
               else next((r for r in options if sum(x['family'] == r['family'] for x in picked) > 1), options[0]))
        picked[picked.index(old)] = best
        retained.add(best['issue_id'])
        changes.append({'reason': label, 'admitted': best['issue_id'], 'deferred': old['issue_id']})
    return changes


def refresh_measured(history, checks, evaluated):
    """Keep prior interventions in the advisor bank, never reuse stale distances."""
    keep, audit = [], []
    decided = {(r['subject'], r['target'], r['measurement']['relation']): r['satisfied']
               for r in evaluated if r.get('subject') and r.get('target') and
               r.get('measurement', {}).get('relation') and 'satisfied' in r}
    for old in history:
        check = old.get('structure_check')
        relations = old.get('relation_checks')
        if not check and not relations:
            keep.append(old)
            continue
        status = 'unverified'
        if check:
            current = checks.get(old['objects'][0], {})
            if current.get('state') == 'assembly_parts_exempt':
                audit.append({'issue_id': old['issue_id'], 'state': 'assembly_parts_exempt'})
                continue
            members = {n for g in check['detached_groups'] for n in g['members']}
            complete = (len(check['detached_groups']) == check['detached_count']
                        and all(g['member_count'] == len(g['members']) for g in check['detached_groups']))
            if (complete and members and (members | {check.get('part_a')}).issubset(current.get('exempt_members', ()))):
                audit.append({'issue_id': old['issue_id'], 'state': 'assembly_parts_exempt'})
                continue
            if current.get('state') == 'separated':
                status = 'remeasured'
            elif (complete and current.get('state') == 'near' and current['core'] == check['part_a']
                  and members.issubset(current['verified_near'])):
                status = 'verified_near'
        elif relations:
            outcomes = [decided.get((r['subject'], r['target'], r['relation'])) for r in relations]
            if False in outcomes:
                status = 'remeasured'
            elif all(outcomes) and len(outcomes) == old['relation_count']:
                status = 'satisfied'
        audit.append({'issue_id': old['issue_id'], 'state': status})
        if status not in ('verified_near', 'satisfied'):
            stale = deepcopy(old)
            stale['facets'] = []
            stale['measurement'] = {}
            stale['prior_measurement_status'] = status
            stale['description'] = 'Previous finding requires fresh evidence. No previous distance applies to this scene.'
            keep.append(stale)
    return keep, audit
