"""Advisory structure evidence for the host. Never edits calibration, poses or routing."""
from __future__ import annotations

import math
from statistics import median

BACKGROUND = """
[Structural context and output extension]
Preserve foreground coverage. Compare real sizes across depth. Perspective already
shrinks distant peers. Check support levels and mount parts on their actual hosts.
Treat each visible facade as a boundary of a volume. Respect occlusion and real gaps.
After "n" and "a", return a separate top-level "structure_groups" array using exact
background IDs. Record clear rows in street order, parts of one building, or a span
and its two supports. Example with placeholder IDs:
"structure_groups":[["row","a","b","c"],["building","a","a_side"],["connects","s","p","q"]].
Up to six groups. Use [] if uncertain. Never add these surfaces or hidden objects to "n"."""

REVIEW = """
[Structural cross-check]
Use spatial_review as hypotheses. Inspect the reference and BEV for improbable depth,
inconsistent real-world scale, broken support or connectivity. A close projection can hide
a thin sheet or a stretched surface. Check continuous frontages across occlusion, allowing
real passages and setbacks. Compare repeated openings at comparable physical scale.
Check entrances against their landing, windows for overlap, signs and railings for supports,
and fixtures against their host. Do not force uniform dimensions or alignments.
Preserve reliable calibration and poses. A warning alone never warrants a mask retry or
camera change. For remaining risks, return a top-level "modeling_constraints" array of up
to three [existing_node_id_string, concise English instruction for the builder] pairs.
Use [] if no action is warranted. Do not invent identities or hidden detail."""


def decode_groups(rows, surfaces):
    """Keep only links whose endpoints were actually observed in this request."""
    roles = {s['id']: s['role'] for s in surfaces}
    result = []
    if not isinstance(rows, list):
        return result
    for row in rows[:12]:
        if not isinstance(row, list) or not 3 <= len(row) <= 17 or not all(isinstance(x, str) for x in row):
            continue
        kind, *ids = row
        if len(set(ids)) != len(ids) or not all(i in roles for i in ids):
            continue
        if kind == 'connects':
            if len(ids) != 3 or roles[ids[0]] != 'structure':
                continue
        elif kind in ('building', 'row'):
            if not any(roles[i] in ('facade', 'building_volume') for i in ids):
                continue
            if kind == 'row' and not all(roles[i] in ('facade', 'building_volume', 'wall') for i in ids):
                continue
        else:
            continue
        if row not in result:
            result.append(row)
        if len(result) == 6:
            break
    return result


def decode_constraints(rows, nodes):
    known = {node['id'] for node in nodes}
    hints = {}
    for row in rows[:8] if isinstance(rows, list) else ():
        if not isinstance(row, list) or len(row) != 2 or not all(isinstance(x, str) for x in row):
            continue
        owner, message = row
        if owner in known and message.strip():
            hints[owner] = ' '.join(message.split())[:180]
        if len(hints) == 3:
            break
    return [[k, v] for k, v in hints.items()]


def _bounds(item):
    """Conservative horizontal bounds. Intersecting boxes do not establish contact."""
    if not item:
        return None
    poly = item.get('polygon_xyz')
    if poly:
        x, y = zip(*(p[:2] for p in poly))
        return min(x), min(y), max(x), max(y)
    pos = item.get('position_xyz') or item.get('bottom_center_m')
    size = item.get('size_wdh') or item.get('size_m')
    if not size and item.get('width_m'):
        size = [item['width_m'], item.get('thickness_m', 0)]
    if not pos or not size:
        return None
    yaw = math.radians(item.get('yaw_deg') or 0)
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    dx, dy = (c*size[0]+s*size[1])/2, (s*size[0]+c*size[1])/2
    return pos[0]-dx, pos[1]-dy, pos[0]+dx, pos[1]+dy


def _separation(a, b):
    if a is None or b is None:
        return 0.0
    return math.hypot(*(max(0, a[i]-b[i+2], b[i]-a[i+2]) for i in (0, 1)))


def _turn(a, b):
    return abs((a - b + 90) % 180 - 90)


def _frontage(p, q, box_a, box_b):
    """Flag metric discontinuities only between visually adjacent peers in a declared row."""
    if not box_a or not box_b:
        return
    if any(not all(s.get(k) for k in ('width_m','height_m','bottom_center_m'))
           or 'yaw_deg' not in s for s in (p, q)):
        return
    turn = (q['yaw_deg']-p['yaw_deg']+90) % 180 - 90
    if abs(turn) > 18:
        return
    if min(box_a[3], box_b[3]) <= max(box_a[1], box_b[1]):
        return
    if max(box_a[0], box_b[0])-min(box_a[2], box_b[2]) > .12*min(
            box_a[2]-box_a[0], box_b[2]-box_b[0]):
        return
    # Compare lengths along the fitted frontage. Omit distant parallel rows across a street.
    dx, dy = (p['bottom_center_m'][i]-q['bottom_center_m'][i] for i in (0, 1))
    yaw = math.radians(p['yaw_deg']+turn/2)
    u, v = math.cos(yaw), math.sin(yaw)
    height = min(p['height_m'], q['height_m'])
    if abs(dx*v-dy*u) > .5*height:
        return
    w1, w2 = p['width_m'], q['width_m']
    gap = abs(dx*u+dy*v)-(w1+w2)/2
    if gap > .5*height or gap < -.5*min(w1,w2):
        key = 'gap_m' if gap > 0 else 'overlap_m'
        distance = gap if gap > 0 else min(-gap, w1, w2)
        return {'type':'check_frontage', 'ids':[p['primitive_id'],q['primitive_id']],
                key:round(distance, 2)}


def assess(spec, bg, *, layout=None, relations=(), scale=1.0):
    """Screen for joint risks, retaining the unaltered geometric estimates as evidence."""
    if bg.get('scene_topology') == 'partial_surface':
        return {}
    primitives = {p['primitive_id']: p for p in bg['primitives']}
    facades = [p['id'] for p in spec['surfaces'] if p['role'] == 'facade']
    volumes = [p['id'] for p in spec['surfaces'] if p['role'] in ('facade', 'building_volume')]
    groups = spec.get('structure_groups', [])
    boxes = {s['id']:s.get('bbox_xyxy') for s in spec['surfaces']}
    outdoor = 'outdoor' in bg.get('scene_topology', '')
    planes = {p['primitive_id']: p for p in bg.get('wall_planes', [])}
    eye = bg['camera'].get('position_m')
    risks = []
    for iid in facades:
        p = primitives.get(iid, {})
        field = planes.get(iid, {})
        if not eye or not field.get('normal_inward') or not p.get('height_m') or not p.get('bottom_center_m'):
            continue
        nx, ny = field['normal_inward'][:2]
        x, y = (p['bottom_center_m'][i]-eye[i] for i in (0, 1))
        angle = math.degrees(math.asin(min(1, abs(nx*x+ny*y)/max(math.hypot(x,y), 1e-6))))
        residual = field.get('residual_p50_m', 0) * scale / p['height_m']
        aspect = p['width_m'] / p['height_m']
        # Incidence alone is normal on a receding street. Require corroboration.
        if (angle < 12 and residual > .025) or (residual > .08 and aspect > 2):
            risks.append({'type':'uncertain_plane', 'id':iid, 'view_deg':round(angle,1),
                          'residual_over_height':round(residual,3), 'width_over_height':round(aspect,2)})

    def gap(a, b, kind, margin):
        aa = _bounds(primitives.get(a)) or _bounds((layout or {}).get(a))
        bb = _bounds(primitives.get(b)) or _bounds((layout or {}).get(b))
        distance = _separation(aa, bb)
        if distance > margin:
            risks.append({'type':kind, 'ids':[a,b], 'xy_gap_m':round(distance,2)})

    for kind, *ids in groups:
        if kind == 'connects':
            for endpoint in ids[1:]:
                gap(ids[0], endpoint, 'check_connection', .35)
        if kind == 'row':
            for a, b in zip(ids, ids[1:]):
                risk = _frontage(primitives.get(a, {}), primitives.get(b, {}),
                                 boxes.get(a), boxes.get(b))
                if risk:
                    risks.append(risk)
            for a,b,c in zip(ids, ids[1:], ids[2:]):
                trio = [primitives.get(i,{}) for i in (a,b,c)]
                if not all(x.get('height_m') and 'yaw_deg' in x for x in trio):
                    continue
                l, m, r = (x['yaw_deg'] for x in trio)
                ratio = trio[1]['height_m']/median([trio[0]['height_m'],trio[2]['height_m']])
                if _turn(l,r)<15 and (min(_turn(l,m),_turn(m,r))>40 or ratio<.45 or ratio>2.2):
                    risks.append({'type':'check_row', 'ids':[a,b,c], 'relative_height':round(ratio,2)})

    # Floor masks can stop at occluders. Skip partial floor extents inside rooms.
    if layout:
        for a,rel,b in relations:
            if rel != 'on' or not layout.get(a):
                continue
            host = primitives.get(b,{})
            if not outdoor and host.get('role') in ('ground','floor'):
                continue
            size = layout[a].get('size_wdh')
            if size and (outdoor or layout.get(b) or host.get('shape')=='extruded_box'):
                gap(a, b, 'check_support', max(.3, .5*max(size[:2])))
    # Preserve at least one example of each independent failure mode in a small packet.
    first = {}
    for risk in risks:
        first.setdefault(risk['type'], risk)
    distinct = list(first.values())
    alerts = (distinct + [r for r in risks if r not in distinct])[:5]
    if not (volumes or groups or alerts):
        return {}
    return {'volume_surfaces':volumes, 'groups':groups, 'alerts':alerts,
            'overview':bool(len(volumes)>1 or groups or alerts)}
