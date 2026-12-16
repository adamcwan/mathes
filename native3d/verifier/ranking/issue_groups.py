"""Deterministic finding groups and private evidence ranking. No inference."""
from copy import deepcopy
import math
import re
from native3d.modeling.scene_contract import finding, stable_issue

CATEGORIES = ('asset_appearance', 'asset_pose', 'background_geometry',
              'background_appearance', 'global')
ASPECTS = ('shape', 'appearance', 'position', 'orientation', 'contact',
           'structure', 'camera_projection', 'lighting', 'exposure', 'presence')


def classify(f, graph):
    """Old recorded findings remain replayable; live outputs use explicit enums."""
    text = (f.get('predicate', '')+' '+f.get('finding_key', '')).lower()
    aspect = f.get('aspect')
    if aspect not in ASPECTS:
        aspect = next((a for keys, a in [
            (('camera', 'framing'), 'camera_projection'),
            (('illumination', 'lighting'), 'lighting'), (('exposure',), 'exposure'),
            (('orientation', 'front', 'facing'), 'orientation'),
            (('layout', 'placement', 'arrang', 'position'), 'position'),
            (('color', 'colour', 'material', 'tone', 'texture', 'upholstery'), 'appearance')]
            if any(k in text for k in keys)), 'shape')
    category = f.get('category')
    if aspect in ('camera_projection', 'lighting', 'exposure'): category = 'global'
    nodes = {r['instance_id']: r for r in graph.get('inventory', [])}
    if category in ('asset_appearance', 'asset_pose') and f.get('objects') and all(
            nodes.get(i, {}).get('role') == 'shell' for i in f['objects']):
        category = 'background_appearance' if aspect == 'appearance' else 'background_geometry'
    if category not in CATEGORIES:
        nodes = {r['instance_id']: r for r in graph.get('inventory', [])}
        shell = bool(f.get('objects')) and all(nodes.get(i, {}).get('role') == 'shell' for i in f['objects'])
        category = ('global' if aspect in ('camera_projection', 'lighting', 'exposure') else
                    'background_appearance' if shell and aspect == 'appearance' else
                    'background_geometry' if shell else
                    'asset_pose' if aspect in ('orientation', 'position', 'contact') else 'asset_appearance')
    return category, aspect


def normalize(observers, graph, *, mathes=False):
    rows, effects, limits = [], [], []
    for role, result in observers.items():
        from native3d.verifier.geometry.reporting import findings as module_findings
        extra=module_findings(result.get('geometry_module_reports',[])) if role=='visual_global' else []
        for f in result.get('findings', [])+extra:
            if f.get('repair_class') == 'cosmetic_detail' and not mathes: continue
            category, aspect = classify(f, graph)
            subjects = f.get('objects', []) if category != 'global' else ['global']
            if not subjects: continue
            # Legacy multi-asset descriptions are expanded before grouping.
            for subject in subjects:
                objects = [] if subject == 'global' else [subject]
                identity = category+':'+aspect if f.get('category') else f.get('finding_key', f.get('predicate', 'shape'))
                if mathes: identity += ':' + (f.get('finding_key') or f.get('predicate') or aspect) + ':' + ','.join(sorted(f.get('context_objects', [])))
                kind = 'visual_'+category+':'+aspect if f.get('category') else 'visual_'+f.get('predicate', 'shape')
                row = finding(kind, objects,
                    f.get('reference_observation', '')+' → '+f.get('current_observation', ''),
                    ['visual_reference', 'visual_current'], .9, identity=identity,
                    severity=f.get('severity', 'major'), actionability=f.get('actionability', 'repair'),
                    status='open' if f.get('actionability', 'repair') == 'repair' else 'needs_review',
                    category=category, aspect=aspect, subject_id=subject,
                    group_key=subject+':'+category+(':'+aspect if category == 'global' else ''),
                    measurement={'finding_key': identity, 'current_impact_score': f.get('impact_score', 60),
                        'source_task': role, 'reference_observation': f.get('reference_observation', ''),
                        'current_observation': f.get('current_observation', '')},
                    evidence_refs=list(f.get('evidence_refs', [])),
                    context_objects=list(f.get('context_objects', [])))
                if role == 'visual_global' and f.get('evidence_support'):
                    row['own_evidence_review'] = {
                        'verdict': f['evidence_support'], 'supported_aspects': [aspect],
                        'evidence_ids': list(f.get('evidence_refs', [])),
                        'support_score': f.get('evidence_support_score', 0),
                        'reason': f.get('evidence_reason', '')}
                if f.get('repair_class'): row['repair_class'] = f['repair_class']
                elif f.get('source_module'): row['repair_class'] = 'structural_error'
                row['same_as'] = f.get('same_as')
                if result.get('_binary_decisions'):
                    row['_binary_decisions'] = True
                    row['_binary_dismissed'] = f.get('actionability') == 'dismiss'
                    row['counter_evidence_ids'] = list(f.get('counter_evidence_ids',[]))
                    row.update(status='dismissed' if row['_binary_dismissed'] else 'open',
                               actionability='dismiss' if row['_binary_dismissed'] else 'repair')
                row['source_modules'] = [f['source_module']] if f.get('source_module') else []
                rows.append(row)
        if role == 'visual_global': effects = result.get('repair_effects', [])
        limits.extend(result.get('limitations', []))
    return rows, effects, limits


def registry(branches):
    """Only service-owned measurements can produce numerical support."""
    out = {}
    geometry = branches.get('geometry3d', {})
    geometry = geometry.get('extension', geometry)
    for o in geometry.get('observations', []):
        if o.get('status') != 'measured': continue
        eid = o['observation_id']; kind = o.get('kind')
        if kind == 'geometry3d_orientation' and o.get('angular_error_deg') is not None:
            established = o.get('comparison_frame') == 'registered_world'
            out[eid] = dict(evidence_id=eid, objects=o.get('objects', []), aspects=['orientation'],
                category='asset_pose', level='registered_3d' if established else 'conditional_3d',
                weight=1.25 if established else 1.10, measurement=deepcopy(o))
        elif kind == 'geometry3d_region' and o.get('cloud_rank_stable'):
            out[eid] = dict(evidence_id=eid, objects=[o.get('region_id')],
                aspects=['structure', 'position'], category='background_geometry',
                level='conditional_3d', weight=1.10, measurement=deepcopy(o))
        elif kind in ('geometry3d_camera', 'geometry3d_region', 'geometry3d_pose'):
            out[eid] = dict(evidence_id=eid, objects=o.get('objects', []),
                aspects=['camera_projection'] if kind == 'geometry3d_camera' else ['position'] if kind == 'geometry3d_pose' else ['structure','position','shape'],
                category='global' if kind == 'geometry3d_camera' else 'background_geometry',
                level='conditional_3d', weight=1., measurement=deepcopy(o))
    for name in ('physics', 'semantic'):
        for r in branches.get(name, {}).get('issues', []):
            m = r.get('measurement', {}); kind = r.get('kind', '')
            intrusion = kind == 'physics_penetration' and m.get('status') == 'confirmed' and m.get('penetration_lower_bound_m', 0) > .005
            gap = kind in ('physics_support_gap', 'semantic_relation') and m.get('support_absence_confirmed') is True
            if not (intrusion or gap): continue
            out[r['issue_id']] = dict(evidence_id=r['issue_id'], objects=r.get('objects', []),
                aspects=['contact'], category='asset_pose', level='measured_contact', weight=1.20,
                measurement={k: m[k] for k in ('penetration_lower_bound_m', 'gap_m', 'support_absence_confirmed') if k in m})
    return out


def catalog(branches):
    rows=[]
    for e in registry(branches).values():
        row={k:v for k,v in e.items() if k not in ('weight','level')}
        if e['evidence_id'].startswith('geometry3d:'):
            row['measurement']={'details_in':'geometry_observations','observation_id':e['evidence_id']}
        rows.append(row)
    return rows


def weighted(row, evidence, judgements=None):
    r = deepcopy(row); aspect = r.get('aspect'); subject = r.get('subject_id')
    impact = float(r.get('impact_score', r.get('measurement', {}).get('current_impact_score', 60)))
    impact = min(100., max(0., impact))
    visual = r.get('kind', '').startswith('visual')
    assessment = deepcopy(r.get('own_evidence_review') or (judgements or {}).get(r.get('group_key'), {})) if visual else {}
    verdict = assessment.get('verdict', 'not_reviewed')
    refs = assessment.get('evidence_ids', [])
    if visual:
        # The reviewer, not asset/category matching, decides semantic relevance.
        support = [evidence[i] for i in refs if i in evidence] if (
            verdict in ('supported', 'partial') and assessment.get('reason', '').strip()
            and aspect in assessment.get('supported_aspects', [])) else []
    else:
        # A numerical finding carries its own measurement, not a visual association.
        support = [evidence[r['issue_id']]] if r['issue_id'] in evidence else []
    valid = [e['evidence_id'] for e in support]
    invalid = [i for i in r.get('evidence_refs', []) if i not in valid and i not in ('visual_reference', 'visual_current')]
    factor = max([1.] + [e['weight'] for e in support])
    level = max(support, key=lambda e: e['weight'])['level'] if support else 'visual'
    binary = visual and r.get('_binary_decisions')
    if binary:
        from native3d.verifier.ranking.candidates import refuted
        rejected = r.get('_binary_dismissed') or (assessment.get('actionability') == 'dismiss'
            and refuted(assessment, {'visual_reference','visual_current',*evidence}))
        r.update(status='dismissed' if rejected else 'open',actionability='dismiss' if rejected else 'repair')
    if visual and not binary and verdict == 'contradicted':
        r.update(status='needs_review', actionability='review')
    if visual and not binary and verdict != 'contradicted' and assessment.get('actionability') in ('repair','review'):
        r['actionability']=assessment['actionability'];r['status']='open' if assessment['actionability']=='repair' else 'needs_review'
    if visual:
        # Content significance belongs to the reviewer. Existence of a matching
        # field/measurement alone earns no support; private ranking stays local.
        score = assessment.get('support_score', 0)
        score = score if type(score) is int and 0 <= score <= 5 and support else 0
        factor = .8 + .04*score
        r['evidence_support_score'] = score
        if score == 0: valid=[];level='visual'
    r.update(impact_score=impact, ranking_impact=round(impact*factor, 3),
        evidence_weight=factor, evidence_level=level, supported_evidence_ids=valid,
        unsupported_evidence_refs=invalid)
    if visual:r['evidence_assessment'] = assessment or {'verdict': 'not_reviewed', 'reason': 'No content review supplied.'}
    return r


def group_findings(rows, branches, assets=None, graph=None, judgements=None, *, binary=False, mathes=False):
    assets = assets or {}; graph = graph or {}
    nodes = {r['instance_id']: r for r in graph.get('inventory', [])}
    evidence = registry(branches); groups = {}; others = []
    for raw in rows:
        if raw.get('actionability') == 'acceptable': continue
        raw = deepcopy(raw)
        if not raw.get('group_key') and raw.get('objects') and raw.get('kind', '').startswith(('physics_', 'semantic_relation')):
            raw.setdefault('actionability', 'repair'); raw.setdefault('status', 'open')
            ids = raw['objects']; m = raw.get('measurement', {})
            subject = next((w['subject'] for w in m.get('witnesses', [])
                if not assets.get(w['subject'], {}).get('structural_role')), ids[0])
            category = 'background_geometry' if nodes.get(subject, {}).get('role') == 'shell' else 'asset_pose'
            if not binary and all(assets.get(i, {}).get('structural_role') or nodes.get(i,{}).get('role')=='shell' for i in ids):
                raw.update(actionability='review', status='needs_review')
            raw.update(subject_id=subject, category=category, aspect='contact',
                group_key=subject+':'+category, context_objects=[i for i in ids if i != subject])
            if 'current_impact_score' not in m:
                magnitude = numeric_magnitude(raw, assets)
                # Bounded area-like severity: size(m)*gap/depth(m)*affected fraction.
                # 0.02 m² is the half-saturation scale; tiny contacts cannot become
                # a maximum-impact scene defect merely because they are measurable.
                raw['measurement']['current_impact_score'] = 100*magnitude/(magnitude+.02) if magnitude else 5.
            raw['measurement'].update(reference_observation='Required physical contact without unintended intrusion.',
                current_observation=raw.get('description', ''), source_task=raw['kind'].split('_')[0])
        if not raw.get('group_key'):
            others.append(deepcopy(raw)); continue
        if mathes:
            from native3d.advisor.bank import signature
            from native3d.verifier.compact_policy import key
            raw['group_key'] = 'defect:' + key(signature(raw))
        r = weighted(raw, evidence, judgements)
        groups.setdefault(r['group_key'], []).append(r)
    out = []
    for key, members in sorted(groups.items()):
        # A review-only occurrence cannot authorize a repair on another occurrence's behalf.
        actionable = [r for r in members if r.get('actionability') == 'repair' and r.get('status') == 'open']
        source = actionable or members
        from native3d.advisor.recommendation.goals import tier
        representative = min(source, key=lambda r: (tier(r), -r['ranking_impact'], -r['impact_score'], r['issue_id']))
        row = deepcopy(representative)
        details = []; seen = set()
        detail_members = source if any(r.get('_binary_decisions') for r in members) else members
        for r in sorted(detail_members, key=lambda r: (-r['ranking_impact'], r['issue_id'])):
            m = r['measurement']; sig = re.sub(r'\W+', '', m.get('current_observation', '').lower())
            if sig in seen: continue
            seen.add(sig)
            details.append({'aspect': r['aspect'], 'reference': m.get('reference_observation', ''),
                'current': m.get('current_observation', ''), 'impact_score': r['impact_score'],
                'ranking_impact': r['ranking_impact'], 'source': m.get('source_task'),
                'actionability': r.get('actionability', 'repair'),
                'evidence_assessment': r.get('evidence_assessment', {}),
                'evidence_ids': r['supported_evidence_ids']})
        row.update(display_group_id=stable_issue('finding_group', [row['subject_id']], key),
            visual_decay_group_key=key if any(r['kind'].startswith('visual') for r in members) else None,
            impact_score=max(r['impact_score'] for r in members),
            ranking_impact=max(r['ranking_impact'] for r in source),
            details=details, occurrence_count=len(members),
            source_issue_ids=sorted({r['issue_id'] for r in members}),
            source_modules=sorted({m for r in members for m in r.get('source_modules',[])}),
            supported_evidence_ids=sorted({e for r in members if r['kind'].startswith('visual') for e in r['supported_evidence_ids']})
                if representative['kind'].startswith('visual') else sorted({e for r in members for e in r['supported_evidence_ids']}),
            measurement_evidence_ids=sorted({e for r in members if not r['kind'].startswith('visual') for e in r['supported_evidence_ids']}))
        row['measurement']['current_impact_score'] = row['impact_score']
        row['description'] = ' | '.join(d['reference']+' → '+d['current'] for d in details[:4])
        out.append(row)
    return out + others


def public_issue(row):
    """Whitelist advisor input; private weights/scores never enter model context."""
    if row is None: return None
    fields = ('issue_id', 'kind', 'objects', 'description', 'category', 'aspect',
              'status', 'actionability', 'context_objects', 'supported_evidence_ids','source_modules','repair_class')
    out = {k: deepcopy(row[k]) for k in fields if k in row}
    if row.get('details'):
        out['observations'] = [{k: d[k] for k in ('aspect', 'reference', 'current', 'source', 'evidence_ids', 'actionability', 'evidence_assessment')}
                               for d in row['details'][:4]]
        out.pop('description', None)
    else:
        out['measurement'] = {k: v for k, v in row.get('measurement', {}).items()
            if k in ('penetration_lower_bound_m', 'gap_m', 'angular_error_deg', 'comparison_frame')}
    return out


def review_candidates(task, observers, limit=12):
    """A bounded unweighted shortlist. No automatic 3D relevance inference."""
    rows = normalize(observers, task.get('target_graph', {}), mathes=task.get('advisor_mode') == 'mathes_v1')[0]
    groups = group_findings(rows, {}, graph=task.get('target_graph', {}), mathes=task.get('advisor_mode') == 'mathes_v1')
    from native3d.advisor.recommendation.goals import tier
    groups = sorted(groups, key=lambda r: (0 if task.get('advisor_mode') == 'mathes_v1' else tier(r), -r['impact_score'], r['group_key']))[:limit]
    out = []
    for r in groups:
        item = {'candidate_id': r['group_key'], **public_issue(r)}
        for o in item.get('observations', []): o.pop('evidence_assessment', None)
        out.append(item)
    return out


def review_schema(candidate_ids, evidence_ids):
    item = {'type': 'object', 'properties': {
        'candidate_id': {'enum': candidate_ids or ['none']},
        'verdict': {'enum': ['supported', 'partial', 'inconclusive', 'contradicted', 'unrelated']},
        'supported_aspects': {'type': 'array', 'items': {'enum': list(ASPECTS)}, 'maxItems': 4},
        'evidence_ids': {'type': 'array', 'items': {'type': 'string', 'enum': evidence_ids or ['none']}, 'maxItems': 3},
        'support_score': {'type': 'integer', 'minimum': 0, 'maximum': 5},
        'actionability': {'enum':['repair','review']},
        'reason': {'type': 'string', 'maxLength': 240}},
        'additionalProperties': False}
    item['required'] = list(item['properties'])
    return {'type': 'array', 'maxItems': len(candidate_ids), 'items': item}


def reviewed_associations(observers):
    """Omissions/duplicates remain unreviewed; never synthesize a model verdict."""
    rows = observers.get('visual_global', {}).get('evidence_review', [])
    counts = {}
    for r in rows:counts[r.get('candidate_id')] = counts.get(r.get('candidate_id'), 0)+1
    return {r['candidate_id']: deepcopy(r) for r in rows if counts[r.get('candidate_id')] == 1}


def numeric_magnitude(row, assets):
    """Size times measured intrusion/gap; no box overlap is treated as penetration."""
    ids = row.get('objects', []); m = row.get('measurement', {})
    boxes = [assets[i] for i in ids if i in assets and not assets[i].get('structural_role')]
    if not boxes: boxes = [assets[i] for i in ids if i in assets]
    sizes = [math.prod(max(.001, float(b['bbox_max'][j])-float(b['bbox_min'][j])) for j in range(3))**(1/3) for b in boxes]
    size = min(sizes) if sizes else .1
    if row.get('kind') == 'physics_penetration':
        depth = float(m.get('penetration_lower_bound_m', 0) or 0)
        metrics = [x for x in m.get('contact_metrics', []) if x.get('status') == 'sampled']
        fraction = max([x.get('surface_intrusion_ratio_estimate', 0) for x in metrics] or [.05])
        return size*depth*(.1+fraction)
    if row.get('kind') == 'physics_support_gap':
        return size*float(m.get('min_sampled_support_gap_m', m.get('gap_m', 0)) or 0)
    return 0.
