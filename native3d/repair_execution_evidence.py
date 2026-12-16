"""Bounded current numerical evidence for executing already-selected repairs.

No discovery, inference, scoring, state mutation, scene writes, or model calls.
Object names come from the current verified binding, never from string matching.
"""
from copy import deepcopy
import math

MAX_MEMBERS = 8
MAX_OBJECT_NAMES = 24
MEASUREMENT_FIELDS = (
    'status', 'a', 'b', 'subject', 'target', 'triangle_hits',
    'penetration_lower_bound_m', 'gap_m', 'gap_lower_bound_m',
    'measurement_basis', 'base_coverage_ratio', 'near_contact_fraction',
    'centre_proxy_margin_m', 'support_absence_confirmed',
    'min_sampled_support_gap_m', 'max_sampled_support_gap_m',
    'support_search_distance_m', 'mesh_clearance_threshold_m', 'risk_flags',
)
CONTACT_FIELDS = (
    'subject', 'target', 'status', 'surface_intrusion_ratio_estimate',
    'surface_intrusion_ratio_interval', 'normalized_depth_lower_bound',
    'sample_count', 'sampling_basis', 'target_scope', 'interval_scope',
)


def measurement_summary(measurement):
    if not isinstance(measurement, dict):
        return {}
    out = {key: deepcopy(measurement[key]) for key in MEASUREMENT_FIELDS if key in measurement}
    witnesses = measurement.get('witnesses') or []
    if isinstance(witnesses, list) and witnesses:
        # Prefer the strongest recorded witness, without inventing a correction.
        total = len(witnesses)
        def depth(x):
            v = x.get('depth_lower_bound_m')
            return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else 0
        witnesses = sorted((x for x in witnesses if isinstance(x, dict)), key=depth, reverse=True)
        out['witnesses'] = [{k: deepcopy(x[k]) for k in ('subject','inside','point','depth_lower_bound_m') if k in x}
                            for x in witnesses[:2]]
        out['witness_count'] = total
        out['witnesses_omitted'] = max(0, total - len(out['witnesses']))
    metrics = measurement.get('contact_metrics') or []
    if isinstance(metrics, list) and metrics:
        out['contact_metrics'] = [{k: deepcopy(x[k]) for k in CONTACT_FIELDS if k in x}
                                  for x in [x for x in metrics if isinstance(x, dict)][:2]]
        out['contact_metric_count'] = len(metrics)
        out['contact_metrics_omitted'] = max(0, len(metrics) - len(out['contact_metrics']))
    return out


def attach_execution_evidence(state, rows):
    """Enrich selected CURRENT physics rows; preserve selection and history."""
    bindings = state.get('asset_bindings', [])
    if isinstance(bindings, dict):
        bindings = [{'instance_id': key, **value} for key, value in bindings.items() if isinstance(value, dict)]
    if not isinstance(bindings, list):
        bindings = []
    byid = {}; conflicts = set()
    for binding in bindings:
        if not isinstance(binding, dict) or not isinstance(binding.get('instance_id'), str):
            continue
        oid = binding['instance_id']
        if oid in byid and byid[oid] != binding:
            conflicts.add(oid)
        byid[oid] = binding
    version = state.get('version')
    latest = next((r for r in reversed(state.get('reports', []))
                   if r.get('verified_version') == version and not r.get('stale')), {})
    evidence = {x['evidence_id']: x for x in latest.get('evidence', []) if x.get('evidence_id')}
    for row in rows:
        if (not str(row.get('kind', '')).startswith('physics')
                or row.get('actionability', 'repair') != 'repair'
                or row.get('evidence_currency') == 'historical_not_rechecked'
                or row.get('last_observed_version') != version):
            continue
        ids = row.get('member_issue_ids') or [row['issue_id']]
        members = []; skipped = []
        for iid in ids[:MAX_MEMBERS]:
            item = state.get('issues', {}).get(iid)
            if not item or item.get('last_observed_version') != version:
                skipped.append(iid); continue
            selectors = []
            for oid in item.get('objects', []):
                binding = byid.get(oid) if oid not in conflicts else None
                raw_names = binding.get('objects', []) if binding else []
                names = list(dict.fromkeys(x for x in raw_names if isinstance(x, str))) if isinstance(raw_names, list) else []
                selectors.append({'instance_id': oid, 'object_names': names[:MAX_OBJECT_NAMES],
                    'object_count': len(names), 'omitted_object_count': max(0, len(names)-MAX_OBJECT_NAMES),
                    'binding_status': 'ambiguous' if oid in conflicts else 'current_measured_group' if binding else 'not_available',
                    'target_status': binding.get('target_status', 'unknown') if binding else 'unknown'})
            refs = [{k: deepcopy(evidence[eid][k]) for k in ('evidence_id','path','report_path','description')
                     if k in evidence[eid]} for eid in item.get('evidence_ids', []) if eid in evidence]
            members.append({'issue_id': iid, 'object_selectors': selectors,
                            'measurement': measurement_summary(item.get('measurement')),
                            'evidence_refs': refs})
        row['execution_evidence'] = {
            'verified_version': version, 'verification_id': latest.get('verification_id'),
            'verified_snapshot_sha256': state.get('scene_sha256'),
            'member_count': len(ids), 'omitted_member_count': max(0, len(ids)-MAX_MEMBERS),
            'unavailable_member_ids': skipped, 'members': members,
            'interpretation': 'Exact measured Blender names, not semantic identity certification. '
                'Witness positions/depths use snapshot-world metres and are NOT proposed translations. '
                'Inspect intended assembly/contact before editing; verify afterward. '
                'Evidence refers to this frozen version, not to the scene after your next edit.',
        }
