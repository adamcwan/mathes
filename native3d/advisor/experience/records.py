"""Formal repair records and supporting execution measurements."""

from copy import deepcopy
import math
import json
from pathlib import Path

from native3d.verifier.compact_policy import key
from native3d.runtime.storage import read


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


VERSION = 'repair_record_v2'
EXTRA = {'attempt_id', 'motivation', 'actual_operation', 'mechanism', 'steps',
         'parameters', 'preserve', 'execution_status', 'execution_ref', 'proposal_ref',
         'strategy_type_id', 'source_refs', 'before', 'after', 'before_sha256',
         'after_sha256', 'combined', 'event_ids'}
EXTRA.update({'basis_refs','observed_after','failure_reason','target_scope','record_kind'})
STATUSES = {'executed', 'completed', 'succeeded', 'partial', 'failed', 'unknown',
            'proposed', 'suggested', 'not_executed'}


def clean(row):
    if not isinstance(row, dict):
        raise ValueError('expected repair object')
    ids = row.get('issue_ids') or ([row['issue_id']] if row.get('issue_id') else [])
    instances = row.get('instance_ids', [])
    for values, maximum in ((ids, 30), (instances, 100)):
        if not isinstance(values, list) or len(values) > maximum or any(
                not isinstance(x, str) or not 0 < len(x) <= 100 for x in values):
            raise ValueError('invalid repair target IDs')
    if not ids:
        raise ValueError('repair requires issue_ids')
    feedback=row.get('record_kind')=='strategy_feedback' or (row.get('execution_status')=='not_executed' and bool(row.get('failure_reason')))
    operation = row.get('actual_operation') or row.get('method') or row.get('strategy_summary')
    if feedback:
        if not isinstance(row.get('failure_reason'),str) or not row['failure_reason'].strip():raise ValueError('strategy feedback requires a failure reason')
        operation='strategy_feedback'
    if not isinstance(operation, str) or not operation.strip() or len(operation) > 4000:
        raise ValueError('actual operation/method must contain 1..4000 characters')
    out = {k: deepcopy(row[k]) for k in EXTRA if k in row}
    # Hosts may naturally emit a list of receipts. Canonicalize at this boundary,
    # rather than silently losing provenance and later rejecting real repairs.
    refs = row.get('execution_refs')
    if refs is not None:
        if isinstance(refs, str):
            refs = [refs]
        if not isinstance(refs, list) or len(refs) > 100 or any(
                not isinstance(ref, str) or not ref.strip() for ref in refs):
            raise ValueError('execution_refs must contain nonempty strings')
        source_refs = out.get('source_refs', [])
        if not isinstance(source_refs, list):
            raise ValueError('invalid source_refs')
        out['source_refs'] = list(dict.fromkeys([*source_refs, *refs]))
        if not out.get('execution_ref') and refs:
            out['execution_ref'] = refs[0]
    if not out.get('execution_status') and isinstance(row.get('executed'), bool):
        out['execution_status'] = 'executed' if row['executed'] else 'not_executed'
    out.update(protocol=VERSION, issue_ids=sorted(set(ids)), instance_ids=sorted(set(instances)),
               method=operation.strip(), actual_operation=operation.strip())
    if feedback:out.update(record_kind='strategy_feedback',execution_status='not_executed')
    if row.get('baseline_ref') is not None:
        if not isinstance(row['baseline_ref'], str) or not 0 < len(row['baseline_ref']) <= 100:
            raise ValueError('invalid baseline_ref')
        out['baseline_ref'] = row['baseline_ref']
    for field in ('attempt_id', 'motivation', 'mechanism', 'execution_ref', 'proposal_ref', 'strategy_type_id'):
        if field in out and out[field] is not None and (
                not isinstance(out[field], str) or len(out[field]) > 2000):
            raise ValueError('invalid '+field)
    if 'parameters' in out and not isinstance(out['parameters'], dict):
        raise ValueError('parameters must be an object')
    if 'target_scope' in out and not isinstance(out['target_scope'], dict):
        raise ValueError('target_scope must be an object')
    steps = out.get('steps', [])
    if not isinstance(steps, list) or len(steps) > 32 or any(
            not isinstance(s, dict) or not s.get('op') or not isinstance(s.get('params', {}), dict) for s in steps):
        raise ValueError('steps require op and structured params')
    for field in ('preserve', 'source_refs', 'event_ids'):
        if field in out and (not isinstance(out[field], list) or len(out[field]) > 100):
            raise ValueError('invalid '+field)
    if out.get('execution_status', 'unknown') not in STATUSES:
        raise ValueError('invalid execution_status')
    if len(json.dumps(out, ensure_ascii=False, allow_nan=False)) > 16000:
        raise ValueError('repair record exceeds 16000 characters')
    return out


def semantic_key(row):
    if row.get('record_kind')=='strategy_feedback':
        return key([row['issue_ids'],row.get('proposal_ref'),row.get('failure_reason'),row.get('basis_refs'),row.get('source_refs')])
    return key([row['issue_ids'], row.get('actual_operation') or row.get('method'),
                row.get('parameters', {}), row.get('steps', [])])


def collect(task, state, explicit):
    """Collect only the selected ancestor/current interval; disclose every drop."""
    rows = []; seen = {}; journal_keys = {}; diagnostics = []
    stats = dict(journal_records=0, explicit_records=0, normalized_records=0,
                 rejected_records=0, duplicate_records=0, conflicting_records=0)
    root = Path(task.get('run_root', '.')).resolve()
    before_version = task.get('compare_version')
    after_version = task.get('version', state.get('version'))
    events = task.get('events', state.get('events', []))

    def add(raw, source, event=None, saved=None, index=0):
        stats[source+'_records'] += 1
        try:
            row = clean(raw)
            row['execution_status'] = row.get('execution_status') or 'executed'
            row['record_source'] = 'native_save_journal' if saved is not None else 'explicit_host_submission'
            fingerprint = semantic_key(row)
            if saved is not None:
                row.setdefault('attempt_id', 'A'+key([saved.get('sha256'), index, fingerprint]))
                row.setdefault('event_ids', [event['action_id']])
                row['source_save_sha256'] = saved.get('sha256')
                # The comparison is the verification interval, not an invented
                # individual snapshot at each intermediate save.
                row['intermediate_snapshot_retained'] = False
            elif not row.get('attempt_id') and fingerprint in journal_keys:
                matches = journal_keys[fingerprint]
                if len(matches) == 1:
                    row['attempt_id'] = matches[0]
                else:
                    raise ValueError('ambiguous explicit duplicate of repeated journal operations')
            row.setdefault('attempt_id', 'A'+key([before_version, task.get('snapshot', {}).get('scene_sha256'), fingerprint]))
            aid = row['attempt_id']
            # A reference locates the host's actual-edit report, not proof that
            # its claimed result is correct. Reuse retained save/snapshot IDs;
            # never ask a model to invent audit IDs or promote execution status.
            saved_sha = saved.get('sha256') if saved is not None else None
            snapshot_sha = task.get('snapshot', {}).get('scene_sha256')
            if row.get('record_kind')!='strategy_feedback' and not row.get('execution_ref') and (saved_sha or snapshot_sha):
                row['execution_ref'] = 'repair:' + key([saved_sha or snapshot_sha, aid])
                row['execution_provenance'] = {
                    'kind': 'native_save_journal' if saved_sha else 'host_report_bound_to_snapshot',
                    'scene_sha256': saved_sha or snapshot_sha,
                    'attempt_id': aid,
                    'event_ids': row.get('event_ids', []),
                }
            if aid in seen:
                if semantic_key(seen[aid]) != fingerprint or seen[aid]['execution_status'] != row['execution_status']:
                    stats['conflicting_records'] += 1
                    raise ValueError('attempt_id conflicts with an existing actual operation')
                stats['duplicate_records'] += 1
                # A richer explicit resubmission may supply a real receipt for
                # an earlier journal row. It is still the same repair/effect.
                previous = seen[aid]
                if row.get('execution_ref') and (not previous.get('execution_ref') or
                        (previous.get('execution_provenance') and not row.get('execution_provenance'))):
                    previous['execution_ref'] = row['execution_ref']
                    previous.pop('execution_provenance', None)
                    if row.get('execution_provenance'):
                        previous['execution_provenance'] = deepcopy(row['execution_provenance'])
                if row.get('source_refs'):
                    previous['source_refs'] = list(dict.fromkeys([
                        *previous.get('source_refs', []), *row['source_refs']]))
                return
            seen[aid] = row; rows.append(row); stats['normalized_records'] += 1
            if saved is not None:
                journal_keys.setdefault(fingerprint, []).append(aid)
        except (ValueError, TypeError) as exc:
            stats['rejected_records'] += 1
            diagnostics.append({'source': source, 'record_index': index, 'reason': str(exc)[:200]})

    visited = set()
    for event in events:
        av = event.get('after_version', -1)
        if not event.get('ok') or (before_version is not None and av <= before_version):
            continue
        if after_version is not None and av > after_version:
            continue
        path = event.get('native_save_record_path')
        if not path or path in visited:
            continue
        visited.add(path)
        try:
            p = Path(path).resolve(); p.relative_to(root/'state/native_saves')
            data = read(p)
            if not isinstance(data, dict): raise ValueError('missing journal')
            for saved in data.get('records', []):
                for index, raw in enumerate(saved.get('repair_attempts', [])):
                    add(raw, 'journal', event, saved, index)
        except (ValueError, OSError, TypeError) as exc:
            diagnostics.append({'source': 'journal', 'reason': str(exc)[:200]})
    if explicit is not None:
        if not isinstance(explicit, list):
            diagnostics.append({'source': 'explicit', 'reason': 'repair_attempts must be a list'})
        else:
            for index, raw in enumerate(explicit): add(raw, 'explicit', index=index)
    stats['bound_attempts'] = len(rows)
    stats['assessment_targets'] = sum(len(r['issue_ids']) for r in rows)
    stats['status'] = 'repair_ingest_incomplete' if diagnostics else 'complete'
    task['repair_ingestion'] = {**stats, 'diagnostics': diagnostics}
    return rows
