"""Versioned executed-repair input, independent of model taxonomy and quality.

Save journals and explicit verify arguments converge here. No success is inferred
from a save, and raw records remain available even when normalization fails.
"""
from copy import deepcopy
from pathlib import Path
import json
from .compact_policy import key
from .storage import read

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
