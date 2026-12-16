"""Incremental calibrated classification with auditable invalidation and merges."""
from copy import deepcopy
from pathlib import Path
import json

from native3d.runtime.storage import write
from native3d.verifier.compact_policy import key
from native3d.advisor.bank import bank, identify
from native3d.advisor.pipeline import KINDS as OPS
from native3d.verifier.ranking.candidates import FAMILIES, family, obj_schema
from native3d.advisor.strategy.context import VERSION, CORE, LABELS_SHA256, REGEN_ID, REGEN
from native3d.advisor.strategy.identity import regeneration_request, variant_record

EXECUTED = {'executed', 'completed', 'succeeded', 'partial'}


def schema():
    text = {'type': 'string', 'maxLength': 360}
    pair = {'type': 'array', 'minItems': 2, 'maxItems': 2, 'items': {'type': 'string'}}
    return obj_schema({
        'p': {'type': 'array', 'items': pair}, 'a': {'type': 'array', 'items': pair},
        'n': {'type': 'array', 'items': obj_schema({
            'ref': {'type': 'string'}, 'problem': {'type': 'string', 'enum': FAMILIES},
            'name': {'type': 'string', 'maxLength': 140}, 'basis': text, 'rule': text,
            'action': text, 'when': text, 'exclude': text,
            'op': {'type': 'string', 'enum': OPS}})},
        'm': {'type': 'array', 'items': pair},
        'v': {'type': 'array', 'items': {'type':'array', 'minItems':4, 'maxItems':4, 'items':{'type':'string', 'maxLength':300}}},
        'invalid': {'type': 'array', 'items': pair}, 'pending': {'type': 'array', 'items': pair}})


def invalid_reason(a):
    if a.get('execution_status') == 'not_executed':
        return 'NOT_EXECUTED'
    operation = a.get('actual_operation') or a.get('method')
    if not isinstance(operation, str) or not operation.strip():
        return 'NO_REPAIR_STRATEGY'
    if a.get('execution_status') not in EXECUTED or not a.get('execution_ref'):
        return 'EXECUTION_UNCONFIRMED'
    if not str(a.get('motivation') or '').strip() or not str(a.get('mechanism') or '').strip():
        return 'MISSING_BASIS'
    return None


def canonical(b, sid):
    seen = set()
    while sid in b['strategy_types'] and b['strategy_types'][sid].get('merged_into'):
        if sid in seen:
            return None
        seen.add(sid)
        sid = b['strategy_types'][sid]['merged_into']
    return sid if sid in b['strategy_types'] else None


def active(card):
    return card.get('version') == VERSION and not card.get('merged_into') and bool(card.get('source_attempt_ids'))


def _archive_binding(b, case):
    if case.get('strategy_policy_version') != VERSION:
        b.setdefault('strategy_binding_archive_v3', {}).setdefault(case['case_id'], {}).setdefault(
            case.get('strategy_policy_version') or 'unclassified', {
                k: deepcopy(case.get(k)) for k in
                ('strategy_type_id', 'classification_status', 'strategy_policy_version', 'strategy_variant')})
        b.setdefault('strategy_binding_archive', {}).setdefault(case['case_id'], {
            k: deepcopy(case.get(k)) for k in ('strategy_type_id', 'classification_status', 'strategy_policy_version')})


def invalidate(b, attempt_id, reason):
    for case in b['attempts'].values():
        if case['attempt_id'] == attempt_id:
            _archive_binding(b, case)
            case.update(strategy_type_id=None, classification_status='invalid',
                        classification_reason=reason, strategy_policy_version=VERSION)


def prepare(ledger, current, batch, model_config):
    b = bank(ledger)
    b['strategy_policy_version'] = VERSION
    questions, attempts, rejected = {}, {}, {}
    seen = set()
    for row in [*[x['issue'] for x in batch], *current]:
        if row['issue_id'] in seen:
            continue
        seen.add(row['issue_id'])
        questions['Q' + str(len(questions) + 1)] = row
    # All formal reports retain a disposition, including missing/unexecuted ones.
    for item in batch:
        a = deepcopy(item['attempt'])
        old = next((v for v in attempts.values() if v['attempt_id'] == a['attempt_id']), None)
        if old is not None:
            old['issue_ids'] = sorted(set(old.get('issue_ids', []) + a.get('issue_ids', [])))
        else:
            attempts['A' + str(len(attempts) + 1)] = a
    # Migrate old actual records incrementally; never import an old aggregate mean.
    for case in b['attempts'].values():
        if len(attempts) >= 6:
            break
        if case.get('strategy_policy_version') == VERSION or not case.get('executed'):
            continue
        if any(a['attempt_id'] == case['attempt_id'] for a in attempts.values()):
            continue
        a = deepcopy(case)
        a['issue_ids'] = [c['issue_id'] for c in b['attempts'].values() if c['attempt_id'] == a['attempt_id']]
        attempts['A' + str(len(attempts) + 1)] = a
        for iid in a['issue_ids']:
            if iid not in seen:
                inst = b['instances'][b['aliases'][iid]]
                row = {'issue_id': iid, 'description': inst.get('condition', ''),
                       'objects': inst.get('objects', []), 'family': (inst.get('problem_type_id') or 'P_appearance_geometry')[2:]}
                questions['Q' + str(len(questions) + 1)] = row
                seen.add(iid)
    send = {}
    for ref, a in attempts.items():
        reason = invalid_reason(a)
        if reason:
            rejected[ref] = reason
            invalidate(b, a['attempt_id'], reason)
            continue
        cases = [c for c in b['attempts'].values() if c['attempt_id'] == a['attempt_id'] and c.get('executed')]
        if cases and all(c.get('strategy_policy_version') == VERSION and
                         c.get('classification_status') == 'classified' and
                         active(b['strategy_types'].get(canonical(b, c.get('strategy_type_id')), {})) for c in cases):
            continue
        send[ref] = a
    # This bounded directory is explicit about completeness; no silent duplicate creation.
    catalog = {sid: {k: deepcopy(v.get(k)) for k in
               ('label', 'problem_type_id', 'problem_type_ids', 'basis', 'rule', 'action', 'requires', 'exclude', 'operation_kind')}
               for sid, v in sorted(b['strategy_types'].items()) if active(v)}
    complete = len(catalog) <= 80
    catalog = dict(list(catalog.items())[:80])
    qsend = {}
    for ref, row in questions.items():
        iid = row.get('issue_instance_id') or b['aliases'].get(row['issue_id'])
        inst = b['instances'].get(iid, {})
        if not inst.get('problem_type_id') or any(row['issue_id'] in a.get('issue_ids', []) for a in send.values()):
            qsend[ref] = row
    payload = {'version': VERSION, 'calibration_sha256': LABELS_SHA256,
        'catalog_complete': complete, 'q': [[r, q.get('description', ''), family(q)] for r, q in qsend.items()],
        'a': [{'ref': ref, 'q': [qr for qr, q in questions.items() if q['issue_id'] in a.get('issue_ids', [])],
               **{k: a.get(k) for k in ('motivation', 'mechanism', 'actual_operation', 'steps', 'parameters', 'execution_status', 'execution_ref', 'target_scope')}}
              for ref, a in send.items()], 'catalog': catalog}
    signature = key([VERSION, CORE, payload, {k: model_config.get(k) for k in
                     ('base_url', 'model', 'reasoning_effort', 'max_output_tokens')}])
    return payload, questions, attempts, rejected, signature


def merge(b, source, target):
    source, target = canonical(b, source), canonical(b, target)
    if not source or not target or source == target:
        return False
    a, z = b['strategy_types'][source], b['strategy_types'][target]
    if REGEN_ID in (source,target):
        return False  # The built-in boundary cannot be merged into an unrelated method.
    if not active(a) or not active(z):
        return False
    # Source cards/records stay auditable. Utility is always recomputed from cases.
    a['merged_into'] = target
    for c in b['attempts'].values():
        if c.get('strategy_type_id') == source:
            c.setdefault('strategy_binding_history', []).append(source)
            c['strategy_type_id'] = target
    for field in ('source_attempt_ids', 'problem_type_ids', 'operation_kinds'):
        z[field] = sorted(set(z.get(field, []) + a.get(field, [])))
    z.setdefault('variants', []).append({k: deepcopy(a.get(k)) for k in
        ('strategy_type_id', 'label', 'basis', 'rule', 'action', 'requires', 'exclude', 'operation_kind')})
    b.setdefault('strategy_merges', []).append({'source': source, 'target': target, 'version': VERSION})
    return True


def commit(ledger, result, questions, attempts, rejected=None):
    b = bank(ledger)
    b['mechanism_protocol'] = 'mechanism_v2'
    b['strategy_policy_version'] = VERSION
    rejected = dict(rejected or {})
    pending, invalid_rows = [], []
    bp = ba = merged = 0
    before = {s for s, c in b['strategy_types'].items() if active(c)}
    seenp = set()
    for ref, f in result.get('p', []):
        if ref not in questions or f not in FAMILIES or ref in seenp:
            pending.append([ref, 'INVALID_PROBLEM_BINDING']); continue
        seenp.add(ref)
        row = questions[ref]
        if ledger.get('problem_policy')=='hierarchical_v1' and f!=family(row):
            pending.append([ref,'PARENT_FAMILY_CONFLICT']);continue
        iid = row.get('issue_instance_id') or b['aliases'].get(row['issue_id']) or identify(ledger, row)
        pid = 'P_' + f
        b['problem_types'].setdefault(pid, {'problem_type_id': pid, 'label': f, 'definition': f, 'version': VERSION})
        b['instances'][iid].update(problem_type_id=pid, classification_status='classified')
        row['problem_type_id'] = pid
        bp += 1
    for ref, reason in result.get('invalid', []):
        if ref in attempts:
            rejected[ref] = reason if reason in ('NO_REPAIR_STRATEGY', 'MISSING_BASIS', 'NOT_EXECUTED', 'EXECUTION_UNCONFIRMED') else 'NO_REPAIR_STRATEGY'
    for ref, reason in rejected.items():
        if ref in attempts:
            invalidate(b, attempts[ref]['attempt_id'], reason)
            invalid_rows.append({'ref': ref, 'attempt_id': attempts[ref]['attempt_id'], 'reason': reason})
    cards = {}
    duplicate_cards = set()
    for card in result.get('n', []):
        if card['ref'] in cards:
            duplicate_cards.add(card['ref'])
        cards[card['ref']] = card
    created, seena = {}, set()
    variants = {}
    for row in result.get('v', []):
        if len(row) == 4 and row[0] in attempts:
            variants[row[0]] = row
    normalized = []
    bindings = dict(result.get('a', []))
    for ref, a in attempts.items():
        already = [c for c in b['attempts'].values() if c['attempt_id']==a['attempt_id']]
        classified = already and all(c.get('strategy_policy_version')==VERSION and
            c.get('classification_status')=='classified' for c in already)
        if (not classified or ref in bindings) and ref not in rejected and not invalid_reason(a) and regeneration_request(a):
            bindings[ref] = REGEN_ID
            normalized.append(ref)
    for ref, sid in bindings.items():
        if ref not in attempts or ref in rejected or ref in seena:
            continue
        seena.add(ref)
        a = attempts[ref]
        reason = invalid_reason(a)
        if reason:
            invalidate(b, a['attempt_id'], reason)
            invalid_rows.append({'ref': ref, 'attempt_id': a['attempt_id'], 'reason': reason}); continue
        cases = [c for c in b['attempts'].values() if c['attempt_id'] == a['attempt_id'] and c.get('executed')]
        if not cases:
            pending.append([ref, 'EXECUTION_UNCONFIRMED']); continue
        if sid == REGEN_ID and not regeneration_request(a):
            pending.append([ref, 'REGEN_EXECUTION_PATH_UNCONFIRMED']); continue
        if sid == REGEN_ID:
            cards[REGEN_ID] = dict(REGEN, problem='appearance_geometry', ref=REGEN_ID)
        if sid in duplicate_cards:
            pending.append([ref, 'DUPLICATE_NEW_CARD']); continue
        if sid in cards:
            card = cards[sid]
            if card.get('problem') not in FAMILIES or any(not str(card.get(k) or '').strip() for k in ('name', 'basis', 'rule', 'action', 'when')):
                pending.append([ref, 'INCOMPLETE_STRATEGY_CARD']); continue
            if card.get('op') == 'quality_replacement' and not regeneration_request(a):
                pending.append([ref, 'REGEN_EXECUTION_PATH_UNCONFIRMED']); continue
            realid = REGEN_ID if sid == REGEN_ID else 'S' + key([VERSION, card['basis'], card['rule'], card['action']])
            if realid not in b['strategy_types']:
                b['strategy_types'][realid] = {'strategy_type_id': realid, 'problem_type_id': 'P_' + card['problem'],
                    'problem_type_ids': ['P_' + card['problem']], 'label': card['name'], 'protocol': 'mechanism_v2',
                    'version': VERSION, 'operation_kind': card['op'], 'operation_kinds': [card['op']],
                    'basis': card['basis'], 'rule': card['rule'], 'action': card['action'], 'boundary': card['when'],
                    'mechanism': '; '.join(card[k] for k in ('basis', 'rule', 'action')),
                    'requires': [card['when']], 'exclude': [card['exclude']] if card.get('exclude') else [],
                    'steps_template': [card['action']], 'slots': {'instance_parameters': 'remeasure_or_reestimate'},
                    'preserve': [], 'check': 'Evaluate independently against reference and before/after evidence', 'source_attempt_ids': [], 'invariants_status': 'recorded',
                    'calibration_sha256': LABELS_SHA256}
            created[sid] = realid
            sid = realid
        sid = canonical(b, sid)
        definition = b['strategy_types'].get(sid, {})
        if definition.get('version') != VERSION:
            pending.append([ref, 'UNREVIEWED_STRATEGY_VERSION']); continue
        valid = [c for c in cases if b['instances'][c['issue_instance_id']].get('problem_type_id')]
        if not valid:
            pending.append([ref, 'MISSING_PROBLEM_TYPE']); continue
        for c in valid:
            _archive_binding(b, c)
            c.update(strategy_type_id=sid, classification_status='classified', classification_reason=None, strategy_policy_version=VERSION)
            if ref in variants or not c.get('strategy_variant'):
                c['strategy_variant'] = variant_record(a, variants.get(ref))
            pid = b['instances'][c['issue_instance_id']]['problem_type_id']
            definition['problem_type_ids'] = sorted(set(definition.get('problem_type_ids', []) + [pid]))
        definition['source_attempt_ids'] = sorted(set(definition['source_attempt_ids'] + [a['attempt_id']]))
        ba += 1
    for source, target in result.get('m', []):
        s, t = created.get(source, source), created.get(target, target)
        if merge(b, s, t):
            merged += 1
        else:
            pending.append([source, 'INVALID_OR_REDUNDANT_MERGE'])
    for sid in list(b['strategy_types']):
        c = b['strategy_types'][sid]
        if c.get('version') == VERSION and not c.get('source_attempt_ids'):
            del b['strategy_types'][sid]
    for ref, reason in result.get('pending', []):
        if ref in attempts and ref not in rejected and ref not in seena:
            pending.append([ref, reason])
    for ref, a in attempts.items():
        cases = [c for c in b['attempts'].values() if c['attempt_id'] == a['attempt_id']]
        if ref not in rejected and not any(c.get('strategy_policy_version') == VERSION and
                c.get('classification_status') in ('classified', 'invalid') for c in cases) and not any(p[0] == ref for p in pending):
            pending.append([ref, 'MISSING_CLASSIFICATION'])
    new = len({s for s, c in b['strategy_types'].items() if active(c)} - before)
    b['catalog_version'] += int(bool(new or merged))
    report = {'version': VERSION, 'calibration_sha256': LABELS_SHA256, 'problem_bindings': bp,
              'attempt_bindings': ba, 'new_strategies': new, 'merged_strategies': merged,
              'canonicalized_regeneration': normalized,
              'invalid': invalid_rows, 'invalid_count': len(invalid_rows), 'pending': pending}
    b['last_learning'] = deepcopy(report)
    return report


def run(ledger, current, batch, folder, request, api, *, similarity=None):
    payload, questions, attempts, rejected, signature = prepare(ledger, current, batch, api)
    cache = ledger.setdefault('taxonomy_cache', {})
    needed = bool(payload['q'] or payload['a'])
    # Retain an existing classification rather than making another call for hints.
    if similarity and needed and signature not in cache:
        hints = similarity.taxonomy(payload, questions, attempts, bank(ledger))
        if hints:
            from native3d.advisor.similarity import ENCODER
            payload['similarity_hints'] = hints
            signature = key([signature, ENCODER, hints])
    hit = signature in cache
    result = {'p': [], 'a': [], 'n': [], 'm': [], 'v': [], 'invalid': [], 'pending': []}
    if needed:
        if hit:
            result = deepcopy(cache[signature])
        else:
            record = request('taxonomy', CORE, payload, schema(), [], folder, 'taxonomy',
                             row_fields=['p', 'a', 'n', 'm', 'v', 'invalid', 'pending'])
            result = record['result']
            if not record.get('section_validation_errors'):
                cache[signature] = deepcopy(result)
    report = commit(ledger, result, questions, attempts, rejected)
    report.update(cache_hit=hit, input_chars=len(json.dumps(payload, ensure_ascii=False)), model_requests=int(needed and not hit))
    write(Path(folder) / 'learning.json', report)
    return report
