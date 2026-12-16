"""Report-only aggregation; atomic evidence, identity and repair histories survive."""
from copy import deepcopy
from native3d.advisor.recommendation import priority as recommendation_priority

KEYS = ('collision_merge', 'semanic_merge')


def configure(ledger, verification):
    for key in KEYS:
        value = verification.get('parallel', {}).get(key, False)
        if type(value) is not bool:
            raise ValueError(key + ' must be a boolean')
        ledger[key] = value


def source_provenance(rows, raw):
    """Recover complete source provenance without changing candidate grouping/rank."""
    sources = {}
    for module, findings in raw.items():
        for finding in findings:
            sources.setdefault(finding['issue_id'], set()).add(module)
    for row in rows:
        modules = set(row.get('source_modules', []))
        for iid in row.get('source_issue_ids', [row['issue_id']]):
            modules.update(sources.get(iid, ()))
        row['report_source_modules'] = sorted(modules)


def admit_collisions(rows):
    """Preserve contact evidence without promoting unresolved contacts to repairs."""
    for row in rows:
        if row.get('family') != 'collision':
            continue
        row['collision_assessment'] = {
            'decision': row['global_decision'], 'reason': row.get('global_reason', ''),
            'presence': row.get('presence_assessment', 'unspecified'),
        }
        if recommendation_priority.eligible(row):
            row['collision_reporting'] = 'confirmed_for_repair'


def group_kind(row, ledger):
    if row.get('family') == 'collision':
        return 'collision' if ledger.get('collision_merge') else None
    if ledger.get('semanic_merge') and 'semantic' in row.get('report_source_modules', row.get('source_modules', [])):
        return 'semantic'
    return None


def partition(ledger, rows, k):
    """Reserve one nonempty slot per enabled group, then run unchanged normal selection."""
    groups = {}
    normal = []
    for row in rows:
        kind = group_kind(row, ledger)
        if kind and recommendation_priority.eligible(row) and row.get('priority_score', 1) > 0:
            groups.setdefault(kind, []).append(row)
        else:
            normal.append(row)
    chosen = []
    members = {}
    for kind in ('collision', 'semantic'):
        children = sorted(expand(groups.get(kind, [])), key=recommendation_priority.rank)
        if children and len(chosen) < k:
            representative = children[0]
            chosen.append(representative)
            members[representative['issue_id']] = (kind, children)
    return chosen, normal, members


def facet_key(facet):
    """Keep different counterpart/predicate facts under the same coarse parent."""
    m=facet.get('measurement',{})
    pair=tuple(sorted((str(m['a']),str(m['b'])))) if m.get('a') and m.get('b') else ()
    return (facet.get('issue_id'),pair,facet.get('member_ref','self'),facet.get('presence',0))


def facets(row):
    return row.get('facets') or [dict(issue_id=row.get('source_issue_id',row['issue_id']),
        description=row.get('description',''),measurement=deepcopy(row.get('measurement',{})),
        member_ref=row.get('member_ref','self'),presence=row.get('presence',0))]


def expand(rows):
    """Read old/new display trees as leaves; never inherit aggregate text or scope.

    First occurrence wins for the same condition. Callers place authoritative
    current rows before fallback display/history copies. Distinct facets survive.
    """
    found={};stack=list(reversed(rows or []))
    while stack:
        row=stack.pop()
        if 'report_members' in row or row.get('report_group'):
            stack.extend(reversed(row.get('report_members') or []))
            continue
        key=(row['issue_id'],row.get('subtype'),row.get('member_ref','self'))
        if key not in found:
            found[key]=deepcopy(row)
            continue
        target=found[key]
        joined={facet_key(f):deepcopy(f) for f in facets(target)}
        for f in facets(row):joined.setdefault(facet_key(f),deepcopy(f))
        target['facets']=list(joined.values())
        target['description']='; '.join(dict.fromkeys(f.get('description','') for f in joined.values()))
        target['context_objects']=sorted(set(target.get('context_objects',[])+row.get('context_objects',[])))
        target['source_issue_ids']=list(dict.fromkeys(target.get('source_issue_ids',[])+row.get('source_issue_ids',[])))
    return list(found.values())


def clean_history(ledger):
    """Migrate a working ledger copy; retained receipts and repair bank stay intact."""
    for name in ('candidate_pool','unresolved_findings'):
        if name in ledger:ledger[name]=expand(ledger[name])
    if 'issues' in ledger:
        ledger['issues']={r['issue_id']:r for r in expand(list(ledger['issues'].values()))}


def project(selected, members, task=None):
    task = task or {}
    labels = {n['instance_id']: n.get('label', n['instance_id'])
              for n in task.get('target_graph', {}).get('inventory', [])}
    for binding in task.get('asset_bindings', []):
        iid = binding['instance_id']
        if iid.startswith('unmapped_'):
            labels[iid] = ', '.join(binding.get('objects', [])) or iid
    out = []
    for row in selected:
        group = members.get(row['issue_id'])
        if not group:
            out.append(row)
            continue
        kind, children = group
        children=expand(children)
        card = deepcopy(row)
        # The displayed ID and plan still refer only to this real representative.
        # Every member exposes its own repair ID for exact journal/effect attribution.
        card.update(report_group=kind, report_member_count=len(children),
                    report_members=deepcopy(children),
                    representative_issue_id=row['issue_id'],
                    advice_scope={'issue_ids': [row['issue_id']], 'scope': 'representative_only'},
                    objects=sorted({o for c in children for o in c.get('objects', [])+c.get('context_objects', [])}),
                    details=[])
        label = 'Collision/contact observations in the scene' if kind == 'collision' else 'Semantic relation observations in the scene'
        card['description'] = label + ' (' + str(len(children)) + ' items): ' + '; '.join(
            '[' + c['issue_id'] + '; ' + ' ↔ '.join(labels.get(o, o) for o in
                dict.fromkeys(c.get('objects', [])+c.get('context_objects', []))) + '] ' + c['description'] +
            (' (Review: ' + c.get('global_reason', '') + ')' if kind == 'collision' else '')
            for c in children)
        out.append(card)
    return out
