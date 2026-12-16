"""Conservative scope advice. It never promotes local evidence to full coverage."""
from .issue_protocol import snapshot_identity
from .memory import scene_diff, same_value


def suggest(state):
    reports = [r for r in state.get('reports', []) if r.get('status') == 'completed'
               and not r.get('stale') and r.get('snapshot') and r.get('scope') == 'scene']
    if not reports:
        return {'scope': 'scene', 'targets': [], 'reasons': ['No completed baseline with dependency metadata'], 'advisory': True}
    previous = reports[-1]
    current = snapshot_identity(state)
    reasons = [k + ' changed' for k in ('graph_version', 'registry_sha256', 'camera_sha256', 'reference_sha256')
               if previous['snapshot'].get(k) != current.get(k)]
    baseline = state.get('versions', {}).get(str(previous['verified_version']))
    ancestors = set(); version = state['version']
    while version is not None and str(version) in state['versions']:
        ancestors.add(version); version = state['versions'][str(version)]['parent']
    if not baseline or previous['verified_version'] not in ancestors:
        reasons.append('Baseline is unavailable or is not an ancestor')
    before = baseline['manifest'] if baseline else {}
    after = state['manifest']
    # Lighting/background changes can invalidate every visual comparison.
    if not same_value(before.get('world'), after.get('world')) or not same_value(before.get('render_settings'),after.get('render_settings')):
        reasons.append('World lighting/render settings changed')
    diff = scene_diff(before, after)
    touched = set(sum(diff.values(), []))
    if not touched and baseline and baseline.get('sha256')!=state.get('scene_sha256'):
        reasons.append('Scene bytes changed without localized manifest changes')
    bindings = state.get('asset_bindings', [])
    for name in touched:
        row = after.get('objects', {}).get(name) or before.get('objects', {}).get(name, {})
        if row.get('type') in ('LIGHT', 'CAMERA'):
            reasons.append('Lighting/camera object changed'); break
    targets = {b['instance_id'] for b in bindings if touched.intersection(b.get('objects', []))}
    if touched - {n for b in bindings for n in b.get('objects', [])}:
        reasons.append('Unmapped changed objects need global review')
    shell_ids={n['instance_id'] for n in state.get('target_graph',{}).get('inventory',[])
               if n.get('role')=='shell' or n.get('category') in ('wall','floor','ceiling')}
    for b in bindings:
        if b['instance_id'] in targets and (b.get('structural_role') or b['instance_id'] in shell_ids):
            reasons.append('Room shell changed'); break
    if reasons:
        return {'scope': 'scene', 'targets': [], 'compare_version': previous['verified_version'],
                'reasons': sorted(set(reasons)), 'advisory': True}
    # Include relation neighbours and current AABB neighbours, not just the
    # target being edited. All pairs are still checked in the shared probe.
    neighbours = set(targets)
    for edge in state.get('target_graph', {}).get('relations', []):
        if targets.intersection((edge['subject'], edge['target'])):
            neighbours.update((edge['subject'], edge['target']))
    from .scene_contract import asset_facts
    assets = asset_facts(after, bindings)
    for iid in targets:
        a = assets.get(iid)
        if not a: continue
        for other, b in assets.items():
            if all(a['bbox_min'][k] - .1 <= b['bbox_max'][k] and b['bbox_min'][k] - .1 <= a['bbox_max'][k] for k in range(3)):
                neighbours.add(other)
    return {'scope': 'local' if neighbours else 'scene', 'targets': sorted(neighbours),
            'compare_version': previous['verified_version'], 'advisory': True,
            'reasons': ['Changed assets plus relation/contact neighbours' if neighbours else 'No localized changes; do not create a redundant verification'],
            'final_delivery_requires': 'Current full four-branch verification; local reports never satisfy finish'}
