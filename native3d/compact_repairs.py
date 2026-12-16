"""Small repair evidence adapters; no inference, rendering or quality gate."""
from copy import deepcopy
from pathlib import Path
from .storage import digest


def bind_before(task, state):
    """Use the exact selected ancestor's saved RGB, including across restarts."""
    if not task.get('compact_attempts') or task.get('compare_version') is None:
        return
    from .visual_history import eligible_visual
    for report in reversed(state.get('reports', [])):
        if report.get('verified_version') != task['compare_version'] or not eligible_visual(report):
            continue
        snapshot=report.get('snapshot', {})
        current=task.get('snapshot', {})
        if any(snapshot.get(k) != current.get(k) for k in ('reference_sha256','graph_version')
               if k in snapshot or k in current):
            continue
        baseline=task.get('snapshot_refs',{}).get('baseline')
        before_sha=snapshot.get('scene_sha256') or state.get('versions',{}).get(str(report['verified_version']),{}).get('sha256')
        if baseline and (before_sha!=baseline['sha256'] or report['verified_version']!=baseline['scene_version']):
            task['before_binding_limit']='baseline_scene_hash_mismatch';continue
        evidence=next((e for e in report['evidence'] if e.get('evidence_id')=='visual_current'
                  and e.get('path') and Path(e['path']).is_file()),None)
        if evidence is None:continue
        path=evidence['path'];image_sha=digest(Path(path))
        if baseline and evidence.get('image_sha256') and evidence['image_sha256']!=image_sha:
            task['before_binding_limit']='before_image_hash_mismatch';continue
        task['compact_before']={'path':path,'image_sha256':image_sha,
            'scene_version':report['verified_version'],'verification_id':report.get('verification_id'),
            'source':'previous_verification_current_rgb'}
        if baseline:
            task['compact_before']['snapshot_id']=baseline['snapshot_id']
            task['compact_before']['binding_validation']='image_and_scene_receipt' if evidence.get('image_sha256') else 'legacy_scene_receipt_current_image_hash'
        if before_sha:
            task['compact_before']['scene_sha256'] = before_sha
        return


def positive_checks(task, branches):
    """Keep a satisfied atomic check tied to its historical subject/condition."""
    history={r['issue_id']:r for r in task.get('verifier_history', [])}
    checks=[];seen=set()
    for branch_name,branch in branches.items():
        for raw in branch.get('positive_rechecks', []):
            old=history.get(raw.get('issue_id'))
            if not old or raw.get('satisfied') is not True:
                continue
            objects=raw.get('measurement', {}).get('objects') or old.get('objects', [])
            if set(objects) != set(old.get('objects', [])):
                continue
            identity=(raw['issue_id'],branch_name,tuple(sorted(objects)))
            if identity in seen:continue
            seen.add(identity)
            # A contradictory active measurement is not silently erased.
            conflict=any((r.get('issue_id')==raw['issue_id'] or
                          (r.get('kind')==old.get('kind') and set(r.get('objects',[]))==set(objects)))
                         and r.get('measurement',{}).get('status')=='confirmed'
                         for r in branch.get('issues', []))
            checks.append({**deepcopy(raw),'branch':branch_name,'check_kind':old.get('kind'),
                'objects':list(objects),'scope':'specific_historical_check',
                'conflicting_current_finding':conflict})
    return checks


def persist_check_facts(ledger, outcomes, checks):
    """Persist tool facts separately from the model's overall effect judgement."""
    ledger['current_check_rechecks']=deepcopy(checks)
    for outcome in outcomes:
        matches=[c for c in checks if c['issue_id']==outcome['issue_id']]
        if not matches:continue
        outcome['check_results']=deepcopy(matches)
        outcome['check_status']='conflicting' if any(c['conflicting_current_finding'] for c in matches) else 'satisfied'
        case=(ledger.get('advisor_bank',{}).get('attempts',{}).get(outcome['case_id'])
              or ledger['cases'].get(outcome['case_id']))
        if case is not None:
            case['check_results']=deepcopy(matches)
            case['check_status']=outcome['check_status']
