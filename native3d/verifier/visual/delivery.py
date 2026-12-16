"""Select comparable visual history and project observer findings."""

from copy import deepcopy
from pathlib import Path


def visual_review_alerts(rows):
    """Surface bounded image-fidelity reviews without changing repair ranking."""
    reviews=[r for r in rows if r.get('kind','').startswith('visual_') and r.get('actionability')=='review'
             and r.get('severity')=='major' and r.get('status','open') not in ('resolved','dismissed')]
    reviews.sort(key=lambda r:(-float(r.get('confidence',0)),r.get('issue_id','')))
    chosen=[]
    for kind in ('visual_relative_position','visual_visible_face_projection'):
        match=next((r for r in reviews if r.get('kind')==kind),None)
        if match:chosen.append(match)
    for row in reviews:
        if len(chosen)>=3:break
        if row not in chosen:chosen.append(row)
    def objects(row):
        values=row.get('objects',[])
        return {'objects':values[:6],'object_count':len(values),'omitted_object_count':max(0,len(values)-6)}
    alerts=[{**{k:r[k] for k in ('issue_id','kind','severity','actionability','description','confidence') if k in r},
             **objects(r),'evidence_ids':(r.get('evidence_ids') or (r.get('measurement') or {}).get('evidence_ids',[]))[:6],
             'evidence_id_count':len((r.get('evidence_ids') or (r.get('measurement') or {}).get('evidence_ids',[]))),
             'omitted_evidence_id_count':max(0,len((r.get('evidence_ids') or (r.get('measurement') or {}).get('evidence_ids',[])))-6),
             'limitation':(r.get('measurement') or {}).get('evidence_limitations') or
                'Visible discrepancy needs cause assessment. No metric move or world rotation is certified.'} for r in chosen]
    index=[[r['issue_id'],r.get('kind'),r.get('objects',[])[:3],len(r.get('objects',[])),max(0,len(r.get('objects',[]))-3)] for r in reviews[:24]]
    return {'visual_review_count':len(reviews),'visual_review_alerts':alerts,
            'visual_review_index':{'columns':['issue_id','kind','objects','object_count','omitted_object_count'],
                                   'rows':index,'omitted_count':max(0,len(reviews)-24)},
            'visual_review_policy':'Evidence reviews, separate from direct repair recommendations; full subjects and evidence remain in report.'}


def compact_coverage(coverage):
    if not isinstance(coverage,dict):return coverage
    out=deepcopy(coverage);full=out.get('visual_windows')
    if not isinstance(full,dict):return out
    keys=('protocol','status','observer_calls','elapsed_seconds','regions_path','sam_calls')
    card={k:full[k] for k in keys if k in full}
    card.update(audit_count=len(full.get('audit',[])),facing_check_count=len(full.get('facing_checks',[])),
        relation_check_count=len(full.get('relation_checks',[])),subject_check_count=len(full.get('subject_checks',[])),acceptable_deviation_count=len(full.get('acceptable_deviations',[])),
        failed_observer_count=len(full.get('failures',{})),missing_audit_count=len(full.get('missing_audit',[])),
        coverage_gap_count=len(full.get('coverage_gaps',[])),
        audit_conflict_count=len(full.get('audit_conflicts',[])),
        omitted_details='Full visual evidence, per-subject checks, task timing and acceptable deviations remain in the verification report.')
    card['failed_observers']=list(full.get('failures',{}))
    out['visual_windows']=card;return out


def scene_level_findings(rows,recommendations=None,adjudicated_issue_ids=None):
    """Disclose up to four adjudicated scene checks without reprioritizing them."""
    keys={'scene_lighting','scene_camera_projection','scene_architectural_anchors','scene_wall_mounted_layout'}
    grouped={};judged=None if adjudicated_issue_ids is None else set(adjudicated_issue_ids)
    for row in rows:
        if judged is not None and not judged.intersection([row.get('issue_id')]+row.get('aliases',[])):continue
        m=row.get('measurement') or {};key=m.get('finding_key')
        if key not in keys or m.get('source_task')!='visual_global' or row.get('status') in ('resolved','dismissed'):continue
        if row.get('actionability') not in ('repair','review'):continue
        if key not in grouped or row.get('confidence',0)>grouped[key].get('confidence',0):grouped[key]=row
    ranked={r['issue_id'] for r in recommendations or []}
    cards=[]
    for key,row in sorted(grouped.items()):
        objects=row.get('objects',[]);evidence=row.get('evidence_ids') or (row.get('measurement') or {}).get('evidence_ids',[])
        cards.append({**{k:deepcopy(row[k]) for k in ('issue_id','kind','severity','actionability','description','confidence') if k in row},
            'scene_check':key,'objects':objects[:6],'object_count':len(objects),'omitted_object_count':max(0,len(objects)-6),
            'evidence_ids':evidence[:6],'evidence_count':len(evidence),
            'in_priority_list':bool(ranked.intersection([row['issue_id']]+row.get('aliases',[]))) if recommendations is not None else None,
            'interpretation':'Adjudicated visible difference; not an automatic edit or metric correction.'})
    return {'scene_level_findings':cards,'scene_level_finding_count':len(grouped),
            'scene_level_policy':'Bounded disclosure outside the ranked list; severity and actionability are unchanged.'}


def eligible_visual(report):
    if report.get('stale') or report.get('status') not in ('completed','partial'):return False
    if report.get('branches',{}).get('visual',{}).get('status')!='completed':return False
    return any(e.get('evidence_id')=='visual_current' and e.get('path') and Path(e['path']).is_file()
               for e in report.get('evidence',[]))

def select_baseline(reports,ancestors):
    return next((r['verified_version'] for r in reversed(reports)
        if r.get('verified_version') in ancestors and eligible_visual(r)),None)
