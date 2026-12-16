"""Separate builder experience and verifier-owned issue decisions."""
from __future__ import annotations
import hashlib
import math
from datetime import datetime, timezone
from native3d.runtime.storage import write,read
from native3d.verifier.reporting.issue_protocol import canonical_key,issue_card
from native3d.modeling.scene_contract import stable_issue

SEVERITY = {'critical':0,'major':1,'minor':2,'info':3}


def same_value(a,b):
    """Ignore Blender's float32 decomposition jitter, not meaningful scene edits."""
    if isinstance(a,bool) or isinstance(b,bool):return a==b
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):
        return math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-5)
    if isinstance(a,dict) and isinstance(b,dict):return a.keys()==b.keys() and all(same_value(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):return len(a)==len(b) and all(same_value(x,y) for x,y in zip(a,b))
    return a==b

def short_event(e):
    row=dict(e)
    if row.get('diff'):
        row['diff_counts']={k:len(v) for k,v in row['diff'].items()}
        row['diff']={k:v[:12] for k,v in row['diff'].items()}
    return row


def event(state, kind, *, ok, before, after, intent='', issue_ids=None, diff=None, error=None):
    row={'action_id':len(state['events'])+1,'created_at':datetime.now(timezone.utc).isoformat(),'kind':kind,'ok':ok,'before_version':before,
         'after_version':after,'intent':intent,'addresses_issue_ids':issue_ids or [],
         'diff':diff or {},'error':error}
    state['events'].append(row)
    return row


def scene_diff(before, after):
    a,b=before.get('objects',{}),after.get('objects',{})
    return {'added':sorted(b.keys()-a.keys()),'removed':sorted(a.keys()-b.keys()),
            'changed':sorted(k for k in a.keys()&b.keys() if not same_value(a[k],b[k]))}


def invalidate(state, diff, full=False):
    touched=set(diff.get('added',[])+diff.get('removed',[])+diff.get('changed',[]))
    # Observations use logical instance IDs; execution diffs use Blender part names.
    touched.update(b['instance_id'] for b in state.get('asset_bindings',[]) if touched.intersection(b.get('objects',[])))
    for issue in state['issues'].values():
        if full or touched.intersection(issue.get('objects',[])) or not issue.get('objects'):
            issue['status']='needs_review'


def apply_report(state, report):
    if report['status'] not in ('completed','partial') or report.get('stale') or report['verified_version']!=state['version']:
        return
    observed=set()
    evidence_verification_id=report.get('evidence_verification_id') or report['verification_id']
    v2=report.get('coverage',{}).get('completion_protocol')=='verification_completion_v2'
    bounded=report.get('coverage',{}).get('completion_revision')=='bounded_completion_v3'
    def independently_reviewed(branches,iid=None,positive=False):
        coverage=report.get('coverage',{})
        return v2 and ((not bounded and coverage.get('adjudication_complete')) or iid in coverage.get('adjudicated_issue_ids',[]) or
            (positive and iid in coverage.get('positive_rechecked_issue_ids',[]))) and any(
            report.get('branches',{}).get(b,{}).get('status')=='completed' for b in branches)
    for finding in report.get('issues',[]):
        iid=finding.get('issue_id')
        if not iid:
            identity='|'.join(sorted(finding.get('objects',[])))+'|'+finding.get('kind','visual')+'|'+finding['description']
            iid='I'+hashlib.sha256(identity.encode()).hexdigest()[:12]
        old=state['issues'].get(iid,{})
        # Preserve an established issue ID across equivalent cross-branch findings.
        key=canonical_key(finding)
        equivalent=[(k,v) for k,v in state['issues'].items() if k!=iid and
                    ((key is not None and canonical_key(v)==key) or iid in v.get('aliases',[]) or k in finding.get('aliases',[]))]
        if not old and equivalent:
            iid,old=equivalent.pop(0)
        aliases=set(old.get('aliases',[])+finding.get('aliases',[]))
        if finding.get('issue_id')!=iid and finding.get('issue_id'):aliases.add(finding['issue_id'])
        observations=list(old.get('observations',[]))
        for alias,duplicate in equivalent:
            aliases.add(alias);aliases.update(duplicate.get('aliases',[]));observations+=duplicate.get('observations',[])
        if iid in observed:continue
        observed.add(iid)
        if old.get('verification_id')==report['verification_id'] and old.get('last_observed_version')==state['version']:continue
        if finding.get('status')=='resolved':
            if (report['status']!='completed' or bounded) and not independently_reviewed({'visual','physics','semantic','geometry3d'},iid,positive=True):continue
            if not old or not finding.get('evidence_ids'): continue
            branch=('geometry3d' if old.get('kind','').startswith('3d_') else
                    'physics' if old.get('kind','').startswith('physics') else
                    'semantic' if old.get('kind','').startswith('semantic') else 'visual')
            checked={'physics','semantic'} if key and key[0]=='support_contact' else {branch}
            if (report['status']!='completed' or bounded) and not independently_reviewed(checked,iid,positive=True):continue
            if report.get('branches') and not checked.intersection(report['branches']):continue
            if report['scope']=='local' and not set(old.get('objects',[])).issubset(set(report['targets'])):
                continue
            # A changed target is a changed specification, not a successful repair.
            old_graph=old.get('graph_version');new_graph=report.get('snapshot',{}).get('graph_version')
            if old_graph is not None and new_graph is not None and old_graph!=new_graph:continue
            if report.get('branches'):
                positive=resolution_evidence(old,finding,report['branches'])
                if not positive:continue
                finding={**finding,'kind':old['kind'],'objects':old.get('objects',[]),
                         'measurement':old.get('measurement',{}),'resolution_evidence':positive}
        status=finding.get('status','open')
        for alias,_ in equivalent:state['issues'].pop(alias,None)
        unique={(o.get('verification_id'),o.get('version')):o for o in observations}
        unique[(evidence_verification_id,state['version'])]={'version':state['version'],'status':status,'verification_id':evidence_verification_id}
        state['issues'][iid]={**old,**finding,'issue_id':iid,'status':status,
            'aliases':sorted(aliases-{iid}),'graph_version':report.get('snapshot',{}).get('graph_version',old.get('graph_version')),
            'first_version':old.get('first_version',state['version']),
            'last_observed_version':state['version'],
            'verification_id':report['verification_id'],
            'observations':list(unique.values()),'evidence_currency':'current',
            'recurrences':old.get('recurrences',0)+int(old.get('status') in ('resolved','dismissed') and status=='open')}
    # Rejection is a verifier disposition, not a repaired defect. This matters
    # when a partial attempt already persisted every unreviewed candidate.
    if report['status']=='completed' or (v2 and (report.get('coverage',{}).get('adjudication_complete') or report.get('coverage',{}).get('adjudicated_issue_ids'))):
        for decision in report.get('candidate_decisions',[]):
            if decision.get('decision')!='reject' or not str(decision.get('reason','')).strip():continue
            iid=next((k for k,i in state['issues'].items() if decision.get('issue_id') in [k]+i.get('aliases',[])),None)
            if not iid or iid in observed:continue
            if report['status']!='completed' and not report.get('coverage',{}).get('adjudication_complete') and decision['issue_id'] not in report.get('coverage',{}).get('adjudicated_issue_ids',[]):continue
            old=state['issues'][iid]
            branch='geometry3d' if old.get('kind','').startswith('3d_') else 'physics' if old.get('kind','').startswith('physics') else 'semantic' if old.get('kind','').startswith('semantic') else 'visual'
            checked={'physics','semantic'} if canonical_key(old) and canonical_key(old)[0]=='support_contact' else {branch}
            if (report['status']!='completed' or bounded) and not independently_reviewed(checked,iid):continue
            if not checked.intersection(report.get('branches',{})):continue
            if report['scope']=='local' and not set(old.get('objects',[])).issubset(report.get('targets',[])):continue
            old_graph=old.get('graph_version');new_graph=report.get('snapshot',{}).get('graph_version')
            if old_graph is not None and new_graph is not None and old_graph!=new_graph:continue
            observations={(o.get('verification_id'),o.get('version')):o for o in old.get('observations',[])}
            observations[(evidence_verification_id,state['version'])]={'version':state['version'],'status':'dismissed','verification_id':evidence_verification_id}
            old.update(status='dismissed',dismissal_reason=decision['reason'],verification_id=report['verification_id'],
                       last_observed_version=state['version'],observations=list(observations.values()))
    for iid,old in state['issues'].items():
        if iid not in observed and old.get('status') not in ('resolved','dismissed'):
            in_scope=report.get('scope')=='scene' or set(old.get('objects',[])).issubset(report.get('targets',[]))
            if in_scope:
                old.update(status='needs_review',evidence_currency='historical_not_rechecked',
                           recheck_reason='Not positively observed or resolved in the current report; history is not a current finding.')
    state['latest_assessed_version']=report['verified_version']
    if report['status']=='completed':
        state['latest_verified']=report['verified_version']
        if report['scope']=='scene' and (not v2 or report.get('coverage',{}).get('full_validation_eligible')): state['latest_full_verified']=report['verified_version']


def positive_resolution(old,finding,branches):
    return bool(resolution_evidence(old,finding,branches))


def resolution_evidence(old,finding,branches):
    """Require the same predicate's current positive measurement, not its omission."""
    objects=old.get('objects',[]);kind=old.get('kind','');evidence=set(finding.get('evidence_ids',[]))
    if canonical_key(old) and canonical_key(old)[0]=='support_contact':
        relation=canonical_key(old)[2]
        normalize=lambda r:{'on_top_of':'on','supported_by':'on','hangs_on':'mounted_on','hangs_from':'hang'}.get(r,r)
        if 'physics' in evidence:
            for x in branches.get('physics',{}).get('supports',[]):
                on=relation in ('on','on_top_of','supported_by')
                intrusion=any({p.get('a'),p.get('b')}==set(objects) and p.get('status')=='confirmed' and p.get('penetration_lower_bound_m',0)>.005
                              for p in branches.get('physics',{}).get('pairs',[]))
                if [x.get('subject'),x.get('target')]==objects and normalize(x.get('relation'))==relation and x.get('gap_m') is not None and x['gap_m']<=.03 and (not on or (x.get('support_contact_valid') is True and not intrusion and not x.get('mesh_support_evidence',{}).get('support_absence_confirmed'))):
                    return {'branch':'physics','measurement':x}
        if 'semantic' in evidence:
            for x in branches.get('semantic',{}).get('evaluated_relations',[]):
                if [x.get('subject'),x.get('target')]==objects and normalize(x.get('relation'))==relation and x.get('satisfied') is True:
                    return {'branch':'semantic','measurement':x}
        return None
    if kind=='semantic_relation':
        if 'semantic' in evidence:
            for x in branches.get('semantic',{}).get('evaluated_relations',[]):
                relation=x.get('measurement',{}).get('relation',x.get('relation'))
                if [x.get('subject'),x.get('target')]==objects and x.get('satisfied') is True and (relation==old.get('measurement',{}).get('relation') or
                     stable_issue('semantic_relation',objects,relation) in {old['issue_id'],*old.get('aliases',[])}):
                    return {'branch':'semantic','measurement':x}
        return None
    if kind=='semantic_count':
        if 'semantic' in evidence:
            for x in branches.get('semantic',{}).get('count_measurements',[]):
                if x.get('constraint_id')==old.get('measurement',{}).get('constraint_id') and x.get('satisfied') is True:
                    return {'branch':'semantic','measurement':x}
        return None
    # Other modalities must attach an explicit current recheck record; lack of
    # finite collision witnesses or a missing 3D candidate never closes an issue.
    for name,b in branches.items():
        for x in b.get('positive_rechecks',[]):
            if x.get('issue_id') in {old['issue_id'],*old.get('aliases',[])} and x.get('satisfied') is True and (name in evidence or bool(evidence.intersection(x.get('evidence_ids',[])))) and x.get('explanation'):
                return {'branch':name,'measurement':x}
    return None


def context(state, targets=None, issue_ids=None, limit=10, basic=False):
    if state.get("compact_verifier", {}).get("enabled"):
        from native3d.verifier.compact_service import context as compact_context
        return compact_context(state, targets, issue_ids, limit, basic)
    targets=set(targets or []); ids=set(issue_ids or [])
    relevant=lambda i: not(targets or ids) or bool(ids.intersection([i['issue_id']]+i.get('aliases',[]))) or bool(targets.intersection(i.get('objects',[])))
    issues=[dict(i) for i in state['issues'].values() if i['status'] not in ('resolved','dismissed') and relevant(i)]
    for i in issues:
        if i.get('last_observed_version')!=state['version']:
            i.update(status='needs_review',evidence_currency='historical_not_rechecked')
    diagnostics=[i for i in issues if i.get('actionability')=='diagnostic' and i.get('severity')!='critical']
    if limit is not None:issues=[i for i in issues if i not in diagnostics]
    attempts=lambda i: sum(bool(set([i['issue_id']]+i.get('aliases',[])).intersection(e['addresses_issue_ids'])) for e in state['events'])
    # Keep severity primary. Within a severity tier, persistently observed problems gain
    # weight but repeated repair attempts lower it, avoiding fixation on the same detail.
    # Policy caps keep self-reported VLM certainty from overpowering measurements.
    # They are ranking weights, not calibrated probabilities.
    effective=lambda i:min(float(i.get('confidence',.5)),.65 if i.get('evidence_class','').startswith('conditional') else .85 if i.get('evidence_class')=='paired_visual_observation' else 1.)
    score=lambda i: (1+len(i.get('observations',[])))*effective(i)/(1+attempts(i))**2
    issues.sort(key=lambda i:(SEVERITY.get(i.get('severity'),2),-score(i),i['issue_id']))
    chosen=issues if limit is None else issues[:limit]
    if limit is not None:
        chosen += [i for i in issues[limit:] if i.get('severity')=='critical']
    out=[]
    for i in chosen:
        row={**issue_card(i),'first_version':i.get('first_version'),'last_observed_version':i.get('last_observed_version')}
        row['priority_score']=score(i)
        row['ranking_reasons']={'severity':i.get('severity'),'observations':len(i.get('observations',[])),
            'repair_attempts':attempts(i),'confidence':i.get('confidence',.5),'ranking_confidence':effective(i),'recurrences':i.get('recurrences',0)}
        if not basic:
            row['prior_methods']=[short_event(e) for e in state['events'] if set([i['issue_id']]+i.get('aliases',[])).intersection(e['addresses_issue_ids'])][-5:]
        out.append(row)
    reviews=[]
    from native3d.advisor.recommendation.budget import suspended_alerts
    suspended=suspended_alerts(state)
    suspended_ids={r['issue_id'] for r in suspended}
    if state.get('recommendation_policy') in ('native_v2','additive_v1'):
        from native3d.advisor.recommendation.selection import recommendations,eligible
        out=recommendations(state,issues,attempts,limit,basic)
        reviews=[issue_card(i) for i in issues if not eligible(i) and i not in diagnostics]
    # Critical history remains visible as a RECHECK alert, never a direct edit command.
    for i in issues:
        if i.get('severity')=='critical' and i.get('status')=='needs_review' and i['issue_id'] not in suspended_ids and not any(r['issue_id']==i['issue_id'] for r in out):
            out.append({**issue_card(i),'status':'needs_review','actionability':'review',
                'evidence_currency':'historical_not_rechecked','last_observed_version':i.get('last_observed_version'),
                'ranking_reasons':{'selection_reason':'historical_critical_recheck'}})
    if not basic:
        from native3d.advisor.experience.records import attach_execution_evidence
        attach_execution_evidence(state, out)
    events=state['events']
    if targets or ids:
        events=[e for e in events if ids.intersection(e['addresses_issue_ids']) or targets.intersection(sum(e.get('diff',{}).values(),[]))]
    return {'current_version':state['version'],'latest_verified':state.get('latest_verified'),
            'latest_assessed_version':state.get('latest_assessed_version'),
            'verification_current':state.get('latest_verified')==state['version'],
            'latest_full_verified':state.get('latest_full_verified'),
            'latest_result':short_event(state['events'][-1]) if state['events'] else None,
            'recommendations':out if not basic else [],'issues':out if basic else None,
            'suspended_repairs':suspended,
            'builder_history':[short_event(e) for e in events[-5:]] if not basic else [],'total_relevant_issues':len(issues),
            'diagnostic_count':len(diagnostics),'diagnostics':[issue_card(i) for i in diagnostics[:8]] if limit is not None else [],
            'review_issues':reviews,'ranking_version':('attempt_decay_v1' if state.get('repair_recommendation_config',{}).get('attempt_decay',{}).get('enabled') else state.get('recommendation_policy','legacy_v1')),
            'all_open_issues':[issue_card(i) for i in issues] if limit is None else None}


def materialize(paths, state, *, writer=write):
    # Derived readable projections; the atomically replaced run state is authoritative.
    writer(paths.root/'memory/builder/episodes.json',state['events'])
    writer(paths.root/'memory/verifier/issues.json',state['issues'])
    writer(paths.root/'memory/verifier/recommendations.json',state.get('recommendation_history',[]))
    writer(paths.root/'state/artifacts.json',state['artifacts'])
    writer(paths.root/'state/scene_manifest.json',state['manifest'])
    c=context(state)
    task_files=[p for directory in ('perception','verifications') for p in (paths.root/directory).glob('*/session.json')]
    task_files.sort(key=lambda p:p.stat().st_mtime)
    writer(paths.root/'state/resume_packet.json',{
        'schema_version':3,'run_id':paths.root.name,'goal':state.get('goal',''),
        'scene_sha256':state.get('scene_sha256'),'host_context_compaction':'not_managed_by_mcp',
        'current_version':state['version'],'graph_version':state.get('graph_version',0),
          'build_plan_id':state.get('build_plan_id'),
        'reference_image':state.get('reference_image'),
        'verification_current':c['verification_current'],'latest_full_verified':state.get('latest_full_verified'),
        'phase':('verified' if c['verification_current'] else 'repair' if state.get('reports') else
                 'build' if state.get('build_plan_id') or state.get('version',0)>0 else 'perception' if state.get('target_graph') else 'initialized'),
        'coordinate_frame':{k:(state.get('target_graph') or {}).get(k) for k in ('coordinate_frame','units')},
        'key_decisions':[{'action_id':e.get('action_id'),'intent':e.get('intent'),'ok':e.get('ok'),
                          'addresses_issue_ids':e.get('addresses_issue_ids',[])} for e in state.get('events',[])[-3:]],
        'unresolved_issue_ids':[i['issue_id'] for i in state.get('issues',{}).values()
              if i.get('status') not in ('resolved','dismissed')][:20],
        'unresolved_issue_count':sum(i.get('status') not in ('resolved','dismissed') for i in state.get('issues',{}).values()),
        'constraints_path':str(paths.root/'state'/f"target_graph_v{state.get('graph_version',0):04d}.json"),
        'total_relevant_issues':c['total_relevant_issues'],
        'recent_specialist_tasks':[{'task_id':p.parent.name,'session_path':str(p),
            'status':read(p,{}).get('status')} for p in task_files[-8:]],
        'asset_batches':[{'batch_id':p.parent.name,'manifest_path':str(p)} for p in sorted((paths.root/'assets/batches').glob('B*/batch.json'),key=lambda p:p.stat().st_mtime)[-3:]],
        'asset_batch_index_path':str(paths.root/'assets/batches'),
        'paths':{'scene':str(paths.scene),'build_plan':str(paths.root/'state/build_plans'/(state['build_plan_id']+'.json')) if state.get('build_plan_id') else None,
            'scene_manifest':str(paths.root/'state/scene_manifest.json'),
            'artifact_index':str(paths.root/'state/artifacts.json'),
            'asset_registry':str(paths.root/'state/assets.json'),
            'target_graph':str(paths.root/'state'/f"target_graph_v{state.get('graph_version',0):04d}.json"),
            'builder_memory':str(paths.root/'memory/builder/episodes.json'),
            'verifier_memory':str(paths.root/'memory/verifier/issues.json')},
        'recent_reports':[{k:r.get(k) for k in ('verification_id','verified_version','status','scope','report_path')} for r in state.get('reports',[])[-3:]]})
