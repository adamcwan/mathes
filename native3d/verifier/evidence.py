"""Record evidence for comparisons before and after repairs."""

from copy import deepcopy
from pathlib import Path

from native3d.runtime.storage import read, write, digest
from native3d.runtime.public_json import unique_rows


PROTOCOL='verification_evidence_v1'


def enabled(context):
    return (context or {}).get('validation_protocol')==PROTOCOL


def coalesce_intervals(attempts,ledger=None):
    """Save journal + verify annotations describe one immutable repair interval."""
    import json
    groups={}
    for a in attempts:
        key=(a['issue_id'],a.get('before_sha256'),a.get('after_sha256'),
             a.get('before_reference_sha256'),a.get('graph_comparable'))
        # Missing immutable identity cannot be merged by names/description.
        if not key[1] or not key[2]:key=key+(a['attempt_id'],)
        groups.setdefault(key,[]).append(a)
    out=[]
    for values in groups.values():
        a=deepcopy(values[0]);a['method_scope_consistent']=True
        a['event_ids']=list(dict.fromkeys(e for v in values for e in v.get('event_ids',[])))
        methods={json.dumps(m,sort_keys=True,ensure_ascii=False):m for v in values for m in v.get('methods',[])}
        a['methods']=list(methods.values());a['actual_change_confirmed']=any(v.get('actual_change_confirmed') for v in values)
        if ledger is not None:
            ledger[a['attempt_id']]=deepcopy(a)
            for old in values[1:]:
                ledger[old['attempt_id']]['duplicate_of']=a['attempt_id']
                ledger[old['attempt_id']]['historical_only']=True
        out.append(a)
    return out


def request_manifest(images,payload):
    order=payload.get('image_order',[])
    return [{'path':str(Path(p).resolve()),'sha256':digest(Path(p)),
             'role':order[j] if j<len(order) else {'role':'context','index':j}}
            for j,p in enumerate(images)]


def delivered(folder,role):
    """Only a corresponding received response proves the request was accepted."""
    p=Path(folder)/(role+'_api');req=read(p/'request.json',{});resp=read(p/'response.json',{})
    if not req.get('request_id') or req.get('request_id')!=resp.get('request_id'):return []
    good=[]
    for row in req.get('image_manifest',[]):
        path=Path(row['path'])
        if path.is_file() and digest(path)==row.get('sha256'):good.append(row)
    return good


def prepare(folder,task,context,comparisons,branches,render,cached_frames):
    """Capture actual first-observer inputs, not merely globally existing files."""
    packets=[];sent=delivered(folder,'visual_global') or delivered(folder,'visual')
    def role_name(row):
        role=row.get('role');return role.get('role') if isinstance(role,dict) else str(role).lower()
    ref=next((r for r in sent if role_name(r) in ('reference','visual_reference')),None)
    cur=next((r for r in sent if role_name(r) in ('current','visual_current')),None)
    attempts={a['issue_id']:a for a in context.get('attempts',[])}
    for j,c in enumerate(comparisons):
        iid=c['issue_id'];a=attempts.get(iid,{})
        frame=cached_frames.get(iid);before=next((r for r in sent if frame and r.get('sha256')==frame.get('sha256')),None)
        pair=bool(ref and cur and before)
        branch=c.get('branch');numeric=bool(branch in branches and c.get('numerical_pair_comparable'))
        ids=(['visual_reference','visual_current'] if ref and cur else [])+([frame['evidence_id']] if before else [])
        c.update(service_evidence={'protocol':PROTOCOL,'visual_current_delivered':bool(ref and cur),
                  'visual_pair_delivered':pair,'visual_evidence_ids':ids,
                  'numeric_evidence_ids':[branch,'repair_measurements'] if branch in branches else [],
                  'numeric_pair_available':numeric})
        packets.append({'slot':j,'issue_id':iid,'attempt_id':a.get('attempt_id'),
            'before_sha256':a.get('before_sha256'),'after_sha256':a.get('after_sha256'),
            'reference_sha256':task.get('snapshot',{}).get('reference_sha256'),
            'visual':c['service_evidence'],'source_request':'visual_global' if delivered(folder,'visual_global') else 'visual',
            'input_images':[r for r in [ref,cur,before] if r]})
    write(Path(folder)/'evidence_packets.json',{'protocol':PROTOCOL,'packets':packets})
    return packets


def attach(report,context,result):
    """Populate mechanical legacy fields from the registered comparison chain."""
    out=deepcopy(result);comparisons={c['issue_id']:c for c in report.get('repair_experience',{}).get('comparisons',[])}
    independent={r['issue_id']:r for r in report.get('repair_rechecks',[])}
    attempts={a['issue_id']:a for a in context.get('attempts',[])}
    rows,errors=unique_rows(out.get('repair_assessments',[]))
    for row in rows:
        iid=row['issue_id'];c=comparisons.get(iid,{});proof=c.get('service_evidence',{})
        observation=independent.get(iid);outcome=row.get('outcome','unknown')
        visual=bool(proof.get('visual_current_delivered') and observation and observation.get('explanation'))
        numeric=bool(c.get('positive_predicate') if outcome=='resolved' else c.get('numerical_pair_comparable'))
        row['evidence_ids']=[];row['evidence_level']='insufficient'
        if numeric and proof.get('numeric_evidence_ids') and outcome!='unknown' and (
                not observation or observation.get('outcome') in ('unknown',outcome)):
            # An occluded visual observer cannot veto a positive mesh witness.
            row['evidence_level']='measurement';row['evidence_ids']=proof['numeric_evidence_ids']
        elif visual:
            if observation.get('outcome')!=outcome:
                row['outcome']='unknown';row['reason']=('Independent visual outcome conflict: '+str(row.get('reason','')))[:240]
            elif outcome=='resolved' or proof.get('visual_pair_delivered'):
                row['evidence_level']='visual';row['evidence_ids']=proof.get('visual_evidence_ids',[])
        row.setdefault('condition_keys',[])
        row.setdefault('combined_method',len(attempts.get(iid,{}).get('methods',[]))>1)
    out['repair_assessments']=rows
    if errors:out['_row_errors']=errors
    return out


EXPERIENCE_TRANSACTION_FIELDS = ('version', 'run_id', 'repair_experience',
                                 'asset_bindings', 'manifest', 'target_graph')


def _experience_trial_state(state, legacy_commit):
    """Isolate all fields read/written by the known experience transaction.

    The built-in transaction only writes repair_experience and reads the listed
    current facts. Full scene/version/report history is not a transaction input.
    Unknown callbacks keep full isolation rather than assuming the same contract.
    """
    from native3d.advisor.experience.history import _commit_v1
    if legacy_commit is not _commit_v1:
        return deepcopy(state)
    return {key: deepcopy(state[key]) for key in EXPERIENCE_TRANSACTION_FIELDS if key in state}


def localize_effects(state,report,context,legacy_commit):
    """One bad row cannot erase independent effect/classification transactions."""
    result=report['repair_experience']['assessment'];errors=result.pop('_row_errors',[])
    old_cases=set(state['repair_experience']['cases'])
    from native3d.advisor.experience.history import experience_schema
    import jsonschema
    schema=experience_schema();props=schema['properties'];clean={};conflicts={}
    for key,definition in props.items():
        if definition.get('type')!='array':continue
        rows=result.get(key,[])
        ident='ref' if key.startswith('new_') else 'issue_id' if key in ('problem_assignments','repair_assessments') else None
        if ident:rows,err=unique_rows(rows,ident);errors.extend({'section':key,**e} for e in err)
        valid=[]
        for row in rows:
            try:jsonschema.validate(row,definition['items']);valid.append(row)
            except (jsonschema.ValidationError,TypeError):errors.append({'section':key,'error':'invalid_row'})
        clean[key]=valid
    known={kind:set(state['repair_experience']['catalog'][kind])|{d['ref'] for d in clean[key]}
           for kind,key in [('problem','new_problem_types'),('method','new_method_types')]}
    for key,field,kind in [('problem_assignments','type_ref','problem'),('problem_assignment_groups','type_ref','problem'),('repair_assessments','method_ref','method')]:
        for row in clean.get(key,[]):
            if row.get(field) is not None and row[field] not in known[kind]:row[field]=None
    # Validate/save taxonomy first even when there are no attempted repairs.
    base=deepcopy(clean);base['repair_assessments']=[]
    trial=_experience_trial_state(state,legacy_commit);r=deepcopy(report);r['repair_experience']['assessment']=base
    try:
        status=legacy_commit(trial,r,context);state['repair_experience']=trial['repair_experience']
    except Exception as exc:
        errors.append({'section':'taxonomy','error':str(exc)[:160]});status={'status':'partial'}
    for row in clean['repair_assessments']:
        trial=_experience_trial_state(state,legacy_commit);r=deepcopy(report);one=deepcopy(clean);one['repair_assessments']=[row]
        r['repair_experience']['assessment']=one
        ctx=deepcopy(context);ctx['catalog_revision']=trial['repair_experience']['revision']
        # Existing definitions in this same reply must resolve to stable IDs.
        # Use the same full reply per row; deterministic type IDs are retained by
        # prebinding definition refs to their committed catalog identities below.
        for kind,key in [('problem','new_problem_types'),('method','new_method_types')]:
            defs={d['ref']:next((tid for tid,t in trial['repair_experience']['catalog'][kind].items()
                if t.get('created_verification_id')==report['verification_id'] and t.get('name')==d['name'] and t.get('boundary')==d['boundary']),None) for d in one[key]}
            fields=[('problem_assignments','type_ref'),('problem_assignment_groups','type_ref')] if kind=='problem' else [('repair_assessments','method_ref')]
            for field,keyref in fields:
                for rec in one.get(field,[]):
                    if rec.get(keyref) in defs:rec[keyref]=defs[rec[keyref]]
            one[key]=[]
        try:
            status=legacy_commit(trial,r,ctx);state['repair_experience']=trial['repair_experience']
        except Exception as exc:errors.append({'section':'repair','issue_id':row['issue_id'],'error':str(exc)[:160]})
    relevant=[c for c in state['repair_experience']['cases'].values() if c.get('verification_id')==report['verification_id']]
    return {**status,'status':'partial' if errors else status.get('status','recorded'),'row_errors':errors,
        'case_count':len(set(state['repair_experience']['cases'])-old_cases),
        'scored_case_count':sum(c.get('weight',0)>0 for c in relevant),
        'unreviewed_issue_ids':sorted({a['issue_id'] for a in context['attempts']}-
                                    {r['issue_id'] for r in clean['repair_assessments']})}


def bind_before(task, state):
    """Use the exact selected ancestor's saved RGB, including across restarts."""
    if not task.get('compact_attempts') or task.get('compare_version') is None:
        return
    from native3d.verifier.visual.delivery import eligible_visual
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
