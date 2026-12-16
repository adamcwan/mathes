"""Four independent evidence branches followed by bounded agent adjudication."""
from __future__ import annotations
import json,threading,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageDraw
from pydantic import BaseModel,ConfigDict,Field
from native3d.runtime.storage import write
from native3d.modeling.scene_contract import compact_manifest,stable_issue
from native3d.verifier.geometry.scene_probe import probe
from native3d.verifier.geometry.measurements import physics_checks,semantic_checks
from native3d.verifier.geometry.checks import check_geometry
from native3d.verifier.reporting.issue_protocol import merge_candidates,issue_card
from native3d.runtime.execution import local_deadline,check_deadline


VISUAL_DIMENSIONS=('counts','facing','appearance','image_layout')


def measured_card(row):
    """Bounded numerical evidence, not repeated logs, point clouds or prose."""
    keys=('subject','target','relation','satisfied','gap_m','gap_lower_bound_m','measurement_basis','facing_angle_deg',
          'difference_deg','reference_unsigned_angle_deg','actual_unsigned_angle_deg','penetration_lower_bound_m',
          'triangle_hits','registration_status','delta_xyz_m','recommended_translation_xyz_m','before_surface_residual_m',
          'after_surface_residual_m','reference_samples','match_score','predicate','reference_visible_total','current_visible_total',
          'reference_visible_count','current_visible_count','expected_count','current_count',
          'component_gap_lower_bound_m','part_a','part_b','part_count','interpretation','contact_metrics',
          'protocol','targets','host_sources','sampling_basis','base_samples','base_coverage_ratio','unsupported_fraction',
          'near_contact_fraction','near_contact_tolerance_m','gap_p95_m','centre_proxy_margin_m','centre_proxy_basis',
          'support_polygon_vertices','risk_flags','assessment','stability_certified','support_absence_confirmed',
          'completed_base_samples','far_or_missing_support_samples','missing_host_hits','invalid_support_samples',
          'min_sampled_support_gap_m','max_sampled_support_gap_m','support_search_distance_m',
          'mesh_clearance_threshold_m','support_evidence_scope')
    def rounded(value):
        if isinstance(value,float):return round(value,4)
        if isinstance(value,(list,tuple)):return [rounded(x) for x in value[:4]]
        return value
    result={k:rounded(row[k]) for k in keys if k in row}
    if 'contact_metrics' in row:result['contact_metrics']=[{k:v for k,v in r.items() if k in (
        'subject','target','status','surface_intrusion_ratio_estimate','surface_intrusion_ratio_interval','sample_count','tolerance_m',
        'normalized_depth_lower_bound','depth_p95_inside_estimate_m','target_scope','interval_scope')} for r in row['contact_metrics']]
    if isinstance(row.get('measurement'),dict):result['measurement']=measured_card(row['measurement'])
    return result


def candidate_table(candidates,asset_ids):
    def numbers(i):
        m=i.get('measurement',{});kind=i.get('kind','')
        if kind=='3d_position':return [m.get('delta_xyz_m'),m.get('before_surface_residual_m'),m.get('after_surface_residual_m'),m.get('registration_status'),m.get('match_score')]
        if kind=='physics_penetration':return [m.get('penetration_lower_bound_m'),m.get('triangle_hits')]
        if kind=='physics_support_gap':return [m.get('gap_m'),m.get('gap_lower_bound_m'),m.get('relation'),m.get('measurement_basis')]
        return measured_card(m) | {k:str(m[k])[:180] for k in ('reference_observation','current_observation') if k in m}
    def rounded(v):
        if isinstance(v,float):return round(v,4)
        if isinstance(v,list):return [rounded(x) for x in v]
        return v
    return {'columns':['issue_id','kind','object_indices','severity','confidence','actionability','brief','measurement','evidence_ids'],
            'object_index_source':'logical_instance_ids; an unmapped object is retained as its string ID',
            'measurement_columns':{'3d_position':['delta_xyz_m','before_residual_m','after_residual_m','registration_status','match_score'],
                'physics_penetration':['penetration_lower_bound_m','triangle_hits'],
                'physics_support_gap':['sampled_gap_m','gap_lower_bound_m','relation','measurement_basis']},
            'rows':[[i['issue_id'],i.get('kind'),[asset_ids.index(o) if o in asset_ids else o for o in i.get('objects',[])],i.get('severity'),round(i.get('confidence',.5),3),
                     i.get('actionability','repair'),i.get('description','')[:220 if i.get('kind','').startswith('visual') else 80],rounded(numbers(i)),i.get('evidence_ids',[])] for i in candidates]}


def adjudication_schema(assessment,candidate_ids):
    candidate_ids=list(dict.fromkeys(candidate_ids))
    schema=assessment.model_json_schema()
    for key in ('evidence','usage','branches','evidence_verification_id'):schema['properties'].pop(key,None)
    schema['required']=list(dict.fromkeys(schema.get('required',[])+['issues','candidate_decisions']))
    identity={'type':'string','enum':candidate_ids} if candidate_ids else {'type':'string'}
    schema['properties']['candidate_decisions']={'type':'array','minItems':len(candidate_ids),'maxItems':len(candidate_ids),
        'items':{'type':'object','properties':{'issue_id':identity,'decision':{'enum':['keep','reject','uncertain']},
                  'reason':{'type':'string','minLength':1}},'required':['issue_id','decision','reason'],'additionalProperties':False}}
    return schema


def enforce_candidate_review(result,candidates,aliases,review_ids=None):
    """An empty/completed model submission cannot silently discard branch evidence."""
    known={i['issue_id']:i for i in candidates};decisions={};errors=[]
    expected=set(known) if review_ids is None else set(review_ids)
    if expected-set(known):raise ValueError('E_REVIEW_SCOPE: unknown selected candidate')
    for raw in result.get('candidate_decisions',[]):
        iid=aliases.get(raw.get('issue_id'),raw.get('issue_id'));decision=raw.get('decision');reason=raw.get('reason')
        if iid not in known or iid not in expected or decision not in ('keep','reject','uncertain') or not isinstance(reason,str) or not reason.strip() or iid in decisions:
            errors.append('Invalid or duplicate candidate decision: '+str(iid));continue
        decisions[iid]={**raw,'issue_id':iid}
    kept={}
    for raw in result.get('issues',[]):
        iid=aliases.get(raw.get('issue_id'),raw.get('issue_id'));row={**raw,'issue_id':iid}
        if iid in known:
            original=known[iid]
            for key in ('aliases','source_findings','actionability','evidence_class','measurement'):
                if key in original:
                    if key=='actionability':
                        order={'repair':0,'review':1,'diagnostic':2}
                        row[key]=max((original[key],row.get(key,'repair')),key=lambda x:order.get(x,1))
                    else:row[key]=original[key]
            row['evidence_ids']=sorted(set(row.get('evidence_ids',[])+original.get('evidence_ids',[])))
            if decisions.get(iid,{}).get('decision')=='reject':
                errors.append('Rejected candidate also returned as an issue: '+iid);row['status']='needs_review'
        kept[iid or ('new_'+str(len(kept)))]=row
    unreviewed=[]
    for iid,candidate in known.items():
        decision=decisions.get(iid,{}).get('decision')
        if not decision:
            unreviewed.append(iid)
            kept[iid]={**kept.get(iid,candidate),'status':'needs_review'}
        elif decision!='reject' and iid not in kept:
            kept[iid]={**candidate,'status':'needs_review' if decision=='uncertain' else candidate.get('status','open')}
        elif decision=='uncertain' and iid in kept:kept[iid]['status']='needs_review'
    result['issues']=list(kept.values());result['candidate_decisions']=list(decisions.values())
    result['unreviewed_candidate_ids']=unreviewed
    missing=[i for i in unreviewed if i in expected]
    if review_ids is not None:
        result.setdefault('coverage',{}).update(missing_selected_candidate_ids=missing,
            deferred_numeric_count=len(set(unreviewed)-expected),candidate_validation_errors=errors)
    if errors or missing:
        label='selected candidates' if review_ids is not None else 'candidates'
        result['status']='partial';result.setdefault('limitations',[]).extend(errors+([f'{len(missing)} {label} lack explicit adjudication.'] if missing else []))
    if review_ids is not None and set(unreviewed)-expected:
        result.setdefault('limitations',[]).append(f'{len(set(unreviewed)-expected)} numerical candidates deferred outside this prioritized review; not passed or resolved.')
    return result


class Region(BaseModel):
    model_config=ConfigDict(extra='forbid')
    region_id:str=Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    bbox_xyxy:tuple[float,float,float,float]
    reason:str


class RegionPlan(BaseModel):
    model_config=ConfigDict(extra='forbid')
    regions:list[Region]=Field(min_length=2,max_length=2)
    coverage_note:str


class CallBudget:
    def __init__(self,limit,deadline):self.limit=limit;self.deadline=deadline;self.calls=0;self.lock=threading.Lock()
    def backend(self,backend,final=False):
        budget=self
        class Wrapped:
            @property
            def remaining_calls(self):return budget.limit-budget.calls
            def decide(self,**kwargs):
                with budget.lock:
                    ceiling=budget.limit if final else budget.limit-1
                    if budget.calls>=ceiling:raise RuntimeError('Verification inference budget exhausted; final call is reserved')
                    if time.time()+660>budget.deadline:raise TimeoutError('Insufficient remaining verification time for gateway window')
                    budget.calls+=1
                from native3d.runtime.inference import request_deadline
                token=request_deadline.set(budget.deadline)
                try:return backend.decide(**kwargs)
                finally:request_deadline.reset(token)
            def last_record(self):return backend.last_record() if hasattr(backend,'last_record') else None
        return Wrapped()


def valid_region(box):
    if len(box)!=4 or not all(0<=x<=1 for x in box) or box[2]-box[0]<.02 or box[3]-box[1]<.02:
        raise ValueError('Region must be a positive normalized xyxy box in [0,1]')


def crop_pair(reference,current,box,folder,prefix):
    valid_region(box);folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);paths=[]
    for name,source in [('reference',reference),('current',current)]:
        im=Image.open(source).convert('RGB');w,h=im.size
        # Identical normalized windows, never independent object recentering.
        im=im.crop((int(box[0]*w),int(box[1]*h),int(box[2]*w),int(box[3]*h)))
        im.thumbnail((900,900));path=folder/f'{prefix}_{name}.png';im.save(path);paths.append(str(path))
    return paths


def visual_branch(specialists,task,current,budget,folder):
    from native3d.specialists import ExploratoryLoop,Assessment
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    assessment_schema=Assessment.model_json_schema()
    for key in ('evidence','usage','branches','evidence_verification_id'):assessment_schema['properties'].pop(key,None)
    dimension={'type':'object','properties':{'status':{'enum':['checked','uncertain','not_checked']},
        'reference_observation':{'type':['string','null']},'current_observation':{'type':['string','null']}},
        'required':['status','reference_observation','current_observation'],'additionalProperties':False}
    assessment_schema['properties']['coverage']={'type':'object','properties':{k:dimension for k in VISUAL_DIMENSIONS},
        'required':list(VISUAL_DIMENSIONS),'additionalProperties':False}
    assessment_schema.setdefault('required',[]).append('coverage')
    planner=ExploratoryLoop(budget.backend(specialists.backend('visual_planner',folder/'planner')),max_steps=1,max_tokens=400000)
    selection=planner.run('Choose exactly two high-value image regions for independent visual comparison. Inspect the whole reference and current image. '
        'Consider dense/occluded assets AND markings, patterns, surfaces or sparse but important details. Do not assert an error to justify a region. '
        'Include repeated-instance counts and directional/front-back cues when choosing coverage; do not let texture detail consume all coverage. '
        'Boxes are normalized xyxy in the original image. Report limited coverage honestly.',
        {'goal':task['goal'],'image_order':['reference','current'],'deadline_epoch':budget.deadline},[],{},RegionPlan.model_json_schema(),folder/'planner',
        images=[task['reference_image'],current])
    plan=RegionPlan.model_validate({k:v for k,v in selection.items() if k!='usage'})
    for r in plan.regions:valid_region(r.bbox_xyxy)
    if plan.regions[0].bbox_xyxy==plan.regions[1].bbox_xyxy:raise ValueError('Two regions must differ')
    write(folder/'regions.json',plan.model_dump(mode='json'))
    def inspect(region):
        sub=folder/region.region_id;sub.mkdir(parents=True,exist_ok=True)
        paths=crop_pair(task['reference_image'],current,region.bbox_xyxy,sub,'initial');count=0
        def crop(bbox_xyxy):
            nonlocal count
            if count>=1:raise ValueError('One additional crop per region is the exploration budget')
            count+=1
            return {'image_paths':crop_pair(task['reference_image'],current,bbox_xyxy,sub,f'detail{count}'),
                    'bbox_xyxy':bbox_xyxy,'note':'Global normalized image coordinates; no new render.'}
        tool={'type':'function','function':{'name':'crop_region','description':'Inspect a closer corresponding pair using GLOBAL normalized coordinates.',
            'parameters':{'type':'object','properties':{'bbox_xyxy':{'type':'array','items':{'type':'number'},'minItems':4,'maxItems':4}},'required':['bbox_xyxy']}}}
        loop=ExploratoryLoop(budget.backend(specialists.backend('visual_region',sub)),max_steps=2,max_tokens=400000)
        try:
            report=loop.run('Independently compare this reference/current image pair. Discover visible mismatches, do not endorse a preselected error. '
                'Focus on appearance, patterns, facing cues, omissions, details and image-space layout. Physics is another branch. '
                'Explicitly compare visible instance counts (missing, extra or duplicated assets) and front/back or functional-facing relationships. '
                'A supplied inventory is a fallible identity aid, not ground truth or a limit on what you may detect. '
                'Keep count/facing findings separate from color or shape differences. Where supported, record reference/current visible counts, image regions and facing cues in measurement. '
                'Distinguish an extra visible instance from an instance hidden by occlusion or outside the crop; do not infer unseen totals or force a discrepancy. '
                'Only report differences with direct image evidence; no required issue count. Unknown/occluded details remain uncertain. '
                'Return coverage for counts, facing, appearance and image_layout: each needs status checked/uncertain/not_checked, '
                'reference_observation and current_observation. Unknown counts/fronts must remain uncertain; checked does not imply a mismatch. '
                'For each finding supply measurement.predicate as a short stable property (for example visible_count or functional_facing), not its wording. '
                'For a supplied prior visual issue, you may return positive_rechecks only when direct paired image evidence demonstrates that exact predicate is satisfied. '
                'Each recheck needs issue_id, satisfied=true and a concrete explanation describing both images; omission is not resolution. '
                'Use the supplied logical instance IDs in objects; use an empty list if identity is uncertain. '
                'You may crop once. Evidence IDs are visual_'+region.region_id+'. Do not claim whole-scene coverage.',
                {'region':region.model_dump(mode='json'),'image_order':['reference crop','current crop','reference overview','current overview'],
                 'instances':[{k:n.get(k) for k in ('instance_id','label','reference_bbox_xyxy')} for n in task['target_graph'].get('inventory',[])],
                 'prior_visual_issues':[issue_card(i) for i in task.get('verifier_history',[]) if not i.get('kind','').startswith(('3d_','physics','semantic'))][:20],
                 'deadline_epoch':budget.deadline},[tool],{'crop_region':crop},assessment_schema,sub,
                images=paths+[task['reference_image'],current])
            report=Assessment.model_validate(report).model_dump()
            missing=[k for k in VISUAL_DIMENSIONS if not isinstance(report['coverage'].get(k),dict) or
                     report['coverage'][k].get('status') not in ('checked','uncertain','not_checked') or
                     (report['coverage'][k].get('status')=='checked' and not all(report['coverage'][k].get(f) for f in ('reference_observation','current_observation')))]
            if missing:
                report['status']='partial';report['limitations'].append('Missing visual coverage records: '+', '.join(missing))
            # The reference/current pair is an absolute evaluation, not an edit history.
            report['change']='absolute'
            prior_ids={i['issue_id'] for i in task.get('verifier_history',[]) if not i.get('kind','').startswith(('3d_','physics','semantic'))}
            report['positive_rechecks']=[{**r,'evidence_ids':['visual_'+region.region_id]} for r in report.get('positive_rechecks',[])
                if r.get('issue_id') in prior_ids and r.get('satisfied') is True and r.get('explanation')]
        except Exception as exc:report={'status':'failed','summary':str(exc),'issues':[]}
        for i in report.get('issues',[]):
            i['region_id']=region.region_id;i['evidence_ids']=['visual_'+region.region_id]
            if not i.get('issue_id'):i['issue_id']=stable_issue(i.get('kind','visual'),i.get('objects',[]),region.region_id+'|'+i['description'])
            i['evidence_class']='paired_visual_observation'
        report['image_paths']=paths;write(sub/'report.json',report);return report
    with ThreadPoolExecutor(max_workers=2) as executor:reports=list(executor.map(inspect,plan.regions))
    return {'status':'completed' if all(x['status']=='completed' for x in reports) else 'partial',
            'issues':[i for x in reports for i in x.get('issues',[])],'regions':plan.model_dump(mode='json'),
            'planner_usage':selection.get('usage',{}),
            'coverage':{'regions':[{'region_id':region.region_id,'checks':report.get('coverage',{})} for region,report in zip(plan.regions,reports)]},
            'positive_rechecks':[r for report in reports for r in report.get('positive_rechecks',[])],
            'region_reports':reports,'image_paths':[p for r in reports for p in r.get('image_paths',[])],
            'limitations':['Two selected regions are a focused sample, not exhaustive detail coverage.']}


def verify_four_way(specialists,task,engine):
    deadline=time.time()+specialists.config.get('verification',{}).get('deadline_seconds',3000)
    token=local_deadline.set(deadline)
    try:return _verify_four_way(specialists,task,engine,deadline)
    finally:local_deadline.reset(token)


def _verify_four_way(specialists,task,engine,deadline):
    from native3d.specialists import Assessment,ExploratoryLoop,schema
    folder=Path(task['folder']);cfg=specialists.config.get('verification',{})
    requested=task.get('checks') or ['geometry3d','physics','semantic','visual']
    local_default=4 if 'visual' in requested else 3
    budget=CallBudget(cfg.get('local_max_model_calls',local_default) if task['scope']=='local' else cfg.get('max_model_calls',6),deadline);branches={};evidence=[]
    camera=task['manifest']['cameras'][task['manifest']['active_camera']]
    standard=folder/'standard_target.png';render_errors=[]
    try:
        engine.render(Path(task['target']),standard,camera)
        evidence.append({'evidence_id':'standard_target','path':str(standard),'description':'Current standard target view'})
    except Exception as exc:render_errors.append('Standard target render failed: '+str(exc))
    for j,view in enumerate(task.get('views',[])):
        path=folder/f'requested_{j}.png'
        try:
            engine.render(Path(task['target']),path,view)
            evidence.append({'evidence_id':f'requested_{j}','path':str(path),'description':view.get('purpose','Requested view')})
        except Exception as exc:render_errors.append(f'Requested {j} render failed: '+str(exc))
    if task.get('baseline'):
        path=folder/'standard_baseline.png'
        try:
            engine.render(Path(task['baseline']),path,camera)
            evidence.append({'evidence_id':'standard_baseline','path':str(path),'description':'Baseline with identical resolved target camera'})
        except Exception as exc:render_errors.append('Baseline render failed: '+str(exc))
    reference=task['calibration'].get('reference_bundle',{})
    try:
        measured=(probe(engine,task['target'],folder/'mesh_probe',task['asset_bindings'],task['target_graph']) if set(requested)-{'visual'}
                  else {'status':'not_requested','assets':{},'pairs':[],'supports':[]})
    except Exception as exc:measured={'status':'failed','assets':{},'pairs':[],'supports':[],'error':str(exc),'limitations':['Mesh probe failed; geometric conclusions unavailable.']}
    write(folder/'mesh_probe.json',measured)
    size=Image.open(task['reference_image']).size
    handlers={'geometry3d':lambda:check_geometry(task,measured,reference,folder),
              'physics':lambda:physics_checks(measured),
              'semantic':lambda:semantic_checks(task['target_graph'],measured,camera,size,task['asset_bindings']),
              'visual':lambda:visual_branch(specialists,task,str(standard),budget,folder/'visual')}
    handlers={k:v for k,v in handlers.items() if k in requested}
    def run(name):
        start=time.monotonic();token=local_deadline.set(deadline)
        try:
            check_deadline()
            if name!='visual' and measured['status']!='completed':raise RuntimeError(measured['error'])
            if name=='visual' and not standard.is_file():raise RuntimeError('Standard render unavailable')
            result=handlers[name]()
        except Exception as exc:result={'status':'failed','issues':[],'error':str(exc)}
        finally:local_deadline.reset(token)
        result['elapsed_seconds']=time.monotonic()-start;write(folder/(name+'.json'),result)
        return name,result
    with ThreadPoolExecutor(max_workers=4) as executor:
        for name,result in executor.map(run,handlers):branches[name]=result
    for name,result in branches.items():
        evidence.append({'evidence_id':name,'report_path':str(folder/(name+'.json')),'description':name+' independent evidence'})
        for j,path in enumerate(result.get('image_paths',[])):
            evidence.append({'evidence_id':name+'_image_'+str(j),'path':path,'description':name+' evidence'})
        if name=='visual':
            for region,result in zip(result.get('regions',{}).get('regions',[]),result.get('region_reports',[])):
                evidence.append({'evidence_id':'visual_'+region['region_id'],'description':'Paired crop evidence','paths':result.get('image_paths',[])})
    targets=set(task['targets'])
    relevant=lambda x:not targets or bool(targets.intersection(x.get('objects',[]) or [x.get('subject'),x.get('target')]))
    raw_candidates=[i for b in branches.values() for i in b.get('issues',[]) if relevant(i)]
    candidates,aliases=merge_candidates(raw_candidates,task.get('verifier_history',[]))
    write(folder/'candidates.json',{'candidates':candidates,'aliases':aliases,'raw_count':len(raw_candidates)})
    summary={name:{k:v for k,v in value.items() if k in ('status','coverage','limitations','error','regions')} for name,value in branches.items()}
    for name,value in summary.items():
        value['candidate_count']=len(set(aliases[i['issue_id']] for i in branches[name].get('issues',[]) if relevant(i)))
        value['limitations']=[str(x)[:160] for x in value.get('limitations',[])[:2]]
        if name=='visual':
            value['regions']=[{'region_id':r['region_id'],'bbox_xyxy':r['bbox_xyxy']} for r in branches[name].get('regions',{}).get('regions',[])]
            value['coverage']={'regions':[{'region_id':r.get('region_id'),'checks':{k:c.get('status') for k,c in r.get('checks',{}).items()}}
                for r in branches[name].get('coverage',{}).get('regions',[])]}
        prior_ids={i['issue_id'] for i in task.get('verifier_history',[])}
        value['positive_rechecks']=[x for x in branches[name].get('positive_rechecks',[]) if x.get('issue_id') in prior_ids][:8]
        # Positive evidence is essential: omission from an issue list does not prove resolution.
        if name=='physics':value['contact_measurements']=[measured_card(x) for x in branches[name].get('supports',[]) if relevant(x)][:4]
        if name=='semantic':value['relation_measurements']=[measured_card(x) for x in branches[name].get('evaluated_relations',[]) if relevant(x)][:4]
        if name=='semantic':
            value['unverified_relation_count']=len(branches[name].get('unverified_relations',[]))
            value['unverified_relations']=[{k:x[k] for k in ('subject','relation','target','reason') if k in x} for x in branches[name].get('unverified_relations',[]) if relevant(x)][:6]
            value['count_measurements']=branches[name].get('count_measurements',[])[:12]
    views_used=len(task.get('views',[]))
    def render_view(view):
        nonlocal views_used
        from native3d.modeling.cameras import validate_requests,resolve
        check_deadline()
        if task['view_policy']=='requested_only' or views_used>=task['max_views']:raise ValueError('Additional diagnostic view disabled/exhausted')
        resolved=resolve(validate_requests([view],1)[0],task['manifest']);path=folder/f'diagnostic_{views_used}.png'
        engine.render(Path(task['target']),path,resolved);eid=f'diagnostic_{views_used}';views_used+=1
        evidence.append({'evidence_id':eid,'path':str(path),'description':resolved.get('purpose','Diagnostic geometry view')})
        paths=[str(path)]
        if task.get('baseline'):
            before=folder/f'{eid}_baseline.png';engine.render(Path(task['baseline']),before,resolved);paths.append(str(before))
            evidence.append({'evidence_id':eid+'_baseline','path':str(before),'description':'Paired baseline diagnostic'})
        return {'evidence_ids':[eid],'image_paths':paths,'camera':resolved}
    tool=schema('render_view','Choose an additional view to resolve an explicit remaining uncertainty; reference-unseen appearance has no GT.',
        {'type':'object','properties':{'view':__import__('native3d.modeling.cameras',fromlist=['adapter']).TypeAdapter(__import__('native3d.modeling.cameras',fromlist=['CameraRequest']).CameraRequest).json_schema()},'required':['view']})
    def inspect_branch(branch,issue_ids=None):
        if branch not in branches:raise ValueError('Branch was not requested; available checks: '+', '.join(branches))
        result=branches[branch];wanted=set(issue_ids or [])
        rows=[i for i in result.get('issues',[]) if not wanted or i['issue_id'] in wanted or aliases.get(i['issue_id']) in wanted]
        selected=set(o for i in rows for o in i.get('objects',[]))
        selected.update(o for i in task.get('verifier_history',[]) if i['issue_id'] in wanted for o in i.get('objects',[]))
        local=lambda x:relevant(x) and (not wanted or bool(selected.intersection([x.get('subject'),x.get('target')])))
        response={'status':result['status'],'issues':[],'report_path':str(folder/(branch+'.json')),
                'contact_measurements':[measured_card(x) for x in result.get('supports',[]) if local(x)][:6],
                'relation_measurements':[measured_card(x) for x in result.get('evaluated_relations',[]) if local(x)][:6],
                'positive_rechecks':[x for x in result.get('positive_rechecks',[]) if not wanted or x.get('issue_id') in wanted][:2]}
        for i in rows[:8]:
            card=issue_card(i);card['issue_id']=aliases.get(i['issue_id'],i['issue_id']);card['description']=card['description'][:260];card['recommendation']=card.get('recommendation','')[:220]
            card['measurement']=measured_card(i.get('measurement',{}))
            for key in ('reference_observation','current_observation'):
                if key in i.get('measurement',{}):card['measurement'][key]=str(i['measurement'][key])[:200]
            response['issues'].append(card)
            if len(json.dumps(response,ensure_ascii=False))>4600:response['issues'].pop();break
        response['omitted_count']=len(rows)-len(response['issues'])
        response['omitted_issue_ids']=[aliases.get(i['issue_id'],i['issue_id']) for i in rows[len(response['issues']):]]
        return response
    inspect_tool=schema('inspect_branch','Read detailed candidate evidence from a branch report; issue_ids can select up to eight candidates.',
        {'type':'object','properties':{'branch':{'enum':list(branches)},'issue_ids':{'type':'array','items':{'type':'string'},'maxItems':8}},'required':['branch']})
    context=task['context']
    def prior_in_scope(i):
        branch='geometry3d' if i.get('kind','').startswith('3d_') else 'physics' if i.get('kind','').startswith('physics') else 'semantic' if i.get('kind','').startswith('semantic') else 'visual'
        return branch in branches and relevant(i)
    candidate_ids={i['issue_id'] for i in candidates}
    prior=[{k:i.get(k) for k in ('issue_id','kind','objects','status','confidence','severity')} for i in task.get('verifier_history',[]) if prior_in_scope(i) and i['issue_id'] not in candidate_ids][-20:]
    payload={'goal':task['goal'],'scope':task['scope'],'targets':task['targets'],'requested_checks':list(branches),'branches':summary,
        'logical_instance_ids':[b['instance_id'] for b in task['asset_bindings']],
        'context':{'current_version':context.get('current_version'),'prior_issues':prior,
                   'recommendations':[{k:i.get(k) for k in ('issue_id','priority_score','ranking_reasons')} for i in context.get('recommendations',[])]},
        'scene':{'active_camera':task['manifest'].get('active_camera'),'part_count':len(task['manifest'].get('objects',{})),
                 'logical_asset_count':len(task['asset_bindings']),'units':'metres'},
        'target_relations':[[e['subject'],e['relation'],e['target']] for e in task['target_graph'].get('relations',[])],
        'available_evidence':[{k:v for k,v in e.items() if k in ('evidence_id','description')} for e in evidence],'deadline_epoch':deadline}
    nodes={n['instance_id']:n for n in task['target_graph'].get('inventory',[])}
    ids=payload['logical_instance_ids']
    payload['target_relations']=[[ids.index(e['subject']) if e['subject'] in ids else e['subject'],e['relation'],ids.index(e['target']) if e['target'] in ids else e['target']] for e in task['target_graph'].get('relations',[])]
    payload['target_relation_format']='[subject index in logical_instance_ids, relation, target index]'
    payload['registry']={'part_counts_in_id_order':[len(b.get('objects',[])) for b in task['asset_bindings']],
        'unresolved_indices':[j for j,b in enumerate(task['asset_bindings']) if not b.get('objects') and b.get('representation')!='embedded'],
        'extra_indices':[j for j,b in enumerate(task['asset_bindings']) if b.get('target_status')=='extra'],
        'mapped_category_counts':{category:sum(bool(b.get('objects')) and nodes.get(b['instance_id'],{}).get('category')==category for b in task['asset_bindings'])
            for category in sorted({n.get('category','unknown') for n in nodes.values()})},
        'note':'Measured membership counts under host semantic bindings, not visibility counts; the target labels may be wrong.'}
    payload['candidate_table']=candidate_table(candidates,ids)
    payload['omitted_candidate_details']=0
    # Every candidate retains an ID, predicate and numerical summary. Long prose
    # belongs in branch artifacts. Leave room for two bounded tool observations.
    if len(json.dumps(payload,ensure_ascii=False))>33000:
        for row in payload['candidate_table']['rows']:row[6]=row[6][:50]
    write(folder/'adjudication_payload.json',payload)
    if len(json.dumps(payload,ensure_ascii=False))>33000:
        return {'status':'partial','summary':'Adjudication brief exceeds reserved text budget; no model request was made.',
                'issues':[{**i,'status':'needs_review'} for i in candidates], 'branches':branches,'evidence':evidence,
                'unreviewed_candidate_ids':[i['issue_id'] for i in candidates],'usage':{'model_calls':budget.calls},
                'limitations':['Read indexed branch reports or narrow the check; the final response needs context reserve.']}
    loop=ExploratoryLoop(budget.backend(specialists.backend('verifier',folder/'adjudication'),final=True),max_steps=3,max_tokens=600000)
    images=[task['reference_image']]+([str(standard)] if standard.is_file() else [])+[e['path'] for e in evidence if e.get('path') and e['path']!=str(standard)][:8]
    try:
        assessment_schema=adjudication_schema(Assessment,[i['issue_id'] for i in candidates])
        result=loop.run('You are the final independent Verifier. Combine four branch reports, inspect paired visual evidence, merge duplicate issues and assess confidence. '
            'Preserve supplied issue IDs for existing issues. Candidate measurements are evidence, not automatic verdicts. '
            'For each candidate use candidate_decisions: issue_id, decision (keep/reject/uncertain), reason. Do not silently drop candidates. '
            'Both issues and candidate_decisions are REQUIRED arrays. A summary alone is invalid. Submit exactly one decision per supplied candidate, even when uncertain. '
            'candidate_table.columns defines the row format. All candidates have a numerical brief; inspect_branch gives bounded detail and reports omitted IDs. '
            'Keep uncertainty for estimated reference geometry and legal contact. Do not change scene, camera calibration or target graph. '
            'The target graph is a reviewed hypothesis and may still be wrong: image contradictions require graph review, not automatic geometry changes. '
            'Diagnostic candidates with unreliable registration must retain diagnostic actionability; they are not executable repairs. '
            'New views can establish internal geometry but cannot establish unseen target appearance. Completed means evaluation finished, not quality pass. '
            'Only requested_checks are in scope; intentionally unrequested branches do NOT mean failure or partial. '
            'A failed requested branch means partial. Use explicit current contact/relation measurements when reviewing prior IDs, including satisfied relations. '
            'Never infer resolution from absence in the candidate list. Use supplied logical instance IDs in objects. Prior repair intent is not evidence of success.',
            payload,([tool] if task['view_policy']=='requested_plus_auto' else [])+[inspect_tool],{'render_view':render_view,'inspect_branch':inspect_branch},assessment_schema,folder/'adjudication',images)
        result=Assessment.model_validate(result).model_dump()
    except Exception as exc:
        result={'status':'partial','summary':'Final adjudication incomplete: '+str(exc),'issues':[],'usage':{}}
    result.pop('evidence_verification_id',None)
    result=enforce_candidate_review(result,candidates,aliases)
    ids={e['evidence_id'] for e in evidence}
    for finding in result.get('issues',[]):
        if not set(finding.get('evidence_ids',[])).issubset(ids):
            finding['evidence_ids']=[];finding['status']='needs_review';result['status']='partial'
        if finding.get('status')=='resolved':
            from native3d.advisor.memory import resolution_evidence
            old=next((i for i in task.get('verifier_history',[]) if finding.get('issue_id') in [i['issue_id']]+i.get('aliases',[])),None)
            positive=resolution_evidence(old,finding,branches) if old else None
            if not positive:
                finding['status']='needs_review';result['status']='partial'
                result.setdefault('limitations',[]).append('Resolution lacks a matching current positive measurement: '+str(finding.get('issue_id')))
            else:finding['resolution_evidence']=positive
    if any(b['status']!='completed' for b in branches.values()):result['status']='partial'
    if render_errors:result['status']='partial'
    if task['scope']=='scene' and len(branches)!=4:result['status']='partial'
    if task['scope']=='local':result['issues']=[i for i in result.get('issues',[]) if set(task['targets']).intersection(i.get('objects',[]))]
    if result['status']!='completed':
        for finding in result.get('issues',[]):
            if finding.get('status')=='resolved':finding['status']='needs_review'
    if not task.get('baseline'):result['change']='absolute'
    result.update(branches=branches,evidence=evidence,limitations=result.get('limitations',[])+render_errors+[x for b in branches.values() for x in b.get('limitations',[])])
    modules={'adjudication':result.get('usage',{})}
    if 'visual' in branches:
        modules['visual_planner']=branches['visual'].get('planner_usage',{})
        for j,r in enumerate(branches['visual'].get('region_reports',[])):modules['visual_region_'+str(j)]=r.get('usage',{})
    result['usage']={'model_calls':budget.calls,'total_tokens':sum(x.get('total_tokens',0) for x in modules.values()),'modules':modules,
                     'elapsed_seconds':cfg.get('deadline_seconds',3000)-(deadline-time.time())}
    return result
