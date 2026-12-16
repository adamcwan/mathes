"""Opt-in parallel verifier (pipeline=parallel_v1)."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from copy import deepcopy
from pathlib import Path
import json
import threading
import time
from native3d.runtime.storage import read,write,digest
from .compact_policy import initial,acceptance,key
from native3d.runtime.fixed_api import structured_request
from native3d.verifier.fixed import official_image
from .compact_evidence import prepare_numeric
from native3d.advisor import bank as bank_api
from native3d.verifier.ranking import candidates
from native3d.advisor.experience import effects as effects_api
from native3d.advisor.experience import taxonomy
from native3d.advisor.recommendation import advice
from native3d.verifier.reporting import report_groups


def asset_bounds_from_manifest(task):
    import numpy as np
    assets={};objects=task['manifest'].get('objects',{})
    for b in task['asset_bindings']:
        box=[objects[n][k] for n in b['objects'] if n in objects and all(k in objects[n] for k in ('bbox_min','bbox_max')) for k in ('bbox_min','bbox_max')]
        if box:
            a=np.asarray(box);assets[b['instance_id']]={'bbox_min':a.min(0).tolist(),'bbox_max':a.max(0).tolist()}
    return {'assets':assets}


def geometry_candidates(branch):
    rows=deepcopy(branch.get('issues',[]))
    known={r['issue_id'] for r in rows}
    for o in branch.get('observations',[]):
        if o.get('status') not in ('measured','confirmed') or o.get('observation_id') in known:continue
        f=candidates.family(o)
        score=20
        if f=='camera':score=min(70,abs(o.get('rotation_difference_deg',0))*3+abs(o.get('reference_fov_deg',0)-o.get('current_fov_deg',0))*3)
        rows.append(dict(issue_id=o['observation_id'],kind=o['kind'],objects=o.get('objects',[]),
            description=o.get('reason') or 'Conditional 3D measurement; inspect evidence before treating as a defect.',
            family=f,severity='minor',status='needs_review',actionability='diagnostic',confidence=.5,
            evidence_ids=[o['observation_id']],measurement={**o,'current_impact_score':score}))
    return rows


def _is_priority_global_candidate(row):
    """Identify high-stakes structural/physical/plausibility/dominant candidates for higher-effort review."""
    if row.get('family') in ('collision', 'camera', 'orientation', 'missing'):
        return True
    if row.get('subtype') in ('support', 'structure', 'background_structure') or row.get('presence_conflict'):
        return True
    mods = row.get('report_source_modules') or row.get('source_modules') or []
    if 'visual_plausibility' in mods or 'semantic' in mods:
        return True
    if bool(row.get('visual_subject')) and bool(row.get('clear_error')):
        return True
    return False


def _partition_global_candidates(poolrows, *, max_priority=8):
    """Deterministically split candidates into high-priority and standard batches without dropping any item."""
    # Guarantee the first measured contact and semantic relation a chance
    # before one family consumes the priority batch. Keep order within batches.
    slots = {}
    preferred = []
    others = []
    for i, row in enumerate(poolrows):
        sources = row.get('report_source_modules') or row.get('source_modules') or []
        if row.get('family') == 'collision' or 'semantic' in sources:
            slots.setdefault('contact' if row.get('family') == 'collision' else 'semantic', i)
            preferred.append(i)
        elif row.get('structure_check') or row.get('presence_conflict'):
            preferred.append(i)
        elif _is_priority_global_candidate(row):
            others.append(i)
    ranked = list(dict.fromkeys([*slots.values(), *preferred, *others]))
    chosen = set(ranked[:max_priority])
    return ([r for i, r in enumerate(poolrows) if i in chosen],
            [r for i, r in enumerate(poolrows) if i not in chosen])


def verify(specialists, task, engine):
    task=deepcopy(task);cfg=specialists.config['verification'];folder=Path(task['folder']);folder.mkdir(parents=True,exist_ok=True)
    scoped=task.get('verification_route')
    if scoped:
        from native3d.verifier.routing import diagnostic
        task.update(checks=scoped['resolved']['modules'],verifier_history=[],compact_before={},compact_ledger={})
        if 'visual' not in task['checks']:
            write(folder/'frozen_task.json',task)
            return diagnostic(task,prepare_numeric(task,engine,folder,cfg,specialists.config))
    start=time.monotonic();deadline=min(task.get('execution_deadline_epoch',float('inf')),time.time()+cfg.get('deadline_seconds',420))
    k=max(1,int(cfg.get('parallel',{}).get('top_k',6)));half=(k+1)//2
    strategy_policy=cfg.get('parallel',{}).get('strategy_policy','brag_v1')
    calibrated=strategy_policy=='unified_v3'
    unified=strategy_policy=='unified_v3'
    hierarchical=cfg.get('parallel',{}).get('problem_policy')=='hierarchical_v1'
    from native3d.verifier.ranking import hierarchical_issues as hierarchy
    candidate_api=hierarchy if hierarchical else candidates
    from native3d.advisor.quality_policy import enabled as revision_enabled, CONSTRUCTION
    revision=hierarchical and revision_enabled(specialists.config)
    task['construction_policy']=deepcopy(specialists.config.get('construction_policy',{}))
    applicability_report={'status':'legacy_not_enabled','model_requests':0}
    ledger=deepcopy(task.get('compact_ledger') or initial());ledger['advisor_mode']='mathes_v1';ledger['pipeline']='parallel_v1'
    from native3d.advisor.recommendation import priority as recommendation_priority
    recommendation_priority.configure(ledger,cfg)
    report_groups.configure(ledger,cfg)
    report_groups.clean_history(ledger)
    from native3d.advisor import policy as advice_policy
    from native3d.advisor.experience import feedback as strategy_feedback
    autonomous=revision
    if autonomous:
        ledger['advice_policy']=advice_policy.VERSION
        strategy_feedback.ingest(ledger,task)
    feedback_items=strategy_feedback.packet(ledger) if autonomous else []
    b=bank_api.bank(ledger);b['mechanism_protocol']='mechanism_v2'
    batch=[] if scoped else effects_api.formal_batch(task,ledger);modules={};timeline={};failures=[];lock=threading.Lock()
    before=None;before_meta=task.get('compact_before',{})
    if before_meta and Path(before_meta['path']).is_file() and digest(Path(before_meta['path']))==before_meta['image_sha256']:
        before=before_meta['path']
    oldfolder=Path(before).parent if before else None
    before_probe=read(Path(task.get('before_probe_path') or oldfolder/'mesh_probe.json'),{}) if oldfolder else {}
    before_bounds=read(Path(task.get('before_bounds_path') or oldfolder/'render_bounds.json'),{}) if oldfolder else {}
    previous_report=read(oldfolder/'fixed_report.json',{}) if oldfolder else {}
    before_branches=previous_report.get('branches',{})
    history=report_groups.expand(list(ledger.get('issues',{}).values()) or task.get('verifier_history',[]))
    window_config = cfg.get('visual_windows', {})
    split = revision and window_config.get('local_strategy') == 'adaptive_split'
    if split and 'visual_hints' not in task:
        from native3d.perception.contracts import visual_hints
        task['visual_hints'] = visual_hints(task['target_graph'],
            (task.get('external_scene') or {}).get('reference_hypothesis'), task['reference_image'])
    write(folder/'frozen_task.json',task)
    if hierarchical:hierarchy.migrate(ledger,history,batch,task)
    backlog=[]
    if revision:
        from native3d.verifier.visual.candidates import Candidates, unresolved
        backlog=unresolved(ledger,history)
        candidate_api=Candidates([n['instance_id'] for n in task['target_graph'].get('inventory',[])],backlog,autonomous=autonomous)
    local_types=deepcopy(ledger.get('local_subtypes',{}))

    def span(name,fn,submitted=None):
        began=time.monotonic()
        try:return fn()
        finally:
            timeline[name]={'start_seconds':began-start,'end_seconds':time.monotonic()-start,
                'elapsed_seconds':time.monotonic()-began,'queue_seconds':max(0,began-(submitted or began))}

    def request(name,system,payload,schema,images,dest,role=None,previous_turns=None,row_fields=None):
        role=role or name;api={**cfg.get('api',{}),**cfg.get('observer_apis',{}).get(role,{})}
        remaining=deadline-time.time()
        if remaining<=0:raise TimeoutError('Verifier deadline reached; no automatic retry.')
        api.update(timeout_seconds=min(api.get('timeout_seconds',150),remaining),previous_turns=previous_turns or [],row_validation_fields=row_fields or [])
        began=time.monotonic()
        try:
            result=structured_request(system,payload,schema,images,dest,api)
            return result
        finally:
            record=read(Path(dest)/'result.json',{})
            response=read(Path(dest)/'response.json',{})
            raw=response.get('content') or ''.join(c.get('arguments','') for c in response.get('tool_calls',[]))
            with lock:
                modules[name]={'role':role,'model':api.get('model'),'elapsed_seconds':time.monotonic()-began,
                    'start_seconds':began-start,'end_seconds':time.monotonic()-start,'state':record.get('state','failed'),
                    'usage':record.get('usage') or response.get('usage',{}),'model_requests':record.get('model_requests',1),
                    'input_chars':len(json.dumps(payload,ensure_ascii=False,separators=(',',':'))),'output_chars':len(raw),
                    'image_count':len(images)+sum(len(t.get('images',[])) for t in previous_turns or []),
                    'continued_public_turns':len(previous_turns or []),'error':record.get('error'),
                    'timings':record.get('timings',{})}

    from native3d.modeling.construction import protected_instances
    protected=protected_instances(task,cfg)
    with ThreadPoolExecutor(max_workers=16) as pool:
        def submit(name,fn):return pool.submit(span,name,fn,time.monotonic())
        nf=(submit('numeric',lambda:prepare_numeric(task,engine,folder,cfg,specialists.config))
            if not scoped or set(task['checks'])-{'visual'} else None)
        render_cfg=cfg
        if specialists.config.get('decomposition',{}).get('enabled'):
            render_cfg={**cfg,'decomposition_enabled':True}
        rf=submit('render',lambda:official_image(task,engine,folder,render_cfg))
        similarity = None
        if not scoped and unified and hierarchical and cfg.get('parallel',{}).get('similarity_hints') is True:
            from native3d.advisor.similarity import SimilarityHints
            similarity = SimilarityHints(key([task.get('run_id'), ledger['scene_identity']]))
            similarity.prefetch(batch, b, backlog or history)
        def render_gallery():
            rf.result()  # Do not compete with official RGB rendering for the GPU.
            return effects_api.gallery(task,engine,folder/'effect_gallery',batch,asset_bounds_from_manifest(task),before_probe)
        gf=submit('effect_gallery',render_gallery) if batch else None
        render=rf.result();current=render['path'];reference=task['reference_image']
        from native3d.verifier.visual.regions import prepare_regions
        regions=span('visual_windows',lambda:prepare_regions(reference,current,task['target_graph'],folder/'windows',
            current_bounds=read(folder/'render_bounds.json',{}),config=window_config,
            **({'hints': task['visual_hints']} if split else {})))
        ids=[n['instance_id'] for n in task['target_graph'].get('inventory',[])]
        plausibility_enabled=bool(cfg.get('parallel',{}).get('visual_plausibility',True)) and hasattr(candidate_api,'PLAUSIBILITY_PROMPT')
        local=[]
        handoff = set(regions.get('handoff_ids', []))
        for number in (1,2):
            role='visual_region_'+str(number)
            images=[reference,current]+[r['pair_path'] for r in regions.get('regions',[])[number-1::2]]
            payload={'limit':k,'primary_limit':half,'reserve_quota':k-half,'families':candidates.FAMILIES,
                     'instances':[[i,n['instance_id'],n.get('label'),n.get('attached')] for i,n in enumerate(task['target_graph'].get('inventory',[]))],
                     'image_roles':['REFERENCE','CURRENT']+['PAIRED_CROP']*(len(images)-2)}
            if hierarchical:payload['subtypes']=[[i,t[0],t[1],t[2]] for i,t in enumerate(hierarchy.TYPES)]
            prompt = candidate_api.LOCAL_PROMPT
            if split:
                region = regions['regions'][number-1]
                owners = set(region['owner_ids'])
                images = [region['pair_path']]
                payload.update(image_roles=['REFERENCE_LEFT_CURRENT_RIGHT'], region=region['region_id'],
                               roi=region['reference_roi'], owner_indices=[i for i, x in enumerate(ids) if x in owners],
                               handoff_indices=[i for i, x in enumerate(ids) if x in handoff])
                prompt = candidate_api.REGION_PROMPT
            local.append((role,submit(role,lambda role=role,payload=payload,images=images,prompt=prompt:
                request(role,prompt,payload,candidate_api.local_schema(ids,k),images,folder/(role+'_api')))))
        if plausibility_enabled:
            p_payload={'limit':k, 'instances':[[i, iid] for i, iid in enumerate(ids)],
                       'subtypes':candidate_api.physical_subtypes(), 'image_roles':['CURRENT']}
            local.append(('visual_plausibility',submit('visual_plausibility',lambda payload=p_payload,img=current:
                request('visual_plausibility',candidate_api.PLAUSIBILITY_PROMPT,payload,
                        candidate_api.plausibility_schema(ids,k),[img],folder/'visual_plausibility_api',row_fields=['f']))))

        overview = None
        if revision and cfg.get('parallel', {}).get('visual_overview') is True:
            from native3d.verifier.visual.regions import overview_images
            def inspect_overview():
                images = overview_images(reference, current, folder)
                return request('visual_overview', candidate_api.OVERVIEW_PROMPT,
                               {'image_roles': ['REFERENCE', 'CURRENT']}, candidate_api.overview_schema(),
                               images, folder/'visual_overview_api')
            overview_deadline = time.monotonic() + 48.
            overview = submit('visual_overview', inspect_overview)
        if similarity:
            for _, future in local:
                future.add_done_callback(similarity.observe)

        def global_round1():
            raw={};selection={};poolrows=[]
            for role,future in local:
                try:
                    parsed=candidate_api.canonical_hosts(candidate_api.visual_rows(future.result()['result'],role,ids),task)
                    if split and role.startswith('visual_region_'):
                        parsed = [item for item in parsed if not (item.get('subtype') == 'missing'
                                  and (not item.get('objects') or handoff.intersection(item['objects'])))]
                    if role=='visual_plausibility':
                        for item in parsed:item['evidence_ids']=['visual_current']
                    raw[role]=parsed
                except Exception as exc:raw[role]=[];failures.append(role+':'+str(exc)[:180])
            numerical=nf.result() if nf else {}
            if overview is not None:
                # Bound the extra wait at the existing join. Never retry or revise a closed batch.
                try:
                    remaining = max(0., min(32., overview_deadline-time.monotonic(), deadline-time.time()))
                    result = span('overview_join', lambda: overview.result(timeout=remaining))['result']
                    parsed = candidate_api.visual_rows(result, 'visual_overview', ids)
                    raw['visual_overview'] = candidate_api.canonical_hosts(parsed, task)
                except Exception as exc:
                    raw['visual_overview'] = []
                    failures.append('visual_overview:'+type(exc).__name__)
            if render.get('component_gaps') and (not scoped or 'geometry3d' in task['checks']):
                numerical=deepcopy(numerical)
                for iid,gap in render['component_gaps'].items():
                    numerical.setdefault('geometry3d',{}).setdefault('issues',[]).append(dict(
                        issue_id='component:'+iid,kind='component_geometry',objects=[iid],family='appearance_geometry',subtype='structure',
                        description='Measured separation inside this instance. Check whether the separated groups belong attached or are independent.',
                        severity='major',actionability='review',status='needs_review',measurement=gap,evidence_ids=['component:'+iid]))
            for name,branch in numerical.items():raw[name]=geometry_candidates(branch) if name=='geometry3d' else branch.get('issues',[])
            if hierarchical:hierarchy.resolve_local_types(raw,local_types,request,folder/'local_types_api')
            rechecks=[]
            if revision and not scoped:
                from native3d.verifier.semantic.candidates import refresh_measured
                backlog[:],rechecks=refresh_measured(backlog,read(folder/'component_checks.json',{}),
                    numerical.get('semantic',{}).get('evaluated_relations',[]))
            if revision:
                poolrows,selection,reserves=candidate_api.candidate_pool(raw,half,k,
                    probe=read(folder/'mesh_probe.json',{}),scene_sha=task.get('snapshot',{}).get('scene_sha256'),
                    task=task, current_bounds=read(folder/'render_bounds.json',{}))
            else:poolrows,selection,reserves=candidate_api.candidate_pool(raw,half,k)
            selection['_dedup']['measured_rechecks']=rechecks
            report_groups.source_provenance(poolrows+reserves,raw)
            write(folder/'module_preselection.json',{'selection':selection,'raw':raw,'selected':poolrows,'reserves':reserves})

            def _build_global_inputs(batch_rows, attach_feedback, stage='global_round1'):
                b_payload={'k':min(k,len(batch_rows)),'candidates':candidate_api.packet(batch_rows,history),'image_roles':['REFERENCE','CURRENT']}
                b_prompt=candidate_api.GLOBAL_PROMPT
                if revision and stage == 'global_round1_priority':
                    b_prompt += candidate_api.PRIORITY_CONTEXT
                elif revision and stage == 'global_round1_standard':
                    b_prompt += candidate_api.STANDARD_CONTEXT
                if revision:
                    b_prompt += candidate_api.completion_rule(len(batch_rows))
                b_schema=candidate_api.global_schema(len(batch_rows))
                if attach_feedback and feedback_items:
                    b_payload['strategy_feedback']=feedback_items
                    b_prompt+='\n'+strategy_feedback.PROMPT
                    b_schema['properties']['strategy_feedback']=strategy_feedback.schema(len(feedback_items))
                if revision:
                    b_payload.update(instances=[[i,n['instance_id'],n.get('label')] for i,n in enumerate(task['target_graph'].get('inventory',[]))],
                        subtypes=[[i,t[0],t[1],t[2]] for i,t in enumerate(hierarchy.TYPES)])
                b_images=[reference,current]
                extra=[]
                for row in batch_rows:
                    for f in row['facets']:
                        p=f.get('measurement',{}).get('evidence_path')
                        if p and Path(p).is_file() and p not in extra:extra.append(p)
                b_images+=extra;b_payload['image_roles']+=['CANDIDATE_3D_EVIDENCE']*len(extra)
                if similarity:
                    hints = similarity.global_review(b_payload['candidates'], stage)
                    if hints:
                        b_payload['similarity_hints'] = hints
                return b_prompt,b_payload,b_schema,b_images

            split_enabled=bool(cfg.get('parallel',{}).get('parallel_global_split',True))
            max_priority=max(1,int(cfg.get('parallel',{}).get('global_priority_max_items',8)))
            ready=time.monotonic()-start
            global_prompt=candidate_api.GLOBAL_PROMPT
            payload={'k':k,'candidates':candidate_api.packet(poolrows,history),'image_roles':['REFERENCE','CURRENT']}
            images=[reference,current]
            if poolrows:
                priority_rows,standard_rows=_partition_global_candidates(poolrows,max_priority=max_priority) if split_enabled else ([],poolrows)
                if split_enabled and len(poolrows)>6 and priority_rows and standard_rows:
                    p_prompt,p_payload,p_schema,p_images=_build_global_inputs(priority_rows,attach_feedback=False,stage='global_round1_priority')
                    s_prompt,s_payload,s_schema,s_images=_build_global_inputs(standard_rows,attach_feedback=True,stage='global_round1_standard')
                    with ThreadPoolExecutor(max_workers=2) as gpool:
                        fp=gpool.submit(span,'global_round1_priority',lambda:request(
                            'global_round1_priority',p_prompt,p_payload,p_schema,p_images,
                            folder/'global_round1_priority_api','visual_global_priority',row_fields=['r'])['result'],time.monotonic())
                        fs=gpool.submit(span,'global_round1_standard',lambda:request(
                            'global_round1_standard',s_prompt,s_payload,s_schema,s_images,
                            folder/'global_round1_standard_api','visual_global',
                            row_fields=['r']+(['strategy_feedback'] if feedback_items else []))['result'],time.monotonic())
                        res_p=fp.result();res_s=fs.result()
                    rows_p,err_p=candidate_api.decode_global(res_p,priority_rows,history)
                    rows_s,err_s=candidate_api.decode_global(res_s,standard_rows,history)
                    rows=rows_p+rows_s;failures.extend(err_p);failures.extend(err_s)
                    selection['_dedup']['global_split']={'enabled':True,'priority_count':len(priority_rows),'standard_count':len(standard_rows)}
                    result={'r':list(res_p.get('r',[]))+list(res_s.get('r',[])),
                            **({'strategy_feedback':res_s['strategy_feedback']} if 'strategy_feedback' in res_s else {})}
                    global_prompt=s_prompt;payload={'priority':p_payload,'standard':s_payload};images=p_images
                else:
                    use_priority=bool(split_enabled and priority_rows and not standard_rows)
                    role_name='visual_global_priority' if use_priority else 'visual_global'
                    global_prompt,payload,global_schema,images=_build_global_inputs(
                        poolrows,attach_feedback=True,stage='global_round1_priority' if use_priority else 'global_round1')
                    result=request('global_round1',global_prompt,payload,global_schema,images,folder/'global_round1_api',role_name,
                        row_fields=['r']+(['strategy_feedback'] if feedback_items else []))['result']
                    rows,errors=candidate_api.decode_global(result,poolrows,history);failures.extend(errors)
                    selection['_dedup']['global_split']={'enabled':False,'role':role_name,'total_count':len(poolrows)}
                report_groups.admit_collisions(rows)
                # A diagnostic-only observation has completed review. It cannot
                # cause a refill request simply to occupy a recommendation slot.
                kept=sum(r['global_decision'] in ('keep', 'observe') for r in rows)
                if kept<k and reserves:
                    # One bounded refill from already observed candidates; no repeated vision/geometry.
                    extra_rows=reserves[:k-kept]
                    refill_payload={'k':k-kept,'candidates':candidate_api.packet(extra_rows,history),'image_roles':['REFERENCE','CURRENT'],
                                    'already_selected':[[r['objects'],r['family']] for r in rows if r['global_decision']=='keep']}
                    if revision:
                        refill_payload.update(instances=[[i,n['instance_id'],n.get('label')] for i,n in enumerate(task['target_graph'].get('inventory',[]))],
                            subtypes=[[i,t[0],t[1],t[2]] for i,t in enumerate(hierarchy.TYPES)])
                    refill_prompt = candidate_api.GLOBAL_PROMPT
                    if revision:
                        refill_prompt += candidate_api.completion_rule(len(extra_rows))
                    refill=request('global_refill',refill_prompt,refill_payload,candidate_api.global_schema(len(extra_rows)),
                        [reference,current],folder/'global_refill_api','visual_global',row_fields=['r'])['result']
                    added,errors=candidate_api.decode_global(refill,extra_rows,history);rows+=added;failures.extend(errors)
                    report_groups.admit_collisions(added)
                    selection['_dedup']['global_refill_count']=len(extra_rows)
            else:rows=[];result={'r':[]}
            return rows,selection,{'system':global_prompt,'payload':payload,'images':images,'result':result},ready

        if scoped:
            rows,selection,_,_=global_round1()
            kept=[row for row in rows if row.get('global_decision')=='keep' and
                  (row.get('module','').startswith('visual') or 'visual_current' in row.get('evidence_ids',[]))]
            return diagnostic(task,nf.result() if nf else {},visual=kept,failures=failures,
                              modules=modules,render=render)
        global_future=submit('global_path',global_round1)

        def effect_batch():
            numerical=nf.result();probe=read(folder/'mesh_probe.json',{})
            pairs={};gallery_info={}
            if gf:
                try:pairs,gallery_info=gf.result()
                except Exception as exc:gallery_info={'status':'failed','error':str(exc)[:240]};failures.append('effect_gallery_failed')
            write(folder/'effect_gallery.json',gallery_info)
            bounds=read(folder/'render_bounds.json',{});judgments=[];pending={}
            for i,item in enumerate(batch):
                def call(item=item,i=i):
                    try:return effects_api.judge(item,task,before,current,folder/'effects'/str(i),request,numerical,probe,before_probe,before_branches,pairs,bounds,before_bounds)
                    except Exception as exc:
                        failures.append('effect:'+item['issue']['issue_id']+':'+str(exc)[:100])
                        return effects_api.outcome(item,code='EFFECT_CALL_FAILED')
                pending[submit('effect_path_'+str(i),call)]=i
            for future in as_completed(pending):judgments.append((pending[future],future.result()))
            return [r for _,r in sorted(judgments)]

        effects_future=submit('effect_batch',effect_batch)
        learning_base=deepcopy(ledger)
        def run_taxonomy(target, current_issues, repairs):
            api = {**cfg.get('api',{}), **cfg.get('observer_apis',{}).get('taxonomy',{})}
            return taxonomy.run(target, current_issues, repairs, folder/'taxonomy_api', request, api,
                                policy=strategy_policy, similarity=similarity)

        def learn_previous():
            assessed=effects_future.result()
            outcomes=bank_api.record(learning_base,task.get('snapshot',{}).get('scene_sha256') or task['version'],
                [r['attempt'] for r in batch],assessed,[r['issue'] for r in batch])
            for outcome in outcomes:
                bank_api.bank(learning_base)['attempts'][outcome['case_id']]['score_source']='independent_effect_vlm'
                outcome['score_source']='independent_effect_vlm'
            try:
                # Filter out synthetic missing:* placeholders for untouched issues so advisor_learning
                # does not inflate invalid_count with NO_REPAIR_STRATEGY on intentionally skipped items.
                tax_batch=[r for r in batch if not str(r['attempt'].get('attempt_id','')).startswith('missing:')]
                learning=span('taxonomy',lambda:run_taxonomy(learning_base,[],tax_batch))
            except Exception as exc:learning={'status':'failed','error':str(exc)[:240]};failures.append('taxonomy_failed')
            return learning_base,outcomes,learning
        learning_future=submit('learning_path',learn_previous) if batch else None
        try:rows,selection,first_turn,global_ready=global_future.result()
        except Exception as exc:
            failures.append('global_failed:'+str(exc)[:180]);rows=[];global_ready=0
            selection={'_dedup':{'final_unique':0,'review_failed':True}};first_turn={}
        # Keep diagnostic observations in the audit, outside the advisor bank,
        # active issue identities, public cards and all selection fallbacks.
        reviewed = rows
        rows = [r for r in reviewed if r['global_decision'] != 'observe']
        for r in reviewed:
            if r['global_decision'] == 'observe':
                r.update(priority_score=0, focus_multiplier=0.0, focus_scope='impact_class:observe')
        selected=sorted([r for r in rows if recommendation_priority.eligible(r)],key=lambda r:(-r['severity_score'],r['issue_id']))[:k]
        if learning_future:
            ledger,outcomes,learning=learning_future.result();b=bank_api.bank(ledger)
        if autonomous:strategy_feedback.assess(ledger,feedback_items,first_turn.get('result',{}))
        if hierarchical:ledger['local_subtypes']=local_types
        # Only shortlisted findings get history identities. A model-confirmed same-condition link is validated by asset/family above.
        for row in rows:
            if hierarchical:
                hierarchy.bind(ledger,row,observe=str(task['version']) if row['global_decision']=='keep' else None)
                row['source_issue_id']=row['issue_id'];row['issue_id']=row['issue_instance_id']
            iid=row.get('issue_instance_id') or b['aliases'].get(row['issue_id'])
            if iid in b['instances']:
                b['aliases'][row['issue_id']]=iid;row['issue_instance_id']=iid
                b['instances'][iid].update(condition=row['description'],issue_id=row['issue_id'])
            else:bank_api.identify(ledger,row)
            row.update(recommendation_priority.priority(ledger,row))
        if recommendation_priority.ranking_enabled(ledger):
            selected=sorted([r for r in rows if recommendation_priority.eligible(r) and r['priority_score']>0],
                            key=recommendation_priority.rank)[:k]
        blocked=[];report_members={}
        reserved,normal_rows,report_members=report_groups.partition(ledger,rows,k)
        if hierarchical:
            remaining=k-len(reserved)
            selected,blocked=hierarchy.select(ledger,normal_rows,task,read(folder/'mesh_probe.json',{}),protected,remaining) if remaining else ([],[])
            selected=reserved+selected
            write(folder/'hierarchical_selection.json',{'selected':selected,'blocked':blocked,'local_types':local_types})
        elif reserved:
            selected=reserved+sorted([r for r in normal_rows if recommendation_priority.eligible(r) and r['priority_score']>0],key=recommendation_priority.rank)[:k-len(reserved)]
        assessed=effects_future.result()
        if not learning_future:
            outcomes=[]
            try:
                learning=span('taxonomy',lambda:run_taxonomy(ledger,selected,[]))
            except Exception as exc:learning={'status':'failed','error':str(exc)[:240]};failures.append('taxonomy_failed')
        else:
            # Current findings already carry the fixed coarse family, confirmed by Global;
            # only actual previous repairs need the independent mechanism classifier.
            for row in selected:
                pid='P_'+row['family'];b['problem_types'].setdefault(pid,{'problem_type_id':pid,'label':row['family'],'definition':row['family'],'version':taxonomy.VERSION})
                b['instances'][row['issue_instance_id']].update(problem_type_id=pid,classification_status='classified',type_source='global_confirmed_coarse_family')
        # Unknown current types remain explicit; do not fabricate an inferred classification.
        for row in selected:row['problem_type_id']=b['instances'][row['issue_instance_id']].get('problem_type_id')
        if calibrated:
            # Reflect authoritative classifications, including invalid rows, in the public projection.
            outcomes=[deepcopy(b['attempts'].get(o['case_id'],o)) for o in outcomes]
            from native3d.advisor.strategy import applicability as strategy_applicability
            applicability_report=span('strategy_applicability',lambda:strategy_applicability.run(
                ledger,selected,task,read(folder/'mesh_probe.json',{}),protected,folder/'applicability_api',request,
                {**cfg.get('api',{}),**cfg.get('observer_apis',{}).get('taxonomy',{})},policy=strategy_policy))
        advice_start=time.monotonic()
        write(folder/'ledger_pre_advice.json',ledger)
        try:payload=advice.prepare(ledger,selected,task,read(folder/'mesh_probe.json',{}),protected,require_applicability=calibrated,unified=unified)
        except Exception as exc:
            failures.append('advice_prepare:'+str(exc)[:180]);payload=None
        if selected and payload is not None:
            try:
                if autonomous and unified:
                    advice_prompt=advice_policy.ADVICE_PROMPT_V2
                else:
                    from native3d.advisor.strategy.context import ADVICE_CONTEXT
                    advice_prompt=advice.PROMPT+('\n'+ADVICE_CONTEXT if calibrated else '')
                    if autonomous:advice_prompt=advice_policy.ADVICE_PROMPT+('\n'+ADVICE_CONTEXT if calibrated else '')
                    if unified:
                        advice_prompt=advice_prompt.replace('On explore sampling, explore different evidence/feedback rules/interventions; changing only step magnitude is parameter_retry, not a new strategy.',
                            'On explore sampling, explore new mechanisms or new variants of existing strategies; changing only step magnitude is parameter_retry, and variants do not masquerade as new types.')
                    if hierarchical and not autonomous:advice_prompt+='\n'+hierarchy.ADVICE_CONTEXT
                    if revision:
                        advice_prompt=advice_prompt.replace('do not regenerate once replacement allowance is exhausted.','do not reroll unchanged; continue when concrete new correction evidence exists.')+'\n'+CONSTRUCTION
                    if autonomous:advice_prompt+='\n'+advice_policy.AGENT_CONTEXT
                    if unified:
                        advice_prompt=advice_prompt.replace('Confirm current evidence before preserving structure; use needs_probe when prerequisites are unknown.',
                            'Preserving structure marks only this intervention scope, not that structure is already right; use needs_probe only when essential prerequisites are genuinely unknown.')
                result=request('global_round2',advice_prompt,{k:v for k,v in payload.items() if not k.startswith('_')},advice.schema(len(selected),unified=unified),[reference,current],folder/'global_round2_api',
                    'global_advice',previous_turns=None,row_fields=['cards','identity'] if unified else ['cards'])['result']
                failures.extend(advice.install(selected,result,payload,ledger=ledger))
            except Exception as exc:failures.append('global_advice:'+str(exc)[:180]);advice.install(selected,{},payload,ledger=ledger)
        elif selected:
            for row in selected:row['recommended_method']={'status':'unavailable','reason':'Advice preparation failed; retained independent effects and taxonomy.'}
        timeline['advice_path']={'start_seconds':advice_start-start,'elapsed_seconds':time.monotonic()-advice_start}
        numeric=nf.result()
    # Persist all evidence and bookkeeping without sending it back through an LLM.
    probe=read(folder/'mesh_probe.json',{});positive=[]
    for branch in numeric.values():positive+=branch.get('positive_rechecks',[])
    for i,row in enumerate(selected):row['recommendation_rank']=i+1
    current_issues={r['issue_id']:r for r in rows}
    if hierarchical:
        current_issues={}
        for r in sorted(rows,key=lambda x:-x['severity_score']):current_issues.setdefault(r['issue_id'],deepcopy(r))
        for iid,r in current_issues.items():
            r['measurement']['hierarchy']={'parent_issue_id':iid,'family':r['family'],
                'children':deepcopy(b['instances'][iid]['children']), 'occurrences':r['persistent_rounds']}
    selected=report_groups.project(selected,report_members,task)
    for i,row in enumerate(selected):row['recommendation_rank']=i+1
    ledger.update(issues=current_issues,recommendations=selected,selected=selected[0] if selected else None,
        last_outcomes=outcomes,candidate_pool=rows,candidate_workset=selection,
        asset_bounds={iid:{k:a.get(k) for k in ('bbox_min','bbox_max','center')} for iid,a in probe.get('assets',{}).items()},
        last_verification={'coverage_status':'partial','branch_status':{n:b.get('status') for n,b in numeric.items()},
                           'focus_available':False,'advice_source':'global_second_turn','limitations':failures})
    if revision:
        from native3d.verifier.visual.candidates import preserve_backlog
        preserve_backlog(ledger,backlog,reviewed)
    evidence=[{'evidence_id':'visual_reference','path':reference},{'evidence_id':'visual_current','path':current}]
    if before:evidence.append({'evidence_id':'visual_before','path':before})
    limits=['Module Top-half preselection is bounded and may omit lower-ranked defects; full diagnostics retained.',
        'Finite geometry sampling and conditional registration do not certify absence of all penetration.']+failures
    requested=task.get('checks') or ['physics','semantic','geometry3d','visual']
    local_roles=('visual_region_1','visual_region_2')+(('visual_plausibility',) if plausibility_enabled else ())
    if overview is not None:
        local_roles += ('visual_overview',)
    global_ok=(modules.get('global_round1',{}).get('state')=='completed') or (
        modules.get('global_round1_priority',{}).get('state')=='completed' and modules.get('global_round1_standard',{}).get('state')=='completed') or (
        selection.get('_dedup',{}).get('final_unique',0)==0)
    numeric['visual']={'status':'completed' if (all(modules.get(r,{}).get('state')=='completed' for r in local_roles)
                       and not any(f.startswith('visual_overview:') for f in failures) and global_ok) else 'partial',
                       'issues':reviewed,'coverage':{'preselected':selection['_dedup']['final_unique'],'reviewed':len(reviewed),
                       'observation_only':len(reviewed)-len(rows)}}
    # Optional discovery can lose coverage without invalidating completed core decisions.
    core_failures = [f for f in failures if not f.startswith('visual_overview:')]
    if overview is not None:
        numeric['visual']['coverage']['visual_overview'] = ('unavailable' if len(core_failures) < len(failures)
                                                            else 'completed')
    executed=not core_failures and all(numeric.get(n,{}).get('status') in ('completed','partial') for n in requested)
    tokens={'prompt_tokens':0,'completion_tokens':0,'total_tokens':0,'cached_tokens':0,'reasoning_tokens':0}
    for m in modules.values():
        u=m['usage']
        for t in ('prompt_tokens','completion_tokens','total_tokens'):tokens[t]+=u.get(t,0) or 0
        tokens['cached_tokens']+=(u.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0
        tokens['reasoning_tokens']+=(u.get('completion_tokens_details') or {}).get('reasoning_tokens',0) or 0
    from native3d.specialists import Finding
    public=[{field:deepcopy(r[field]) for field in Finding.model_fields if field in r} for r in
            (current_issues.values() if hierarchical else rows) if r['global_decision']!='dismiss']
    gate=acceptance({},available=executed)
    report={'status':'completed' if executed else 'partial','execution_status':'completed' if executed else 'partial',
        'adjudication_status':'completed' if executed else 'partial','coverage_status':'partial',
        'scene_quality':'needs_changes' if any(r['global_decision']=='keep' for r in rows) else 'undetermined',
        'summary':f'Parallel Verifier: {len(selected)} formal recommendations; {len(outcomes)} prior repair outcomes; {learning.get("attempt_bindings",0)} induced strategy bindings.',
        'change':'uncertain' if before else 'absolute','issues':public,'positive_rechecks':positive,
        'evidence':evidence,'branches':numeric,'limitations':limits,'candidate_acceptance':gate,
        'repair_outcomes':{'items':outcomes,'count':len(outcomes)},
        'compact_verifier':{'protocol':'compact_verifier_v1','pipeline':'parallel_v1','ledger':ledger,
            'recommendations':selected,'io_profile':'compact_v1','advisor_mode':'mathes_v1','learning':learning,
            'strategy_policy':strategy_policy,'strategy_applicability':applicability_report,
            'problem_policy':cfg.get('parallel',{}).get('problem_policy','legacy'),
            'blocked_recommendations':blocked,
            'advice_authority':'reference_only' if autonomous else 'legacy',
            'strategy_feedback':deepcopy(ledger.get('strategy_feedback',{})),
            'module_preselection':selection,'formal_batch_size':len(batch),'effect_judgments':assessed,
            'focus_available':False,'focus_model_requests':0,'advisor_memory_requests':0,'separate_advice_requests':int(bool(selected)),
            'candidate_workset':selection,'geometry_module_reports':[],
            'legacy_vote_validator_invoked':False,'legacy_candidate_adjudication_invoked':False},
        'usage':{'execution_backend':'parallel_verifier_v1','model_calls':sum(m['model_requests'] for m in modules.values()),
            'modules':modules,'tokens':tokens,'elapsed_seconds':time.monotonic()-start,'timeline':timeline,
            'numeric_timings':read(folder/'numeric_timing.json',{}),'global_dependency_ready_seconds':global_ready,
            'target_seconds':90,'target_met':time.monotonic()-start<=90,'render_cache_hit':render.get('cache_hit',False)}}
    if similarity:
        similarity.save(folder)
    write(folder/'fixed_report.json',report);write(folder/'advisor_learning.json',learning)
    return report
