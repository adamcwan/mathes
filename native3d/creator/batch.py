"""Durable Creator batches. Only opt-in selection may start a per-batch planner."""
from __future__ import annotations
import hashlib
import json
import re
import time
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from native3d.runtime.storage import read, write, locked, digest

ACTIVE={'CREATED','QUEUED','LEASED','RUNNING','REVISION_QUEUED','ACCEPTED','PUBLISHING'}
SCHEMA='creator_batch.v1'


def configured_job_budget(config):
    cfg=(config or {}).get('creator_batch',{}).get('run_job_budget') or {}
    if not cfg.get('enabled'):return None
    raw=cfg.get('max_jobs',6)
    if isinstance(raw,bool) or not isinstance(raw,int) or raw<1:
        raise ValueError('creator_batch.run_job_budget.max_jobs must be an integer >= 1')
    return raw


class AssetBatches:
    def __init__(self,service):
        self.service=service

    def _creator_data(self,p):
        specialists=self.service.specialists
        return getattr(specialists,'creator_data',specialists.creator)(p,self.service.engine)

    def _job_budget(self,p):
        limit=configured_job_budget(getattr(self.service.specialists,'config',{}))
        if limit is None:return None
        store=getattr(self._creator_data(p),'store',None)
        list_jobs=getattr(store,'list_jobs',None)
        used=len(list_jobs()) if callable(list_jobs) else 0
        return {'max_jobs':limit,'used_jobs':used,'remaining_jobs':max(0,limit-used)}

    def folder(self,run_id,batch_id):
        if not re.fullmatch(r'B[0-9a-f]{24}',batch_id):raise ValueError('Invalid batch_id')
        return self.service.paths(run_id).root/'assets/batches'/batch_id

    def create(self,run_id,items,idempotency_key,deadline_seconds=5400,plan_id=None):
        from native3d.server import AssetItem,AssistedAssetItem
        from native3d.runtime.profiles import enabled
        assisted=enabled(self.service)
        if not idempotency_key:raise ValueError('Batch idempotency_key required')
        plan_record=None
        if assisted and plan_id:raise ValueError('E_ASSISTED_NO_BUILD_PLAN: submit independent asset items')
        if plan_id:
            if items is not None:raise ValueError('Provide items OR plan_id')
            from native3d.modeling.build_plans import BuildPlans
            plan_record=read(BuildPlans(self.service).path(self.service.paths(run_id),plan_id))
            if not plan_record:raise ValueError('Build plan not found')
            items=BuildPlans(self.service).specs(plan_record)
        cfg=getattr(self.service.specialists,'config',{})
        batch_max=max(32,cfg.get('creator_batch',{}).get('run_max_jobs',32)) if cfg.get('mathes') else 32
        if not items or not 1<=len(items)<=batch_max:raise ValueError(f'A batch accepts 1..{batch_max} asset prototypes')
        if not 1<=deadline_seconds<=10800:raise ValueError('deadline_seconds must be 1..10800')
        item_type=AssistedAssetItem if assisted else AssetItem
        cfg=getattr(self.service.specialists,'config',{})
        routed=assisted and cfg.get('expert_chains',{}).get('creator',{}).get('enabled')
        if routed:
            from native3d.server import RoutedAssetItem
            item_type=RoutedAssetItem
        specs=[item_type.model_validate(i).model_dump(mode='json') for i in items]
        for spec in specs:
            if spec.get('repair_of') is None:spec.pop('repair_of',None)
            if routed:
                policy={k:v for k,v in (spec.pop('creator_route',None) or {}).items() if v is not None}
                if policy:
                    spec['creator_route']=policy
                    if policy.get('mask_path'):
                        spec['creator_mask_sha256']=digest(Path(policy['mask_path']))
        if assisted and any(len(set(x['members']))!=len(x['members']) or x['asset_id'] in x['members'] for x in specs):
            raise ValueError('Duplicate/self assembly members')
        if len({i['asset_id'] for i in specs})!=len(specs):raise ValueError('Batch requires unique prototype asset_id; reuse prototypes for repeated instances')
        if len({i['idempotency_key'] for i in specs})!=len(specs):raise ValueError('Asset idempotency keys must be unique')
        p=self.service.paths(run_id)
        from native3d.creator.queues import enabled as stage_queues_enabled, PROTOCOL
        if stage_queues_enabled(getattr(self.service.specialists,'config',{})) and read(p.state,{}).get('creator_scheduling_protocol')!=PROTOCOL:
            raise ValueError('E_CREATOR_SCHEDULER_MISMATCH: keep old jobs on their original scheduler')
        self.service.specialists._batch_refresh=self.refresh
        with locked(p.lock):
            state=self.service._load(p);self.service._check_scene(p,state)
            if assisted:
                for item in specs:
                    if item.get('creator_route',{}).get('input_mode')=='text':
                        item['reference_image_uri']=None
                    elif not item.get('reference_image_uri'):item['reference_image_uri']=state.get('reference_image')
            based_on=state['version'];graph_version=state.get('graph_version',0)
            if plan_record:
                from native3d.modeling.build_plans import graph_slice,fingerprint
                if state.get('build_plan_id')!=plan_id:raise ValueError('E_PLAN_NOT_ACTIVE: use the latest reviewed plan')
                if fingerprint(graph_slice(state.get('target_graph',{}),set(plan_record['related_ids'])))!=plan_record['graph_fingerprint']:
                    raise ValueError('E_PLAN_DEPENDENCY_CHANGED: review the plan before generation')
        bid='B'+hashlib.sha256((plan_id or idempotency_key).encode()).hexdigest()[:24]
        folder=self.folder(run_id,bid)
        signature_fields=[specs,deadline_seconds,plan_id]
        if assisted:signature_fields.append([digest(Path(x['reference_image_uri'])) if x.get('reference_image_uri') else None for x in specs])
        signature=hashlib.sha256(json.dumps(signature_fields,sort_keys=True).encode()).hexdigest()
        with locked(folder/'batch.lock'):
            record=read(folder/'batch.json')
            if record and record['signature']!=signature:raise ValueError('Batch idempotency key reused with different specification')
            if record is None:
                budget=self._job_budget(p)
                if budget is not None:
                    store=getattr(self._creator_data(p),'store',None)
                    finder=getattr(store,'find_by_idempotency',None)
                    new_count=sum(0 if (callable(finder) and finder(s['idempotency_key'])) else 1 for s in specs)
                    if new_count>budget['remaining_jobs']:
                        raise ValueError(
                            f"E_ASSET_JOB_BUDGET_EXCEEDED: requested {new_count} new 3D generation jobs, "
                            f"but only {budget['remaining_jobs']}/{budget['max_jobs']} remain in this run; "
                            f"trim to highest-priority items and build the rest procedurally"
                        )
                record={'schema_version':SCHEMA,'batch_id':bid,'run_id':run_id,'signature':signature,
                    'scheduling_protocol':getattr(self.service.specialists,'config',{}).get('creator_batch',{}).get('scheduling_protocol','whole_asset_v1'),
                    'created_at':time.time(),'deadline_epoch':time.time()+deadline_seconds,
                    'based_on_scene_version':based_on,'graph_version':graph_version,'specs':specs,'items':[],
                    'status':'submitting','submission_complete':False,'plan_id':plan_id,'auto_import':bool(plan_record and plan_record['auto_import'])}
                write(folder/'batch.json',record)
            # Replay a crashed submission with the same per-asset keys. No new
            # generation is created for an already submitted specification.
            if not record['submission_complete']:
                results=[None]*len(specs);fresh=[];indices=[]
                store=getattr(self._creator_data(p),'store',None)
                for idx,spec in enumerate(specs):
                    existing=store.find_by_idempotency(spec['idempotency_key']) if plan_record and store else None
                    if existing:
                        results[idx]={'ok':True,'data':{'job_id':existing.job_id}}
                    else:fresh.append(spec);indices.append(idx)
                if fresh and routed:
                    from native3d.creator.routing import resolve
                    def submit_ready(subset,routes):
                        group=[dict(fresh[i],_creator_plan=routes.get(fresh[i]['idempotency_key'])) for i in subset]
                        if not group:return
                        values=self.service.specialists.create(p,group,self.service.engine)
                        for j,value in zip(subset,values):results[indices[j]]=value
                    finder=getattr(store,'find_by_idempotency',None)
                    existing={row['idempotency_key'] for row in fresh if callable(finder) and finder(row['idempotency_key'])}
                    routes=resolve(fresh,cfg,folder,record['deadline_epoch'],submit_ready,existing)
                    submit_ready([i for i,j in enumerate(indices) if results[j] is None],routes)
                elif fresh:
                    generated=self.service.specialists.create(p,fresh,self.service.engine)
                    for idx,value in zip(indices,generated):results[idx]=value
                record['items']=[{'asset_id':spec['asset_id'],'job_id':(r.get('data') or {}).get('job_id'),
                    'submission_ok':bool(r.get('ok')),'submission_error':r.get('error') or (r.get('summary') if not r.get('ok') else None)}
                    for spec,r in zip(specs,results)]
                record['submission_complete']=True;record['status']='queued'
                write(folder/'batch.json',record)
            self.service.specialists._pump(p,self._creator_data(p),self.service.engine)
            receipt={'schema_version':SCHEMA,'kind':'batch_receipt','batch_id':bid,'status':record['status'],
                'requested_prototype_count':len(specs),'accepted_prototype_count':sum(bool(i['job_id']) for i in record['items']),
                'rejected_specs':[i for i in record['items'] if not i['job_id']],
                'based_on_scene_version':record['based_on_scene_version'],
                'graph_version':record['graph_version'],'deadline_epoch':record['deadline_epoch'],
                'plan_id':plan_id,'auto_import':record.get('auto_import',False),'host_wait':self.wait_hint(record),
                'manifest_path':str(folder/'batch.json'),'next':'await_asset_batch once at scene handoff; do not resubmit or poll per asset'}
            budget=self._job_budget(p)
            if budget is not None:receipt['job_budget']=budget
        if record.get('scheduling_protocol')=='stage_queues_v1':self.get(run_id,bid,False,0)
        return receipt

    @staticmethod
    def wait_hint(record):
        remaining=max(0,record['deadline_epoch']-time.time())
        return {'strategy':'service_await_then_host_suspend','sleep_seconds':min(600,remaining),
                'deadline_epoch':record['deadline_epoch'],'resume_batch_id':record['batch_id'],
                'on_wake':'Resume await_asset_batch for the SAME batch; zero timeout is only an already-settled handoff.',
                'service_timeout_seconds':min(600,remaining),
                'host_capability_required':True,'short_poll_fallback':False}

    def _item(self,p,row,imported_jobs=()):
        if not row['job_id']:
            return {**row,'status':'SUBMISSION_FAILED','visual_verdict':None,'generation_status':'failed'}
        service=self._creator_data(p)
        with locked(service.store.jobs_root/'store.lock'):
            job=service.store.load(row['job_id'])
        cur=job.current_revision()
        summary=job.compact_summary()
        metadata=[]
        for path in sorted((p.root/'asset_jobs'/job.job_id/'generator/candidates').glob('*/generation.json')):
            saved=read(path,{})
            metadata.append({'candidate_id':saved.get('candidate_id'),'mode':saved.get('mode'),
                'provider':(saved.get('generated') or {}).get('provider'),'generation_path':str(path)})
        acceptance=read(p.root/'asset_jobs'/job.job_id/'host_acceptance.json',{})
        accepted=bool(acceptance.get('accepted') and acceptance.get('candidate_revision')==job.revision)
        pose=(summary.get('published') or {}).get('pose_descriptor') or read(p.root/'asset_jobs'/job.job_id/'pose_descriptor.json',{})
        report=cur.visual_verification if cur else None
        if report is None and job.status=='FAILED_FINAL' and job.verifier_reports:
            latest=job.verifier_reports[-1]
            if latest.delivery_policy=='binary_v1':report=latest
        binary=bool(report and report.delivery_policy=='binary_v1')
        delivery=('keep' if summary.get('visual_verdict')=='pass' else 'reject' if summary.get('visual_verdict')=='fail'
                  else getattr(report,'delivery_decision',None) or 'review')
        if binary:delivery=report.delivery_decision
        actions=summary['next_allowed_actions']
        if service.fast_generation_single_attempt and job.status=='REVIEW_READY':actions=[a for a in actions if a!='revise']
        if binary and delivery=='keep' and job.status=='REVIEW_READY':actions=['status']
        if job.error_code in ('E_IMAGE_DOWNLOAD_PENDING','E_MESH_DOWNLOAD_PENDING'):
            attempts=read(p.root/'asset_jobs'/job.job_id/'download_resume.json',{}).get('attempts',0)
            actions=['status']+(['resume'] if attempts<2 else [])+['cancel']
        if job.error_code=='E_BATCH_DEADLINE':actions=['status','resume','cancel']
        from native3d.creator.review.cache import recovery_card
        review_recovery=recovery_card(service.store.job_dir(job.job_id),job)
        if review_recovery:actions=['status']+(['resume'] if review_recovery['allowed'] else [])
        blocked=job.error_code in {'E_IMAGE_DOWNLOAD_PENDING','E_MESH_DOWNLOAD_PENDING','E_IMAGE_OUTCOME_UNKNOWN','E_PROVIDER_PENDING','E_BUDGET_EXCEEDED','E_BATCH_DEADLINE',
                                  'E_CLEAN_VIEW_REVIEW_UNAVAILABLE','E_FAST_VERIFY'} and job.status!='FAILED_FINAL'
        from native3d.creator.generation.local_mesh import LOCAL_MESH_ERRORS
        blocked=blocked or (job.error_code in LOCAL_MESH_ERRORS and job.status=='FAILED_RETRYABLE')
        generation_status='blocked' if blocked else 'running' if job.status in ACTIVE else 'review_ready' if job.status in {'REVIEW_READY','PUBLISHED'} else 'failed'
        publication_recovery=False
        error_code,error_message=job.error_code,job.error_message
        if job.status=='PUBLISHING':
            from native3d.creator.publication import publication_state
            publication=publication_state(service.store.job_dir(job.job_id),job.revision)
            if publication['state']=='recoverable' and not getattr(service,'trusted_canonical_receipts',False):
                publication={'state':'blocked','error_code':'E_PUBLICATION_PROFILE_CHANGED'}
            publication_recovery=publication['state']=='recoverable'
            generation_status=('running' if publication['state']=='running' else
                               'review_ready' if publication_recovery else 'blocked')
            error_code=publication['error_code']
            error_message=('Original local publication stopped; the same reviewed revision can be recovered once.'
                           if publication_recovery else
                           'Await the original publication.' if generation_status=='running' else
                           'Local publication requires engineering recovery; original candidate retained.')
            actions=['status','accept'] if publication_recovery else ['status']
        result={'asset_id':job.asset_id,'job_id':job.job_id,'status':job.status,'candidate_revision':job.revision,
            'generation_status':generation_status,'publication_recovery_pending':publication_recovery,
            'host_accepted':accepted,'host_acceptance':acceptance if accepted else None,
            'visual_verdict':report.verdict if binary else summary.get('visual_verdict'),
            'review_required':not binary and summary.get('review_required',False) and delivery!='keep' and not accepted,
            'delivery_policy':report.delivery_policy if report else 'legacy',
            'acceptance_authority':'creator' if binary else 'legacy',
            'non_blocking_differences':report.accepted_variations if binary and delivery=='keep' else [],
            'rejection_reasons':report.blocking_findings if binary and delivery=='reject' else [],
            'actual_generation_mode':metadata[-1]['mode'] if metadata else None,'generation_history':metadata,
            'candidate_blend':cur.candidate_blend if cur else None,'preview_paths':cur.preview_paths if cur else [],
            # Legacy target_dimensions_m is W,H,D; public protocol is W,D,H.
            'size_wdh_m':[job.constraints.target_dimensions_m[i] for i in (0,2,1)] if job.constraints.target_dimensions_m else None,
            'size_source':'requested_target_not_measurement',
            'required_parts':job.constraints.required_parts,
            'front_descriptor':pose,'review_feedback':summary.get('review_feedback'), 'delivery_decision':delivery,
            'risk':'' if delivery=='keep' else summary.get('latest_verifier_feedback','')[:350],
            'error_code':error_code,'error_message':error_message,'next_allowed_actions':actions,'review_recovery':review_recovery,
            'published':summary.get('published'),'scene_bind_status':'IMPORTED' if job.job_id in imported_jobs else 'NOT_IMPORTED','usage':summary['usage']}
        if getattr(self.service.specialists,'config',{}).get('expert_chains',{}).get('creator',{}).get('enabled'):
            plan=read(service.store.job_dir(job.job_id)/'creator_route.json',{})
            if plan:
                result['creator_route']={'chain_plan_id':plan['plan_id'],'source':plan['source'],
                    'input_mode':plan['resolved']['input_mode'],'mesh_provider':plan['resolved']['mesh_provider'],
                    'actual_provider':metadata[-1]['provider'] if metadata else None}
        from native3d.creator.cache.library import enabled as cache_enabled
        if cache_enabled(getattr(self.service.specialists,'config',{})):
            from native3d.creator.cache.identity import public_projection
            return public_projection(result)
        return result

    def _sheets(self,folder,rows):
        signature=hashlib.sha256(json.dumps([{k:r.get(k) for k in ('asset_id','status','visual_verdict','candidate_revision','preview_paths')} for r in rows],sort_keys=True).encode()).hexdigest()[:16]
        paths=[]
        for page in range((len(rows)+11)//12):
            path=folder/f'contact_{signature}_{page+1}.png';paths.append(str(path))
            if path.is_file():continue
            subset=rows[page*12:(page+1)*12];cols=min(3,len(subset));height=((len(subset)+cols-1)//cols)*270
            sheet=Image.new('RGB',(cols*300,height),'white');draw=ImageDraw.Draw(sheet)
            for i,row in enumerate(subset):
                x=(i%cols)*300;y=(i//cols)*270
                draw.text((x+8,y+7),row['asset_id'][:43],fill='black')
                draw.text((x+8,y+23),str(row.get('status'))+' / '+str(row.get('delivery_decision') or row.get('visual_verdict')),fill='black')
                previews=[Path(p) for p in row.get('preview_paths',[]) if Path(p).is_file()]
                if previews:
                    with Image.open(previews[0]) as image:
                        thumb=ImageOps.contain(image.convert('RGB'),(284,214))
                        sheet.paste(thumb,(x+8+(284-thumb.width)//2,y+47))
            temp=path.with_name('.sheet.tmp')
            try:sheet.save(temp,format='PNG');temp.replace(path)
            finally:temp.unlink(missing_ok=True)
        return paths

    def get(self,run_id,batch_id,include_previews=False,wait_seconds=0):
        if not 0<=wait_seconds<=30:raise ValueError('wait_seconds must be 0..30')
        folder=self.folder(run_id,batch_id);p=self.service.paths(run_id)
        if not (folder/'batch.json').is_file():raise ValueError('Asset batch not found')
        self.service.specialists._pump(p,self._creator_data(p),self.service.engine)
        until=time.monotonic()+wait_seconds
        while True:
            with locked(folder/'batch.lock'):
                record=read(folder/'batch.json')
                if not record:raise ValueError('Asset batch not found')
                state=read(p.state,{})
                imported_jobs={o.get('creator_job_id') for o in state.get('manifest',{}).get('objects',{}).values() if o.get('creator_job_id')}
                rows=[]
                for item in record['items']:
                    for attempt in range(3):
                        try:
                            rows.append(self._item(p,item,imported_jobs));break
                        except (OSError,ValueError,KeyError) as exc:
                            if attempt<2:time.sleep(.03);continue
                            rows.append({**item,'status':'UNAVAILABLE','generation_status':'failed','visual_verdict':None,
                                'error_code':'E_JOB_STATE_UNAVAILABLE','error_message':type(exc).__name__+'; inspect retained job state'})
                previous={r.get('job_id'):r for r in read(folder/'result.json',{}).get('items',[])}
                for row in rows:
                    old=previous.get(row.get('job_id'),{})
                    if old.get('candidate_revision')==row.get('candidate_revision') and old.get('candidate_blend')==row.get('candidate_blend'):
                        row.update({k:old[k] for k in ('candidate_artifact_id','evidence_artifact_ids') if k in old})
                for row in rows:
                    acceptance=record.get('host_acceptances',{}).get(row.get('job_id'),{})
                    if acceptance.get('accepted') and acceptance.get('candidate_revision')==row.get('candidate_revision'):
                        row['host_accepted']=True;row['review_required']=False
                active=[r for r in rows if r['generation_status']=='running']
                status='running' if active else 'completed'
                if active and time.time()>=record['deadline_epoch']:status='partial'
                if not record['submission_complete']:status='blocked'
                if any(r['status']=='UNAVAILABLE' for r in rows):status='blocked'
                if any(r['generation_status']=='blocked' for r in rows):status='blocked'
                from native3d.creator.publication import terminal, state as publication_state
                publication=publication_state(folder,rows) if record.get('scheduling_protocol')=='stage_queues_v1' else {}
                if terminal(record,rows) and publication.get('status') not in ('completed','partial','blocked'):
                    status='running'  # Background publication is part of delivery.
                if publication.get('status')=='blocked':status='blocked'
                counts={'requested_prototypes':len(record['specs']),'review_ready':sum(r['status']=='REVIEW_READY' or r.get('publication_recovery_pending',False) for r in rows),
                    'failed':sum(r['generation_status']=='failed' for r in rows),'pending':len(active),
                    'blocked':sum(r['generation_status']=='blocked' for r in rows),
                    'visual_pass':sum(r.get('visual_verdict')=='pass' for r in rows),
                    'visual_revise':sum(r.get('visual_verdict')=='revise' for r in rows),
                    'published':sum(r['status']=='PUBLISHED' for r in rows),
                    'imported':sum(r.get('scene_bind_status')=='IMPORTED' for r in rows)}
                full={'schema_version':SCHEMA,'kind':'batch_result','batch_id':batch_id,'generation_status':status,
                    'based_on_scene_version':record['based_on_scene_version'],'graph_version':record['graph_version'],
                    'plan_id':record.get('plan_id'),'auto_import':record.get('auto_import',False),
                    'counts':counts,'items':rows,'deadline_epoch':record['deadline_epoch'],
                    'elapsed_seconds':time.time()-record['created_at'],'host_usage':None,
                    'scene_imported':counts['imported']==len(rows) and bool(rows),'scope_note':'Generation completion is not acceptance, import or scene verification.'}
                full['import_tracking']='Current scene Creator provenance tags; pre-upgrade imports may be untracked.'
                full['contact_sheet_paths']=self._sheets(folder,rows) if include_previews else record.get('contact_sheet_paths',[])
                full['manifest_path']=str(folder/'result.json')
                full['host_wait']=self.wait_hint(record)
                budget=self._job_budget(p)
                if budget is not None:full['job_budget']=budget
                write(folder/'result.json',full)
                record.update(status=status,contact_sheet_paths=full['contact_sheet_paths']);write(folder/'batch.json',record)
                # Durable completion/partial receipts can be consumed by a
                # non-LLM host bridge after interruption.
                if status!='running':write(folder/'completion.json',{'batch_id':batch_id,'status':status,'result_path':str(folder/'result.json'),'counts':counts,
                    'errors':[{k:r.get(k) for k in ('asset_id','error_code','error_message')} for r in rows if r.get('error_code')]})
            from native3d.creator.publication import request as request_publication
            request_publication(self,run_id,record,rows)
            if status!='running' or time.monotonic()>=until:return self.compact(full)
            time.sleep(min(.25,max(0,until-time.monotonic())))

    @staticmethod
    def compact(full):
        keep=('asset_id','job_id','status','candidate_revision','generation_status','visual_verdict','review_required',
            'delivery_policy','acceptance_authority',
            'delivery_decision','host_accepted','actual_generation_mode','size_wdh_m','size_source','risk','error_code','next_allowed_actions','publication_recovery_pending','review_recovery')
        return {**{k:v for k,v in full.items() if k!='items'},
            'items':[{**{k:r.get(k) for k in keep},
                      'non_blocking_differences':r.get('non_blocking_differences',[])[:3],
                      'non_blocking_difference_count':len(r.get('non_blocking_differences',[])),
                      'rejection_reasons':r.get('rejection_reasons',[])[:3]} for r in full['items']],
            'rejected_assets':[r['asset_id'] for r in full['items'] if r.get('delivery_policy')=='binary_v1' and r.get('delivery_decision')=='reject' and r['generation_status']!='running'],
            'decision_required':[r['asset_id'] for r in full['items'] if (r.get('review_required') or r['generation_status'] in ('failed','blocked')) and not (r.get('delivery_policy')=='binary_v1' and r.get('delivery_decision')=='reject')],
            'next':('Commit independent work then await_asset_batch for the SAME batch handoff; do not resubmit.' if full.get('auto_import') else
                    'Creator keep/reject is final for assets; await the same batch to publish retained candidates, then import them. Differences are informational; assess scene impact in verify_scene.' if any(r.get('delivery_policy')=='binary_v1' for r in full['items']) else
                    'Review candidate evidence, accept selected jobs, then import_asset_batch; failures remain explicit.')}

    def await_result(self,run_id,batch_id,timeout_seconds=600,include_previews=True):
        if not 0<=timeout_seconds<=3000:raise ValueError('timeout_seconds must be 0..3000')
        from native3d.runtime.execution import check_cancelled, pause
        import uuid
        p=self.service.paths(run_id);folder=self.folder(run_id,batch_id)
        record=read(folder/'batch.json')
        if record is None:raise ValueError('Asset batch not found')
        check_cancelled()
        started=time.monotonic()
        # The provider deadline and this pickup window are separate limits.
        until=started+min(timeout_seconds,max(0,record['deadline_epoch']-time.time()))
        receipt={'batch_id':batch_id,'timeout_seconds':timeout_seconds,'started_at':time.time(),
                 'status':'waiting','new_generation_jobs_submitted':0,'llm_status_calls_by_wait_worker':0}
        receipt_path=folder/'waits'/('W'+uuid.uuid4().hex[:12]+'.json');write(receipt_path,receipt)
        try:
            self.service.specialists._pump(p,self._creator_data(p),self.service.engine)
            while True:
                check_cancelled()
                result=self.get(run_id,batch_id,False,0)
                if result['generation_status']!='running' or time.monotonic()>=until:
                    receipt.update(status='settled' if result['generation_status']!='running' else 'timeout',
                                   generation_status=result['generation_status'])
                    result=self.get(run_id,batch_id,include_previews)
                    from native3d.runtime.profiles import enabled
                    if record.get('scheduling_protocol')!='stage_queues_v1' and (result['generation_status']!='running' or enabled(self.service)):
                        failures=[]
                        for row in result['items']:
                            if row.get('delivery_policy')=='binary_v1' and row.get('delivery_decision')=='keep' and row['status']=='REVIEW_READY':
                                try:
                                    accepted=self.service.specialists.manage(p,'accept',row['job_id'],self.service.engine,
                                        acceptance_source='creator_binary_keep')
                                    if not accepted.get('ok'):failures.append({'asset_id':row['asset_id'],'reason':'publication_incomplete'})
                                except Exception as exc:
                                    failures.append({'asset_id':row['asset_id'],'reason':'publication_incomplete','error_type':type(exc).__name__})
                        result=self.get(run_id,batch_id,include_previews)
                        if failures:result['publication_exceptions']=failures
                    result['wait']={**receipt,'elapsed_seconds':time.monotonic()-started,'receipt_path':str(receipt_path)}
                    return result
                # This loop is local compute, not another LLM request.
                pause(min(1,max(0,until-time.monotonic())))
        except InterruptedError:
            receipt['status']='interrupted';raise
        finally:
            receipt['elapsed_seconds']=time.monotonic()-started;write(receipt_path,receipt)

    def refresh(self,run_id):
        """Called on worker completion, not by a model status round-trip."""
        p=self.service.paths(run_id)
        for path in (p.root/'assets/batches').glob('B*/batch.json'):
            record=read(path,{})
            if record.get('submission_complete'):self.get(run_id,record['batch_id'])

    def review(self,run_id,batch_id,decisions):
        folder=self.folder(run_id,batch_id);record=read(folder/'batch.json')
        if not record:raise ValueError('Asset batch not found')
        allowed={r['job_id'] for r in record['items'] if r['job_id']}
        if len({r['job_id'] for r in decisions})!=len(decisions):raise ValueError('Duplicate review job_id')
        if any(r['job_id'] not in allowed or r['action'] not in ('accept','cancel') for r in decisions):raise ValueError('Invalid batch review decision')
        results=[];p=self.service.paths(run_id)
        for row in decisions:
            try:
                result=self.service.specialists.manage(p,row['action'],row['job_id'],self.service.engine)
                if result.get('ok'):
                    with locked(folder/'batch.lock'):
                        current=read(folder/'batch.json')
                        if row['action']=='accept':
                            snapshot=self._item(p,next(i for i in current['items'] if i['job_id']==row['job_id']))
                            current.setdefault('host_acceptances',{})[row['job_id']]={
                                'candidate_revision':snapshot.get('candidate_revision'),'accepted':True,'accepted_at':time.time()}
                        else:current.setdefault('host_acceptances',{}).pop(row['job_id'],None)
                        write(folder/'batch.json',current)
                results.append({'job_id':row['job_id'],'ok':result.get('ok'),
                    'status':(result.get('data') or {}).get('status'),'error':result.get('error')})
            except Exception as exc:
                results.append({'job_id':row['job_id'],'ok':False,'error_type':type(exc).__name__,'error':str(exc)[:500]})
        return {'batch_id':batch_id,'decisions':results,'result':self.get(run_id,batch_id)}
