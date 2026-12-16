"""Host-native specialist sessions. This module never calls an LLM backend.

The host owns expert judgement. Durable sessions own evidence, immutable inputs and
validated submissions; local compute is restartable and runs outside MCP's loop.
"""
from __future__ import annotations
import copy
import hashlib
import json
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
from native3d.modeling import cameras
from native3d.advisor import memory
from .storage import read, write, locked, digest
from native3d.verifier.reporting.issue_protocol import snapshot_identity, merge_candidates, issue_card
from native3d.runtime.execution import local_deadline
from .staged_tasks import StagedTasks
from native3d.perception.fast_perception import FastPerception

BRANCHES=('geometry3d','physics','visual','semantic')
VISUAL_DIMENSIONS=('identity','counts','facing','shape','appearance','image_layout')


class NativeTasks(FastPerception,StagedTasks):
    def __init__(self, service):
        self.service=service
        self.config=getattr(service.specialists,'config',{})
        self.pool=ThreadPoolExecutor(max_workers=4,thread_name_prefix='native3d-evidence')
        self.running={};self.guard=threading.Lock()

    def _path(self,run_id,task_id):
        if not isinstance(task_id,str) or len(task_id)!=33 or task_id[0] not in 'PV' or not all(c in '0123456789abcdef' for c in task_id[1:]):
            raise ValueError('Invalid specialist task ID')
        p=self.service.paths(run_id)
        return p.root/('perception' if task_id[0]=='P' else 'verifications')/task_id

    def _task(self,run_id,task_id,role=None):
        folder=self._path(run_id,task_id);task=read(folder/'session.json')
        if task is None:raise ValueError('Specialist task not found')
        if role and task['role']!=role:raise ValueError('Tool not available to this specialist role')
        return folder,task

    def _active(self,task):
        if task['status']!='active':raise ValueError('Specialist task already submitted')
        if time.time()>task['deadline_epoch']:raise TimeoutError('Specialist task deadline exceeded; submit partial results')

    def _add_artifacts(self,task,folder,paths):
        p=self.service.paths(task['run_id']);artifacts=[]
        for raw in paths:
            path=Path(raw)
            if not path.is_file():continue
            path.resolve().relative_to(folder.resolve())
            kind=('segmentation_mask' if path.name.startswith('mask_') else 'image') if path.suffix.lower() in ('.png','.jpg','.jpeg','.webp') else 'specialist_evidence'
            a=p.artifact(path,task['version'],kind)
            artifacts.append(a)
            task['artifacts'][a['artifact_id']]=a
        if artifacts:
            with locked(p.lock):
                state=self.service._load(p)
                state['artifacts'].update({a['artifact_id']:a for a in artifacts})
                self.service._save(p,state)
        return artifacts

    def _receipt(self,task,artifacts,description,role=None,extra=None):
        eid='E'+uuid.uuid4().hex
        task['evidence'][eid]={'evidence_id':eid,'description':description,
                               'artifact_ids':[a['artifact_id'] for a in artifacts],
                               'paths':[a['path'] for a in artifacts if a['kind']=='image'],
                               'roles':[role] if role else [],**(extra or {})}
        return eid

    def _card(self,folder,task,**extra):
        return {'ok':True,'run_id':task['run_id'],'task_id':task['task_id'],'role':task['role'],
                'status':task['status'],'observed_version':task['version'],'task_root':str(folder),
                'deadline_epoch':task['deadline_epoch'],'submission_path':str(folder/'submission.json'),**extra}

    def _begin(self,run_id,role,goal='',scope='scene',targets=None,target_version=None,compare_version=None,
               views=None,view_policy='requested_plus_auto',max_views=3,checks=None):
        began=time.time()
        if scope not in ('scene','local') or (scope=='local' and not targets):raise ValueError('Local scope requires target IDs')
        if checks is not None and (not checks or set(checks)-set(BRANCHES)):raise ValueError('Invalid requested checks')
        if view_policy not in ('requested_only','requested_plus_auto'):raise ValueError('Invalid view policy')
        requests=cameras.validate_requests(views,max_views)
        p=self.service.paths(run_id)
        with locked(p.lock):
            s=self.service._load(p);self.service._check_scene(p,s)
            if target_version is not None:self.service._version(s,target_version)
            if not s.get('reference_image'):raise ValueError('Reference image required')
            if role=='verifier':
                if not s.get('target_graph') or not s.get('asset_bindings'):raise ValueError('E_SCENE_CONTRACT_REQUIRED')
                cal=s.get('calibration') or {};active=s['manifest'].get('active_camera')
                if not cal or not memory.same_value(cal.get('accepted_camera'),s['manifest'].get('cameras',{}).get(active)):
                    raise ValueError('E_CAMERA_CALIBRATION_REQUIRED')
                if cal.get('reference_sha256')!=digest(Path(s['reference_image'])) or cal.get('graph_version')!=s.get('graph_version'):
                    raise ValueError('E_STALE_CALIBRATION')
                anchor_ids=cal.get('fitted_instances',[])
                previous=cal.get('anchor_records')
                if previous is None:
                    old={**s,'manifest':s['versions'][str(cal['accepted_version'])]['manifest']}
                    previous=self.service._anchor_records(old,anchor_ids)
                if not memory.same_value(previous,self.service._anchor_records(s,anchor_ids)):raise ValueError('E_STALE_CALIBRATION: anchors changed')
                ancestors=set();cur=s['versions'][str(s['version'])]['parent']
                while cur is not None:
                    ancestors.add(cur);cur=s['versions'][str(cur)]['parent']
                if compare_version is None:
                    from native3d.verifier.visual.delivery import select_baseline
                    compare_version=select_baseline(s['reports'],ancestors)
                if compare_version is not None and compare_version not in ancestors:raise ValueError('Compare version must be an ancestor')
            tid=('P' if role=='perception' else 'V')+uuid.uuid4().hex
            folder=self._path(run_id,tid);folder.mkdir(parents=True)
            reference=folder/('reference'+Path(s['reference_image']).suffix.lower());shutil.copyfile(s['reference_image'],reference)
            target=folder/'target.blend';shutil.copyfile(p.checkpoint(s['version']),target)
            baseline=None
            if role=='verifier' and compare_version is not None:
                baseline=folder/'baseline.blend';shutil.copyfile(p.checkpoint(compare_version),baseline)
            task={'task_id':tid,'run_id':run_id,'role':role,'goal':goal or s['goal'],'scope':scope,'targets':targets or [],
                  'version':s['version'],'snapshot':snapshot_identity(s),'reference_image':str(reference),
                  'reference_sha256':digest(reference),'target':str(target),'target_sha256':digest(target),
                  'baseline':str(baseline) if baseline else None,'compare_version':compare_version,
                  'created_at':began,'deadline_epoch':began+float(self.config.get('perception' if role=='perception' else 'verification',{}).get('deadline_seconds',3000)),
                  'status':'active','artifacts':{},'evidence':{},'jobs':{},'branches':{},'refinements':[],
                  'requested_checks':checks or list(BRANCHES),'requested_views':requests,
                  'view_policy':view_policy,'max_views':max_views,'diagnostic_views':[],
                  'execution_backend':'host_native','host_usage':None}
            # Frozen domain context is not injected into the reference-first brief.
            spec={'goal':task['goal'],'reference_image':str(reference),'version':s['version'],'scope':scope,'targets':targets or [],
                  'target':str(target),'baseline':task['baseline'],'manifest':s['manifest'],'target_graph':s.get('target_graph',{}),
                  'graph_version':s.get('graph_version',0),'asset_bindings':s.get('asset_bindings',[]),'calibration':s.get('calibration'),
                  'verifier_history':list(s['issues'].values()) if self.service.memory_mode=='dual' else [],
                  'run_root':str(p.root),'folder':str(folder),'deadline_epoch':task['deadline_epoch'],
                  'events':[e for e in s['events'] if e['after_version']>(compare_version if compare_version is not None else -1)]}
            write(folder/'frozen_context.json',spec)
            task['context_sha256']=digest(folder/'frozen_context.json')
            task['baseline_sha256']=digest(baseline) if baseline else None
            from native3d.perception.contracts import ScenePerception
            from native3d.specialists import Assessment
            output_schema=(ScenePerception if role=='perception' else Assessment).model_json_schema()
            write(folder/'output_schema.json',output_schema)
            artifacts=[p.artifact(reference,task['version'],'reference_image'),p.artifact(folder/'output_schema.json',task['version'],'specialist_schema')]
            task['artifacts'].update({a['artifact_id']:a for a in artifacts})
            s['artifacts'].update({a['artifact_id']:a for a in artifacts});self.service._save(p,s)
            eid=self._receipt(task,[a for a in artifacts if a['kind']=='image'],'Frozen reference image','reference')
            write(folder/'session.json',task)
        return self._card(folder,task,goal=task['goal'],scope=scope,targets=targets or [],reference_evidence_id=eid,
                          output_schema_path=str(folder/'output_schema.json'),artifacts=artifacts,
                          scene_refine_review_required=bool(role=='perception' and scope=='scene' and self.config.get('require_scene_refine_review',False)),
                          instruction='Delegate this task ID to the native3d-'+role+' skill. No result exists until '+('submit_perception' if role=='perception' else 'submit_verification')+' succeeds.')

    def begin_perception(self,run_id,goal='',scope='scene',targets=None,geometry='default',request_id=None):
        if self.fast_perception:return self._fast_begin_once(run_id,goal,scope,targets,geometry,request_id)
        card=self._begin(run_id,'perception',goal,scope,targets)
        return self._stage_init(card) if self.staged else card

    def begin_verification(self,run_id,target_version,scope='scene',targets=None,compare_version=None,
                           views=None,view_policy='requested_plus_auto',max_views=3,checks=None):
        card=self._begin(run_id,'verifier','',scope,targets,target_version,compare_version,views,view_policy,max_views,checks)
        return self._stage_init(card) if self.staged else card

    def _assert_frozen(self,folder,task):
        if digest(Path(task['reference_image']))!=task['reference_sha256'] or digest(Path(task['target']))!=task['target_sha256']:
            raise ValueError('E_FROZEN_INPUT_CHANGED')
        if digest(folder/'frozen_context.json')!=task['context_sha256'] or (task['baseline'] and digest(Path(task['baseline']))!=task['baseline_sha256']):
            raise ValueError('E_FROZEN_CONTEXT_CHANGED')

    def _queue(self,run_id,task_id,action,args):
        folder,_=self._task(run_id,task_id)
        with locked(folder/'session.lock'):
            task=read(folder/'session.json');self._active(task)
            if task.get('fast_perception') and action not in ('fast_geometry','reference'):
                raise ValueError('E_FAST_PERCEPTION_TOOL: use review_perception or direct reference crops; refine and raw operators are disabled')
            if action=='render' and not args.get('standard'):
                # Reserve distinct cameras atomically; changing resolution does
                # not consume another view, and concurrent clients cannot overrun.
                views={json.dumps(j['args']['view'],sort_keys=True) for j in task['jobs'].values()
                       if j['action']=='render' and not j['args'].get('standard') and j['status']!='failed'}
                if json.dumps(args['view'],sort_keys=True) not in views and len(views)>=task['max_views']:
                    raise ValueError('Diagnostic view budget exhausted')
            dependencies=sorted((k,j['status']) for k,j in task['jobs'].items() if j['action'] in ('detect','segment','vggt')) if action=='checks' else []
            key=hashlib.sha256(json.dumps([action,args,dependencies],sort_keys=True).encode()).hexdigest()[:24]
            if key not in task['jobs']:
                task['jobs'][key]={'job_id':key,'action':action,'args':args,'status':'queued','created_at':time.time(),'attempts':1}
                write(folder/'session.json',task)
        self._start_job(folder,key)
        return self._card(folder,task,job_id=key,job_status=task['jobs'][key]['status'])

    def _start_job(self,folder,key):
        with self.guard:
            token=str(folder)+':'+key
            if token in self.running and not self.running[token].done():return
            with locked(folder/'session.lock'):
                task=read(folder/'session.json')
                if task['jobs'][key]['status'] in ('completed','failed'):return
                if task['status']!='active' or time.time()>task['deadline_epoch']:return
            self.running[token]=self.pool.submit(self._work,folder,key)

    def _work(self,folder,key):
        lease=folder/('job_'+key+'.lock')
        try:
            with locked(lease,timeout=0):
                with locked(folder/'session.lock'):
                    task=read(folder/'session.json');job=task['jobs'][key]
                    if job['status'] in ('completed','failed') or task['status']!='active':return
                    job.update(status='running',started_at=time.time());write(folder/'session.json',task)
                deadline=local_deadline.set(task['deadline_epoch']);started=time.monotonic()
                try:
                    self._assert_frozen(folder,task)
                    result=self._compute(folder,task,job)
                    status='completed'
                except Exception as exc:
                    result={'status':'failed','error':str(exc),'error_type':type(exc).__name__};status='failed'
                finally:local_deadline.reset(deadline)
                with locked(folder/'session.lock'):
                    current=read(folder/'session.json')
                    jobdir=folder/'tools'/key;jobdir.mkdir(parents=True,exist_ok=True)
                    write(jobdir/'result.json',result)
                    paths=[jobdir/'result.json']+list(jobdir.glob('*.png'))
                    # Model workers may put preview images one directory deeper.
                    paths+=list(jobdir.glob('*/detections.png'))+list(jobdir.glob('*/depth.png'))
                    paths+=list(jobdir.glob('*/mask_*.png'))+list(jobdir.glob('*/geometry.npz'))
                    paths+=[Path(p) for p in result.get('image_paths',[]) if Path(p).is_file()]
                    arts=self._add_artifacts(current,folder,paths)
                    roles=result.get('image_roles',[])
                    image_entries=[{'path':path,'role':role,'scene_version':current['version'] if role=='current' else current.get('compare_version') if role=='baseline' else None,
                                    'camera':result.get('camera'),'bbox_xyxy':result.get('reference_bbox') if role=='reference' else result.get('current_bbox'),'job_id':key} for path,role in zip(result.get('image_paths',[]),roles)]
                    eid=self._receipt(current,arts,job['action'],extra={'roles':roles,'images':image_entries,'job_id':key})
                    current['jobs'][key].update(status=status,elapsed_seconds=time.monotonic()-started,
                                                result_path=str(jobdir/'result.json'),evidence_id=eid,
                                                artifact_ids=[a['artifact_id'] for a in arts])
                    if status=='completed':
                        if job['action']=='refine':current['refinements'].append(result)
                        if job['action']=='checks':
                            for name,branch in result['branches'].items():current['branches'][name]=branch
                        if job['action']=='render' and not job['args'].get('standard',False):current['diagnostic_views'].append(job['args']['view'])
                    write(folder/'session.json',current)
        except TimeoutError:
            # Another MCP process owns this persistent local job, not an error.
            return

    def get_specialist_task(self,run_id,task_id,job_id=None,wait_seconds=0,retry_failed=False,result_detail='summary'):
        if not 0<=wait_seconds<=30:raise ValueError('wait_seconds must be 0..30')
        if result_detail not in ('summary','full'):raise ValueError('result_detail must be summary or full')
        folder,task=self._task(run_id,task_id)
        if task.get('fast_perception') and task['status']=='active' and job_id is None:
            for key,job in task['jobs'].items():
                if job['status'] in ('queued','running'):self._start_job(folder,key)
            return self._fast_packet(folder,read(folder/'session.json'))
        if job_id and job_id not in task['jobs']:raise ValueError('Unknown evidence job')
        if retry_failed:
            if not job_id:raise ValueError('Explicit failed job_id required for retry')
            with locked(folder/'session.lock'):
                task=read(folder/'session.json');self._active(task);job=task['jobs'][job_id]
                if job['status']!='failed':raise ValueError('Only failed local evidence jobs can be retried')
                if job.get('attempts',1)>=3:raise ValueError('Local evidence retry limit reached')
                job.setdefault('attempt_history',[]).append({k:job[k] for k in ('status','result_path','evidence_id','elapsed_seconds') if k in job})
                # Retain each failure instead of overwriting the receipt on retry.
                if job.get('result_path'):
                    previous=Path(job['result_path']);archive=previous.with_name('attempt_'+str(job.get('attempts',1))+'.json')
                    shutil.copyfile(previous,archive);job['attempt_history'][-1]['result_path']=str(archive)
                    archived=self._add_artifacts(task,folder,[archive])[0]
                    old_result_ids={a for a in job.get('artifact_ids',[]) if task['artifacts'][a]['path']==str(previous)}
                    receipt=task['evidence'].get(job.get('evidence_id'))
                    if receipt:receipt['artifact_ids']=[a for a in receipt['artifact_ids'] if a not in old_result_ids]+[archived['artifact_id']]
                job.update(status='queued',attempts=job.get('attempts',1)+1)
                for key in ('result_path','evidence_id','artifact_ids'):job.pop(key,None)
                write(folder/'session.json',task)
        for key,j in task['jobs'].items():
            if j['status'] in ('queued','running'):self._start_job(folder,key)
        until=time.monotonic()+wait_seconds
        while time.monotonic()<until:
            task=read(folder/'session.json')
            jobs=[task['jobs'][job_id]] if job_id else list(task['jobs'].values())
            if all(j['status'] in ('completed','failed') for j in jobs):break
            time.sleep(.1)
        task=read(folder/'session.json')
        jobs=[task['jobs'][job_id]] if job_id else list(task['jobs'].values())
        response=self._card(folder,task,jobs=[{k:v for k,v in j.items() if k!='args'} for j in jobs],
                            expired=time.time()>task['deadline_epoch'],branches={k:{'status':v.get('status'),'issue_count':len(v.get('issues',[]))} for k,v in task['branches'].items()})
        if job_id:
            j=task['jobs'][job_id]
            if j.get('result_path'):
                result=read(Path(j['result_path']))
                response['result']={k:v for k,v in result.items() if k not in ('branches','samples','detections')}
                response['full_result_path']=j['result_path']
                if result_detail=='summary':
                    for key in ('manifest','raw','point_map','points','masks','frozen_context'):
                        response['result'].pop(key,None)
                    if isinstance(response['result'].get('issues'),list):
                        response['result']['issues']=[issue_card(i) for i in response['result']['issues']]
                if 'detections' in result:response['result']['detections']=[{k:v for k,v in d.items() if k!='mask'} for d in result['detections']][:100]
                response['artifacts']=[task['artifacts'][a] for a in j.get('artifact_ids',[])]
                response['evidence_id']=j['evidence_id']
        if task.get('submission_result'):
            from native3d.runtime.transport.delivery import project
            response['submission_result']=project(task['submission_result'],result_detail)
        return response

    def await_specialist_jobs(self,run_id,task_id,job_ids,timeout_seconds=600):
        """Wait for selected already-queued local jobs without model polling."""
        if not job_ids or len(set(job_ids))!=len(job_ids):raise ValueError('Provide unique existing job_ids')
        if not 0<=timeout_seconds<=3000:raise ValueError('timeout_seconds must be 0..3000')
        folder,task=self._task(run_id,task_id)
        if any(j not in task['jobs'] for j in job_ids):raise ValueError('Unknown evidence job')
        for key in job_ids:
            if task['jobs'][key]['status'] in ('queued','running'):self._start_job(folder,key)
        until=min(time.time()+timeout_seconds,task['deadline_epoch'])
        from native3d.runtime.execution import check_cancelled,pause
        while True:
            check_cancelled()
            task=read(folder/'session.json');jobs=[task['jobs'][j] for j in job_ids]
            settled=all(j['status'] in ('completed','failed') for j in jobs)
            if settled or time.time()>=until:
                return self._card(folder,task,jobs=[{k:v for k,v in j.items() if k!='args'} for j in jobs],
                    jobs_settled=settled,expired=time.time()>task['deadline_epoch'],
                    next='Read needed job evidence with get_specialist_task(job_id). Job completion is not expert submission.')
            pause(min(.25,max(0,until-time.time())))

    def inspect_reference(self,run_id,task_id,bbox_xyxy=None):
        return self._queue(run_id,task_id,'reference',{'bbox_xyxy':bbox_xyxy})

    def detect_reference_objects(self,run_id,task_id,prompt):
        if not prompt.strip():raise ValueError('Detection prompt required')
        return self._queue(run_id,task_id,'detect',{'prompt':prompt})

    def segment_reference_objects(self,run_id,task_id,boxes=None,detection_job_id=None):
        if bool(boxes)==bool(detection_job_id):raise ValueError('Provide boxes OR detection_job_id')
        if boxes:
            for box in boxes:
                self._box(box['bbox_xyxy'])
                if not isinstance(box.get('instance_id'),str) or not box['instance_id'] or not isinstance(box.get('label'),str) or not box['label']:
                    raise ValueError('Explicit boxes require nonempty instance_id and label')
        return self._queue(run_id,task_id,'segment',{'boxes':boxes,'detection_job_id':detection_job_id})

    def estimate_reference_geometry(self,run_id,task_id):
        return self._queue(run_id,task_id,'vggt',{})

    def refine_layout(self,run_id,task_id,request=None,graph_path=None):
        folder,_=self._task(run_id,task_id,'perception')
        if (request is None)==(graph_path is None):raise ValueError('Provide request OR task-local graph_path')
        if graph_path:
            path=Path(graph_path).resolve();path.relative_to(folder.resolve())
            from native3d.perception.geometry.refinement import request_from_graph
            request,omitted=request_from_graph(read(path))
            # Unknown rows remain in the final graph, not in a fabricated origin box.
            request={**request,'_omitted_ids':omitted}
        return self._queue(run_id,task_id,'refine',request)

    def preview_layout(self,run_id,task_id,graph):
        self._task(run_id,task_id,'perception')
        return self._queue(run_id,task_id,'preview',{'graph':graph})

    @staticmethod
    def _box(box):
        if box is None:return (0.,0.,1.,1.)
        if len(box)!=4 or not all(isinstance(x,(int,float)) and 0<=x<=1 for x in box) or box[2]<=box[0] or box[3]<=box[1]:
            raise ValueError('Expected normalized positive xyxy bbox in original image coordinates')
        return tuple(box)

    def render_verification_view(self,run_id,task_id,view=None,resolution=512):
        folder,task=self._task(run_id,task_id,'verifier')
        if resolution not in (512,1024):raise ValueError('Resolution must be 512 or 1024')
        if view is not None:
            cameras.validate_requests([view],1)
            # Requested-only permits exactly the cameras explicitly supplied by the host.
            if task['view_policy']=='requested_only' and view not in task['requested_views']:raise ValueError('Additional views disabled')
        return self._queue(run_id,task_id,'render',{'standard':view is None,'view':view,'resolution':resolution})

    def crop_verification_pair(self,run_id,task_id,reference_bbox,current_bbox=None,render_job_id=None):
        self._task(run_id,task_id,'verifier');self._box(reference_bbox);self._box(current_bbox or reference_bbox)
        return self._queue(run_id,task_id,'pair',{'reference_bbox':reference_bbox,'current_bbox':current_bbox or reference_bbox,'render_job_id':render_job_id})

    def run_scene_checks(self,run_id,task_id,checks):
        _,task=self._task(run_id,task_id,'verifier')
        if not checks or set(checks)-{'geometry3d','physics','semantic'} or set(checks)-set(task['requested_checks']):raise ValueError('Checks outside declared scope')
        if 'geometry3d' in checks:
            completed={j['action'] for j in task['jobs'].values() if j['status']=='completed'}
            missing=sorted({'vggt','segment'}-completed)
            if missing:return self._card(self._path(run_id,task_id),task,checks_ready=False,missing_evidence=missing,
                next='Prepare only missing reference evidence, then run_scene_checks; no check job started.')
        return self._queue(run_id,task_id,'checks',{'checks':list(dict.fromkeys(checks))})

    def prepare_verification_evidence(self,run_id,task_id,checks=None,include_official_view=True):
        folder,task=self._task(run_id,task_id,'verifier')
        checks=checks or ['physics','semantic']
        jobs=[];missing=[];waiting_geometry=False
        if include_official_view:jobs.append(self.render_verification_view(run_id,task_id)['job_id'])
        if 'geometry3d' in checks:
            completed={j['action'] for j in task['jobs'].values() if j['status']=='completed'}
            if 'vggt' not in completed:
                jobs.append(self.estimate_reference_geometry(run_id,task_id)['job_id']);waiting_geometry=True
            if 'segment' not in completed:missing.append('segment_reference_objects: supply independently localized boxes or a detection job')
        numeric=[x for x in checks if x!='geometry3d'] if missing or waiting_geometry else checks
        if numeric:
            card=self.run_scene_checks(run_id,task_id,numeric)
            if card.get('job_id'):jobs.append(card['job_id'])
        return self._card(folder,task,queued_job_ids=list(dict.fromkeys(jobs)),missing_evidence=missing,
            next='await_specialist_jobs once; then run geometry3d after its stated prerequisites. No model calls are hidden here.')

    def _completed(self,folder,task,action,job_id=None):
        choices=[j for k,j in task['jobs'].items() if j['action']==action and j['status']=='completed' and (not job_id or k==job_id)]
        if not choices:raise ValueError('E_EVIDENCE_REQUIRED: complete '+action+' first')
        return read(Path(choices[-1]['result_path']))

    def _segments(self,folder,task):
        jobs=[j for j in task['jobs'].values() if j['action']=='segment' and j['status']=='completed']
        if not jobs:raise ValueError('E_EVIDENCE_REQUIRED: complete segment first')
        rows={}
        for j in sorted(jobs,key=lambda x:x.get('created_at',0)):
            result=read(Path(j['result_path']))
            for index,row in enumerate(result.get('detections',[])):
                identity=row.get('target_instance_id') or row.get('instance_id') or (j['job_id']+':'+str(index))
                rows[identity]=row
        return {'status':'completed','detections':list(rows.values()),'source_jobs':[j['job_id'] for j in jobs],
                'note':'Incremental independently localized masks; newest localization wins per instance.'}

    def _compute(self,folder,task,job):
        action=job['action'];args=job['args'];out=folder/'tools'/job['job_id'];out.mkdir(parents=True,exist_ok=True)
        if action=='fast_geometry':return self._fast_compute(folder,task,job)
        if action.startswith('workflow_'):return self._compute_workflow(folder,task,job)
        if action=='reference':
            box=self._box(args['bbox_xyxy'])
            with Image.open(task['reference_image']) as im:
                w,h=im.size;im.crop((round(box[0]*w),round(box[1]*h),round(box[2]*w),round(box[3]*h))).save(out/'reference.png')
            return {'status':'completed','bbox_xyxy':box,'original_size':[w,h],'image_roles':['reference'],'image_paths':[str(out/'reference.png')]}
        if action in ('detect','segment','vggt'):
            from native3d.perception.evidence_cache import reference_model
            req={'image':task['reference_image'],'out':str(out/'model')}
            if action=='detect':req['prompt']=args['prompt']
            if action=='segment':
                if args.get('detection_job_id'):
                    detected=self._completed(folder,task,'detect',args['detection_job_id'])
                    boxes=[]
                    with Image.open(task['reference_image']) as im:w,h=im.size
                    for i,d in enumerate(detected['detections']):
                        boxes.append({**d,'instance_id':d.get('instance_id','detection_'+str(i)),'bbox_xyxy':d['bbox_xyxy'],'localization_source':'detector'})
                else:
                    with Image.open(task['reference_image']) as im:w,h=im.size
                    boxes=[{**b,'target_instance_id':b['instance_id'],'score':b.get('score',.7),
                            'bbox_xyxy':[v*s for v,s in zip(b['bbox_xyxy'],[w,h,w,h])],
                            'localization_source':b.get('localization_source','specialist_reference_bbox')} for b in args['boxes']]
                req['boxes']=boxes
            result=reference_model({'detect':'detect_only','segment':'segment','vggt':'vggt'}[action],req,self.config,self.service.paths(task['run_id']).root/'perception/reference_cache')
            result['image_roles']=['reference'];return result
        if action=='refine':
            from native3d.perception.geometry.refinement import refine
            from native3d.perception.review.preview import layout_preview
            request={k:v for k,v in args.items() if not k.startswith('_')}
            if args.get('_freeze_ids'):
                request['fixed_ids']=sorted(set(request.get('fixed_ids',[]))|set(args['_freeze_ids']))
            result=refine(**request);result['omitted_unknown_ids']=args.get('_omitted_ids',[])
            paths=[]
            for name,rows in [('before',result['raw_estimates']),('after',result['refined_estimates'])]:
                graph={'coordinate_frame':'reference_camera_canonical','inventory':[], 'estimated_layout':rows}
                paths+=layout_preview(graph,out/name).get('image_paths',[])
            result.update(image_paths=paths,image_roles=['hypothesis_before','hypothesis_after'])
            return result
        if action=='preview':
            from native3d.perception.review.preview import layout_preview
            return layout_preview(args['graph'],out)
        if action=='render':
            spec=read(folder/'frozen_context.json');manifest=copy.deepcopy(spec['manifest'])
            manifest['logical_assets']={b['instance_id']:facts for b in spec['asset_bindings'] if (facts:=self._asset_fact(b,manifest))}
            request=args.get('view') or {'mode':'existing','camera_id':manifest.get('active_camera')}
            camera=cameras.resolve(request,manifest)
            if not args.get('standard') and task['max_views']==0:raise ValueError('Diagnostic views disabled')
            paths=[]
            for label,source in [('current',task['target']),('baseline',task['baseline'])]:
                if source:
                    path=out/(label+'.png');self.service.engine.render(Path(source),path,camera,resolution=args['resolution']);paths.append(str(path))
            return {'status':'completed','camera':camera,'image_paths':paths,'image_roles':['current']+(['baseline'] if task['baseline'] else []),
                    'resolution':args['resolution'],'note':'Same camera is used for current and baseline; reference photograph has its original camera.'}
        if action=='pair':
            rendered=self._completed(folder,task,'render',args.get('render_job_id'))
            paths=[]
            for name,source,bbox in [('reference',task['reference_image'],args['reference_bbox']),('current',rendered['image_paths'][0],args['current_bbox'])]:
                with Image.open(source) as im:
                    w,h=im.size;box=self._box(bbox);path=out/(name+'.png')
                    im.crop((int(box[0]*w),int(box[1]*h),int(box[2]*w),int(box[3]*h))).save(path);paths.append(str(path))
            return {'status':'completed','image_paths':paths,'image_roles':['reference','current'],**args,
                    'overview_paths':[task['reference_image'],rendered['image_paths'][0]],'camera':rendered.get('camera'),
                    'warning':'A missing object must be checked in the current overview/own ROI; absence from this crop is not scene absence.'}
        if action=='checks':return self._checks(folder,task,out,args['checks'])
        raise ValueError('Unknown evidence action')

    @staticmethod
    def _asset_fact(binding,manifest):
        from native3d.modeling.scene_contract import asset_facts
        return asset_facts(manifest,[binding]).get(binding['instance_id'])

    def _checks(self,folder,task,out,checks):
        from native3d.runtime.execution import remaining_timeout
        from native3d.verifier.geometry.scene_probe import probe
        from native3d.verifier.geometry.measurements import physics_checks,semantic_checks
        from native3d.verifier.geometry.checks import check_geometry
        spec=read(folder/'frozen_context.json');branches={}
        # Mesh probing is shared across all independently selected checks/processes.
        with locked(folder/'mesh_probe.lock',timeout=remaining_timeout(600)):
            measured=read(folder/'mesh_probe.json')
            if not measured or measured.get('status')!='completed':
                from native3d.perception.evidence_cache import mesh_probe
                measured=mesh_probe(self.service.engine,task['target'],folder/'mesh_probe',spec['asset_bindings'],spec['target_graph'],spec['manifest'],self.service.paths(task['run_id']).root/'state/probe_cache')
                write(folder/'mesh_probe.json',measured)
        if measured.get('status')!='completed':raise ValueError('Mesh probe incomplete')
        if task.get('workflow') and task['scope']=='local':
            # Raw mesh evidence remains shared; numerical comparison is scoped
            # to changed targets, contact/relationship neighbours and the shell.
            targets=set(task['targets']);keep=set(targets)
            for edge in spec['target_graph'].get('relations',[]):
                if targets.intersection((edge['subject'],edge['target'])):keep.update((edge['subject'],edge['target']))
            for pair in measured.get('pairs',[]):
                if targets.intersection((pair['a'],pair['b'])):keep.update((pair['a'],pair['b']))
            keep.update(i for i,a in measured['assets'].items() if a.get('structural_role'))
            measured={**measured,'assets':{i:a for i,a in measured['assets'].items() if i in keep},
                      'pairs':[p for p in measured.get('pairs',[]) if targets.intersection((p['a'],p['b']))],
                      'supports':[e for e in measured.get('supports',[]) if targets.intersection((e['subject'],e['target']))]}
            spec=copy.deepcopy(spec)
            spec['asset_bindings']=[b for b in spec['asset_bindings'] if b['instance_id'] in keep]
            spec['target_graph']['inventory']=[i for i in spec['target_graph']['inventory'] if i['instance_id'] in keep]
            spec['target_graph']['relations']=[e for e in spec['target_graph'].get('relations',[]) if {e['subject'],e['target']}.issubset(keep)]
        with Image.open(task['reference_image']) as im:size=im.size
        for name in checks:
            started=time.monotonic()
            try:
                if name=='physics':
                    from native3d.perception.evidence_cache import numeric_result
                    clean={k:v for k,v in measured.items() if k!='cache'}
                    result=numeric_result('physics',{'probe':clean},self.service.paths(task['run_id']).root/'state/numeric_cache',lambda:physics_checks(measured))
                elif name=='semantic':
                    camera=spec['manifest']['cameras'][spec['manifest']['active_camera']]
                    from native3d.perception.evidence_cache import numeric_result
                    clean={k:v for k,v in measured.items() if k!='cache'}
                    inputs={'probe':clean,'graph':spec['target_graph'],'camera':camera,'image_size':size,'bindings':spec['asset_bindings']}
                    result=numeric_result('semantic',inputs,self.service.paths(task['run_id']).root/'state/numeric_cache',
                        lambda:semantic_checks(spec['target_graph'],measured,camera,size,spec['asset_bindings']))
                else:
                    # Dependency choice belongs to the specialist, not an implicit chain.
                    try:reference={'vggt':self._completed(folder,task,'vggt'),'detect':self._segments(folder,task)}
                    except ValueError:
                        result={'status':'partial','issues':[],'limitations':['E_EVIDENCE_REQUIRED: run estimate_reference_geometry and segment_reference_objects, then rerun geometry3d.']}
                    else:result=check_geometry(spec,measured,reference,out)
                result['elapsed_seconds']=time.monotonic()-started
            except Exception as exc:result={'status':'failed','issues':[],'error':str(exc),'elapsed_seconds':time.monotonic()-started}
            branches[name]=result;write(out/(name+'.json'),result)
        return {'status':'completed','branches':branches}

    def _candidates(self,task):
        rows=[i for b in task['branches'].values() for i in b.get('issues',[])]
        if task['targets']:rows=[i for i in rows if set(task['targets']).intersection(i.get('objects',[]))]
        spec=read(self._path(task['run_id'],task['task_id'])/'frozen_context.json')
        candidates,aliases=merge_candidates(rows,spec['verifier_history'])
        revision=hashlib.sha256(json.dumps(candidates,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        return candidates,aliases,revision

    def record_visual_findings(self,run_id,task_id,findings,coverage,evidence_ids,region_id='whole',status='completed',positive_rechecks=None):
        from native3d.specialists import Finding
        from native3d.modeling.scene_contract import stable_issue
        folder,_=self._task(run_id,task_id,'verifier')
        if status not in ('completed','partial','failed'):raise ValueError('Invalid visual status')
        with locked(folder/'session.lock'):
            task=read(folder/'session.json');self._active(task)
            if 'visual' not in task['requested_checks']:raise ValueError('Visual branch not requested')
            if not set(evidence_ids).issubset(task['evidence']):raise ValueError('Unknown visual evidence')
            roles={role for eid in evidence_ids for role in task['evidence'][eid].get('roles',[])}
            if not {'reference','current'}.issubset(roles):raise ValueError('Visual evidence must include reference AND current images')
            missing=[d for d in VISUAL_DIMENSIONS if not isinstance(coverage.get(d),dict) or coverage[d].get('status') not in ('checked','uncertain','not_checked') or
                     (coverage[d].get('status')=='checked' and not all(coverage[d].get(k) for k in ('reference_observation','current_observation')))]
            if missing:status='partial'
            rows=[]
            allowed={b['instance_id'] for b in read(folder/'frozen_context.json')['asset_bindings']}
            for raw in findings:
                i=Finding.model_validate(raw).model_dump(mode='json')
                if not set(i['objects']).issubset(allowed):raise ValueError('Unknown logical asset; use objects=[] for uncertain identity')
                if i['status']=='resolved':raise ValueError('Visual observations cannot close history; use positive_rechecks and final submission')
                predicate=i['measurement'].get('predicate')
                if not predicate:raise ValueError('Visual finding requires a stable measurement.predicate')
                if not set(i['evidence_ids']).issubset(set(evidence_ids)):raise ValueError('Finding cites evidence outside its paired observation')
                i['evidence_ids']=sorted(set(i['evidence_ids']+evidence_ids))
                i['issue_id']=i['issue_id'] or stable_issue(i['kind'],i['objects'],predicate)
                i['evidence_class']='paired_visual_observation';i['region_id']=region_id
                if predicate in ('identity','asset_identity','missing_asset','extra_asset','visible_count','silhouette','major_shape') and i['severity'] in ('minor','info'):
                    i['severity']='major'
                rows.append(i)
            existing=task['branches'].get('visual',{})
            regions=[x for x in existing.get('region_reports',[]) if x.get('region_id')!=region_id]
            rechecks=[]
            for item in positive_rechecks or []:
                if item.get('satisfied') is not True or not item.get('issue_id') or not item.get('explanation'):raise ValueError('Positive rechecks need exact issue ID, satisfied=true and paired explanation')
                rechecks.append({**item,'evidence_ids':evidence_ids})
            regions.append({'region_id':region_id,'status':status,'issues':rows,'coverage':coverage,'positive_rechecks':rechecks,'evidence_ids':evidence_ids})
            task['branches']['visual']={'status':'completed' if all(x['status']=='completed' for x in regions) else 'partial',
                'issues':[i for x in regions for i in x['issues']],'coverage':{'regions':[{ 'region_id':x['region_id'],'checks':x['coverage']} for x in regions]},
                'region_reports':regions,'positive_rechecks':[i for x in regions for i in x['positive_rechecks']],
                'limitations':['Visual coverage is bounded; unchecked or occluded details are not passed.']}
            write(folder/'visual.json',task['branches']['visual']);write(folder/'session.json',task)
        return self._card(folder,task,visual_status=task['branches']['visual']['status'],issue_count=len(rows))

    def inspect_verification_evidence(self,run_id,task_id,branch=None,issue_ids=None):
        from native3d.verifier.verification import adjudication_schema,measured_card
        from native3d.specialists import Assessment
        folder,task=self._task(run_id,task_id,'verifier')
        candidates,aliases,revision=self._candidates(task)
        if branch and branch not in task['branches']:raise ValueError('Branch has no recorded result')
        rows=candidates if not issue_ids else [i for i in candidates if i['issue_id'] in issue_ids or set(i.get('aliases',[])).intersection(issue_ids)]
        if branch:
            raw_ids={i['issue_id'] for i in task['branches'][branch].get('issues',[])}
            rows=[i for i in rows if i['issue_id'] in raw_ids or raw_ids.intersection(i.get('aliases',[]))]
        schema=adjudication_schema(Assessment,[i['issue_id'] for i in candidates]);write(folder/'adjudication_schema.json',schema)
        write(folder/'candidates.json',{'candidates':candidates,'aliases':aliases,'candidate_revision':revision})
        summary={k:{'status':b.get('status'),'issue_count':len(b.get('issues',[])),'limitations':b.get('limitations',[])[:4],
                    'positive_rechecks':b.get('positive_rechecks',[])[:12],
                    'positive_measurements':[measured_card(x) for x in b.get('supports',b.get('evaluated_relations',[]))[:12]]} for k,b in task['branches'].items()}
        return self._card(folder,task,candidate_revision=revision,candidate_count=len(candidates),
                          candidates=[issue_card(i)|{'measurement':measured_card(i.get('measurement',{}))} for i in rows[:80]],
                          omitted_ids=[i['issue_id'] for i in rows[80:]],branches=summary,
                          adjudication_schema_path=str(folder/'adjudication_schema.json'),
                          candidate_ids=[i['issue_id'] for i in candidates],
                          evidence=[{k:v for k,v in e.items() if k!='paths'} for e in task['evidence'].values()])

    def _submission(self,folder,result,result_path):
        if (result is None)==(result_path is None):raise ValueError('Supply result OR result_path')
        if result_path:
            path=Path(result_path).resolve();path.relative_to(folder.resolve())
            if path.stat().st_size>4_000_000:raise ValueError('Submission exceeds 4 MB')
            result=read(path)
        if not isinstance(result,dict):raise ValueError('Submission must be a JSON object')
        return copy.deepcopy(result)

    def _ready(self,folder,task):
        self._assert_frozen(folder,task)
        # After restart an expired queued job can never be resumed. Preserve the
        # evidence already collected and allow an honest partial submission.
        if time.time()>task['deadline_epoch']:
            for key,job in task['jobs'].items():
                if job['status'] not in ('queued','running'):continue
                try:
                    with locked(folder/('job_'+key+'.lock'),timeout=0):
                        job.update(status='failed',error='Task deadline exceeded before local job completed')
                except TimeoutError:pass  # A live worker still owns this evidence.
            write(folder/'session.json',task)
        if any(j['status'] in ('queued','running') for j in task['jobs'].values()):raise ValueError('E_EVIDENCE_PENDING: wait for local jobs before submission')

    def _verification_card(self,p,s,report,folder,artifacts):
        keys=('verification_id','status','summary','verified_version','current_version','scope','targets','checks',
              'compare_version','change','stale','stale_dimensions','elapsed_seconds','limitations','usage','snapshot','candidate_revision')
        card_report={k:report[k] for k in keys if k in report}
        card_report.update(branches={k:{'status':b['status'],'issue_count':len(b.get('issues',[])),
            'report_path':str(folder/(k+'.json')), 'cache':b.get('cache')} for k,b in report['branches'].items()},
            issues=[issue_card(i) for i in report['issues']],issue_count=len(report['issues']),
            candidate_decision_counts={d:sum(i['decision']==d for i in report['candidate_decisions']) for d in ('keep','reject','uncertain')},
            full_report_path=str(folder/'report.json'))
        return self.service._card(p,s,ok=report['status']=='completed',report=card_report,artifacts=artifacts,
                                  task_id=report['verification_id'],task_status='submitted',submission_accepted=True)

    def _perception_card(self,p,s,data,folder,artifacts,task_id,version,result_detail='summary'):
        full_path=str(folder/'report.json')
        compact={k:data.get(k) for k in ('status','scope','coordinate_frame','units','refinement_status','refinement_review','layout_review','usage','observed_version','stale')}
        compact.update(summary=data.get('summary','')[:600],inventory_count=len(data.get('inventory',[])),
            inventory_index=[{k:r.get(k) for k in ('instance_id','label','role','parent_id')} for r in data.get('inventory',[])],
            uncertainties=data.get('uncertainties',[])[:6],uncertainty_count=len(data.get('uncertainties',[])),full_report_path=full_path)
        from native3d.runtime.profiles import enabled
        if enabled(self.service):
            compact.update(layout_role='suggestion_only',relations=[[r['subject'],r['relation'],r['target']] for r in data.get('relations',[])])
        return self.service._card(p,s,ok=data['status']=='completed',result=data if result_detail=='full' else compact,
            result_detail=result_detail,full_report_path=full_path,graph_path=full_path,artifacts=artifacts,observed_version=version,
            task_id=task_id,task_status='submitted',submission_accepted=True)

    def submit_perception(self,run_id,task_id,result=None,result_path=None,result_detail='summary'):
        from native3d.perception.contracts import validate_result
        from native3d.perception.review.preview import layout_preview
        if result_detail not in ('summary','full'):raise ValueError('result_detail must be summary or full')
        folder,_=self._task(run_id,task_id,'perception')
        with locked(folder/'session.lock'):
            task=read(folder/'session.json')
            if task['status']!='active':
                card=copy.deepcopy(task['submission_result'])
                if result_detail=='full':card['result']=read(folder/'report.json');card['result_detail']='full'
                elif 'estimated_layout' in card.get('result',{}):
                    with locked(self.service.paths(run_id).lock):
                        state=self.service._load(self.service.paths(run_id))
                    card=self._perception_card(self.service.paths(run_id),state,read(folder/'report.json'),folder,card.get('artifacts',[]),task_id,task['version'])
                return card
            if task.get('workflow',{}).get('protocol')=='staged_specialists_v1':
                staged_raw=self._submission(folder,result,result_path)
                expired=time.time()>task['deadline_epoch']
                if task['workflow']['stage']!='review' and not (expired and staged_raw.get('status')=='partial'):
                    raise ValueError('E_STAGE_ORDER: complete inventory, graph, layout and automatic review first')
                accepted=read(folder/'stages/graph.json',{})
                for name in ('inventory','relations','layout_groups','count_constraints'):
                    if name in accepted:staged_raw[name]=accepted[name]
                if not staged_raw.get('geometry_review',{}).get('reason'):
                    raise ValueError('E_GEOMETRY_REVIEW: record use, rejection or unavailability of reference geometry')
                result=staged_raw;result_path=None
            p=self.service.paths(run_id)
            with locked(p.lock):
                s=self.service._load(p)
                existing=next((r for r in s.get('perception_reports',[]) if r['path']==str(folder/'report.json')),None)
                if existing:
                    data=read(folder/'report.json')
                    artifacts=[a for a in s['artifacts'].values() if a['path']==existing['path'] or a['path'] in data.get('layout_review',{}).get('image_paths',[])]
                    card=self._perception_card(p,s,data,folder,artifacts,task_id,task['version'],result_detail)
                    task.update(status='submitted',submission_result=self._perception_card(p,s,data,folder,artifacts,task_id,task['version']));write(folder/'session.json',task)
                    return card
            raw=self._submission(folder,result,result_path)
            if not (task.get('fast_perception') and (time.time()>task['deadline_epoch'] or raw.get('status')=='partial')):
                self._ready(folder,task)
            if task.get('fast_perception'):raw=self._fast_final(folder,task,raw)
            if time.time()>task['deadline_epoch']:raw['status']='partial'
            data=validate_result(raw,{'scope':task['scope'],'targets':task['targets']},task['refinements'])
            if task.get('fast_perception',{}).get('review_refinement') and (data.get('refinement_review') or {}).get('selection')=='unavailable':
                comp=read(folder/'refinement_review'/f"r{task['fast_perception']['revision']:04d}"/'summary.json',{})
                data['refinement_status']='unavailable' if comp.get('status')!='available' else 'unreviewed'
            if task['scope']=='scene' and self.config.get('require_scene_refine_review',False) and not task.get('fast_perception'):
                jobs=[j for j in task['jobs'].values() if j['action']=='refine']
                review=data.get('refinement_review') or {}
                selected=next((j for j in jobs if j['job_id']==review.get('refine_job_id')),None)
                if data['status']=='completed' and (not selected or selected['status']!='completed' or not review.get('inspected_bev')):
                    raise ValueError('E_REFINE_REVIEW_REQUIRED: run refine_layout once, inspect before/after BEV and record refinement_review; on unavailable evidence submit partial with reason')
                if data['status']=='completed' and review.get('selection')=='unavailable':
                    raise ValueError('Unavailable refinement must remain partial')
                if data['status']=='completed':
                    adopted=sum(r.get('source')=='vlm_refined' for r in data['estimated_layout'])
                    if review.get('selection')=='original' and adopted:raise ValueError('Original selection cannot claim adopted refinement')
                    if review.get('selection') in ('refined','mixed') and not adopted:raise ValueError('Refined selection needs actual adopted positions')
                    source=read(Path(selected['result_path']))
                    reviewed_ids={r['instance_id'] for r in source.get('raw_estimates',[])}
                    known={r['instance_id'] for r in data['estimated_layout'] if all(r.get(k) is not None for k in ('position_xyz','size_wdh','yaw_deg'))}
                    if not known.issubset(reviewed_ids):raise ValueError('E_REFINE_COVERAGE: newly known boxes need refinement review')
            data['layout_review']=layout_preview(data,folder)
            if task.get('workflow',{}).get('protocol')=='staged_specialists_v1':
                from .staged_tasks import layout_diagnostics
                data['layout_diagnostics']=layout_diagnostics(data,read(folder/'stages/layout.json',{}))
                write(folder/'layout_diagnostics.json',data['layout_diagnostics'])
                geometry=read(folder/'reference_geometry.json',{})
                data['reference_geometry']={'path':str(folder/'reference_geometry.json'),'status':geometry.get('status','unavailable'),
                                            'dependencies':geometry.get('dependencies',{}),'scale_status':geometry.get('scale_status','unknown')}
                data['workflow_protocol']=task['workflow']['protocol']
            data['usage']={'execution_backend':'host_native','model_calls':None,'total_tokens':None,'elapsed_seconds':time.time()-task['created_at']}
            if task.get('fast_perception'):
                data['workflow_protocol']=task['fast_perception']['protocol']
                data['self_review']=read(folder/'self_review.json')
                data['reference_geometry']=self._fast_packet(folder,task)['result']['geometry']
                data['usage']['time_target_seconds']=task['deadline_epoch']-task['created_at']
            p=self.service.paths(run_id)
            with locked(p.lock):
                s=self.service._load(p)
                stale=snapshot_identity(s)!=task['snapshot'] or digest(p.scene)!=s['scene_sha256']
            data.update(observed_version=task['version'],stale=stale,reference_sha256=task['snapshot']['reference_sha256'])
            write(folder/'report.json',data)
            artifacts=self._add_artifacts(task,folder,[folder/'report.json']+[Path(x) for x in data['layout_review'].get('image_paths',[])])
            with locked(p.lock):
                s=self.service._load(p)
                s.setdefault('perception_reports',[]).append({'path':str(folder/'report.json'),'scope':task['scope'],'status':data['status'],
                                                           'observed_version':task['version'],'summary':data['summary'],'stale':stale})
                self.service._save(p,s)
                card=self._perception_card(p,s,data,folder,artifacts,task_id,task['version'],result_detail)
            task.update(status='submitted',submission_result=self._perception_card(p,s,data,folder,artifacts,task_id,task['version']));write(folder/'session.json',task)
            return card

    def submit_verification(self,run_id,task_id,candidate_revision,result=None,result_path=None):
        folder,task=self._task(run_id,task_id,'verifier')
        if task.get('workflow',{}).get('protocol')=='staged_specialists_v1' and task['status']=='active':
            result,candidate_revision=self._stage_verification_submission(folder,task,candidate_revision,result,result_path)
            result_path=None
        return self._submit_verification(run_id,task_id,candidate_revision,result,result_path)

    def _submit_verification(self,run_id,task_id,candidate_revision,result=None,result_path=None):
        from native3d.specialists import Assessment
        from native3d.verifier.verification import enforce_candidate_review
        folder,_=self._task(run_id,task_id,'verifier')
        with locked(folder/'session.lock'):
            task=read(folder/'session.json')
            if task['status']!='active':return task['submission_result']
            p=self.service.paths(run_id)
            with locked(p.lock):
                s=self.service._load(p)
                existing=next((r for r in s['reports'] if r.get('verification_id')==task_id),None)
                if existing:
                    artifacts=[a for a in s['artifacts'].values() if a['path'] in [str(folder/'report.json')]+[str(folder/(b+'.json')) for b in existing['branches']]]
                    card=self._verification_card(p,s,existing,folder,artifacts)
                    task.update(status='submitted',submission_result=card);write(folder/'session.json',task)
                    return card
            self._ready(folder,task)
            raw=self._submission(folder,result,result_path)
            # Evidence, usage, branch statuses and snapshot identity are runtime facts.
            for name in ('evidence','usage','branches','evidence_verification_id'):raw.pop(name,None)
            data=Assessment.model_validate(raw).model_dump(mode='json')
            candidates,aliases,revision=self._candidates(task)
            if candidate_revision!=revision:raise ValueError('E_CANDIDATES_CHANGED: inspect current evidence before submitting')
            if len(data['candidate_decisions'])!=len(candidates):raise ValueError('Exactly one decision per unique candidate is required')
            known={i['issue_id'] for i in candidates}
            history=read(folder/'frozen_context.json')['verifier_history']
            historical={x for i in history for x in [i['issue_id']]+i.get('aliases',[])}
            for i in data['issues']:
                if i.get('issue_id') not in known|historical:raise ValueError('Record new visual findings before final adjudication')
            data=enforce_candidate_review(data,candidates,aliases)
            available=set(task['evidence'])|set(task['branches'])
            for i in data['issues']:
                if not set(i.get('evidence_ids',[])).issubset(available):raise ValueError('Nonexistent evidence cited')
                if i['status']=='resolved':
                    old=next((o for o in history if i['issue_id'] in [o['issue_id']]+o.get('aliases',[])),None)
                    proof=memory.resolution_evidence(old,i,task['branches']) if old else None
                    if proof:i['resolution_evidence']=proof
                    else:
                        i['status']='needs_review';data['status']='partial';data['limitations'].append('Resolution lacks a matching current positive measurement: '+str(i['issue_id']))
            missing=[b for b in task['requested_checks'] if task['branches'].get(b,{}).get('status')!='completed']
            if task['scope']=='scene' and set(task['branches'])!=set(BRANCHES):missing.append('full_scene_four_way_coverage')
            if missing or time.time()>task['deadline_epoch']:
                data['status']='partial';data['limitations'].append('Incomplete requested checks or expired task: '+', '.join(missing))
            if data['status']!='completed':
                for i in data['issues']:
                    if i['status']=='resolved':i['status']='needs_review'
            for name,branch in task['branches'].items():write(folder/(name+'.json'),branch)
            report={**data,'branches':task['branches'],'evidence':list(task['evidence'].values())+[
                {'evidence_id':name,'report_path':str(folder/(name+'.json')),'description':name+' independently collected evidence'} for name in task['branches']],
                'usage':{'execution_backend':'host_native','model_calls':None,'total_tokens':None},
                'verification_id':task_id,'evidence_verification_id':task_id,'verified_version':task['version'],
                'scope':task['scope'],'targets':task['targets'],'checks':task['requested_checks'],
                'compare_version':task['compare_version'],'snapshot':task['snapshot'],'candidate_revision':revision,
                'change':data['change'] if task['baseline'] else 'absolute','elapsed_seconds':time.time()-task['created_at'],
                'evaluated_action_ids':[e['action_id'] for e in read(folder/'frozen_context.json')['events']]}
            p=self.service.paths(run_id)
            with locked(p.lock):
                s=self.service._load(p)
                current=snapshot_identity(s)
                report['current_version']=s['version'];report['stale_dimensions']=[k for k,v in task['snapshot'].items() if current.get(k)!=v]
                report['stale']=bool(report['stale_dimensions']) or digest(p.scene)!=s['scene_sha256']
                write(folder/'report.json',report)
                artifacts=[]
                for path in [folder/'report.json']+[folder/(b+'.json') for b in task['branches']]:
                    a=p.artifact(path,task['version'],'verification' if path.name=='report.json' else 'verification_branch')
                    s['artifacts'][a['artifact_id']]=a;artifacts.append(a)
                s['recommendation_policy']='native_v2'
                if not report['stale']:memory.apply_report(s,report)
                recommendations=memory.context(s)['recommendations']
                s.setdefault('recommendation_history',[]).append({'verification_id':task_id,'version':task['version'],'stale':report['stale'],
                    'ranking_version':'native_v2','recommendations':recommendations})
                s['reports'].append(report);self.service._save(p,s)
                card=self._verification_card(p,s,report,folder,artifacts)
            task.update(status='submitted',submission_result=card);write(folder/'session.json',task)
            return card
