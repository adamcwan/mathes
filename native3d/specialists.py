"""Bounded exploratory specialists with separate contexts; copied provider backends."""
from __future__ import annotations
import base64
import json
import mimetypes
import os
import sys
import threading
import shutil
import uuid
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from collections import Counter
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from native3d.modeling import cameras
from native3d.modeling.blender import geometry_checks
from native3d.runtime.storage import locked, write, read

LEGACY=Path(__file__).resolve().parents[1]/'legacy'


def legacy_imports():
    # These are project-owned copies; never resolve the original 1015 checkout.
    if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))


class Finding(BaseModel):
    model_config=ConfigDict(extra='forbid')
    issue_id: str | None = None
    kind: str = 'visual'
    description: str
    objects: list[str] = Field(default_factory=list)
    severity: Literal['critical','major','minor','info'] = 'minor'
    status: Literal['open','resolved','needs_review'] = 'open'
    confidence: float = Field(default=.5,ge=0,le=1)
    evidence_ids: list[str] = Field(default_factory=list)
    recommendation: str = ''
    region_id: str | None = None
    measurement: dict = Field(default_factory=dict)
    aliases: list[str] = Field(default_factory=list)
    source_findings: list[dict] = Field(default_factory=list)
    actionability: Literal['repair','review','diagnostic'] = 'repair'
    evidence_class: str = ''
    resolution_evidence: dict = Field(default_factory=dict)
    repair_group_id: str | None = None


class Assessment(BaseModel):
    model_config=ConfigDict(extra='forbid')
    status: Literal['completed','partial','failed']
    execution_status: Literal['completed','partial','failed'] | None = None
    adjudication_status: Literal['completed','partial'] | None = None
    coverage_status: Literal['complete','partial'] | None = None
    scene_quality: Literal['needs_changes','no_confirmed_issues','undetermined'] | None = None
    summary: str
    change: Literal['improved','regressed','unchanged','uncertain','absolute'] = 'uncertain'
    issues: list[Finding] = Field(default_factory=list)
    evidence: list[dict] = Field(default_factory=list)
    usage: dict = Field(default_factory=dict)
    branches: dict = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    candidate_decisions: list[dict] = Field(default_factory=list)
    coverage: dict = Field(default_factory=dict)
    unreviewed_candidate_ids: list[str] = Field(default_factory=list)
    positive_rechecks: list[dict] = Field(default_factory=list)
    evidence_verification_id: str | None = None
    candidate_acceptance: dict | None = None
    candidate_acceptance_context_id: str | None = None
    repair_rechecks: list[dict] = Field(default_factory=list)
    repair_experience: dict = Field(default_factory=dict)
    compact_verifier: dict = Field(default_factory=dict)
    geometry_module_reports: list[dict] = Field(default_factory=list)
    repair_outcomes: dict = Field(default_factory=dict)


def schema(name,description,parameters):
    parameters=json.loads(json.dumps(parameters))
    definitions={}
    def collect(node):
        if isinstance(node,dict):
            definitions.update(node.pop('$defs',{}))
            for value in list(node.values()):collect(value)
        elif isinstance(node,list):
            for value in node:collect(value)
    collect(parameters)
    if definitions:parameters['$defs']=definitions
    return {'type':'function','function':{'name':name,'description':description,'parameters':parameters}}


def image_content(path):
    p=Path(path)
    return {'type':'image_url','image_url':{'url':'data:'+(mimetypes.guess_type(p.name)[0] or 'image/png')+';base64,'+base64.b64encode(p.read_bytes()).decode()}}


class ExploratoryLoop:
    def __init__(self,backend,max_steps=8,max_tokens=32000):
        self.backend=backend;self.max_steps=max_steps;self.max_tokens=max_tokens

    def run(self,system,task,tools,handlers,submit_schema,folder,images=None):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        content=[{'type':'text','text':json.dumps(task,ensure_ascii=False)}]
        content += [image_content(p) for p in (images or []) if p and Path(p).is_file()]
        seen_images={str(Path(p).resolve()) for p in (images or []) if p and Path(p).is_file()}
        messages=[{'role':'system','content':system},{'role':'user','content':content}]
        tools=tools+[schema('submit','Finish when sufficient evidence; otherwise explicitly return partial.',submit_schema)]
        repeats=Counter();trace=[];usage={'model_calls':0,'attempted_model_calls':0,'total_tokens':0,'elapsed_seconds':0,'inputs':[]}
        started=time.monotonic()
        result={'status':'partial','summary':'Exploration budget exhausted'}
        try:
            for step in range(self.max_steps):
                deadline=task.get('deadline_epoch')
                if deadline and time.time()+660>deadline:break
                if usage['total_tokens']>=self.max_tokens:break
                text_size=0;image_chars=0;image_count=0
                for message in messages:
                    body=message.get('content')
                    if isinstance(body,list):
                        for part in body:
                            if part.get('type')=='text':text_size+=len(part.get('text',''))
                            elif part.get('type')=='image_url':image_chars+=len(part['image_url']['url']);image_count+=1
                    else:text_size+=len(body or '')
                    text_size+=len(json.dumps(message.get('tool_calls',[]),ensure_ascii=False))
                if text_size>48000:
                    result={'status':'partial','summary':'Text context exceeds 48,000 characters. Full evidence remains in artifacts; narrow the task or read indexed evidence.'};break
                usage['inputs'].append({'text_characters':text_size,'schema_characters':len(json.dumps(tools,ensure_ascii=False)),
                                        'image_count':image_count,'image_data_characters':image_chars})
                last=step==self.max_steps-1 or getattr(self.backend,'remaining_calls',2)<=1
                offered=[t for t in tools if not last or t['function']['name']=='submit']
                actual_messages=messages+([{'role':'user','content':'This is the final inference available. Submit your evidence-backed conclusion now. Return partial for any unfinished evaluation; do not invent missing evidence.'}] if last else [])
                write(folder/f'input_{step:02d}.json',{'messages':actual_messages,'tools':offered})
                usage['attempted_model_calls']+=1
                decision=self.backend.decide(messages=actual_messages,tools=offered)
                usage['model_calls']+=1
                record=self.backend.last_record() if hasattr(self.backend,'last_record') else None
                usage['total_tokens']+=int((getattr(record,'usage',None) or {}).get('total_tokens',0) or 0)
                name,args=decision.tool,decision.arguments
                trace.append({'step':step,'tool':name,'arguments':args})
                if name not in {t['function']['name'] for t in offered}:
                    result={'status':'partial','summary':'Backend selected an unavailable action: '+name};break
                if name=='submit':result=args;break
                fingerprint=json.dumps([name,args],sort_keys=True)
                repeats[fingerprint]+=1
                if repeats[fingerprint]>2:
                    result={'status':'partial','summary':'Stopped repeated identical tool calls'};break
                try:
                    if name not in handlers:raise ValueError('Unknown specialist tool')
                    observation=handlers[name](**args)
                except Exception as exc:
                    observation={'ok':False,'error':str(exc)}
                trace[-1]['observation']=observation
                call_id=f'call_{step}'
                messages += [{'role':'assistant','content':None,'tool_calls':[{'id':call_id,'type':'function','function':{'name':name,'arguments':json.dumps(args)}}]},
                             {'role':'tool','tool_call_id':call_id,'content':json.dumps(observation,ensure_ascii=False)}]
                paths=[p for p in observation.get('image_paths',[]) if str(Path(p).resolve()) not in seen_images] if isinstance(observation,dict) else []
                if paths:
                    seen_images.update(str(Path(p).resolve()) for p in paths)
                    messages.append({'role':'user','content':[{'type':'text','text':'New images from the preceding observation, in this order: '+json.dumps(paths)}]+[image_content(p) for p in paths]})
        finally:
            usage['elapsed_seconds']=time.monotonic()-started
            write(folder/'trace.json',{'steps':trace,'usage':usage})
        return {**result,'usage':usage}


class Specialists:
    def __init__(self,config=None,backend_factory=None):
        self.config=config or {};self.backend_factory=backend_factory;self._creators={};self._workers={}
        self._creator_guard=threading.RLock();self._worker_guard=threading.Lock()
        self._creator_metadata={};self._asset_cache=None

    def asset_cache(self):
        import sqlite3
        from native3d.creator.cache.library import enabled,AssetCache
        if not enabled(self.config):return None
        with self._creator_guard:
            if self._asset_cache is None:
                try:self._asset_cache=AssetCache(self.config)
                except (OSError,ValueError,sqlite3.Error):return None
            return self._asset_cache

    def creator_data(self,paths,engine):
        """Job/library access without gateways, providers, model wiring or Blender."""
        from native3d.creator.cache.library import enabled
        if not enabled(self.config):return self.creator(paths,engine)
        with self._creator_guard:
            key=str(paths.root)
            if key in self._creators:return self._creators[key]
            if key in self._creator_metadata:return self._creator_metadata[key]
            legacy_imports()
            from assets.service import AssetTaskService
            from assets.scheduler import SchedulerConfig
            from native3d.runtime.profiles import enabled as assisted
            from native3d.creator.batch import configured_job_budget
            run_max_jobs=configured_job_budget(self.config) or int(self.config.get('creator_batch',{}).get('run_max_jobs',32))
            data=AssetTaskService(run_id=paths.root.name,jobs_root=paths.root/'asset_jobs',library_root=paths.root/'assets/library',
                blender_command=Path(engine.executable),empty_scene=paths.root/'assets/empty.blend',providers=None,default_mode='llm',
                scheduler_config=SchedulerConfig(lease_seconds=86400,run_max_jobs=run_max_jobs,
                    run_max_llm_tokens=int(self.config.get('creator_batch',{}).get('run_max_reported_llm_tokens',1200000))),
                default_job_budget={'max_rounds':4,'max_llm_tokens':600000,'max_provider_calls':2,'max_verifier_calls':6,
                    'max_renders':16,'deadline_seconds':5400,**self.config.get('asset_subagent',{}).get('default_budget',{})})
            data.fast_generation_single_attempt=True;data.allow_unsized_requests=assisted(self.config)
            data.scheduler.restore_run_usage(data.store.list_jobs())
            from native3d.creator.local import configured_local_pool
            data.scheduler.local_compute_pool=configured_local_pool(self.config)
            self._creator_metadata[key]=data
            return data

    def backend(self,role,folder):
        if self.backend_factory:return self.backend_factory(role,folder)
        legacy_imports()
        from agents.llm_model import LLMDecisionModel, load_api_key
        if self.config.get('mathes'):
            from .providers.language import key_for
            if role=='perception':
                api=self.config['perception']
            elif role in ('verifier','visual_planner','visual_region'):
                api=self.config['verification']['api']
            else:
                raise ValueError('Unknown specialist role: '+role)
            backend=LLMDecisionModel(api_key=key_for(api),model=api['model'],base_url=api['base_url'],
                reasoning_effort=api['reasoning_effort'],max_retries=0,max_completion_tokens=4096,
                log_dir=Path(folder)/'llm',timeout_seconds=float(self.config.get('llm_timeout_seconds',660)))
            backend.client._mathes_transport=api
            return backend
        model=os.environ.get('NATIVE3D_'+role.upper()+'_MODEL') or os.environ.get('NATIVE3D_MODEL')
        if not model:raise ValueError('Set NATIVE3D_MODEL or role-specific model environment variables')
        return LLMDecisionModel(api_key=load_api_key(),model=model,
            base_url=os.environ.get('NATIVE3D_BASE_URL','https://openrouter.ai/api/v1'),
            reasoning_effort=os.environ.get('NATIVE3D_REASONING_EFFORT','minimal'),
            max_retries=0,max_completion_tokens=4096,log_dir=Path(folder)/'llm',timeout_seconds=float(self.config.get('llm_timeout_seconds',660)))

    def loop(self,role,folder):
        return ExploratoryLoop(self.backend(role,folder),max_steps=int(self.config.get(role+'_max_steps',self.config.get('specialist_max_steps',8))),
                               max_tokens=int(self.config.get(role+'_max_tokens',self.config.get('specialist_max_tokens',32000))))

    def registry(self,folder):
        legacy_imports()
        from providers.registry import build_provider_registry
        gen=self.config.get('generation',{})
        primary=gen.get('mesh_provider','hunyuan3d') if self.config.get('mathes') else 'hunyuan3d'
        if self.config.get('mathes') and primary in ('hunyuan3d','http_mesh'):
            from native3d.creator.resources import configured_accounts
            key=configured_accounts(self.config,stage='mesh')[0]['key']
            gen={**gen,primary:{**gen[primary],'api_key':key}}
        registry=build_provider_registry(str(folder),project_root=LEGACY,generation_cfg=gen)
        if (primary in ('hunyuan3d','http_mesh') and self.config.get('creator_resources',{}).get('enabled')
                and (self.config.get('mathes') or gen.get('hunyuan3d',{}).get('backend')!='hunyuan36_direct')):
            from native3d.creator.generation.provider_pool import PooledGenerationProvider
            base=registry.resolve_generation(primary)
            if hasattr(base,'request_fingerprint'):
                registry.register_generation(primary,PooledGenerationProvider(base,self.config))
        from native3d.creator.generation.provider_pool import install
        return install(registry,self.config,folder)

    def verify(self,task,engine):
        if self.config.get('verification',{}).get('mode')=='api_fixed':
            from native3d.verifier.fixed import verify_fixed
            return verify_fixed(self,task,engine)
        if self.config.get('verification',{}).get('mode')=='four_way':
            from native3d.verifier.verification import verify_four_way
            return verify_four_way(self,task,engine)
        folder=Path(task['folder']);manifest=task['manifest'];evidence=[];diagnostic_count=0
        rendered=[]
        def render_resolved(camera,prefix):
            nonlocal diagnostic_count
            paths=[]
            for label,source in [('target',task['target']),('baseline',task['baseline'])]:
                if not source:continue
                path=folder/f'{prefix}_{label}.png'
                engine.render(Path(source),path,camera)
                eid=f'{prefix}_{label}'
                evidence.append({'evidence_id':eid,'path':str(path),'description':camera.get('purpose',''),'camera':camera})
                paths.append(str(path))
            rendered.append(camera)
            return {'evidence_ids':[e['evidence_id'] for e in evidence[-len(paths):]],'image_paths':paths,'camera':camera}
        initial=[]
        if task['scope']=='scene':
            camera_id=manifest.get('active_camera')
            if not camera_id:raise ValueError('Full verification requires a scene target camera; create one first')
            initial += render_resolved(cameras.resolve({'mode':'existing','camera_id':camera_id},manifest),'standard')['image_paths']
        for camera in task['views']:
            initial+=render_resolved(camera,f'view{diagnostic_count}')['image_paths'];diagnostic_count+=1
        def render_view(view):
            nonlocal diagnostic_count
            if task['view_policy']=='requested_only':raise ValueError('Additional views disabled')
            if diagnostic_count>=task['max_views']:raise ValueError('Diagnostic view budget exhausted')
            req=cameras.validate_requests([view],1)[0]
            cam=cameras.resolve(req,manifest)
            result=render_resolved(cam,f'view{diagnostic_count}');diagnostic_count+=1;return result
        def checks():
            e={'evidence_id':'geometry','description':'Conservative AABB checks','data':geometry_checks(manifest)}
            if not any(x['evidence_id']=='geometry' for x in evidence):evidence.append(e)
            return e
        params={'type':'object','properties':{'view':cameras.TypeAdapter(cameras.CameraRequest).json_schema()},'required':['view'],'additionalProperties':False}
        tools=[schema('geometry_checks','Inspect broad-phase overlap hints; these are not exact collisions.',{'type':'object','properties':{}})]
        if task['view_policy']=='requested_plus_auto':tools.append(schema('render_view','Choose an additional diagnostic camera within remaining budget.',params))
        submit=Assessment.model_json_schema()
        # Evidence and accounting are authored by runtime, not by the model.
        submit['properties'].pop('evidence',None);submit['properties'].pop('usage',None)
        user={k:v for k,v in task.items() if k not in ('target','baseline','folder')}
        user['available_evidence']=evidence;user['comparison']='paired' if task['baseline'] else 'absolute'
        system=(Path(__file__).parent/'prompts/verifier.md').read_text(encoding='utf-8')
        result=self.loop('verifier',folder).run(system,user,tools,
            {'geometry_checks':checks,'render_view':render_view},submit,folder,
            images=([task['reference_image']] if task['reference_image'] else [])+initial)
        result['evidence']=evidence
        ids={e['evidence_id'] for e in evidence}
        for finding in result.get('issues',[]):
            if not set(finding.get('evidence_ids',[])).issubset(ids):raise ValueError('Verifier cited nonexistent evidence')
        if result.get('status')=='completed' and not any(e.get('path') for e in evidence):
            result.update(status='partial',summary='No visual evidence; '+result.get('summary',''))
        if not task['baseline']:result['change']='absolute'
        return Assessment.model_validate(result).model_dump()

    def perceive(self,task,folder):
        legacy_imports()
        if self.config.get('perception_mode','vlm_refine')=='vlm_refine':
            from native3d.perception.geometry.refinement import RefineRequest,refine
            from native3d.perception.contracts import ScenePerception,validate_result
            observations=[]
            def refine_layout(**kwargs):
                result=refine(**kwargs);observations.append(result)
                write(folder/f'refine_{len(observations):02d}.json',result)
                return result
            tools=[schema('refine_layout','Refine VLM box estimates against relations, then inspect changes. No VGGT or external metric provider.',RefineRequest.model_json_schema())]
            submit=ScenePerception.model_json_schema()
            system=(Path(__file__).parent/'prompts/perception.md').read_text(encoding='utf-8')
            result=self.loop('perception',folder).run(system,task,tools,{'refine_layout':refine_layout},submit,folder,
                images=[task['reference_image']] if task['reference_image'] else [])
            usage=result.pop('usage',{})
            return {**validate_result(result,task,observations),'usage':usage}
        from providers.contracts import PerceptionRequest
        registry=self.registry(folder)
        providers = ('layout_http', 'vggt', 'vggt_outdoor')
        def analyze(provider,request):
            if provider not in providers:
                raise ValueError('Select a perception provider from ' + ', '.join(providers))
            req=PerceptionRequest.model_validate({**request,'image_uri':task['reference_image']})
            bundle=registry.resolve_perception(provider).analyze(req).model_dump(mode='json')
            images=[]
            for raw in bundle.get('image_artifacts',{}).values():
                src=Path(raw)
                if src.is_file():
                    target=folder/(uuid.uuid4().hex+src.suffix.lower());shutil.copyfile(src,target);images.append(str(target))
            bundle['image_paths']=images
            write(folder/(uuid.uuid4().hex+'.json'),bundle)
            return bundle
        params={'type':'object','properties':{'provider':{'enum':list(providers)},'request':PerceptionRequest.model_json_schema()},'required':['provider','request']}
        submit={'type':'object','properties':{'status':{'enum':['completed','partial']},'summary':{'type':'string'},'estimates':{'type':'array','items':{'type':'object'}},'uncertainties':{'type':'array','items':{'type':'string'}}},'required':['status','summary','estimates','uncertainties']}
        system=(Path(__file__).parent/'prompts/perception.md').read_text(encoding='utf-8')
        return self.loop('perception',folder).run(system,task,
            [schema('analyze','Select perception provider and desired measurements; provider failures are observations.',params)],
            {'analyze':analyze},submit,folder,images=[task['reference_image']] if task['reference_image'] else [])

    def creator(self,paths,engine,slot=None):
        # Independent backend records/providers/logs per pipeline, shared limits.
        with self._creator_guard:
            return self._creator(paths,engine,slot)

    def _creator(self,paths,engine,slot=None):
        if self.config.get('specialist_execution')=='host_native':
            from native3d.runtime.deployment import load_environment
            load_environment(include_creator=True,config=self.config)
        legacy_imports()
        from assets.service import AssetTaskService
        from assets.scheduler import SchedulerConfig
        from agents.asset_llm_wiring import wire_asset_llm_subagent
        key=str(paths.root)+(f':pipeline-{slot}' if slot is not None else '')
        from native3d.runtime.deployment import check_creator_endpoint
        check_creator_endpoint(self.config)
        if key in self._creators:return self._creators[key]
        empty=paths.root/'assets/empty.blend'
        if not empty.exists():engine.initialize(None,empty)
        model=(self.config['asset_generator']['model'] if self.config.get('mathes') else
               os.environ.get('NATIVE3D_CREATOR_MODEL') or os.environ.get('NATIVE3D_MODEL') or
               self.config.get('asset_generator',{}).get('model'))
        if not model:raise ValueError('Set NATIVE3D_MODEL for Creator')
        budget={'max_rounds':4,'max_llm_tokens':600000,'max_provider_calls':2,
                'max_verifier_calls':6,'max_renders':16,'deadline_seconds':5400,
                **self.config.get('asset_subagent',{}).get('default_budget',{})}
        cfg={**self.config,'asset_subagent':{**self.config.get('asset_subagent',{}),'mode':'llm','sub_creator_fast':True,
             'default_budget':budget,
             'require_visual_pass_on_finish':True,'allow_best_effort_finish':False,'promote_best_score_on_exhaust':False},
             'llm':{'model':model,'base_url':os.environ.get('NATIVE3D_BASE_URL','https://openrouter.ai/api/v1'),
                    'reasoning_effort':os.environ.get('NATIVE3D_REASONING_EFFORT','minimal')},
             'skills':self.config.get('skills',{})}
        from native3d.creator.batch import configured_job_budget
        run_max_jobs=configured_job_budget(self.config) or int(self.config.get('creator_batch',{}).get('run_max_jobs',32))
        service=AssetTaskService(run_id=paths.root.name,jobs_root=paths.root/'asset_jobs',
            library_root=paths.root/'assets/library',blender_command=Path(engine.executable),empty_scene=empty,
            providers=self.registry(paths.root/'assets/generated'),default_mode='llm',
            scheduler_config=SchedulerConfig(lease_seconds=86400,
                run_max_jobs=run_max_jobs,
                run_max_llm_tokens=int(self.config.get('creator_batch',{}).get('run_max_reported_llm_tokens',1200000))),default_wait_seconds=1,
            default_job_budget=cfg['asset_subagent'].get('default_budget',{}))
        if slot is not None:
            base=self.creator(paths,engine)
            service.scheduler=base.scheduler;service.worker.scheduler=base.scheduler
        else:
            if str(paths.root) in self._creator_metadata:
                service.scheduler=self._creator_metadata[str(paths.root)].scheduler;service.worker.scheduler=service.scheduler
            else:service.scheduler.restore_run_usage(service.store.list_jobs())
            from native3d.creator.local import configured_local_pool
            service.scheduler.local_compute_pool=configured_local_pool(self.config)
        service.scheduler.config.max_concurrent_jobs=self._creator_limit('max_concurrent_jobs',3)
        service.scheduler.config.max_provider_calls=self._creator_limit('max_concurrent_mesh_requests',3)
        from native3d.creator.queues import enabled as stage_queues_enabled
        if stage_queues_enabled(self.config):
            # The finite run admission budget bounds task count, not stage or
            # VLM concurrency. Only providers hold image/mesh generation slots.
            service.scheduler.config.max_concurrent_jobs=service.scheduler.config.run_max_jobs
            service.scheduler.config.max_provider_calls=service.scheduler.config.run_max_jobs
        service.scheduler.config.max_blender_processes=self._creator_limit('max_blender_processes',1)
        sub=wire_asset_llm_subagent(service,cfg,project_root=LEGACY,output_dir=paths.root/'asset_jobs'/('logs' if slot is None else f'logs_pipeline_{slot}'))
        service.fast_generation_single_attempt=True
        from native3d.runtime.profiles import enabled
        service.allow_unsized_requests=enabled(self.config)
        sub.config.require_initialize_first=False
        sub.native_text_fallback=bool(self.config.get('generation',{}).get('allow_native_text_fallback',False)) and (self.config.get('generation',{}).get('hunyuan3d',{}).get('backend')!='hunyuan36_direct' and self.config.get('generation',{}).get('mesh_provider','hunyuan3d') not in {'trellis','triposr'})
        if self.config.get('perception_mode','vlm_refine')=='vlm_refine':
            # Target-mask currently invokes the metric layout service. Remove it from both
            # discovery and dispatch in this profile; clean-view and text generation remain.
            original_schemas=sub._tool_schemas
            def available_schemas(job):
                names={'target_mask'}
                if not sub.native_text_fallback:names.add('text2mesh')
                if job.usage.blender_execs==0:
                    names.add('verify_asset')
                # Do not expose a completion action until actual independent evidence
                # exists. The gateway can otherwise hallucinate an entire tool loop.
                if not job.verifier_reports or getattr(job.verifier_reports[-1],'verdict',None)!='pass':
                    names.add('finish_asset')
                return [t for t in original_schemas(job) if t['function']['name'] not in names]
            sub._tool_schemas=available_schemas
            original_dispatch=sub._dispatch
            def dispatch(job,loop,*,tool,args,round_idx):
                from state.tool_result import ToolFailure
                if tool not in {t['function']['name'] for t in sub._tool_schemas(job)}:
                    raise ToolFailure.of('E_UNAVAILABLE_ACTION',f'{tool} is not currently available; inspect actual workspace state')
                return original_dispatch(job,loop,tool=tool,args=args,round_idx=round_idx)
            sub._dispatch=dispatch
        self._creators[key]=service
        return service

    def _creator_limit(self,name,default):
        value=self.config.get('creator_batch',{}).get(name,default)
        if isinstance(value,bool) or not isinstance(value,int) or not 1<=value<=32:
            raise ValueError('Creator '+name+' must be an integer between 1 and 32')
        return value

    def _pump(self,paths,service,engine=None):
        key=str(paths.root)
        def work():
            try:
                with locked(paths.root/'asset_jobs/worker.lock',timeout=0):
                    # Exclusive dispatcher ownership proves old workers have
                    # stopped. Never force-reclaim while its futures are live.
                    if getattr(service,'scheduler',None):service.scheduler.reset_worker_resources()
                    service.recover_interrupted_jobs(force=True,parent_run_id=paths.root.name)
                    from native3d.creator.queues import enabled as stage_queues_enabled
                    count=service.scheduler.config.run_max_jobs if stage_queues_enabled(self.config) else self._creator_limit('max_concurrent_jobs',3)
                    running={};slots=list(range(count))
                    with ThreadPoolExecutor(max_workers=count,thread_name_prefix='creator-pipeline') as pool:
                        while not getattr(self,'_stop_workers',False):
                            changed=False
                            for future in list(running):
                                if not future.done():continue
                                changed=True
                                jid,slot=running.pop(future);slots.append(slot)
                                try:future.result()
                                except Exception as exc:
                                    write(paths.root/'asset_jobs'/('error_'+jid+'.json'),{'error_type':type(exc).__name__})
                                    job=service.store.load(jid)
                                    if job.status in ('QUEUED','LEASED','RUNNING','REVISION_QUEUED'):
                                        job.status='FAILED_RETRYABLE';job.error_code='E_CREATOR_PIPELINE'
                                        job.error_message='Pipeline stopped: '+type(exc).__name__+'; inspect retained workspace before resuming'
                                        service.store.append_event(job,'pipeline_failed',job.error_message)
                            if changed and hasattr(self,'_batch_refresh'):
                                try:self._batch_refresh(paths.root.name)
                                except Exception as exc:write(paths.root/'asset_jobs/batch_refresh_error.json',{'error_type':type(exc).__name__})
                            occupied={v[0] for v in running.values()}
                            queued=sorted((j for j in service.store.list_jobs() if j.status in ('QUEUED','REVISION_QUEUED') and j.job_id not in occupied),key=lambda j:(-j.priority,j.created_at))
                            for job in queued[:len(slots)]:
                                slot=slots.pop()
                                future=pool.submit(self._process_creator_job,paths,service,engine,job.job_id,slot)
                                running[future]=(job.job_id,slot)
                            if running:wait(list(running),timeout=.25,return_when=FIRST_COMPLETED)
                            else:time.sleep(.25)
            except TimeoutError:pass
            except Exception as exc:write(paths.root/'asset_jobs/worker_error.json',{'error_type':type(exc).__name__})
        with self._worker_guard:
            if key in self._workers and self._workers[key].is_alive():return
            worker=threading.Thread(target=work,daemon=True);self._workers[key]=worker;worker.start()

    @staticmethod
    def _creator_batch_owner(paths,job):
        # Membership is historical; only the newest handoff owns scheduling.
        # Specs exist before submission starts, closing the submit/pump race.
        batches=[]
        for path in (paths.root/'assets/batches').glob('B*/batch.json'):
            batch=read(path,{})
            member=any(r.get('job_id')==job.job_id for r in batch.get('items',[]))
            submitting=(not batch.get('submission_complete') and job.idempotency_key and
                any(s.get('idempotency_key')==job.idempotency_key for s in batch.get('specs',[])))
            if member or submitting:batches.append(batch)
        return max(batches,key=lambda b:(b.get('created_at',0),b['batch_id']),default=None)

    def _process_creator_job(self,paths,service,engine,job_id,slot):
        with locked(paths.root/'asset_jobs'/job_id/'pipeline.lock',timeout=0):
            from native3d.runtime.execution import local_deadline
            job=service.store.load(job_id)
            if job.status not in ('QUEUED','REVISION_QUEUED'):return job
            deadline=time.time()+job.budget.deadline_seconds
            batch=self._creator_batch_owner(paths,job)
            review_resume=read(service.store.job_dir(job_id)/'generator/review_resume.json',{})
            if review_resume.get('review_only') and review_resume.get('deadline_epoch'):
                # Explicit local review recovery has its own bounded deadline;
                # the original generation batch can have settled days ago.
                deadline=min(deadline,review_resume['deadline_epoch'])
            elif batch:deadline=min(deadline,batch['deadline_epoch'])
            context={'batch_id':batch['batch_id'] if batch else None,'deadline_epoch':deadline,
                'job_id':job_id,'started_at':time.time()}
            write(service.store.job_dir(job_id)/'execution_context.json',context)
            if time.time()>=deadline:
                job.status='FAILED_RETRYABLE';job.error_code='E_BATCH_DEADLINE'
                job.error_message='Current owning batch deadline expired before starting the queued job'
                service.store.append_event(job,'batch_deadline',job.error_message,context);return job
            token=local_deadline.set(deadline)
            from native3d.runtime.inference import request_deadline
            request_token=request_deadline.set(deadline)
            try:
                from native3d.creator.review.correction import prepare as prepare_correction
                route=prepare_correction(paths,service,job,self.config)
                if route and route.get('handoff'):
                    job.status='FAILED_RETRYABLE';job.error_code='E_CREATOR_HANDOFF'
                    job.error_message=route['handoff']
                    service.store.append_event(job,'correction_handoff',job.error_message,route)
                    return job
                cache=self.asset_cache()
                if cache is not None and job.revision==0:
                    from native3d.creator.cache.identity import intent
                    record=read(service.store.job_dir(job_id)/'request_scope.json',{})
                    if record:
                        request=intent(record['spec'],record.get('context'))
                        try:
                            entry=cache.lookup(request,paths.root.name,job_id)
                            if entry is not None:return cache.materialize(entry,paths,service,job,request)
                        except Exception as exc:
                            cache.audit(paths.root.name,job_id,'fallback',error_type=type(exc).__name__)
                        with cache.generation_slot(request,paths,service,job) as shared:
                            if shared['entry'] is not None:return cache.materialize(shared['entry'],paths,service,job,request)
                            if shared['blocked']:
                                job.status='FAILED_RETRYABLE';job.error_code='E_PROVIDER_PENDING'
                                job.error_message='The original generation operation is unresolved; no duplicate generation submitted.'
                                service.store.append_event(job,'provider_pending',job.error_message);return job
                            result=self._run_creator_pipeline(paths,service,engine,job_id,slot)
                            try:
                                from native3d.creator.package import prepare_asset
                                from native3d.creator.local import configured_local_pool
                                from contextlib import nullcontext
                                current=result.current_revision()
                                if current and current.visual_verification and current.visual_verification.delivery_decision=='keep':
                                    if result.status=='REVIEW_READY':
                                        self.manage(paths,'accept',job_id,engine,acceptance_source='creator_binary_keep')
                                    result=service.store.load(job_id)
                                    if result.status=='PUBLISHED':
                                        pool=configured_local_pool(self.config)
                                        with pool.slot() if pool else nullcontext():
                                            package=prepare_asset(engine,result.published.model_dump(mode='json'),result.asset_id,
                                                paths.root/'assets/prepared'/job_id,members=record['spec'].get('members'),requested_size=record['spec'].get('size_wdh'))
                                            from native3d.creator.cache.preparation import ensure_prepared
                                            package=ensure_prepared(engine,package,self.config,paths.root/'assets/prepared'/job_id/'canonical')
                                        write(service.store.job_dir(job_id)/'delivery/asset.json',package)
                                        admitted=cache.admit(paths.root,result,record['spec'],package,record.get('context'))
                                        if admitted:shared['entry_id']=admitted['id']
                            except Exception as exc:cache.audit(paths.root.name,job_id,'writeback_failed',error_type=type(exc).__name__)
                            return service.store.load(job_id)
                return self._run_creator_pipeline(paths,service,engine,job_id,slot)
            finally:
                request_deadline.reset(request_token);local_deadline.reset(token)

    def _run_creator_pipeline(self,paths,service,engine,job_id,slot):
        pipeline=self.creator(paths,engine,slot=slot) if engine is not None else service
        result=pipeline.worker.process_job(job_id)
        for _ in range(2):
            if result.status!='FAILED_RETRYABLE' or result.error_code not in ('E_IMAGE_DOWNLOAD_PENDING','E_MESH_DOWNLOAD_PENDING'):break
            counter=paths.root/'asset_jobs'/job_id/'download_resume.json'
            attempts=read(counter,{}).get('attempts',0)
            if attempts>=2:break
            write(counter,{'attempts':attempts+1});result.status='QUEUED';result.error_code=None;result.error_message=None
            pipeline.store.append_event(result,'resume_download','Deterministic resume of the same image operation')
            result=pipeline.worker.process_job(job_id)
        return result

    def create(self,paths,items,engine):
        with locked(paths.root/'asset_jobs/service.lock'):
            service=self.creator_data(paths,engine);out=[]
            from native3d.creator.cache.library import enabled as cache_enabled
            use_cache=cache_enabled(self.config)
            from native3d.advisor.quality_policy import enabled as revision_enabled
            if use_cache or revision_enabled(self.config):
                from native3d.creator.cache.identity import request_context,public_projection
                context=request_context(read(paths.state,{}))
            for item in items:
                try:
                    item={**item,'strategy':item.get('strategy','3d_gen')}
                    chain_plan=item.pop('_creator_plan',None)
                    if item.get('repair_of') is None:item.pop('repair_of',None)
                    if not service.store.find_by_idempotency(item.get('idempotency_key')) and len(service.store.list_jobs())>=service.scheduler.config.run_max_jobs:
                        raise ValueError('Persisted run asset-job budget exhausted; no new generation submitted')
                    if item['strategy']!='3d_gen':raise ValueError('Native Creator supports only fast 3d_gen; procedural generation is unavailable')
                    if not item.get('idempotency_key'):raise ValueError('Each asset item requires idempotency_key')
                    from native3d.runtime.profiles import enabled
                    if not item.get('size_wdh') and not enabled(self.config):raise ValueError('Each asset item requires size_wdh [width,depth,height] metres')
                    if enabled(self.config) and item.get('members'):
                        item['description']+= ('\nPreserve the requested semantic assembly and its actual support relationships. Members are binding IDs, not extra objects. Do not invent a host for a contents-only request; do not include contents supported by an independent neighboring host.' if revision_enabled(self.config) else '\nGenerate exactly one main host with the contents explicitly described above and in required_parts. Members are binding IDs, not extra objects. Preserve the reference arrangement; do not duplicate the host.')
                    signatures_path=paths.root/'asset_jobs/request_signatures.json'
                    signatures=read(signatures_path,{})
                    signature=json.dumps(item,sort_keys=True)
                    if enabled(self.config) and item.get('reference_image_uri'):
                        from native3d.runtime.storage import digest
                        signature=json.dumps([item,digest(Path(item['reference_image_uri']))],sort_keys=True)
                    key=item['idempotency_key']
                    if key in signatures and signatures[key]!=signature:raise ValueError('Asset idempotency key reused with different specification')
                    signatures[key]=signature;write(signatures_path,signatures)
                    existing=service.store.find_by_idempotency(key) if chain_plan else None
                    result=service.submit(**{k:v for k,v in item.items() if k not in ('repair_of','creator_route','creator_mask_sha256')},auto_start=False).model_dump(mode='json')
                    if chain_plan and result.get('ok'):
                        job_dir=service.store.job_dir(result['data']['job_id'])
                        retained=read(job_dir/'creator_route.json')
                        if retained or not existing:
                            chain_plan=retained or chain_plan
                            item['chain_plan_id']=chain_plan['plan_id']
                            if not retained:write(job_dir/'creator_route.json',chain_plan)
                    if (use_cache or revision_enabled(self.config)) and result.get('ok'):
                        jid=result['data']['job_id'];record=service.store.job_dir(jid)/'request_scope.json'
                        if not record.is_file():write(record,{'spec':item,'context':context})
                    out.append(public_projection(result) if use_cache else result)
                except Exception as exc:out.append({'ok':False,'error':str(exc),'asset_id':item.get('asset_id')})
            self._pump(paths,service,engine)
            return out

    def manage(self,paths,action,job_id,engine,instructions=None,acceptance_source='explicit_manage_accept'):
        from native3d.creator.generation.local_mesh import LOCAL_MESH_ERRORS
        if action not in ('status','wait','accept','revise','cancel','resume'):raise ValueError('Unsupported asset action')
        with locked(paths.root/'asset_jobs/service.lock'):
            service=self.creator_data(paths,engine)
            job=service.store.load(job_id)
            if action not in ('status','wait','cancel') and job.status!='PUBLISHED':service=self.creator(paths,engine)
            # Infrastructure recovery is not a creative revision. Preserve the
            # description, budgets, revision allowance and upstream identity.
            if action=='revise' and job.status=='FAILED_RETRYABLE' and (job.error_code=='E_BATCH_DEADLINE' or job.error_code in LOCAL_MESH_ERRORS):
                action='resume'
            if action=='resume':
                if job.status!='FAILED_RETRYABLE' or job.error_code not in {'E_IMAGE_DOWNLOAD_PENDING','E_MESH_DOWNLOAD_PENDING','E_BATCH_DEADLINE','E_FAST_VERIFY',*LOCAL_MESH_ERRORS}:
                    raise ValueError('Only a pending image download, batch deadline, or confirmed terminal review timeout can be resumed')
                if job.error_code in LOCAL_MESH_ERRORS:
                    owner=self._creator_batch_owner(paths,job)
                    if owner and time.time()>=owner['deadline_epoch']:
                        raise ValueError('E_BATCH_DEADLINE: resume local mesh under a live owning batch')
                    event='resume_local_mesh';message='Resume local mesh from retained image and fallback receipt; no cloud resubmission'
                    details={'previous_error':job.error_code}
                elif job.error_code=='E_FAST_VERIFY':
                    from native3d.creator.review.cache import request_resume
                    details=request_resume(service.store.job_dir(job_id),job)
                    event='resume_review';message='Explicit review-only recovery of the retained mesh; no generation'
                elif job.error_code=='E_BATCH_DEADLINE':
                    owner=self._creator_batch_owner(paths,job)
                    if not owner or time.time()>=owner['deadline_epoch']:
                        raise ValueError('E_BATCH_DEADLINE: create a new handoff batch reusing this job before resume')
                    event='resume_batch';message='Resume original job under current owning batch'
                    details={'batch_id':owner['batch_id'],'deadline_epoch':owner['deadline_epoch']}
                else:
                    counter=service.store.job_dir(job_id)/'download_resume.json';attempts=read(counter,{}).get('attempts',0)
                    if attempts>=2:raise ValueError('Image download resume budget exhausted; inspect the retained request')
                    write(counter,{'attempts':attempts+1})
                    event='resume_download';message='Resume the same image request without generation';details={}
                job.status='QUEUED';job.error_code=None;job.error_message=None
                service.store.append_event(job,event,message,details)
                action='status'
            if action=='accept' and job.status=='PUBLISHING':
                from native3d.creator.publication import publication_state
                if not getattr(service,'trusted_canonical_receipts',False):
                    raise ValueError('E_PUBLICATION_PROFILE_CHANGED: restore the owning Creator profile before recovery')
                publication=publication_state(service.store.job_dir(job_id),job.revision)
                if publication['state']!='recoverable':
                    raise ValueError((publication['error_code'] or 'E_PUBLICATION_RUNNING')+': retain the original revision; publication is not recoverable now')
            if action=='accept' and job.status not in ('REVIEW_READY','PUBLISHED','PUBLISHING'):
                raise ValueError('Only reviewed candidates may be accepted; failed jobs are not auto-promoted')
            if action in ('revise','accept','cancel') and job.status in ('LEASED','RUNNING'):
                raise ValueError('Job is running; wait for its current bounded exploration before changing it')
            if action=='revise' and not instructions:raise ValueError('revise requires instructions')
            if action=='revise' and service._revise_count(job_id)>=service.max_revises_per_job:
                raise ValueError('Creator revision budget exhausted; candidate is not automatically accepted')
            result=(service._result_from_job(tool='manage_asset',summary=f'Job {job_id}: {job.status}',job=job)
                    if action in ('status','wait') or (action=='accept' and job.status=='PUBLISHED') else service.manage(action=action,job_id=job_id,
                        instructions=instructions,auto_start=False)).model_dump(mode='json')
            if action=='revise' and result.get('ok'):
                cache=self.asset_cache()
                if cache is not None:
                    try:cache.invalidate_job(paths,job_id,instructions or 'asset_revision')
                    except Exception as exc:cache.audit(paths.root.name,job_id,'invalidation_failed',error_type=type(exc).__name__)
            from native3d.creator.review.cache import recovery_card
            recovery=recovery_card(paths.root/'asset_jobs'/job_id,job)
            if recovery:result.setdefault('data',{})['review_recovery']=recovery
            if action=='accept' and result.get('ok'):
                accepted=service.store.load(job_id)
                write(service.store.job_dir(job_id)/'host_acceptance.json',{
                    'job_id':job_id,'candidate_revision':accepted.revision,'accepted':True,
                    'source':acceptance_source,'accepted_at':time.time()})
            self._pump(paths,service,engine)
        if action=='wait':
            deadline=time.monotonic()+30
            while time.monotonic()<deadline and result.get('data',{}).get('status') in ('QUEUED','LEASED','RUNNING','REVISION_QUEUED'):
                time.sleep(.25)
                job=service.store.load(job_id)
                result=service._result_from_job(tool='manage_asset',summary=f'Job {job_id}: {job.status}',job=job).model_dump(mode='json')
            data=result.get('data',{})
            if data.get('status')=='REVIEW_READY' and data.get('delivery_policy')=='binary_v1' and data.get('delivery_decision')=='keep':
                return self.manage(paths,'accept',job_id,engine,acceptance_source='creator_binary_keep')
        from native3d.creator.cache.library import enabled as cache_enabled
        if cache_enabled(self.config):
            from native3d.creator.cache.identity import public_projection
            return public_projection(result)
        return result

    def import_code(self,paths,job_id,placement,engine,**fit):
        with locked(paths.root/'asset_jobs/service.lock'):
            from assets.front_yaw_picker import load_job_front_pick,pending_front_yaw_deg
            creator=self.creator_data(paths,engine)
            from native3d.creator.cache.library import enabled as cache_enabled
            from native3d.creator.package import current_prepared_package
            package=current_prepared_package(paths,job_id) if cache_enabled(self.config) else None
            if cache_enabled(self.config) and package:
                from native3d.creator.package import build_package_import_code
                published=creator.store.load(job_id).published
                code=build_package_import_code(package,published,placement,**fit)
                return code+'\nfor _obj in _collection.all_objects:_obj["native3d_creator_job_id"]='+repr(job_id)+'\n'
            if 'pending_front_yaw_deg' not in fit:
                fit['pending_front_yaw_deg']=pending_front_yaw_deg(load_job_front_pick(creator.store.job_dir(job_id)))
            code,published=creator.import_published(job_id=job_id,placement_hint=placement,**fit)
            # Persist provenance in the actual scene, so batch import counters
            # remain correct after rollback/reload without trusting job prose.
            return code+'\nimport bpy\n_col=bpy.data.collections.get('+repr('ASSET__'+published.asset_key)+')\nif _col:\n    for _obj in _col.all_objects:_obj["native3d_creator_job_id"]='+repr(job_id)+'\n'
