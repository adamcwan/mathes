"""Host-independent scene transactions, explicit verification, and recoverable dual memory."""
from __future__ import annotations
import hashlib
import json
import re
import shutil
import time
import uuid
from copy import deepcopy
from pathlib import Path
from native3d.modeling import cameras
from native3d.advisor import memory
from native3d.modeling.blender import BlenderEngine
from native3d.runtime.storage import RunPaths, digest, locked, read, write
from native3d.modeling.scene_contract import compact_manifest, validate_bindings, asset_facts
from native3d.verifier.reporting.issue_protocol import compact_graph,snapshot_identity,issue_card
from native3d.modeling.shared_snapshots import decorate_verify


class SceneService:
    def __init__(self, runs_root, engine, specialists=None, memory_mode='dual', runtime=None):
        self.runs_root=Path(runs_root).resolve()
        self.engine=engine
        self.specialists=specialists
        self.runtime=runtime
        if memory_mode not in ('dual','basic'): raise ValueError('memory_mode must be dual or basic')
        self.memory_mode=memory_mode

    def get_runtime_status(self):
        if self.runtime is None:
            from native3d.verifier.runtime import effective_verifier
            return {'ok':True,'managed':False,'consistent':None,
                    'effective_verifier':effective_verifier(getattr(self.specialists,'config',{})),
                    'action':'Use the managed startup entry for configuration/code consistency checks.'}
        return {'ok':True,**self.runtime.status(self.specialists.config)}

    def fit_camera(self,run_id,scene_path,perception_ref=None,reference_image=None,mode=None,anchors=None,evidence_overrides=None):
        from native3d.modeling.fitting.scene_fitting import fit
        return fit(self,run_id,scene_path,perception_ref,reference_image,mode,anchors,evidence_overrides,operation='camera')

    def fit_lighting(self,run_id,scene_path,perception_ref=None,reference_image=None,mode=None,evidence_overrides=None):
        from native3d.modeling.fitting.scene_fitting import fit
        return fit(self,run_id,scene_path,perception_ref,reference_image,mode,None,evidence_overrides,operation='lighting')

    def paths(self, run_id):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',run_id): raise ValueError('Invalid run_id')
        return RunPaths(self.runs_root/run_id)

    def _load(self,p):
        s=read(p.state)
        if s is None: raise ValueError('Run not initialized')
        from native3d.runtime.profiles import RELEASE_ID
        if getattr(self.specialists,'config',{}).get('require_release_match') and s.get('release_id')!=RELEASE_ID:
            raise ValueError('E_RUN_RELEASE_MISMATCH: resume this run through its retained legacy entry; do not rewrite its history')
        from native3d.runtime.profiles import enabled
        if enabled(self)!=(s.get('harness_protocol')=='native_assisted_build_v1'):
            raise ValueError('E_RUN_PROFILE_MISMATCH: resume this run with its original profile')
        # Recover a crash between atomic state commit and working-scene refresh.
        pending=read(p.root/'state/pending.json')
        if pending:
            shutil.copyfile(p.checkpoint(s['version']),p.scene)
            (p.root/'state/pending.json').unlink()
        from native3d.verifier.compact_policy import enabled as compact_enabled, migrate as compact_migrate
        if compact_enabled(getattr(self.specialists, 'config', {}).get('verification', {})):
            s.setdefault('compact_verifier', compact_migrate(s))
            return s
        from native3d.advisor.recommendation.packets import activate
        activate(s,getattr(self.specialists,'config',{}))
        from native3d.advisor.recommendation.packets import enabled as packets_enabled,seed_history
        if packets_enabled(s):seed_history(p.root,s)
        return s

    def _save(self,p,s):
        from native3d.runtime.profiles import RELEASE_ID
        from native3d.modeling.shared_snapshots import enabled
        from native3d.runtime.storage import write_if_changed
        persist=write_if_changed if enabled(getattr(self.specialists,'config',{})) else write
        s.setdefault('release_id',RELEASE_ID)
        if 'asset_bindings' in s:
            path=p.root/'state/assets.json';persist(path,{'bindings':s['asset_bindings'],'graph_version':s.get('graph_version',0)})
            a=p.artifact(path,s['version'],'asset_registry');s['artifacts'][a['artifact_id']]=a
        persist(p.state,s,compact=True)
        memory.materialize(p,s,writer=persist)

    def _check_scene(self,p,s):
        if not p.scene.is_file() or digest(p.scene)!=s['scene_sha256']:
            s['external_change']=True; s['latest_full_verified']=None; s['latest_verified']=None
            self._save(p,s)
            raise ValueError('E_EXTERNAL_CHANGE: call sync_scene to inspect and import external changes')
        from native3d.modeling.shared_snapshots import current
        session=current()
        if session:
            session.validate(p.checkpoint(s['version']),s['scene_sha256'],s['version'])
        elif digest(p.checkpoint(s['version']))!=s['scene_sha256']:
            raise ValueError('E_CHECKPOINT_CHANGED: immutable snapshot was modified')

    def _version(self,s,v):
        if v!=s['version']: raise ValueError(f"E_STALE_VERSION: expected {v}, current {s['version']}")

    @staticmethod
    def _anchor_fingerprints(state,instance_ids):
        objects=state['manifest']['objects'];wanted=set(instance_ids)
        return {b['instance_id']:hashlib.sha256(json.dumps({name:{k:objects.get(name,{}).get(k) for k in
                    ('matrix_world','bbox_min','bbox_max','dimensions','geometry_sha256')} for name in b['objects']},sort_keys=True).encode()).hexdigest()
                for b in state.get('asset_bindings',[]) if b['instance_id'] in wanted}

    @staticmethod
    def _anchor_records(state,instance_ids):
        objects=state['manifest']['objects'];wanted=set(instance_ids)
        return {b['instance_id']:{name:{k:objects.get(name,{}).get(k) for k in
                    ('matrix_world','bbox_min','bbox_max','dimensions','geometry_sha256')} for name in b['objects']}
                for b in state.get('asset_bindings',[]) if b['instance_id'] in wanted}

    def _cached(self,s,key,payload):
        if not key: raise ValueError('idempotency_key is required for mutations')
        signature=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
        previous=s['requests'].get(key)
        if previous and previous['signature']!=signature: raise ValueError('Idempotency key reused with different arguments')
        return signature, previous['result'] if previous else None

    def _card(self,p,s,**extra):
        # Mutations return receipts, not another injection of both full memories.
        # get_context explicitly overrides this projection when history is needed.
        from native3d.advisor.recommendation.packets import activate
        from native3d.modeling.construction import construction_policy
        activate(s,getattr(self.specialists,'config',{}))
        c=memory.context(s,basic=self.memory_mode=='basic')
        review_count=len(c.get('review_issues',[]))
        c={k:v for k,v in c.items() if k not in ('builder_history','diagnostics','review_issues','all_open_issues')}
        c['review_issue_count']=review_count
        c['recommendations']=[{k:v for k,v in r.items() if k not in ('prior_methods','source_findings')} for r in c.get('recommendations',[])]
        c['memory_paths']={'builder':str(p.root/'memory/builder/episodes.json'),
            'verifier':str(p.root/'memory/verifier/issues.json')}
        c['history_available']=True
        return {'ok':True,'run_id':p.root.name,'run_root':str(p.root),
                'construction_policy':construction_policy(getattr(self.specialists,'config',{})),
                'protocol_revision':('native_assisted_build_v1' if s.get('harness_protocol')=='native_assisted_build_v1' else 'native3d_execution_handoff_v4_20261025'),'build_plan_id':s.get('build_plan_id'),
                'specialist_workflow':getattr(self.specialists,'config',{}).get('perception',{}).get('execution') or getattr(self.specialists,'config',{}).get('specialist_workflow','exploratory_legacy'),
                'artifact_index':str(p.root/'state/artifacts.json'),
                'resume_packet_path':str(p.root/'state/resume_packet.json'),
                'context':c,**extra}

    def _asset_batches(self):
        from native3d.creator.batch import AssetBatches
        return AssetBatches(self)

    def _batch_card(self,run_id,result):
        p=self.paths(run_id)
        with locked(p.lock):
            state=self._load(p);artifacts=[]
            evidence_version=result.get('based_on_scene_version',state['version'])
            full_path=Path(result['manifest_path']) if result.get('manifest_path') else None
            if result.get('kind')=='batch_result' and full_path and full_path.is_file():
                # Index full-size evidence, but return only contact sheets as
                # image blocks. Reading the index is not viewing every image.
                with locked(full_path.parent/'batch.lock'):
                    full=read(full_path)
                    refs={}
                    for item in full.get('items',[]):
                        item_refs={};evidence=[]
                        raw=item.get('candidate_blend')
                        if raw and Path(raw).is_file():
                            a=p.artifact(raw,evidence_version,'asset_candidate');state['artifacts'][a['artifact_id']]=a
                            item_refs['candidate_artifact_id']=a['artifact_id']
                        for raw in item.get('preview_paths',[]):
                            if Path(raw).is_file():
                                a=p.artifact(raw,evidence_version,'image','Full-size Creator preview');state['artifacts'][a['artifact_id']]=a;evidence.append(a['artifact_id'])
                        if item.get('job_id'):
                            raw=p.root/'asset_jobs'/item['job_id']/'job.json'
                            if raw.is_file():
                                a=p.artifact(raw,evidence_version,'asset_job','Creator report and review evidence');state['artifacts'][a['artifact_id']]=a;evidence.append(a['artifact_id'])
                        item_refs['evidence_artifact_ids']=evidence;item.update(item_refs);refs[item.get('job_id')]=item_refs
                    write(full_path,full)
                    for item in result.get('items',[]):item.update(refs.get(item.get('job_id'),{}))
            paths=[(result.get('manifest_path'),'asset_batch')]+[(x,'image') for x in result.get('contact_sheet_paths',[])]
            for raw,kind in paths:
                if raw and Path(raw).is_file():
                    a=p.artifact(raw,evidence_version,kind);state['artifacts'][a['artifact_id']]=a;artifacts.append(a)
            if result.get('plan_id'):
                from native3d.modeling.build_plans import BuildPlans
                plan=read(BuildPlans(self).path(p,result['plan_id']),{})
                planned={place['instance_id'] for u in plan.get('resolved_units',[]) if u['route']!='procedural' for place in u['placements']}
                present={o.get('instance_id') for o in state['manifest']['objects'].values() if o.get('creator_job_id')}
                result['instance_counts']={'planned':len(planned),'present':len(planned & present),'missing':len(planned-present),
                    'scope':'Physical Creator/reuse instances; embedded members are not separate imports.'}
            self._save(p,state)
            return self._card(p,state,batch=result,artifacts=artifacts)

    def set_build_plan(self,run_id,graph_version,idempotency_key,plan=None,plan_path=None):
        from native3d.modeling.build_plans import BuildPlans
        if (plan is None)==(plan_path is None):raise ValueError('Provide plan OR plan_path')
        if plan_path:
            source=Path(plan_path).resolve();source.relative_to(self.paths(run_id).root);plan=read(source)
        record=BuildPlans(self).set(run_id,graph_version,plan,idempotency_key)
        p=self.paths(run_id)
        with locked(p.lock):return self._card(p,self._load(p),build_plan=record)

    def create_asset_batch(self,run_id,items=None,idempotency_key='',deadline_seconds=5400,plan_id=None):
        from native3d.perception.reference import prewarm_latest_graph
        prewarm_latest_graph(self,run_id)
        if self.specialists is None:raise RuntimeError('Creator backend not configured')
        result=self._asset_batches().create(run_id,items,idempotency_key,deadline_seconds,plan_id=plan_id)
        p=self.paths(run_id)
        with locked(p.lock):
            s=self._load(p)
            if not any(e.get('batch_id')==result['batch_id'] for e in s['events']):
                ev=memory.event(s,'create_asset_batch',ok=not result['rejected_specs'],before=s['version'],after=s['version'],intent='Submit complete asset prototype plan')
                ev['batch_id']=result['batch_id'];self._save(p,s)
        return self._batch_card(run_id,result)

    def get_asset_batch(self,run_id,batch_id,include_previews=False,wait_seconds=0):
        return self._batch_card(run_id,self._asset_batches().get(run_id,batch_id,include_previews,wait_seconds))

    def await_asset_batch(self,run_id,batch_id,timeout_seconds=600,include_previews=True,post_checks=None,render_view=None):
        from native3d.perception.reference import prewarm_latest_graph
        prewarm_latest_graph(self,run_id)
        from native3d.runtime.profiles import enabled
        assisted=enabled(self)
        if assisted and (post_checks or render_view):raise ValueError('E_PACKAGE_ONLY: render/check your native scene; asset pickup never edits it')
        from native3d.modeling.observations import SceneObservations
        SceneObservations.validate(post_checks,render_view)
        result=self._asset_batches().await_result(run_id,batch_id,timeout_seconds,include_previews)
        from native3d.runtime.execution import check_cancelled
        check_cancelled()
        record=read(self._asset_batches().folder(run_id,batch_id)/'batch.json')
        if record.get('plan_id') and record.get('auto_import') and not assisted:
            from native3d.modeling.build_plans import BuildPlans
            result=BuildPlans(self).auto_import(run_id,batch_id,result)
        if assisted:
            if record.get('scheduling_protocol')=='stage_queues_v1':
                from native3d.creator.publication import attach_package
                result=attach_package(self._asset_batches().folder(run_id,batch_id),result)
            else:
                from native3d.creator.package import deliver_batch
                result=deliver_batch(self,run_id,result)
            if getattr(self.specialists,'config',{}).get('decomposition',{}).get('enabled') and result.get('asset_package'):
                result['asset_package']['fine_grained']='Review deliveries. Prioritize editable contents. Refine localized defects first or rebuild procedurally if preferable. Follow references/decomposition.md for optional asynchronous decompose_asset_batch. Keep building on any failure.'
        card=self._batch_card(run_id,result)
        if post_checks or render_view:
            imported=result.get('import_result') or {}
            if result.get('handoff_status')=='imported' and imported.get('ok'):
                version=imported.get('after_version')
                if version is None and imported.get('replayed'):version=imported.get('current_version')
                if version is None:
                    version=next((a['scene_version'] for a in imported.get('artifacts',[]) if a.get('kind')=='checkpoint'),None)
                if version is None:raise ValueError('E_IMPORT_VERSION_UNKNOWN: retained candidates, do not regenerate')
                return SceneObservations(self).attach(run_id,card,version,post_checks,render_view,
                                                     imported.get('post_import_checks'))
            card['post_actions']={'status':'not_started','reason':'Batch has no successful import handoff',
                                  'scene_edited':False,'visual_verification_run':False}
        return card

    def resume_scene_observation(self,run_id,observation_id,retry_failed=False):
        from native3d.modeling.observations import SceneObservations
        return SceneObservations(self).resume(run_id,observation_id,retry_failed)

    def decompose_asset_batch(self,run_id,source_batch_id,items,idempotency_key):
        from native3d.creator.decomposition.jobs import submit
        return submit(self,run_id,source_batch_id,items,idempotency_key)

    def get_decomposition_batch(self,run_id,decomposition_id):
        from native3d.creator.decomposition.jobs import get
        return get(self,run_id,decomposition_id)

    def review_asset_batch(self,run_id,batch_id,decisions):
        result=self._asset_batches().review(run_id,batch_id,decisions)
        card=self._batch_card(run_id,result['result']);card['decisions']=result['decisions']
        card['ok']=all(d['ok'] for d in result['decisions']);return card

    def _commit(self,p,s,candidate,manifest,kind,intent,issues,key,signature,extra=None):
        from native3d.runtime.execution import check_cancelled
        check_cancelled()  # Last cancellation boundary before atomic scene publication.
        before=s['version']; after=before+1
        diff=memory.scene_diff(s['manifest'],manifest)
        cp=p.checkpoint(after)
        if cp.exists():
            # Only an orphan left before a state commit may occupy this next number.
            cp.rename(cp.with_name(cp.name+'.orphan.'+uuid.uuid4().hex))
        from native3d.modeling.shared_snapshots import current
        session=current();shared=session is not None and kind=='external_snapshot'
        if shared:
            candidate=Path(candidate).resolve()
            if candidate.is_relative_to((p.root/'scratch').resolve()):
                # Capture and checkpoint are on the same volume. No second 700MB write.
                with session.span('publish_rename',source=str(candidate),target=str(cp)):
                    candidate.replace(cp)
            else:
                # A metadata-only version may reuse a previously published snapshot.
                # Never move or hardlink the mutable working file.
                candidate.relative_to((p.root/'checkpoints').resolve())
                with session.span('metadata_version_copy',source=str(candidate),target=str(cp)):
                    shutil.copyfile(candidate,cp)
            expected=(s.get('external_scene',{}).get('sha256') if manifest.get('snapshot_transport')=='exact_byte_copy_all_dependencies_embedded' else None)
            ref=session.validate(cp,expected,after,manifest);checksum=ref['sha256']
        else:
            shutil.copyfile(candidate,cp);checksum=digest(cp)
        s['versions'][str(after)]={'parent':before,'sha256':checksum,'manifest':manifest,'kind':kind,
            'asset_bindings':deepcopy(s.get('asset_bindings',[])),
            'contact_graph':{'relations':deepcopy((s.get('target_graph') or {}).get('relations',[]))}}
        if shared:s['versions'][str(after)]['snapshot_ref']={k:v for k,v in ref.items() if k!='lease_id'}
        s.update(version=after,manifest=manifest,scene_sha256=checksum if shared else digest(cp),external_change=False)
        camera_changed=any(not memory.same_value(s['versions'][str(before)]['manifest'].get(k),manifest.get(k)) for k in ('cameras','active_camera','world','render_settings'))
        memory.invalidate(s,diff,full=kind in ('rollback','sync_scene') or camera_changed or not any(diff.values()) or bool((extra or {}).get('bindings_changed')))
        ev=memory.event(s,kind,ok=True,before=before,after=after,intent=intent,issue_ids=issues,diff=diff)
        if shared and (extra or {}).get('native_save_record_path'):ev['native_save_record_path']=extra['native_save_record_path']
        artifact=p.artifact(cp,after,'checkpoint',**({'verified_sha256':checksum} if shared else {}))
        s['artifacts'][artifact['artifact_id']]=artifact
        result=self._card(p,s,action_id=ev['action_id'],before_version=before,after_version=after,diff=diff,artifacts=[artifact],**(extra or {}))
        s['requests'][key]={'signature':signature,'result':result}
        write(p.root/'state/pending.json',{'before':before,'after':after})
        self._save(p,s)
        if shared:
            with session.span('working_copy_sync',source=str(cp),target=str(p.scene),bytes=cp.stat().st_size):
                shutil.copyfile(cp,p.scene)
        else:shutil.copyfile(cp,p.scene)
        (p.root/'state/pending.json').unlink()
        return result

    def initialize(self, run_id, goal='', reference_image=None, source_blend=None):
        cfg=getattr(self.specialists,'config',{})
        profile={'revision':cfg.get('deployment_revision','unversioned'),
                 'release_id':cfg.get('release_id'),
                 'harness_protocol':cfg.get('harness_protocol','legacy'),
                 'creator_parallelism':cfg.get('creator_batch',{}).get('max_concurrent_jobs',3),
                 'creator_quality':cfg.get('verifier_gates',{}).get('delivery_policy','legacy'),
                 'perception':cfg.get('perception',{}).get('execution','legacy'),
                 'verification':cfg.get('verification',{}).get('mode','legacy')}
        from native3d.creator.batch import configured_job_budget
        if cfg.get('decomposition',{}).get('enabled'):
            profile['fine_grained']={'max_assets':cfg['decomposition']['max_assets'],
                'instructions':'Review delivered assemblies first. Choose direct split, refine then split, procedural rebuild or keep. Follow references/decomposition.md. Submit eligible items via decompose_asset_batch once. Never wait for parts. Continue with the last usable placement on failure.'}
        budget_limit=configured_job_budget(cfg)
        if budget_limit is not None:profile['creator_run_max_jobs']=budget_limit
        if cfg.get('harness_protocol')=='native_assisted_build_v1':
            profile.update(creator_parallelism_scope='local_asset_pipelines',
                           creator_cloud_capacity='unverified',
                           verification_deadline_seconds=cfg.get('verification',{}).get('deadline_seconds',60),
                           perception_deadline_seconds=cfg.get('perception',{}).get('vlm_deadline_seconds',180),
                           perception_review_timeout_seconds=cfg.get('perception',{}).get('review_timeout_seconds',30))
        from native3d.creator.queues import enabled as stage_queues_enabled
        scheduling=cfg.get('creator_batch',{}).get('scheduling_protocol','whole_asset_v1')
        if stage_queues_enabled(cfg):
            profile.update(creator_parallelism_scope='per_generation_stage',
                           creator_stage_slots={k:cfg['creator_batch'][k+'_stage_slots'] for k in ('image','mesh')},
                           creator_review_parallelism=None,creator_publication='after_batch_review')
            if cfg.get('mathes'):
                from native3d.runtime.capacity import summary
                profile.update(creator_parallelism=summary(cfg)['mesh']['effective'],
                               creator_review_parallelism=cfg['creator_resources']['inference_slots'])
        p=self.paths(run_id); p.ensure()
        with locked(p.lock):
            if p.state.exists():
                s=self._load(p); self._check_scene(p,s)
                if s.get('creator_scheduling_protocol','whole_asset_v1')!=scheduling:
                    raise ValueError('E_CREATOR_SCHEDULER_MISMATCH: resume this run with its original configuration; start a fresh run for stage queues')
                memory.materialize(p,s)
                return self._card(p,s,resumed=True,goal=s.get('goal',''),reference_image=s.get('reference_image'),execution_profile=profile)
            reference=None
            if reference_image:
                src=Path(reference_image).resolve()
                if not src.is_file(): raise FileNotFoundError(src)
                reference=p.root/'inputs'/('reference'+src.suffix.lower())
                shutil.copyfile(src,reference)
            cp=p.checkpoint(0)
            manifest=self.engine.initialize(source_blend,cp)
            shutil.copyfile(cp,p.scene)
            s={'schema_version':1,'goal':goal,'reference_image':str(reference) if reference else None,
               'harness_protocol':cfg.get('harness_protocol','legacy'),
               'creator_scheduling_protocol':scheduling,
               'version':0,'scene_sha256':digest(cp),'manifest':manifest,
               'versions':{'0':{'parent':None,'sha256':digest(cp),'manifest':manifest,'kind':'initialize'}},
               'events':[],'issues':{},'reports':[],'artifacts':{},'requests':{},
               'latest_verified':None,'latest_full_verified':None}
            from native3d.advisor.experience.history import initial
            s['run_id']=run_id
            s['repair_experience']=initial(cfg.get('verification',{}).get('repair_experience',{}).get('mode','off'))
            from native3d.advisor.recommendation.priority import initial as priority_initial
            s['repair_priority']=priority_initial(cfg.get('verification',{}).get('repair_priority',{}))
            for path,kind in [(cp,'checkpoint')]+([(reference,'reference_image')] if reference else []):
                a=p.artifact(path,0,kind);s['artifacts'][a['artifact_id']]=a
            self._save(p,s)
            if cfg.get('verification',{}).get('reference_prewarm') and reference and isinstance(self.engine,BlenderEngine):
                from native3d.perception.reference import prewarm_reference
                prewarm_reference(p.root,str(reference),cfg)
            return self._card(p,s,resumed=False,goal=s.get('goal',''),reference_image=s.get('reference_image'),artifacts=list(s['artifacts'].values()),execution_profile=profile)

    def get_context(self,run_id,targets=None,issue_ids=None,all_issues=False,full_graph=False,recommendation_limit=10,known_revision=None):
        if not 1<=recommendation_limit<=50:raise ValueError('recommendation_limit must be 1..50')
        p=self.paths(run_id)
        with locked(p.lock):
            s=self._load(p);self._check_scene(p,s)
            from native3d.modeling.external_scene import freshness
            if not freshness(s):
                s.update(latest_verified=None,latest_full_verified=None)
                self._save(p,s)
            if issue_ids:
                selected=set(targets or [])
                for row in s.get('issues',{}).values():
                    if set(issue_ids).intersection([row['issue_id'],*row.get('aliases',[])]):selected.update(row.get('objects',[]))
                targets=sorted(selected) or ['__no_matching_asset__']
            c=memory.context(s,targets,issue_ids,limit=None if all_issues else recommendation_limit,basic=self.memory_mode=='basic')
            from native3d.advisor.experience.history import recommendations as solution_recommendations
            if getattr(self.specialists,'config',{}).get('verification',{}).get('repair_experience',{}).get('mode','off')!='off':
                c['recommendations']=solution_recommendations(s,c.get('recommendations',[]))
            objects=s['manifest']['objects']
            model_manifest=compact_manifest(s['manifest'],s.get('asset_bindings'),targets)
            from native3d.verifier.scope import suggest
            scope_suggestion=suggest(s)
            memory.materialize(p,s)
            result=self._card(p,s,context=c,goal=s['goal'],reference_image=s['reference_image'],verification_scope=scope_suggestion,
                perception_reports=s.get('perception_reports',[])[-5:],
                target_graph=s.get('target_graph') if full_graph else compact_graph(s.get('target_graph'),targets),graph_version=s.get('graph_version',0),
                target_graph_path=str(p.root/'state'/f"target_graph_v{s.get('graph_version',0):04d}.json") if s.get('target_graph') else None,
                graph_is_complete=full_graph,
                assets={k:{f:x for f,x in v.items() if f!='objects'} for k,v in asset_facts(s['manifest'],s.get('asset_bindings',[])).items() if not targets or k in targets},
                calibration={k:v for k,v in (s.get('calibration') or {}).items() if k in ('calibration_id','accepted_version','summary','limitations','anchors')},
                scene_summary=model_manifest,
                scene_manifest={**model_manifest,'objects':{k:{f:v[f] for f in ('type','center','dimensions','asset_id') if f in v}
                    for k,v in objects.items() if (not targets and len(objects)<100) or k in (targets or [])}})
            if targets or issue_ids:result['retrieval_scope']={'targets':targets or [],'issue_ids':issue_ids or []}
            revision=hashlib.sha256(json.dumps(result,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            if revision==known_revision:
                return self._card(p,s,context={'current_version':s['version']},unchanged=True,context_revision=revision)
            result.update(unchanged=False,context_revision=revision)
            result['requested_recommendation_limit']=recommendation_limit
            return result

    def set_target_graph(self,run_id,graph=None,source='',notes='',graph_path=None):
        if (graph is None)==(graph_path is None):raise ValueError('Provide graph OR graph_path')
        if graph_path:
            path=Path(graph_path).resolve();path.relative_to(self.paths(run_id).root);graph=read(path)
        from native3d.perception.contracts import InventoryItem,Relation,CountConstraint
        inventory=[InventoryItem.model_validate(x).model_dump(mode='json') for x in graph.get('inventory',[])]
        ids={x['instance_id'] for x in inventory}
        if not ids or len(ids)!=len(inventory):raise ValueError('Graph needs unique inventoried instances')
        relations=[Relation.model_validate(x).model_dump(mode='json') for x in graph.get('relations',[])]
        if any(e['subject'] not in ids or e['target'] not in ids for e in relations):raise ValueError('Graph relation references unknown instance')
        counts=[CountConstraint.model_validate(x).model_dump(mode='json') for x in graph.get('count_constraints',[])]
        if len({x['constraint_id'] for x in counts})!=len(counts):raise ValueError('Duplicate count constraint ID')
        parents={x['instance_id']:x.get('parent_id') for x in inventory}
        for iid in ids:
            seen=set();cur=iid
            while cur is not None:
                if cur not in ids:raise ValueError('Graph parent references unknown instance')
                if cur in seen:raise ValueError('Graph parent cycle')
                seen.add(cur);cur=parents[cur]
        p=self.paths(run_id)
        with locked(p.lock):
            s=self._load(p);self._check_scene(p,s)
            rev=s.get('graph_version',0)+1
            record={**{k:v for k,v in graph.items() if k!='layout_review'},'inventory':inventory,'relations':relations,'count_constraints':counts,'graph_version':rev,'source':source,'host_notes':notes}
            from native3d.perception.review.preview import layout_preview
            try:preview=layout_preview(record,p.root/'state'/f'target_graph_v{rev:04d}_review')
            except Exception as exc:preview={'status':'unavailable','reason':str(exc),'image_paths':[]}
            record['layout_review']=preview
            path=p.root/'state'/f'target_graph_v{rev:04d}.json';write(path,record)
            s.update(target_graph=record,graph_version=rev,latest_verified=None,latest_full_verified=None)
            a=p.artifact(path,s['version'],'target_graph');s['artifacts'][a['artifact_id']]=a
            artifacts=[a]
            for raw in preview.get('image_paths',[])+([preview['index_path']] if preview.get('index_path') else []):
                entry=p.artifact(raw,s['version'],'image' if Path(raw).suffix=='.png' else 'layout_review')
                s['artifacts'][entry['artifact_id']]=entry;artifacts.append(entry)
            memory.invalidate(s,{},full=True);self._save(p,s)
            return self._card(p,s,graph_version=rev,layout_review=preview,artifacts=artifacts)

    def register_assets(self,run_id,bindings=None,based_on_version=None,idempotency_key="",bindings_path=None):
        p=self.paths(run_id)
        if (bindings is None)==(bindings_path is None):raise ValueError('Provide bindings OR bindings_path. Example binding: {"instance_id":"asset_id","objects":["BlenderObject"]}')
        if bindings_path:
            source=Path(bindings_path).resolve();source.relative_to(p.root)
            bindings=read(source)
            if isinstance(bindings,dict):bindings=bindings.get('bindings')
        if not isinstance(bindings,list):raise ValueError('bindings must be a JSON list (or {"bindings": [...]}); use objects, not parts/object_names')
        with locked(p.lock):
            s=self._load(p);sig,cached=self._cached(s,idempotency_key,{'kind':'register_assets','bindings':bindings,'version':based_on_version})
            if cached:return cached
            self._check_scene(p,s);self._version(s,based_on_version)
            if not s.get('target_graph'):raise ValueError('E_TARGET_GRAPH_REQUIRED')
            rows=validate_bindings(bindings,s['manifest'],s['target_graph'])
            code='import bpy\nrows='+repr(rows)+'\n'
            code+='''
for row in rows:
    col=bpy.data.collections.get('ASSET__'+row['instance_id'])
    if col is None:
        col=bpy.data.collections.new('ASSET__'+row['instance_id']);bpy.context.scene.collection.children.link(col)
    for name in row['objects']:
        obj=bpy.data.objects[name];obj['ca3d_asset_id']=row['instance_id']
        obj['ca3d_structural_role']=row.get('structural_role') or ''
        if obj.name not in col.objects:col.objects.link(obj)
'''
            candidate=p.root/'scratch'/('register_'+uuid.uuid4().hex)/'candidate.blend';candidate.parent.mkdir(parents=True)
            manifest=self.engine.execute(p.checkpoint(s['version']),candidate,code)
            s['asset_bindings']=rows
            return self._commit(p,s,candidate,manifest,'register_assets','Register host-reviewed logical asset membership',[],idempotency_key,sig)

    def calibrate_camera(self,run_id,target_version,anchors=None,max_evaluations=80):
        from native3d.modeling.fitting.calibration import calibrate
        p=self.paths(run_id)
        with locked(p.lock):
            s=self._load(p);self._check_scene(p,s);self._version(s,target_version)
            if not s.get('asset_bindings'):raise ValueError('E_ASSET_MAPPING_REQUIRED')
            state=json.loads(json.dumps(s))
        folder=p.root/'renders'/('calibration_'+uuid.uuid4().hex)
        cfg=getattr(self.specialists,'config',{})
        result=calibrate(self.engine,p.checkpoint(target_version),state,folder,anchors or [],max_evaluations,cfg)
        with locked(p.lock):
            s=self._load(p);result['based_on_version']=target_version;result['graph_version']=state.get('graph_version',0)
            cid=folder.name;result['calibration_id']=cid;write(folder/'result.json',result)
            s.setdefault('camera_candidates',{})[cid]=result
            artifacts=[]
            for path in [folder/'result.json']+[Path(x) for x in result.get('image_paths',[])]:
                a=p.artifact(path,target_version,'image' if path.suffix=='.png' else 'calibration');s['artifacts'][a['artifact_id']]=a;artifacts.append(a)
            self._save(p,s);return self._card(p,s,ok=result['status']=='ready',result=result,artifacts=artifacts)

    def accept_camera(self,run_id,calibration_id,based_on_version,idempotency_key,reason):
        from native3d.modeling.fitting.calibration import camera_code
        p=self.paths(run_id)
        with locked(p.lock):
            s=self._load(p);candidate=s.get('camera_candidates',{}).get(calibration_id)
            if not candidate or candidate['status']!='ready':raise ValueError('E_CAMERA_CANDIDATE_NOT_READY')
            payload={'kind':'execute','code':camera_code(candidate['camera']),'intent':reason,'version':based_on_version,'issues':[]}
            _,cached=self._cached(s,idempotency_key,payload)
            if cached and (s.get('calibration') or {}).get('calibration_id')==calibration_id:return cached
            if candidate['based_on_version']!=based_on_version or candidate['graph_version']!=s.get('graph_version'):raise ValueError('E_STALE_CALIBRATION')
        result=self.execute_code(run_id,camera_code(candidate['camera']),reason,based_on_version,idempotency_key)
        if result['ok']:
            with locked(p.lock):
                s=self._load(p)
                if s['version']!=result['context']['current_version']:
                    raise ValueError('E_STALE_CALIBRATION: scene changed during camera acceptance')
                s['calibration']={**candidate,'accepted_version':s['version'],'acceptance_reason':reason,
                    'accepted_camera':s['manifest']['cameras'].get(s['manifest']['active_camera']),
                    'anchor_fingerprints':self._anchor_fingerprints(s,candidate.get('fitted_instances',[])),
                    'anchor_records':self._anchor_records(s,candidate.get('fitted_instances',[])),
                    'reference_sha256':digest(Path(s['reference_image']))}
                self._save(p,s)
        return result

    def execute_code(self,run_id,code=None,intent='',based_on_version=None,idempotency_key='',addresses_issue_ids=None,timeout_seconds=300,code_path=None,bindings_path=None,post_checks=None,render_view=None):
        from native3d.modeling.observations import SceneObservations
        SceneObservations.validate(post_checks,render_view)
        result=self._execute_transaction(run_id,code,intent,based_on_version,idempotency_key,addresses_issue_ids,
                                         timeout_seconds,code_path,bindings_path,post_checks,render_view)
        if result.get('ok') and (post_checks or render_view):
            return SceneObservations(self).attach(run_id,result,result['after_version'],post_checks,render_view)
        return result

    def _execute_transaction(self,run_id,code=None,intent='',based_on_version=None,idempotency_key='',addresses_issue_ids=None,timeout_seconds=300,code_path=None,bindings_path=None,post_checks=None,render_view=None):
        if (code is None)==(code_path is None):raise ValueError('Provide code OR code_path')
        if code_path:
            path=Path(code_path).resolve();path.relative_to(self.paths(run_id).root);code=path.read_text(encoding='utf-8')
        p=self.paths(run_id)
        with locked(p.lock):
            s=self._load(p)
            payload={'kind':'execute','code':code,'intent':intent,'version':based_on_version,'issues':addresses_issue_ids or []}
            binding_file=None
            if bindings_path:
                binding_file=Path(bindings_path).resolve();binding_file.relative_to(p.root)
                payload['bindings_path']=str(binding_file)
            if post_checks:payload['post_checks']=post_checks
            if render_view:payload['render_view']=render_view
            sig,cached=self._cached(s,idempotency_key,payload)
            if cached:
                if binding_file and binding_file.is_file() and cached.get('bindings_sha256') and digest(binding_file)!=cached['bindings_sha256']:
                    raise ValueError('E_BINDINGS_CHANGED: retained committed edit; resume its observation instead')
                return cached
            self._check_scene(p,s);self._version(s,based_on_version)
            if not 1<=timeout_seconds<=900:raise ValueError('timeout_seconds must be 1..900')
            aid=uuid.uuid4().hex
            script=p.root/'scripts'/f'{aid}.py';script.write_text(code,encoding='utf-8')
            script_ref=p.artifact(script,s['version'],'script',intent)
            s['artifacts'][script_ref['artifact_id']]=script_ref
            candidate=p.root/'scratch'/aid/'candidate.blend';candidate.parent.mkdir(parents=True)
            try:
                manifest=self.engine.execute(p.checkpoint(s['version']),candidate,code,timeout_seconds)
                plan_id=s.get('build_plan_id')
                if plan_id:
                    from native3d.modeling.build_plans import BuildPlans
                    plan=read(BuildPlans(self).path(p,plan_id));owned={iid for iid,unit in plan['owners'].items()
                        if next(u for u in plan['resolved_units'] if u['id']==unit)['route'] in ('creator','reuse')}
                    for name,obj in manifest['objects'].items():
                        if name not in s['manifest']['objects'] and (obj.get('asset_id') in owned or name in owned) and not obj.get('creator_job_id'):
                            raise ValueError('E_OWNERSHIP_CONFLICT: Creator owns '+str(obj.get('asset_id') or name)+'; amend the plan before building a replacement')
                # Detect accidental edits to authoritative input even if bpy code ran successfully.
                self._check_scene(p,s)
                validated=None
                if binding_file:
                    data=read(binding_file)
                    if data is None:raise ValueError('E_BINDINGS_REQUIRED: script did not produce bindings_path')
                    validated=validate_bindings(data['bindings'] if isinstance(data,dict) else data,manifest,s.get('target_graph') or {})
            except Exception as exc:
                ev=memory.event(s,'execute_code',ok=False,before=s['version'],after=s['version'],
                                intent=intent,issue_ids=addresses_issue_ids,error=str(exc))
                result=self._card(p,s,ok=False,error=str(exc),action_id=ev['action_id'])
                s['requests'][idempotency_key]={'signature':sig,'result':result};self._save(p,s)
                return result
            extra=None
            if validated is not None:
                changed=validated!=s.get('asset_bindings',[]);s['asset_bindings']=validated
                extra={'bindings_count':len(validated),'bindings_changed':changed,'bindings_sha256':digest(binding_file)}
            return self._commit(p,s,candidate,manifest,'execute_code',intent,addresses_issue_ids,idempotency_key,sig,extra=extra)

    def rollback(self,run_id,target_version,based_on_version,idempotency_key,reason):
        p=self.paths(run_id)
        with locked(p.lock):
            s=self._load(p)
            sig,cached=self._cached(s,idempotency_key,{'kind':'rollback','target':target_version,'base':based_on_version,'reason':reason})
            if cached:return cached
            self._check_scene(p,s);self._version(s,based_on_version)
            if str(target_version) not in s['versions']:raise ValueError('Unknown target version')
            record=s['versions'][str(target_version)]
            if digest(p.checkpoint(target_version))!=record['sha256']:raise ValueError('Checkpoint checksum mismatch')
            return self._commit(p,s,p.checkpoint(target_version),record['manifest'],'rollback',reason,[],idempotency_key,sig)

    def sync_scene(self,run_id,based_on_version,idempotency_key):
        p=self.paths(run_id)
        with locked(p.lock):
            s=self._load(p)
            sig,cached=self._cached(s,idempotency_key,{'kind':'sync_scene','version':based_on_version})
            if cached:return cached
            self._version(s,based_on_version)
            manifest=self.engine.inspect(p.scene)
            return self._commit(p,s,p.scene,manifest,'sync_scene','Import external edits',[],idempotency_key,sig)

    @decorate_verify
    def verify_scene(self,run_id,target_version=None,scope='scene',targets=None,questions=None,views=None,
                     view_policy='requested_plus_auto',max_views=3,compare_version=None,checks=None,
                     scene_path=None,perception_ref=None,target_overrides_path=None,addresses_issue_ids=None,asset_bindings=None,asset_bindings_path=None,repair_attempts=None,resume_review_of=None,recommendation_dispositions=None,revision_gate_request=None,geometry3d_request=None):
        if self.runtime is not None:
            # Before gateways, scene ingest/copies, renders, GPU work or LLM calls.
            self.runtime.assert_current(getattr(self.specialists,'config',{}))
        if resume_review_of:
            from native3d.advisor.recommendation.packets import resume_review
            return resume_review(self,run_id,resume_review_of)
        endpoint_start=time.monotonic();endpoint_epoch=time.time()
        config=getattr(self.specialists,'config',{})
        selector=route=None
        if config.get('expert_chains',{}).get('verifier',{}).get('enabled'):
            from native3d.verifier import routing as verifier_routes
            selector=verifier_routes.begin(self.paths(run_id).root,config,checks)
        if config.get('verification',{}).get('mode')=='api_fixed' and not selector:
            from native3d.runtime.deployment import check_verifier_endpoint
            # Preflight before file freezing, geometry preparation and renders.
            check_verifier_endpoint(config)
        from native3d.runtime.profiles import enabled
        assisted=enabled(self)
        if assisted:
            from native3d.modeling.external_scene import ingest
            if asset_bindings is None and asset_bindings_path is None:
                target_version=ingest(self,run_id,scene_path,perception_ref,target_overrides_path,addresses_issue_ids)
            else:target_version=ingest(self,run_id,scene_path,perception_ref,target_overrides_path,addresses_issue_ids,asset_bindings,asset_bindings_path)
        elif any(x is not None for x in (scene_path,perception_ref,target_overrides_path,asset_bindings,asset_bindings_path)):
            raise ValueError('External scene inputs require native_assisted_build_v1')
        if scope not in ('scene','local'):raise ValueError('scope must be scene or local')
        if scope=='local' and not targets:raise ValueError('Local verification requires targets')
        if view_policy not in ('requested_only','requested_plus_auto'):raise ValueError('Unknown view_policy')
        if selector:
            p=self.paths(run_id)
            with locked(p.lock):
                state=self._load(p)
                last=state.get('reports',[])
                prior=last[-1].get('verified_version',-1) if last else -1
                changes=[e for e in state.get('events',[]) if e.get('after_version',0)>prior]
            checks,source,detail=selector(changes,bool(last))
            if repair_attempts or recommendation_dispositions or revision_gate_request:
                if source!='explicit':
                    checks=list(verifier_routes.FULL)
                    detail['requires_history']=True
            if 'visual' in checks:
                from native3d.runtime.deployment import check_verifier_endpoint
                check_verifier_endpoint(config)
        elif checks is not None and (not checks or set(checks)-{'geometry3d','physics','visual','semantic'}):raise ValueError('Invalid requested checks')
        requests=cameras.validate_requests(views,max_views)
        p=self.paths(run_id)
        with locked(p.lock):
            s=self._load(p);self._check_scene(p,s);self._version(s,target_version)
            manifest=s['manifest'];version=s['version']
            four_way=getattr(self.specialists,'config',{}).get('verification',{}).get('mode') in ('four_way','api_fixed')
            if four_way and not assisted:
                cal=s.get('calibration')
                if not s.get('target_graph') or not s.get('asset_bindings'):raise ValueError('E_SCENE_CONTRACT_REQUIRED')
                if not cal or not memory.same_value(cal.get('accepted_camera'),manifest.get('cameras',{}).get(manifest.get('active_camera'))):
                    raise ValueError('E_CAMERA_CALIBRATION_REQUIRED')
                if cal.get('reference_sha256')!=digest(Path(s['reference_image'])) or cal.get('graph_version')!=s.get('graph_version'):
                    raise ValueError('E_STALE_CALIBRATION: reference or target graph changed')
                anchor_ids=cal.get('fitted_instances',[]);previous=cal.get('anchor_records')
                if previous is None:
                    old={**s,'manifest':s['versions'][str(cal['accepted_version'])]['manifest']}
                    if cal.get('anchor_fingerprints')!=self._anchor_fingerprints(old,anchor_ids):raise ValueError('E_STALE_CALIBRATION: anchor membership changed')
                    previous=self._anchor_records(old,anchor_ids)
                if not memory.same_value(previous,self._anchor_records(s,anchor_ids)):
                    raise ValueError('E_STALE_CALIBRATION: fitted geometric anchors changed')
            ancestors=set();cur=s['versions'][str(version)]['parent']
            while cur is not None:
                ancestors.add(cur);cur=s['versions'][str(cur)]['parent']
            if compare_version is not None and compare_version not in ancestors:raise ValueError('Compare version must be an ancestor')
            if selector:
                route=verifier_routes.compile_scope(checks,s.get('target_graph',{}),targets if scope=='local' else (),source,detail)
                if route['resolved']['diagnostic'] and (repair_attempts or recommendation_dispositions or revision_gate_request):
                    raise ValueError('Submit repair history with full verification only')
            diagnostic=bool(route and route['resolved']['diagnostic'])
            if compare_version is None and not diagnostic:
                from native3d.verifier.visual.delivery import select_baseline
                compare_version=select_baseline(s['reports'],ancestors)
            manifest={**manifest,'logical_assets':asset_facts(manifest,s.get('asset_bindings',[]))}
            resolved=[cameras.resolve(v,manifest) for v in requests]
            vid='V'+uuid.uuid4().hex
            folder=p.root/'verifications'/vid;folder.mkdir(parents=True)
            from native3d.modeling.shared_snapshots import current
            snapshot_session=current();snapshot_refs={}
            if snapshot_session:
                target=p.checkpoint(version)
                snapshot_refs['target']=snapshot_session.validate(target,s['scene_sha256'],version,s['manifest'])
            else:
                target=folder/'target.blend';shutil.copyfile(p.checkpoint(version),target)
            snapshot=snapshot_identity(s)
            frozen_reference=None
            if s.get('reference_image'):
                frozen_reference=folder/('reference'+Path(s['reference_image']).suffix)
                shutil.copyfile(s['reference_image'],frozen_reference)
                if digest(frozen_reference)!=snapshot['reference_sha256']:raise ValueError('E_REFERENCE_CHANGED_DURING_SNAPSHOT')
            baseline=None
            if compare_version is not None:
                if snapshot_session:
                    baseline=p.checkpoint(compare_version);record=s['versions'][str(compare_version)]
                    snapshot_refs['baseline']=snapshot_session.validate(baseline,record['sha256'],compare_version,record['manifest'])
                else:
                    baseline=folder/'baseline.blend';shutil.copyfile(p.checkpoint(compare_version),baseline)
            task={'goal':s['goal'],'reference_image':str(frozen_reference) if frozen_reference else None,'version':version,'scope':scope,'snapshot':snapshot,
                  'targets':targets or [],'questions':questions or [],'manifest':manifest,
                  'context':memory.context(s,targets,limit=10 if four_way else None,basic=self.memory_mode=='basic'),'compare_version':compare_version,
                  'verifier_history':[{**i,'observations':i.get('observations',[])[-3:]} for i in s['issues'].values()
                                      if not targets or set(targets).intersection(i.get('objects',[]))]
                                     if self.memory_mode=='dual' else [],
                  'events':[e for e in s['events'] if e['after_version']>(compare_version if compare_version is not None else -1)],
                  'target':str(target),'baseline':str(baseline) if baseline else None,
                  'views':resolved,'view_policy':view_policy,'max_views':max_views,'folder':str(folder)}
            if route:
                verifier_routes.publish(folder,route)
                if diagnostic:task['verification_route']=route
            if snapshot_session:task['snapshot_refs']=snapshot_refs
            task.update(target_graph=s.get('target_graph',{}),graph_version=s.get('graph_version',0),
                        asset_bindings=s.get('asset_bindings',[]),calibration=s.get('calibration'),run_root=str(p.root),checks=checks,geometry3d_request=deepcopy(geometry3d_request))
            if config.get('verification',{}).get('pipeline')=='parallel_v1' and compare_version is not None:
                task['baseline_asset_bindings']=deepcopy(s['versions'][str(compare_version)].get('asset_bindings',[]))
                task['baseline_manifest']=deepcopy(s['versions'][str(compare_version)].get('manifest',{}))
            if assisted:
                task.update(native_assisted=True,external_scene=deepcopy(s['external_scene']))
                task['calibration']=task.get('calibration') or {}
                task['target_graph']=deepcopy(task['target_graph'])
                known={n['instance_id'] for n in task['target_graph'].get('inventory',[])}
                for binding in task['asset_bindings']:
                    if binding['instance_id'] not in known:
                        task['target_graph'].setdefault('inventory',[]).append({'instance_id':binding['instance_id'],
                            'label':'Unmatched actual geometry','visibility':'inferred','reference_status':'not_established'})
            if getattr(self.specialists,'config',{}).get('verification',{}).get('mode')=='api_fixed':
                # Snapshot, hashing and final memory persistence count toward the
                # user-visible deadline, not just the model subprocess.
                budget=float(self.specialists.config['verification'].get('deadline_seconds',60))
                task['execution_deadline_epoch']=endpoint_epoch+max(1,budget-6)
                from native3d.verifier.compact_policy import enabled as compact_enabled
                if diagnostic:
                    task.update(checks=route['resolved']['modules'],verifier_history=[])
                elif compact_enabled(self.specialists.config["verification"]):
                    from native3d.verifier.compact_service import configure_task
                    configure_task(task, s, repair_attempts, self.specialists.config['verification'])
                    if revision_gate_request is not None:
                        task["revision_gate_request"] = deepcopy(revision_gate_request)
                else:
                    goal_cfg=self.specialists.config['verification'].get('repair_goals',{})
                    if goal_cfg.get('enabled'):
                        from native3d.advisor.recommendation.goals import install
                        install(s,read(Path(goal_cfg['initial_index'])))
                    from native3d.advisor.experience.history import prepare
                    from native3d.advisor.recommendation.packets import submit_methods
                    if self.specialists.config['verification'].get('validation_plumbing',{}).get('enabled'):
                        s['validation_plumbing']={'protocol':'verification_evidence_v1','enabled':True}
                    if repair_attempts is not None:submit_methods(p.root,s,repair_attempts)
                    from native3d.advisor.recommendation.closure import register_dispositions
                    task['recommendation_handoff']=register_dispositions(s,recommendation_dispositions)
                    if s.get('repair_submission_warnings'):task['repair_annotation_warnings']=s['repair_submission_warnings']
                    try:task['repair_context']=prepare(p.root,s,targets) if self.specialists.config['verification'].get('repair_experience',{}).get('mode','off')!='off' else None
                    except Exception as exc:task['repair_context_error']=str(exc)[:240]
                    from native3d.verifier.ranking.single_issue_eval import focus_attempt
                    task['repair_context']=focus_attempt(task.get('repair_context'),s)
                    from native3d.advisor.recommendation.packets import register,review_hints,method_hints
                    if (task.get('repair_context') or {}).get('protocol')=='explicit_repair_v2':
                        register(p.root,s,task['repair_context'])
                        from native3d.verifier.ranking.single_issue_eval import active as single_active
                        if not single_active(s):
                            task['repair_context']['recent_attempts']=review_hints(s)
                            task['repair_context']['method_scores']=method_hints(s)
                        self._save(p,s)
        start=time.monotonic()
        if snapshot_session:snapshot_session.preparation_seconds=start-endpoint_start
        try:
            if self.specialists is None:raise RuntimeError('Verifier backend not configured')
            from native3d.verifier.ranking.fair_review import enabled as fair_enabled, context as fair_context
            if fair_enabled(getattr(self.specialists,'config',{}).get('verification',{})):
                task['fair_review_context']=fair_context(s)
                task['repair_goal_context']=task['fair_review_context'].get('goal_context',{})
                s['fair_review']={'enabled':True,'protocol':'fair_review_v1'}
            assessment=self.specialists.verify(task,self.engine)
            from .specialists import Assessment
            assessment=Assessment.model_validate(assessment).model_dump()
        except Exception as exc:
            assessment={'status':'failed','summary':str(exc),'issues':[],'evidence':[],'usage':{}}
        runtime_receipt=(self.runtime.completion_receipt(config) if self.runtime is not None else {'managed':False})
        report={**assessment,'verification_id':vid,'verified_version':version,
                'verifier_runtime':runtime_receipt,
                'snapshot':task['snapshot'],
                'compare_version':compare_version,'scope':scope,'targets':targets or [],'checks':checks,
                'elapsed_seconds':time.monotonic()-start,'evaluated_action_ids':[e['action_id'] for e in task['events']]}
        if snapshot_session:
            snapshot_session.check_all()
            report['snapshot_evidence']={role:{k:v for k,v in ref.items() if k!='lease_id'} for role,ref in snapshot_refs.items()}
            report['service_timings']=snapshot_session.receipt()
            for evidence in report.get('evidence',[]):
                if evidence.get('evidence_id')=='visual_current' and evidence.get('path'):
                    evidence.update(image_sha256=digest(Path(evidence['path'])),
                        scene_sha256=snapshot_refs['target']['sha256'],snapshot_id=snapshot_refs['target']['snapshot_id'])
        if runtime_receipt.get('consistent_at_completion') is False:
            report.setdefault('limitations',[]).append('Runtime configuration/source changed during verification; result retained with startup identity, but code consistency is unconfirmed. Reconnect before new verification.')
        from native3d.verifier.compact_policy import enabled as compact_enabled
        if diagnostic:
            return verifier_routes.commit(self,p,report,task,folder)
        if compact_enabled(config.get('verification', {})):
            from native3d.verifier.compact_service import commit as commit_compact
            return commit_compact(self, p, report, task, folder)
        with locked(p.lock):
            s=self._load(p)
            if task.get('fair_review_context') is not None:
                s['fair_review']={'enabled':True,'protocol':'fair_review_v1'}
            if digest(p.scene)!=s['scene_sha256']:
                s.update(external_change=True,latest_verified=None,latest_full_verified=None)
            report['current_version']=s['version']
            report['stale']=s['version']!=version or s.get('external_change',False)
            if assisted:
                from native3d.modeling.external_scene import freshness
                report['external_scene_sha256']=task['external_scene']['sha256']
                try:report['current_scene_sha256']=digest(Path(task['external_scene']['path']))
                except OSError:report['current_scene_sha256']=None
                report['stale']=report['stale'] or not freshness({'external_scene':task['external_scene']})
                if report['stale']:s.update(latest_verified=None,latest_full_verified=None)
            report['stale']=report['stale'] or s.get('graph_version',0)!=task.get('graph_version',0)
            try:
                current_identity=snapshot_identity(s)
                report['stale_dimensions']=[k for k,v in task['snapshot'].items() if current_identity.get(k)!=v]
            except (OSError,ValueError):report['stale_dimensions']=['reference_or_state_unreadable']
            if assisted and not freshness({'external_scene':task['external_scene']}):
                report['stale_dimensions'].append('external_scene_or_reference_inputs')
            report['stale']=report['stale'] or bool(report['stale_dimensions'])
            write(folder/'report.json',report)
            a=p.artifact(folder/'report.json',version,'verification');s['artifacts'][a['artifact_id']]=a
            artifacts=[a]
            for name in report.get('branches',{}):
                path=folder/(name+'.json')
                if path.is_file():
                    a=p.artifact(path,version,'verification_branch',name+' independent results');s['artifacts'][a['artifact_id']]=a;artifacts.append(a)
            for e in report.get('evidence',[]):
                if e.get('path'):
                    a=p.artifact(e['path'],version,'image',e.get('description',''));s['artifacts'][a['artifact_id']]=a;artifacts.append(a)
            if getattr(self.specialists,'config',{}).get('verification',{}).get('mode')=='api_fixed':
                s['recommendation_policy']=getattr(self.specialists,'config',{}).get('recommendation_policy','native_v2')
            if not report['stale']:
                from native3d.advisor.recommendation.goals import apply as apply_goals
                gx=report.get('repair_experience',{})
                apply_goals(s,report,gx.get('goal_candidates',[]),gx.get('goal_assignments',[]))
                memory.apply_report(s,report)
            # Optional learning follows validated core verification and cannot
            # affect issue closure, recommendation scores, or trigger inference.
            from native3d.advisor.experience.history import commit as commit_experience,recommendations as solution_recommendations
            learning_start=time.monotonic()
            try:experience_status=commit_experience(s,report,task.get('repair_context'))
            except Exception as exc:experience_status={'status':'unavailable','reason':str(exc)[:240]}
            report.setdefault('usage',{})['repair_experience_local']={'commit_seconds':time.monotonic()-learning_start}
            report['repair_experience_status']=experience_status
            if task.get('repair_annotation_warnings'):
                warnings=task['repair_annotation_warnings']
                report['repair_annotation_status']={'status':'partial','invalid_record_count':len(warnings),
                    'warnings':warnings[:3],'core_verification_blocked':False}
            if task.get('recommendation_handoff',{}).get('status')!='off':
                report['recommendation_handoff']=task.get('recommendation_handoff')
            # Optional shadow analysis never supplies the actual selector or model
            # card. Existing runs stay off; the live config is an immediate kill switch.
            priority_config=getattr(self.specialists,'config',{}).get('verification',{})
            if (priority_config.get('mode')=='api_fixed' and self.memory_mode=='dual'
                and s.get('recommendation_policy')=='native_v2'
                and priority_config.get('repair_priority',{}).get('mode')=='shadow'):
                from native3d.advisor.recommendation.priority import record as record_priority
                try:priority_status=record_priority(p.root,s,report)
                except Exception as exc:priority_status={'status':'unavailable','reason':str(exc)[:240],'applied':False}
                if priority_status:report['repair_priority_shadow']=priority_status
            from native3d.verifier.ranking.single_issue_eval import active as single_active, advice as selected_advice
            if single_active(s) and not report['stale'] and not getattr(self.specialists,'config',{}).get('verification',{}).get('single_issue_eval',{}).get('reactive_baseline'):
                advice_report={**report,'_advice_deadline_epoch':task.get('execution_deadline_epoch')}
                selected=memory.context(s,limit=1)['recommendations']
                try:
                    _,advice_status=selected_advice(s,advice_report,selected,getattr(self.specialists,'config',{}).get('verification',{}),folder/'selected_advice')
                except Exception as exc:
                    # Optional advice cannot invalidate successfully adjudicated evidence.
                    advice_status={'status':'unavailable','reason':str(exc)[:240],'model_requests':0}
                report['selected_advice_status']=advice_status
                report['single_issue_review']={'protocol':'single_issue_eval_v1','reviewed_attempt_ids':[a['attempt_id'] for a in (task.get('repair_context') or {}).get('attempts',[])],
                    'deferred_attempts':(task.get('repair_context') or {}).get('deferred_attempts',[])}
                usage=report.setdefault('usage',{});usage['selected_advice']=advice_status
                usage['model_calls']=usage.get('model_calls',0)+advice_status.get('model_requests',0)
                usage['total_tokens']=usage.get('total_tokens',0)+(advice_status.get('usage') or {}).get('total_tokens',0)
                if advice_status.get('model_requests') and not advice_status.get('usage'):usage['usage_complete']=False
            s.setdefault('recommendation_history',[]).append({'verification_id':vid,'version':version,'stale':report['stale'],
                'recommendations':[{k:i.get(k) for k in ('issue_id','priority_score','ranking_reasons')} for i in memory.context(s)['recommendations']]})
            s['reports'].append(report);self._save(p,s)
            if task.get('repair_context') and s.get('repair_experience'):
                index_start=time.monotonic()
                try:write(p.root/'memory/verifier/repair_experience.json',s['repair_experience'])
                except Exception as exc:
                    report['repair_experience_status']={'status':'unavailable','reason':'Derived index write failed; authoritative run state retained: '+str(exc)[:160]}
                report['usage']['repair_experience_local']['derived_index_seconds']=time.monotonic()-index_start
            card_report=report
            if four_way:
                card_report={**report,'branches':{k:{'status':b['status'],'issue_count':len(b.get('issues',[])),
                              'coverage':b.get('coverage',{}),'elapsed_seconds':b.get('elapsed_seconds'),'report_path':str(folder/(k+'.json'))} for k,b in report.get('branches',{}).items()},
                             'issues':[issue_card(i) for i in report['issues']],
                             'full_report_path':str(folder/'report.json')}
            card=self._card(p,s,ok=report['status']=='completed',report=card_report,artifacts=artifacts)
            if assisted:card['identity_preflight']=s.get('dhs_identity_preflight',{})
            if assisted:card['binding_summary']={'revision':s.get('binding_revision',0),'instance_count':len(s.get('asset_bindings',[])),
                'unmapped_count':len(s['external_scene'].get('mapping_limitations',[]))}
            if assisted and s['external_scene'].get('target_patch_summary'):
                card['target_patch_summary']=s['external_scene']['target_patch_summary']
            if getattr(self.specialists,'config',{}).get('verification',{}).get('repair_experience',{}).get('mode','off')!='off':
                card['context']['recommendations']=solution_recommendations(s,card['context'].get('recommendations',[]))
            if getattr(self.specialists,'config',{}).get('verification',{}).get('mode')=='api_fixed':
                measured={'seconds':time.monotonic()-endpoint_start,'scope':'verify_scene_end_to_end',
                          'target_seconds':self.specialists.config['verification'].get('target_seconds',90),
                          'target_met':time.monotonic()-endpoint_start<self.specialists.config['verification'].get('target_seconds',90),
                          'slow_warning':time.monotonic()-endpoint_start>self.specialists.config['verification'].get('slow_warning_seconds',120),
                          'deadline_seconds':self.specialists.config['verification'].get('deadline_seconds',60)}
                report.setdefault('usage',{})['end_to_end_latency']=measured
                card['report'].setdefault('usage',{})['end_to_end_latency']=measured
                write(folder/'report.json',report)
            return card

    def finish(self,run_id,summary,scene_path=None):
        from native3d.runtime.profiles import enabled
        if enabled(self):
            from native3d.modeling.external_scene import export_scene
            return export_scene(self,run_id,summary,scene_path)
        p=self.paths(run_id)
        with locked(p.lock):
            s=self._load(p);self._check_scene(p,s)
            if s.get('latest_full_verified')!=s['version']:
                return self._card(p,s,ok=False,error='E_VERIFY_REQUIRED: explicitly verify current version with scope=scene')
            export=p.root/'exports'/f'scene_v{s["version"]:06d}.blend'
            shutil.copyfile(p.checkpoint(s['version']),export)
            result=self._card(p,s,summary=summary,unresolved_issues=[i for i in s['issues'].values() if i['status'] not in ('resolved','dismissed')],
                              artifacts=[p.artifact(export,s['version'],'export')])
            for a in result['artifacts']:s['artifacts'][a['artifact_id']]=a
            write(p.root/'exports/report.json',result);self._save(p,s)
            return result

    def perceive_scene(self,run_id,goal='',targets=None,scope='scene'):
        if scope not in ('scene','local'):raise ValueError('Unknown perception scope')
        if scope=='local' and not targets:raise ValueError('Local perception requires target IDs')
        p=self.paths(run_id)
        with locked(p.lock):
            s=self._load(p);self._check_scene(p,s)
            task={'goal':goal or s['goal'],'scope':scope,'targets':targets or [],'reference_image':s['reference_image'],
                  'manifest':compact_manifest(s['manifest'],s.get('asset_bindings'),targets),
                  'context':memory.context(s,targets,basic=self.memory_mode=='basic')}
            version=s['version']
            if scope=='scene':task['coverage_requirement']='Inventory all visible objects, their relations and rough poses in the entire reference. Targets, if supplied, are emphasis only; do not restrict inventory to them.'
        if self.specialists is None:raise RuntimeError('Perception backend not configured')
        folder=p.root/'perception'/uuid.uuid4().hex;folder.mkdir(parents=True)
        try:result=self.specialists.perceive(task,folder)
        except Exception as exc:result={'status':'failed','summary':str(exc)}
        if result.get('status') in ('completed','partial'):
            from native3d.perception.review.preview import layout_preview
            try:result['layout_review']=layout_preview(result,folder)
            except Exception as exc:result['layout_review']={'status':'unavailable','reason':str(exc),'image_paths':[]}
        write(folder/'report.json',result)
        with locked(p.lock):
            s=self._load(p);artifacts=[]
            for path in folder.rglob('*'):
                if not path.is_file() or path.suffix not in ('.json','.png','.jpg','.jpeg','.webp'):continue
                kind='image' if path.suffix in ('.png','.jpg','.jpeg','.webp') else 'perception'
                a=p.artifact(path,version,kind);s['artifacts'][a['artifact_id']]=a;artifacts.append(a)
            if result.get('status') in ('completed','partial'):
                s.setdefault('perception_reports',[]).append({'path':str(folder/'report.json'),'scope':scope,'status':result['status'],'observed_version':version,'summary':result.get('summary','')})
            self._save(p,s)
            return self._card(p,s,ok=result.get('status')=='completed',result=result,artifacts=artifacts,observed_version=version)

    def create_asset(self,run_id,items):
        if not 1<=len(items)<=3:raise ValueError('Provide 1..3 asset items')
        p=self.paths(run_id)
        key='assets:'+hashlib.sha256(json.dumps([i.get('idempotency_key') for i in items]).encode()).hexdigest()
        with locked(p.lock):
            s=self._load(p);sig,cached=self._cached(s,key,items)
            if cached:return cached
        if self.specialists is None:raise RuntimeError('Creator backend not configured')
        # Asset jobs own their workspace; no scene lock is held while generating.
        result=self.specialists.create(p,items,self.engine)
        with locked(p.lock):
            s=self._load(p)
            _,cached=self._cached(s,key,items)
            if cached:return cached
            memory.event(s,'create_asset',ok=all(x.get('ok',False) for x in result),before=s['version'],after=s['version'],
                         intent='Create candidate assets',error=None if all(x.get('ok',False) for x in result) else 'One or more asset jobs failed; see job results')
            artifacts=[]
            for row in result:
                for raw in row.get('artifacts',[]):
                    if raw.get('path') and Path(raw['path']).is_file():
                        a=p.artifact(raw['path'],s['version'],raw.get('kind','asset_job'));s['artifacts'][a['artifact_id']]=a;artifacts.append(a)
            card=self._card(p,s,ok=all(x.get('ok',False) for x in result),results=result,artifacts=artifacts)
            s['requests'][key]={'signature':sig,'result':card};self._save(p,s)
            return card

    def manage_asset(self,run_id,action,job_id,instructions=None):
        p=self.paths(run_id)
        with locked(p.lock):self._load(p)
        result=self.specialists.manage(p,action,job_id,self.engine,instructions)
        with locked(p.lock):
            s=self._load(p);artifacts=[]
            for raw in result.get('images',[]):
                image=Path(raw['path'])
                if image.is_file():
                    a=p.artifact(image,s['version'],'image','Creator preview');s['artifacts'][a['artifact_id']]=a;artifacts.append(a)
            self._save(p,s)
            return self._card(p,s,ok=result.get('ok',False),result=result,artifacts=artifacts)

    def import_asset(self,run_id,job_id,based_on_version,idempotency_key,placement=None):
        code=self.specialists.import_code(self.paths(run_id),job_id,placement,self.engine)
        return self.execute_code(run_id,code,'Import published asset '+job_id,based_on_version,idempotency_key)

    def import_asset_batch(self,run_id,items,based_on_version,idempotency_key,bindings=None,addresses_issue_ids=None):
        """One versioned scene transaction; acceptance remains explicit."""
        if not 1<=len(items)<=32:raise ValueError('Provide 1..32 published asset imports')
        if len({i['job_id'] for i in items})!=len(items):raise ValueError('Import each prototype once; duplicate instances in a subsequent scene edit')
        p=self.paths(run_id)
        issues=addresses_issue_ids or []
        payload={'kind':'import_asset_batch','items':items,'bindings':bindings,'version':based_on_version,'issues':issues}
        with locked(p.lock):
            s=self._load(p);sig,cached=self._cached(s,idempotency_key,payload)
            if cached:return cached
            self._check_scene(p,s);self._version(s,based_on_version)
            if bindings is not None and not s.get('target_graph'):raise ValueError('E_TARGET_GRAPH_REQUIRED')
            try:codes=[self.specialists.import_code(p,i['job_id'],i.get('placement'),self.engine,**{k:i[k] for k in ('target_size_wdh','fit_mode','fit_to_plan_size','pending_front_yaw_deg') if i.get(k) is not None}) for i in items]
            except Exception as exc:
                memory.event(s,'import_asset_batch',ok=False,before=s['version'],after=s['version'],intent='Batch import preparation failed',issue_ids=issues,error=str(exc)[:800]);self._save(p,s)
                return self._card(p,s,ok=False,error=str(exc)[:800],scene_unchanged=True)
            code='\n'.join(codes)
            if bindings is not None:
                code+='\nimport bpy\nrows='+repr(bindings)+'''\nfor row in rows:
    col=bpy.data.collections.get('ASSET__'+row['instance_id'])
    if col is None:
        col=bpy.data.collections.new('ASSET__'+row['instance_id']);bpy.context.scene.collection.children.link(col)
    for name in row['objects']:
        obj=bpy.data.objects[name];obj['ca3d_asset_id']=row['instance_id']
        obj['ca3d_structural_role']=row.get('structural_role') or ''
        if obj.name not in col.objects:col.objects.link(obj)
'''
            script=p.root/'scripts'/('import_batch_'+uuid.uuid4().hex+'.py');script.write_text(code,encoding='utf-8')
            candidate=p.root/'scratch'/('import_batch_'+uuid.uuid4().hex)/'candidate.blend';candidate.parent.mkdir(parents=True)
            try:
                manifest=self.engine.execute(p.checkpoint(s['version']),candidate,code)
                if bindings is not None:s['asset_bindings']=validate_bindings(bindings,manifest,s['target_graph'])
            except Exception as exc:
                memory.event(s,'import_asset_batch',ok=False,before=s['version'],after=s['version'],intent='Batch import failed',issue_ids=issues,error=str(exc)[:800])
                self._save(p,s)
                return self._card(p,s,ok=False,error=str(exc)[:800],scene_unchanged=True)
            a=p.artifact(script,s['version'],'script','Batch asset import');s['artifacts'][a['artifact_id']]=a
            return self._commit(p,s,candidate,manifest,'import_asset_batch','Import and place reviewed assets',issues,idempotency_key,sig,
                extra={'imported_job_ids':[i['job_id'] for i in items]})
