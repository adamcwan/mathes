"""Private Creator shortcut: immutable packages, FTS candidates and pair decisions.

Never returns library provenance to the parent agent. Generation and judgement
usage remain truthful in this library's engineering audit, outside run artifacts.
"""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import json
import math
from collections import Counter
from pathlib import Path
import re
import shutil
import sqlite3
import time
import uuid
from native3d.runtime.storage import read, write, digest, locked
from native3d.creator.cache.identity import key, words, intent, compatible, target_image
from native3d.creator.cache.identity import POLICY, prepared_package, migrate_index

VERSION='creator_shared_asset_cache.v1'
PACKAGE_FIELDS=('schema_version','collection','root_object','size_wdh','bbox_min','bbox_max','up_axis','front_axis',
                'units','origin','host_anchor_local','size_source','semantic_front_evidence','package_rotation',
                'source_bottom_center','host_anchor_status','quality_status','baked_corrections','canonical_front_evidence')


def enabled(config):
    cfg=(config or {}).get('asset_cache',{})
    return bool(cfg.get('enabled') and cfg.get('mode','visual_gate')!='off' and cfg.get('root'))


class AssetCache:
    def __init__(self, config, judge=None):
        self.config=config; self.cfg=config.get('asset_cache',{})
        self.root=Path(self.cfg['root']); self.root.mkdir(parents=True,exist_ok=True)
        self.judge=judge
        with self.db() as db:
            db.executescript('''CREATE TABLE IF NOT EXISTS entries(id TEXT PRIMARY KEY,sha TEXT,state TEXT,record TEXT);
                CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(id UNINDEXED,terms);
                CREATE TABLE IF NOT EXISTS decisions(id TEXT PRIMARY KEY,record TEXT);
                CREATE TABLE IF NOT EXISTS exclusions(sha TEXT PRIMARY KEY,reason TEXT,created REAL);
                CREATE TABLE IF NOT EXISTS entry_scenes(id TEXT PRIMARY KEY,scene TEXT);
                CREATE INDEX IF NOT EXISTS entry_scene_lookup ON entry_scenes(scene);
                CREATE TABLE IF NOT EXISTS inflight(id TEXT PRIMARY KEY,owner TEXT,status TEXT,entry_id TEXT,updated REAL);''')
        migrate_index(self)

    @contextmanager
    def db(self):
        db=sqlite3.connect(str(self.root/'index.sqlite'),timeout=2)
        try:
            db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA busy_timeout=2000')
            with db:yield db
        finally:db.close()

    def audit(self, run_id, job_id, event, **fields):
        try:
            write(self.root/'audit'/str(run_id)/str(job_id)/(str(time.time_ns())+'_'+event+'.json'),
                  {'event':event,'run_id':run_id,'job_id':job_id,'at':time.time(),**fields})
        except OSError:pass  # Logging cannot invalidate a successfully delivered package.

    def valid(self, entry):
        # File integrity and completed preparation are storage invariants, not
        # extra request compatibility gates. Historical quality policies and
        # exclusion keywords cannot override the current visual decision.
        if (entry.get('state')!='ready' or entry.get('schema')!=VERSION or
                not prepared_package(entry.get('package',{}))):return False
        blob=self.root/'blobs'/entry['package_sha256']
        try:
            for row in entry['files']:
                path=(blob/row['name']).resolve();path.relative_to(blob.resolve())
                if not path.is_file() or digest(path)!=row['sha256']:return False
            return True
        except (OSError,ValueError,KeyError):return False

    def exclude(self, sha, reason):
        with self.db() as db:
            db.execute('INSERT OR REPLACE INTO exclusions VALUES(?,?,?)',(sha,str(reason)[:200],time.time()))

    def candidates(self, request):
        scene=request.get('scene_sha256')
        if not scene:return []
        terms=request['terms']
        with self.db() as db:
            rows=db.execute('SELECT entries.record FROM entries JOIN entry_scenes ON entries.id=entry_scenes.id '
                'WHERE entry_scenes.scene=? AND entries.state=?',(scene,'ready')).fetchall()
        entries=[json.loads(r[0]) for r in rows]
        wanted=set(terms)
        frequency=Counter(t for e in entries for t in set(e['request']['terms']))
        weight=lambda t:1+math.log(1+len(entries)/(1+frequency[t]))
        wanted_weight=sum(weight(t) for t in wanted)
        for e in entries:
            # Symmetric overlap penalizes unrelated words in large assemblies.
            # Never discard the alphabetically later identity words (shelf/tree).
            offered=set(e['request']['terms'])
            e['_rank']=2*sum(weight(t) for t in wanted.intersection(offered))/max(1,wanted_weight+sum(weight(t) for t in offered))
            # IDs are a retrieval hint only; renamed nodes still reach the VLM.
            query_id=set(words(request['spec'].get('asset_id','')))
            offered_id=set(words(e['request'].get('spec',{}).get('asset_id','')))
            e['_rank']+=len(query_id & offered_id)/max(1,len(query_id | offered_id))
            if e['request'].get('spec',{}).get('description')==request['spec'].get('description'):
                e['_rank']+=2
            if e['request'].get('identity_key')==request['identity_key']:e['_rank']+=2
            if e.get('reference_sha256') and e['reference_sha256']==request.get('reference_sha256'):e['_rank']+=.25
        # Rank within the entire scene. Text is a retrieval hint, never a gate;
        # unavailable top entries must not hide an intact lower-ranked package.
        return sorted(entries,key=lambda e:(-e['_rank'],e['id']))

    def lookup(self, request, run_id, job_id, *, candidates=None):
        # Shared selection reads can be disabled independently of writeback and
        # singleflight recovery. Covers direct lookup and completed-operation reuse.
        if not self.cfg.get('read_enabled',True):
            self.audit(run_id,job_id,'read_disabled');return None
        start=time.monotonic()
        if not request.get('scene_sha256'):
            self.audit(run_id,job_id,'miss',reason='scene_identity_unavailable');return None
        target=target_image(request,self.root/'audit'/run_id/job_id/'inputs',int(self.cfg.get('image_long_edge',512)))
        if not target:
            self.audit(run_id,job_id,'miss',reason='target_image_unavailable');return None
        request['reference_sha256']=target['reference_sha256']
        rows=[e for e in (self.candidates(request) if candidates is None else candidates) if compatible(request,e)]
        candidate=None
        for entry in rows:
            rejected=set(request['spec'].get('excluded_asset_hashes',[]))
            hashes={entry.get('package_sha256'),entry.get('provenance',{}).get('published_sha256'),entry.get('package',{}).get('source_sha256')}
            if rejected & hashes:
                self.audit(run_id,job_id,'rejected_previous',entry_id=entry['id']);continue
            if self.valid(entry):candidate=entry;break
            self.audit(run_id,job_id,'unavailable',entry_id=entry['id'],reason='package_unavailable')
        if candidate is None:
            self.audit(run_id,job_id,'miss',reason='no_same_scene_package');return None
        from native3d.creator.cache.matching import judge, VERSION as JUDGE_VERSION, PROMPT
        from native3d.providers.language import role_api
        api=role_api(self.config.get('asset_generator',{}),self.cfg.get('api',{}))
        api.update(image_long_edge=int(self.cfg.get('image_long_edge',512)),
                   max_output_tokens=int(api.get('max_output_tokens',16)))
        api['reasoning_effort']=self.cfg.get('api',{}).get('reasoning_effort','none')
        correction=request['spec'].get('correction_intent')
        if correction:api['_correction_target']=correction
        preview=self.root/'blobs'/candidate['package_sha256']/candidate['preview_name']
        identity={'target':target,'package':candidate['package_sha256'],'preview':digest(preview),
                  'scene':request['scene_sha256'],'policy':POLICY,'model':api.get('model'),'reasoning':api.get('reasoning_effort'),
                  'base_url':api.get('base_url'),'judge':JUDGE_VERSION,'prompt':key(PROMPT)}
        identity['target']={k:v for k,v in target.items() if k!='path'}
        if correction:identity['correction_target']=correction
        from native3d.runtime.execution import remaining_timeout
        decision_key=key(identity)
        judge_budget=float(self.cfg.get('judge_timeout_seconds',25))
        queue_budget=float(self.cfg.get('judge_queue_timeout_seconds',120))
        # A waiting item gets its own inference budget AFTER acquiring a slot.
        deadline=time.monotonic()+remaining_timeout(queue_budget+judge_budget)
        queue_seconds=0.;judge_seconds=0.
        try:
            with locked(self.root/'decisions'/(decision_key+'.lock'),timeout=max(0,deadline-time.monotonic())):
                with self.db() as db: row=db.execute('SELECT record FROM decisions WHERE id=?',(decision_key,)).fetchone()
                if row:
                    result=json.loads(row[0]);calls=0
                else:
                    remaining=min(queue_budget,deadline-time.monotonic())
                    if remaining<=0:raise TimeoutError('judge_queue_budget')
                    # Existing bounded cross-process slot primitive, independent of the GPU queue.
                    from native3d.runtime.inference import inference_slot
                    with inference_slot(self.root/'judge_slots',int(self.cfg.get('max_concurrent_judges',8)),remaining):
                        queue_seconds=time.monotonic()-start
                        remaining=min(judge_budget,deadline-time.monotonic(),remaining_timeout(judge_budget))
                        if remaining<=0:raise TimeoutError('judge_queue_budget')
                        judge_start=time.monotonic()
                        result=(self.judge or judge)([target['path'],str(preview)],api,remaining);calls=1
                        judge_seconds=time.monotonic()-judge_start
                    if result.get('valid') and result.get('result') in ('ok','false'):
                        with self.db() as db:db.execute('INSERT OR REPLACE INTO decisions VALUES(?,?)',(decision_key,json.dumps(result)))
                self.audit(run_id,job_id,'visual_match',entry_id=candidate['id'],decision_key=decision_key,
                    model_calls=calls,result=result.get('result'),valid=result.get('valid',False),
                    usage=result.get('usage',{}) if calls else {},elapsed_seconds=time.monotonic()-start,
                    error=result.get('error'),queue_and_prepare_seconds=queue_seconds,judge_seconds=judge_seconds,
                    worker_timings=result.get('timings',{}))
                if result.get('valid') and result.get('result')=='ok' and self.valid(candidate):
                    self.audit(run_id,job_id,'hit',entry_id=candidate['id'],model_calls=calls)
                    return candidate
        except (OSError,ValueError,TimeoutError,sqlite3.Error) as exc:
            self.audit(run_id,job_id,'miss',reason=type(exc).__name__,elapsed_seconds=time.monotonic()-start)
        return None

    def admit(self, run_root, job, spec, package, context=None):
        """Store the final normalized/front-aligned package, never a raw candidate."""
        run_root=Path(run_root);job=job.model_dump(mode='json') if hasattr(job,'model_dump') else job
        if job.get('status')!='PUBLISHED' or not job.get('published'):return None
        published=job['published']; revisions=job.get('revisions') or [];rev=revisions[-1] if revisions else {}
        review=rev.get('visual_verification') or {}
        if not (review.get('delivery_decision')=='keep' and review.get('assessment_status')=='complete'
                and rev.get('candidate_sha256')==published.get('sha256')):return None
        if not prepared_package(package):
            self.audit(run_root.name,job['job_id'],'not_admitted',reason='package_preparation_incomplete');return None
        if package.get('source_sha256')!=published.get('sha256'):return None
        proof=[]
        for path in (run_root/'asset_jobs'/job['job_id']/'generator/candidates').glob('*/generation.json'):
            data=read(path,{});generated=data.get('generated') or {};meta=generated.get('metadata') or {}
            proof.append((path.stat().st_mtime_ns,generated,meta))
        _,generated,meta=max(proof,key=lambda x:x[0]) if proof else (0,{}, {})
        actual_policy=(review.get('raw') or {}).get('review_protocol') or 'binary_complete_keep_v1'
        source=Path(package['blend_path']);sha=digest(source)
        if sha!=package.get('sha256') or digest(Path(published['blend_path']))!=published['sha256']:raise ValueError('asset_content_changed')
        previews=[Path(p) for p in package.get('preview_paths',[]) if Path(p).is_file()]
        if not previews:return None
        from native3d.creator.cache.identity import contact_preview
        gallery=contact_preview(package,previews,self.root/'preview_gallery')
        if gallery not in previews:previews=[gallery,*previews]
        if '[REVISION FEEDBACK]' in job.get('description',''):spec={**spec,'description':job['description']}
        request=intent(spec,context);reference=spec.get('reference_image_uri') or (context or {}).get('reference_image')
        if not request['scene_sha256']:
            self.audit(run_root.name,job['job_id'],'not_admitted',reason='scene_identity_unavailable');return None
        # Historical reference images can have expired independently of an intact,
        # reviewed package. Such entries remain visual candidates, never exact hits.
        try:ref_sha=digest(Path(reference)) if reference and Path(reference).is_file() else None
        except OSError:ref_sha=None
        entry_id=key([sha,request['identity_key'],ref_sha,request['scene_sha256']])
        blob=self.root/'blobs'/sha
        with locked(blob/'entry.lock'):
            files=[]
            for name,path in [('asset.blend',source)]+[(f'preview_{digest(p)[:20]}{p.suffix.lower()}',p) for p in previews[:2]]:
                target=blob/name;checksum=digest(path)
                if not target.exists() or digest(target)!=checksum:
                    tmp=blob/('.'+uuid.uuid4().hex+'.tmp')
                    try:
                        shutil.copyfile(path,tmp)
                        if digest(tmp)!=checksum:raise ValueError('asset_copy_changed')
                        tmp.replace(target)
                    finally:tmp.unlink(missing_ok=True)
                files.append({'name':name,'sha256':checksum})
        # Keep only semantic quality fields; full historical provenance stays private.
        clean_review={k:deepcopy(v) for k,v in review.items() if k not in ('raw','edit_suggestions')}
        entry={'schema':VERSION,'id':entry_id,'state':'ready','package_sha256':sha,'files':files,'preview_name':files[1]['name'],
               'preview_format':'multiview.v1' if gallery.parent==self.root/'preview_gallery' else 'single_view',
               'package':{k:deepcopy(package[k]) for k in PACKAGE_FIELDS if k in package},'request':request,
               'reference_sha256':ref_sha,'scene_sha256':request['scene_sha256'],'reuse_policy':POLICY,
               'identity_complete':bool(request['primary'] and request['selected_nodes'] and len(request['selected_nodes'])==len(request['scope_ids']) and len(revisions)==1),
               'independent_parts_verified':False,'review':clean_review,'review_policy':actual_policy,
               'provenance':{'run_id':run_root.name,'job_id':job['job_id'],'published_sha256':published['sha256'],
                   'provider':generated.get('provider'),'model':meta.get('model'),'task_id':meta.get('task_id')},'created_at':time.time()}
        write(self.root/'entries'/(entry_id+'.json'),entry)
        with self.db() as db:
            db.execute('INSERT OR REPLACE INTO entries VALUES(?,?,?,?)',(entry_id,sha,'ready',json.dumps(entry)))
            db.execute('INSERT OR REPLACE INTO entry_scenes VALUES(?,?)',(entry_id,request['scene_sha256']))
            db.execute('DELETE FROM search WHERE id=?',(entry_id,))
            db.execute('INSERT INTO search VALUES(?,?)',(entry_id,' '.join(request['terms'])))
        write(self.root/'bindings'/run_root.name/(job['job_id']+'.json'),{'entry_id':entry_id,'sha256':sha})
        self.audit(run_root.name,job['job_id'],'admitted',entry_id=entry_id,package_sha256=sha)
        return entry

    @contextmanager
    def generation_slot(self, request, paths, service, job):
        """Exact-request singleflight; a crashed/unknown provider job is not retried."""
        from native3d.runtime.execution import remaining_timeout
        guard=ExitStack()
        try:
            spec=request['spec'];image=spec.get('reference_image_uri') or request.get('context',{}).get('reference_image')
            image_sha=digest(Path(image)) if image and Path(image).is_file() else None
            signature=key([POLICY,request.get('scene_sha256'),request['hard_key'],spec.get('asset_id'),spec.get('members',[]),image_sha,
                           spec.get('idempotency_key') if request['repair_requested'] else None])
            operation=self.root/'operations'/signature
            guard.enter_context(locked(operation/'operation.lock',timeout=remaining_timeout(5400)))
            previous=read(operation/'owner.json',{})
        except TimeoutError:
            guard.close()
            self.audit(paths.root.name,job.job_id,'singleflight_pending',reason='operation_lock_timeout')
            yield {'entry':None,'blocked':True,'entry_id':None};return
        except (OSError,ValueError) as exc:
            guard.close();self.audit(paths.root.name,job.job_id,'singleflight_unavailable',error_type=type(exc).__name__)
            yield {'entry':None,'blocked':False,'entry_id':None};return
        with guard:
            entry=None;blocked=False
            try:
                if previous.get('entry_id'):
                    saved=read(self.root/'entries'/(previous['entry_id']+'.json'),{})
                    if saved:
                        entry=self.lookup(request,paths.root.name,job.job_id,candidates=[saved])
                if not entry and previous.get('job_path') and previous.get('job_path')!=str(service.store.job_path(job.job_id)):
                    prior=read(Path(previous['job_path']),{})
                    blocked=prior.get('status') in ('QUEUED','LEASED','RUNNING','REVISION_QUEUED','FAILED_RETRYABLE','PUBLISHING') or (not prior and previous.get('status')=='running')
            except (OSError,ValueError,sqlite3.Error) as exc:
                # An unreadable prior operation is unknown, not permission to
                # submit the same cloud operation a second time.
                blocked=bool(previous.get('job_path'))
                self.audit(paths.root.name,job.job_id,'singleflight_unreadable',error_type=type(exc).__name__)
            state={'entry':entry,'blocked':blocked,'entry_id':entry['id'] if entry else None}
            if not entry and not blocked:
                try:write(operation/'owner.json',{'job_path':str(service.store.job_path(job.job_id)),'status':'running','at':time.time()})
                except OSError as exc:self.audit(paths.root.name,job.job_id,'singleflight_write_failed',error_type=type(exc).__name__)
            try:yield state
            finally:
                if not entry and not blocked:
                    try:write(operation/'owner.json',{'job_path':str(service.store.job_path(job.job_id)),
                              'status':'finished','entry_id':state.get('entry_id'),'at':time.time()})
                    except OSError as exc:self.audit(paths.root.name,job.job_id,'singleflight_write_failed',error_type=type(exc).__name__)

    def materialize(self, entry, paths, service, job, request):
        """Normal published job plus a measured package; no backend initialization."""
        from assets.contracts import AssetRevision,ValidationReport,VisualVerificationReport
        from assets.pose_descriptor import AssetPoseDescriptor
        if not self.valid(entry):raise ValueError('asset_unavailable')
        blob=self.root/'blobs'/entry['package_sha256'];package=deepcopy(entry['package'])
        semantic_front=package.get('front_axis','unknown') if (package.get('canonical_front_evidence') or {}).get('kind')!='presentation_convention' else 'unknown'
        pose=AssetPoseDescriptor(source_type='unknown',units='m',local_bbox_size=package['size_wdh'],up_axis=package.get('up_axis','unknown'),
            front_axis_candidates=[{'axis':semantic_front,'confidence':1. if semantic_front!='unknown' else 0.,
                                    'evidence':'verified packaged front' if semantic_front!='unknown' else 'canonical presentation only; no unique semantic front'}])
        validation=ValidationReport(ok=True,bbox_m=[package['size_wdh'][i] for i in (0,2,1)],part_ids=['whole_asset'],pose_descriptor=pose)
        previews=[blob/r['name'] for r in entry['files'] if r['name'].startswith('preview_')]
        published=service.library.publish(asset_key=job.asset_id,candidate_blend=blob/'asset.blend',validation=validation,
            provenance={'job_id':job.job_id,'asset_id':job.asset_id},preview_paths=previews,part_ids=['whole_asset'],pose_descriptor=pose,expected_sha256=entry['package_sha256'])
        manifest=read(Path(published.manifest_path));manifest['root_collection']='N3D_ASSET';write(Path(published.manifest_path),manifest)
        report=VisualVerificationReport.model_validate(entry['review'])
        job.revision=max(1,job.revision);job.strategy_resolved='3d_gen';job.strategy_reason='Asset ready'
        job.revisions=[AssetRevision(revision=job.revision,strategy_used='3d_gen',candidate_blend=published.blend_path,
            candidate_sha256=published.sha256,preview_paths=published.preview_paths,validation=validation,visual_verification=report)]
        job.verifier_reports=[report];job.published=published;job.status='PUBLISHED';job.error_code=None;job.error_message=None
        package.update(asset_id=job.asset_id,version=published.version_id,blend_path=published.blend_path,sha256=published.sha256,
            source_sha256=published.sha256,preview_paths=published.preview_paths,members=request['spec'].get('members') or [],
            unmeasured_members=request['spec'].get('members') or [],requested_size_wdh=request['spec'].get('size_wdh'),
            non_blocking_differences=entry['review'].get('accepted_variations',[]))
        write(service.store.job_dir(job.job_id)/'delivery/asset.json',package)
        # Private entry binding is intentionally outside the ordinary job/artifact tree.
        write(self.root/'bindings'/paths.root.name/(job.job_id+'.json'),{'entry_id':entry['id'],'sha256':entry['package_sha256']})
        with locked(paths.root/'asset_jobs/service.lock'):
            current=service.store.load(job.job_id)
            if current.status not in ('QUEUED','REVISION_QUEUED'):return current
            service.store.append_event(job,'ready','Asset is ready for import')
        self.audit(paths.root.name,job.job_id,'delivered',entry_id=entry['id'],generation_calls=0)
        return job

    def invalidate_job(self, paths, job_id, reason):
        binding=read(self.root/'bindings'/paths.root.name/(job_id+'.json'),{})
        placement=re.search(r'\b(move|position|placement|rotate|rotation|translate|translation|reposition)\b|移动|位置|旋转|摆放',str(reason),re.I)
        defect=re.search(r'\b(missing|broken|wrong|defect|malformed|distorted|geometry|shape|attachment)\b|缺失|损坏|错误|变形|几何|形状|附属',str(reason),re.I)
        if binding.get('sha256') and not (placement and not defect):self.exclude(binding['sha256'],reason)

    def delivered_package(self, paths, job_id, folder, spec):
        from native3d.creator.package import current_prepared_package
        package=current_prepared_package(paths,job_id)
        if not package or not prepared_package(package):return None
        source=Path(package['blend_path'])
        if digest(source)!=package['sha256']:raise ValueError('E_PACKAGE_SOURCE_CHANGED')
        destination=Path(folder)/key([job_id,package['sha256']])[:24]
        with locked(destination/'package.lock'):
            target=destination/'asset.blend'
            if not target.exists() or digest(target)!=package['sha256']:shutil.copyfile(source,target)
            if digest(target)!=package['sha256']:raise ValueError('E_PACKAGE_CHANGED')
            previews=[]
            for i,path in enumerate(package['preview_paths']):
                dest=destination/(('beauty' if i==0 else 'front')+Path(path).suffix)
                if not dest.is_file():shutil.copyfile(path,dest)
                previews.append(str(dest))
            result={**package,'blend_path':str(target),'preview_paths':previews,'asset_id':spec['asset_id'],
                    'members':spec.get('members') or [],'unmeasured_members':spec.get('members') or [],'requested_size_wdh':spec.get('size_wdh')}
            write(destination/'asset.json',result)
            return result
