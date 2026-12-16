"""Typed public primitives for native specialists, independent of host SDKs."""
from typing import Literal
from native3d.modeling.cameras import CameraRequest

def register_native_tools(tool,tasks,content):
    register=tool
    staged_tools={'begin_perception','begin_verification','submit_perception_stage','prepare_verification',
                  'await_specialist_result','inspect_reference_batch','crop_verification_pairs','submit_perception','submit_verification'}
    staged_only={'submit_perception_stage','prepare_verification','await_specialist_result','inspect_reference_batch','crop_verification_pairs'}
    api_verifier=tasks.config.get('verification',{}).get('mode')=='api_fixed'
    verifier_only={'begin_verification','render_verification_view','crop_verification_pair','run_scene_checks',
                   'prepare_verification_evidence','inspect_verification_evidence','record_visual_findings','submit_verification',
                   'prepare_verification','crop_verification_pairs'}
    def tool(fn):
        expose=fn.__name__ in staged_tools if tasks.staged else fn.__name__ not in staged_only
        if fn.__name__=='review_perception' and not tasks.fast_perception:expose=False
        if tasks.fast_perception:
            if fn.__name__ in {'review_perception','inspect_reference_batch'}:expose=True
            if fn.__name__ in {'detect_reference_objects','segment_reference_objects','estimate_reference_geometry','refine_layout','preview_layout','submit_perception_stage','inspect_reference','await_specialist_jobs'}:expose=False
        if api_verifier and fn.__name__ in verifier_only:expose=False
        return register(fn) if expose else fn
    def call(name,**kwargs):
        try:return content(getattr(tasks,name)(**kwargs),detail='full' if kwargs.get('result_detail')=='full' else 'summary',operation=name,
                           force_images=True)  # Native experts have independent contexts; never hide their evidence.
        except Exception as exc:
            card={'ok':False,'error':str(exc)[:1200],'error_type':type(exc).__name__}
            if hasattr(exc,'errors'):
                errors=[{'path':list(e['loc']),'message':e['msg'],'type':e['type']} for e in exc.errors(include_input=False)]
                card.update(validation_error_count=len(errors),validation_errors=errors[:12])
                if kwargs.get('run_id') and kwargs.get('task_id'):
                    from native3d.runtime.storage import write
                    path=tasks._path(kwargs['run_id'],kwargs['task_id'])/'validation_errors.json'
                    write(path,{'errors':errors});card['validation_errors_path']=str(path)
            if kwargs.get('run_id'):card.update(run_id=kwargs['run_id'],run_root=str(tasks.service.paths(kwargs['run_id']).root))
            return content(card,operation=name)

    @tool
    def begin_perception(run_id:str,goal:str='',scope:Literal['scene','local']='scene',targets:list[str]|None=None,geometry:Literal['default','none','vggt']='default',request_id:str|None=None):
        """Freeze reference + scene and return a task ID. Delegate to native3d-perception; this does NOT call a model or produce a completed perception."""
        return call('begin_perception',run_id=run_id,goal=goal,scope=scope,targets=targets,geometry=geometry,request_id=request_id)

    @tool
    def review_perception(run_id:str,task_id:str,result:dict|None=None,result_path:str|None=None,expected_revision:int=0,complete_if_checked:bool=False):
        """Submit one full/compact perception draft. With refine_enabled, internally prepares original/refined BEVs on identical axes, marks changed poses red and returns numerical deltas. No hidden VLM or automatic adoption. Inspect both against the reference; submit_perception requires reviewed_revision,self_check and refinement_review={selection:original|refined,reason,inspected_bev:true}; expert updates remain optional. An unavailable candidate requires selection=unavailable. Same-revision retries reuse calculation. complete_if_checked cannot bypass comparison. Historical tasks without refine_enabled retain reference-only completion when geometry=none. Optional geometry/crops share this same review handoff."""
        return call('review_perception',run_id=run_id,task_id=task_id,result=result,result_path=result_path,expected_revision=expected_revision,complete_if_checked=complete_if_checked)

    @tool
    def begin_verification(run_id:str,target_version:int,scope:Literal['scene','local']='scene',targets:list[str]|None=None,
                           compare_version:int|None=None,views:list[CameraRequest]|None=None,
                           view_policy:Literal['requested_only','requested_plus_auto']='requested_plus_auto',max_views:int=3,
                           checks:list[Literal['geometry3d','physics','visual','semantic']]|None=None):
        """Freeze an accepted-camera snapshot. Delegate task to native3d-verifier; no fixed planner/region/adjudication model loop. Full scene needs four branches."""
        return call('begin_verification',run_id=run_id,target_version=target_version,scope=scope,targets=targets,
                    compare_version=compare_version,views=[v.model_dump() for v in views] if views else None,
                    view_policy=view_policy,max_views=max_views,checks=checks)

    @tool
    def get_specialist_task(run_id:str,task_id:str,job_id:str|None=None,wait_seconds:int=0,retry_failed:bool=False,result_detail:Literal['summary','full']='summary'):
        """Read native task/job evidence; status wait <=30 sec. Default returns compact numeric/issue summaries plus images and full_result_path. result_detail=full expands raw fields. retry_failed retries that failed local job only, max3 retained attempts. Completion is NOT expert submission."""
        return call('get_specialist_task',run_id=run_id,task_id=task_id,job_id=job_id,wait_seconds=wait_seconds,retry_failed=retry_failed,result_detail=result_detail)

    @tool
    def await_specialist_jobs(run_id:str,task_id:str,job_ids:list[str],timeout_seconds:int=600):
        """Await selected ALREADY queued local evidence jobs in one service-side wait, no model polling or new inference submissions. Other MCP requests remain responsive. Returns states/evidence handles; fetch only needed result images/details. Does not submit an expert report."""
        return call('await_specialist_jobs',run_id=run_id,task_id=task_id,job_ids=job_ids,timeout_seconds=timeout_seconds)

    @tool
    def inspect_reference(run_id:str,task_id:str,bbox_xyxy:list[float]|None=None):
        """Queue original-reference viewing/cropping; normalized positive xyxy in the original image. No bbox means whole image. Await the returned job with await_specialist_jobs, then fetch its image content/evidence ID once."""
        return call('inspect_reference',run_id=run_id,task_id=task_id,bbox_xyxy=bbox_xyxy)

    @tool
    def detect_reference_objects(run_id:str,task_id:str,prompt:str):
        """Queue GroundingDINO only, using an open-vocabulary prompt such as 'floor . wall . cabinet .'. Returns pixel boxes/scores, not a true count or verified identity."""
        return call('detect_reference_objects',run_id=run_id,task_id=task_id,prompt=prompt)

    @tool
    def segment_reference_objects(run_id:str,task_id:str,boxes:list[dict]|None=None,detection_job_id:str|None=None):
        """Queue SAM2 on exactly the supplied boxes OR a completed detection job. Explicit boxes use normalized bbox_xyxy and instance_id/label. Detector boxes retain their pixel frame. Does NOT rerun DINO."""
        return call('segment_reference_objects',run_id=run_id,task_id=task_id,boxes=boxes,detection_job_id=detection_job_id)

    @tool
    def estimate_reference_geometry(run_id:str,task_id:str):
        """Queue optional VGGT depth/confidence/point map/camera hypotheses. Scale is unknown for one image. No asset semantic-front judgment; no target/GT geometry supplied."""
        return call('estimate_reference_geometry',run_id=run_id,task_id=task_id)

    @tool
    def refine_layout(run_id:str,task_id:str,request:dict|None=None,graph_path:str|None=None):
        """Scene Perception runs once then reviews BEVs. Prefer task-local graph_path (unknown boxes excluded) OR request: estimates[{instance_id,position_xyz,size_wdh,yaw_deg,confidence,support_class}], edges[{subject,relation,target}], host_ids, coordinate_frame='reference_camera_canonical'. Adoption is explicit; confidence is not increased."""
        return call('refine_layout',run_id=run_id,task_id=task_id,request=request,graph_path=graph_path)

    @tool
    def preview_layout(run_id:str,task_id:str,graph:dict):
        """Queue a BEV of a perception hypothesis, not measured truth. graph has coordinate_frame, inventory and estimated_layout. Unknown pose/size may remain null."""
        return call('preview_layout',run_id=run_id,task_id=task_id,graph=graph)

    @tool
    def render_verification_view(run_id:str,task_id:str,view:CameraRequest|None=None,resolution:Literal[512,1024]=512):
        """Queue frozen-snapshot rendering. Omit view for official camera; otherwise existing/orbit/exact consumes the host's max-3 diagnostic budget. Current/baseline use identical resolved camera. Never edits formal camera."""
        return call('render_verification_view',run_id=run_id,task_id=task_id,view=view.model_dump() if view else None,resolution=resolution)

    @tool
    def crop_verification_pair(run_id:str,task_id:str,reference_bbox:list[float],current_bbox:list[float]|None=None,render_job_id:str|None=None):
        """Queue corresponding image crops from frozen reference and a completed render. Boxes are independently normalized to each original image. Check own ROI/overview before declaring an object missing."""
        return call('crop_verification_pair',run_id=run_id,task_id=task_id,reference_bbox=reference_bbox,current_bbox=current_bbox,render_job_id=render_job_id)

    @tool
    def prepare_verification_evidence(run_id:str,task_id:str,checks:list[Literal['geometry3d','physics','semantic']]|None=None,include_official_view:bool=True):
        """Optional evidence bundle: official render, selected numeric checks, and reusable reference VGGT. Returns job IDs and missing segmentation requirements; no hidden model loop or automatic ROI choices. Await jobs once, then inspect only relevant evidence."""
        return call('prepare_verification_evidence',run_id=run_id,task_id=task_id,checks=checks,include_official_view=include_official_view)

    @tool
    def run_scene_checks(run_id:str,task_id:str,checks:list[Literal['geometry3d','physics','semantic']]):
        """Queue any selected numeric branches, sharing one frozen evaluated-mesh probe. geometry3d needs completed VGGT and SAM2 jobs; missing inputs return partial without secretly running another workflow."""
        return call('run_scene_checks',run_id=run_id,task_id=task_id,checks=checks)

    @tool
    def inspect_verification_evidence(run_id:str,task_id:str,branch:Literal['geometry3d','physics','visual','semantic']|None=None,issue_ids:list[str]|None=None):
        """Read compact candidate/positive evidence. Returns unique IDs, candidate_revision and final schema path. Reinspect after adding findings/checks. Does not call an API or resolve issues."""
        return call('inspect_verification_evidence',run_id=run_id,task_id=task_id,branch=branch,issue_ids=issue_ids)

    @tool
    def record_visual_findings(run_id:str,task_id:str,findings:list[dict],coverage:dict,evidence_ids:list[str],region_id:str='whole',
                               status:Literal['completed','partial','failed']='completed',positive_rechecks:list[dict]|None=None):
        """Record independently observed visual candidates, not verifier memory. Include paired reference/current evidence IDs. Findings: description,objects,kind,severity,confidence,measurement.predicate,evidence_ids. coverage keys identity/counts/facing/shape/appearance/image_layout each have status checked/uncertain/not_checked and reference_observation/current_observation. No required issue/region count."""
        return call('record_visual_findings',run_id=run_id,task_id=task_id,findings=findings,coverage=coverage,evidence_ids=evidence_ids,
                    region_id=region_id,status=status,positive_rechecks=positive_rechecks)

    @tool
    def submit_perception(run_id:str,task_id:str,result:dict|None=None,result_path:str|None=None,result_detail:Literal['summary','full']='summary'):
        """Persist native Perception. Completed review requires reviewed_revision,self_check and, when refine_enabled, an inspected original/refined choice. On expiry or interrupted review, result={status:partial} finalizes the saved original draft without those review prerequisites, never claiming inspection or adoption. Unreviewed replacement drafts/patches remain separate. Service records actual adoption, no scene/camera edits. Historical tasks keep their deadlines. Paths must be task-local."""
        return call('submit_perception',run_id=run_id,task_id=task_id,result=result,result_path=result_path,result_detail=result_detail)

    @tool
    def submit_verification(run_id:str,task_id:str,candidate_revision:str,result:dict|None=None,result_path:str|None=None):
        """Submit Assessment via result OR task-local JSON. One keep/reject/uncertain decision/reason per numeric candidate; issues[] required. Staged tasks accept visual_observation={findings,coverage,evidence_ids,positive_rechecks?} in the SAME result; runtime ingests visuals and stable IDs before adjudication. Runtime owns branches/evidence/status and memory; missing coverage stays partial."""
        return call('submit_verification',run_id=run_id,task_id=task_id,candidate_revision=candidate_revision,result=result,result_path=result_path)

    @tool
    def submit_perception_stage(run_id:str,task_id:str,stage:Literal['inventory','graph','layout'],expected_revision:int,result:dict|None=None,result_path:str|None=None):
        """Fixed native stages: inventory → graph → await geometry → layout → await refine/BEVs → submit_perception. Submit task-local JSON or object. Revision and order are checked; identical retries resume original computation. Geometry is automatic reference evidence, never ground truth. No model calls inside."""
        return call('submit_perception_stage',run_id=run_id,task_id=task_id,stage=stage,expected_revision=expected_revision,result=result,result_path=result_path)

    @tool
    def prepare_verification(run_id:str,task_id:str,views:list[CameraRequest]|None=None,regions:list[dict]|None=None):
        """After viewing official pair, submit one observation plan. views: existing/orbit/exact cameras (max task budget); regions: reference_bbox,current_bbox optional, normalized xyxy. Automatically prepares reference geometry, shared physical/semantic/3D checks, diagnostic renders and pairs. One plan update allowed. Read-only; no hidden VLM."""
        return call('prepare_verification',run_id=run_id,task_id=task_id,views=[v.model_dump() for v in views] if views is not None else None,regions=regions)

    @tool
    def await_specialist_result(run_id:str,task_id:str,timeout_seconds:int=600):
        """Complete waiting AND result delivery for the current fixed stage. Default600 sec, task-deadline bounded. Returns compact geometry/refine/candidates, images, evidence IDs and next revision; never separately poll/get result. Restart resumes original jobs. Job completion is not expert submission."""
        return call('await_specialist_result',run_id=run_id,task_id=task_id,timeout_seconds=timeout_seconds)

    @tool
    def inspect_reference_batch(run_id:str,task_id:str,regions:list[list[float]]|None=None):
        """Immediately view whole reference (omit regions) or up to8 normalized xyxy crops with original-image provenance. No background crop job, detector or VLM."""
        return call('inspect_reference_batch',run_id=run_id,task_id=task_id,regions=regions)

    @tool
    def crop_verification_pairs(run_id:str,task_id:str,regions:list[dict]):
        """Immediately return up to8 reference/current crop pairs; each has reference_bbox,current_bbox optional,render_job_id optional. Independent normalized image ROIs. No background crop job or VLM. Use evidence IDs in final visual_observation."""
        return call('crop_verification_pairs',run_id=run_id,task_id=task_id,regions=regions)
