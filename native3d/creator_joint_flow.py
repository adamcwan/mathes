"""Internal joint-review orchestration; no new host-facing tool or scene writes."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import shutil
import sys

from .creator_joint_review import assess_joint
from .creator_review_cache import digest,file_digest
from .storage import read,write


def prepare_front(sub,job,blend_path,folder):
    from .creator_quick_review import enabled
    mode='quick_three_v1' if enabled(getattr(sub,'verifier',None)) else 'full'
    blend_path=Path(blend_path)
    before=file_digest(blend_path)
    # Keep new evidence near the job root: deeply nested candidate/front paths
    # exceed Windows MAX_PATH for otherwise valid ordinary run IDs.
    from assets import front_yaw_picker
    policy=digest({'source':before,'renderer':file_digest(front_yaw_picker.__file__),
                   'config':asdict(sub.front_yaw_picker.config),'review_mode':mode})
    folder=Path(sub.store.job_dir(job.job_id))/'j'/policy[:10]
    old=read(folder/'joint_front_views.json',{})
    if old and (old.get('source_sha256')!=before or old.get('render_signature')!=policy):
        raise RuntimeError('E_JOINT_EVIDENCE_STALE: evidence folder identity collision; preserve existing evidence')
    if old.get('render_signature')==policy and all(Path(p).is_file() and file_digest(p)==old.get('image_sha256',{}).get(k)
            for k,p in old.get('image_paths',{}).items()) and set(old.get('image_paths',{}))==set('PQ' if mode=='quick_three_v1' else 'ABCD'):
        return {**old,'render_invocations_this_call':0}
    if mode=='quick_three_v1' or getattr(getattr(sub,'config',None),'fused_review_rendering',False):
        record={'deferred_joint_review':True,'source_sha256':before,'render_signature':policy,'folder':str(folder),'review_mode':mode,
                'job_root':str(sub.store.job_dir(job.job_id)),
                'image_paths':{},'image_sha256':{},'render_invocations_this_call':0}
        write(folder/'joint_front_views.json',record)
        return record
    with sub.scheduler.blender_slot():
        paths=sub.front_yaw_picker.render_four_views(blend_path,folder/'views')
    if file_digest(blend_path)!=before:
        raise RuntimeError('E_JOINT_EVIDENCE_STALE: front rendering modified the candidate')
    record={'deferred_joint_review':True,'source_sha256':before,'render_signature':policy,'folder':str(folder),
            'job_root':str(sub.store.job_dir(job.job_id)),
            'render_invocations_this_call':1,
            'image_paths':{k:str(v) for k,v in paths.items()},
            'image_sha256':{k:file_digest(v) for k,v in paths.items()}}
    write(folder/'joint_front_views.json',record)
    return record


def task_signature(sub,job):
    from assets import front_yaw_picker
    from . import creator_delivery
    return digest({'asset_id':job.asset_id,'description':job.description,'name':job.display_name,
        'delivery_policy_source':file_digest(creator_delivery.__file__) if sub.verifier.config.delivery_policy=='binary_v1' else None,
        'internal_plan':job.internal_plan.model_dump(mode='json') if job.internal_plan else {},
        'references':[file_digest(x.uri) for x in job.reference_images],
        'gate_config':asdict(sub.verifier.config),
        'backend':{k:getattr(sub.verifier.backend,k,None) for k in
                   ['model','base_url','reasoning_effort','temperature','max_completion_tokens']},
        'front_config':asdict(sub.front_yaw_picker.config),
        'policy':[file_digest(__file__),file_digest(front_yaw_picker.__file__),
                  file_digest(sys.modules[type(sub.verifier).__module__].__file__)]})


def completed_joint_report(sub,job,source,*,record_path=None):
    """Recover a proved canonical mesh without asking for or applying yaw again."""
    root=Path(sub.store.job_dir(job.job_id)).resolve()
    source=Path(source).resolve();current=file_digest(source)
    paths=([Path(record_path).resolve()] if record_path else
           sorted((root/'j').glob('*/joint_application.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True))
    for path in paths:
        path.resolve().relative_to(root)
        record=read(path,{})
        if record.get('status')!='completed':
            if record.get('source_path')==str(source) and current!=record.get('before_sha256'):
                raise RuntimeError('E_JOINT_APPLY_UNKNOWN: retained transform has no completed receipt')
            if record_path:raise RuntimeError('E_JOINT_EVIDENCE_STALE: missing completed review')
            continue
        if record.get('after_sha256')!=current:
            if record_path:raise RuntimeError('E_JOINT_EVIDENCE_STALE: recovered mesh no longer matches its review')
            continue
        if record.get('record_digest')!=digest({k:v for k,v in record.items() if k!='record_digest'}):
            raise RuntimeError('E_JOINT_EVIDENCE_STALE: completed receipt changed')
        front=read(path.parent/'joint_front_views.json',{})
        signature=digest({'task':task_signature(sub,job),'bundle':front.get('bundle_signature')})
        if record.get('task_signature')!=signature:
            raise RuntimeError('E_JOINT_SPEC_CHANGED: retained quality belongs to a different review contract')
        if any(not Path(x['path']).is_file() or file_digest(x['path'])!=x['sha256'] for x in record['evidence']):
            raise RuntimeError('E_JOINT_EVIDENCE_STALE: completed review images changed')
        report=sub.verifier.report_from_decision(job,SimpleNamespace(tool='submit_asset_verdict',arguments=record['quality']),
                                                round_index=job.usage.verifier_calls)
        return report,{**record,'cache_reused':True,'model_calls_this_call':0,'record_path':str(path)}
    return None


def review_and_apply(sub,job,loop,candidate,quality_paths,*,round_index):
    front=candidate.metadata['front_pick'];folder=Path(front['folder']);source=Path(candidate.blend_path)
    current=loop.workspace.current_candidate_path()
    signature=digest({'task':task_signature(sub,job),'bundle':front.get('bundle_signature')})
    journal_path=folder/'joint_application.json';journal=read(journal_path,{})
    source_hash=file_digest(source)
    if source_hash!=file_digest(current):
        raise RuntimeError('E_JOINT_EVIDENCE_STALE: workspace differs from the selected candidate')
    if journal.get('status')=='completed' and source_hash==journal.get('after_sha256'):
        if journal.get('record_digest')!=digest({k:v for k,v in journal.items() if k!='record_digest'}):
            raise RuntimeError('E_JOINT_EVIDENCE_STALE: application receipt changed')
        if journal.get('task_signature')!=signature:
            raise RuntimeError('E_JOINT_SPEC_CHANGED: rebuild local evidence for the changed review task')
        if any(not Path(x['path']).is_file() or file_digest(x['path'])!=x['sha256'] for x in journal['evidence']):
            raise RuntimeError('E_JOINT_EVIDENCE_STALE: retained assessment evidence changed')
        quality=journal['quality']
        return sub.verifier.report_from_decision(job,SimpleNamespace(tool='submit_asset_verdict',arguments=quality),
            round_index=round_index),{**journal,'cache_reused':True}
    if source_hash!=front['source_sha256']:
        raise RuntimeError('E_JOINT_APPLY_UNKNOWN: do not repeat an unconfirmed orientation transform')
    for label,path in front['image_paths'].items():
        if file_digest(path)!=front['image_sha256'][label]:
            raise RuntimeError('E_JOINT_EVIDENCE_STALE: a front image changed')
    # A later retry may reuse the normal vfy directory. Preserve exact assessed
    # frames in a content-addressed folder before canonical yaw is applied.
    frozen=[]
    for source_image in ([] if front.get('review_mode')=='quick_three_v1' else quality_paths):
        image_hash=file_digest(source_image)
        target=folder/'quality_inputs'/(image_hash[:12]+Path(source_image).suffix)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copy2(source_image,target)
        if file_digest(target)!=image_hash:raise RuntimeError('E_JOINT_EVIDENCE_STALE: quality input changed')
        frozen.append(str(target))
    try:
        assessment=assess_joint(sub.verifier,job,quality_paths=frozen,
            front_paths=front['image_paths'],folder=folder/'joint_cache',round_index=round_index)
    except Exception as exc:
        from .creator_review_recovery import record_failure
        from .creator_quick_review import QuickReviewInputError
        from .inference import last_request_receipt
        client=getattr(sub.verifier.backend,'client',None)
        receipt=({'request_id':'local-preflight-'+digest([str(source),str(exc)]),
                  'request_delivery':'not_sent','unknown_outcome':False,
                  'reason':'quick_review_input_error'} if isinstance(exc,QuickReviewInputError)
                 else last_request_receipt(client))
        record_failure(sub.store.job_dir(job.job_id),job,source,
                       receipt)
        raise
    if assessment.model_calls:
        record=getattr(sub.verifier.backend,'last_call_record',None)
        sub.scheduler.record_usage(job,verifier_calls=assessment.model_calls,
                                  llm_tokens=int(getattr(record,'total_tokens',0) or 0))
    if assessment.quality.assessment_status=='incomplete':
        raise RuntimeError('E_CREATOR_ASSESSMENT_INCOMPLETE: retain mesh and evidence; no quality decision or yaw application')
    journal={'status':'applying','task_signature':signature,'before_sha256':source_hash,'source_path':str(source.resolve()),
             'front_choice':assessment.front_choice,'front_reason':assessment.front_reason,
             'quality':assessment.raw['quality'],'model_calls':assessment.model_calls,
             'evidence':assessment.evidence,'assessment_cache':assessment.cache_path}
    write(journal_path,journal)
    pick=sub.front_yaw_picker.finish_choice(blend_path=source,out_dir=folder,
        choice=assessment.front_choice,reason=assessment.front_reason,
        raw={'joint_assessment':assessment.raw},paths={k:Path(v) for k,v in front['image_paths'].items()},
        blender_guard=sub.scheduler.blender_slot,
        **({'capture_manifest':True} if getattr(getattr(sub,'config',None),'fused_pose_inspection',False) else {}))
    if not pick.ok:
        write(journal_path,{**journal,'status':'apply_failed','front_result':pick.to_dict()})
        raise RuntimeError('E_FRONT_PROCESSING_INCOMPLETE: retained mesh and joint verdict require local recovery')
    with sub.scheduler.blender_slot():
        sub._sync_workspace_manifest(loop,blend_path=source)
    journal.update(status='completed',after_sha256=file_digest(source),front_result=pick.to_dict(),
                   evidence_pose='Visual evidence precedes this recorded rigid canonical yaw; geometry checks use the updated mesh.')
    journal['record_digest']=digest(journal)
    write(journal_path,journal)
    sub.store.append_event(job,'joint_quality_front_completed','One assessment; original quality thresholds retained',
        {'model_calls':assessment.model_calls,'front_choice':assessment.front_choice,
         'quality_verdict':assessment.quality.verdict,'evidence_path':str(journal_path)})
    sub.store.save(job)
    return assessment.quality,journal
