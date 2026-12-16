"""Reuse validated asset and review receipts and resume timed-out reviews."""

from dataclasses import asdict, is_dataclass
import hashlib
import json
import sys
import time
from pathlib import Path

from native3d.runtime.storage import locked, read, write, digest as path_digest
from native3d.runtime.execution import remaining_timeout


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                    allow_nan=False).encode('utf-8')).hexdigest()


def file_digest(path):
    # Meshes/Blends can be large. Preserve the exact digest without loading
    # twelve entire candidates into memory concurrently.
    return path_digest(Path(path))


def review_key(reviewer,request,images,*,image_sha256s=None):
    try:
        config=asdict(reviewer.config) if is_dataclass(reviewer.config) else dict(reviewer.config)
        backend=reviewer.backend
        settings={k:getattr(backend,k) for k in ['model','base_url','reasoning_effort',
                                               'temperature','max_completion_tokens']}
        policy=Path(sys.modules[type(reviewer).__module__].__file__)
        from native3d.runtime import inference
        paths=[policy,Path(inference.__file__)]
        if config.get('delivery_policy')=='binary_v1':
            from native3d.creator.review import delivery as creator_delivery
            paths.append(Path(creator_delivery.__file__))
        payload={'revision':1,'config':config,'backend':settings,'request':request,
                 'policy':[file_digest(p) for p in paths],
                 'images':list(image_sha256s) if image_sha256s is not None else [file_digest(p) for p in images]}
        return digest(payload)
    except (AttributeError,TypeError,ValueError,OSError,KeyError):
        # A remote/missing image or unknown model configuration is not a cache
        # hit. Never infer content equality from a path or URL alone.
        return None


def cached_anchor_gate(gate,*,reviewer,folder,request,on_hit=None,max_age_seconds=21600):
    folder=Path(folder)
    def run(**kwargs):
        key=review_key(reviewer,{**request,**kwargs},
                       [request['reference_image_uri'],kwargs['candidate_path']])
        if key is None:return gate(**kwargs)
        path=folder/(key[:12]+'.json')
        with locked(folder/(key[:12]+'.lock'),timeout=remaining_timeout(900)):
            old=None
            try:
                old=read(path)
                valid=bool(old and old['key']==key and 0<=time.time()-old['created_epoch']<=max_age_seconds
                           and old['report_digest']==digest(old['report']))
            except (ValueError,KeyError,TypeError,OSError):
                valid=False
            if valid:
                report=json.loads(json.dumps(old['report']))
                report['usage']={'total_tokens':0,'cached':True}
                report['review_cache']={'hit':True,'source_report_path':str(path),
                                        'source_report_digest':old['report_digest']}
                if on_hit:on_hit(report['review_cache'])
                return report
            # Never overwrite a different full key on a shortened-name collision.
            collision=bool(old and old.get('key') not in {None,key})
            report=gate(**kwargs)
            if (report.get('classification') in {'pass','borderline','hard_fail'}
                    and report.get('raw') and not report.get('error') and not collision):
                try:
                    write(path,{'key':key,'created_epoch':time.time(),'report':report,
                                'report_digest':digest(report)})
                except (ValueError,OSError):
                    pass
            return report
    return run


def _identity(candidate,job,validation):
    from assets import canonicalize, validator
    from tools.blender import candidate_exec
    from state import manifest_inspector, scene_manifest
    return {'revision':1,'candidate_revision':job.revision,'asset_id':job.asset_id,'candidate_sha256':file_digest(candidate),
        'constraints':digest(job.constraints.model_dump(mode='json')),
        'validation':digest(validation.model_dump(mode='json')),
        'policy':[file_digest(canonicalize.__file__),file_digest(candidate_exec.__file__),file_digest(validator.__file__),
                  file_digest(manifest_inspector.__file__),file_digest(scene_manifest.__file__),file_digest(__file__),
                  file_digest(Path(__file__).resolve().parents[2] / 'creator/generation/finalization.py')]}


def write_canonical_receipt(candidate,job,validation):
    if not validation.ok:
        raise ValueError('Cannot record a canonical revision with failed validation')
    record=_identity(candidate,job,validation)
    record['record_digest']=digest(record)
    write(Path(candidate).parent/'canonical.json',record)


def canonical_receipt_current(candidate,job,validation):
    if validation is None or not validation.ok:
        return False
    try:
        record=read(Path(candidate).parent/'canonical.json',{})
        return (record.get('record_digest')==digest({k:v for k,v in record.items() if k!='record_digest'})
                and {k:v for k,v in record.items() if k!='record_digest'}==_identity(candidate,job,validation))
    except (OSError,ValueError,TypeError,KeyError):
        return False


def task_signature(job):
    return digest({'asset_id':job.asset_id,'description':job.description,
        'revision':job.revision,'constraints':job.constraints.model_dump(mode='json'),
        'references':[(r.uri,file_digest(r.uri)) for r in job.reference_images]})


def record_failure(job_dir,job,source,receipt):
    if not receipt:return  # No proof of a request outcome; do not invent recovery.
    source=Path(source).resolve()
    write(Path(job_dir)/'generator/review_failure.json',{
        'task_signature':task_signature(job),'source_path':str(source),
        'source_sha256':file_digest(source),'request':receipt,'recorded_at':time.time()})


def recovery_card(job_dir,job):
    folder=Path(job_dir);failure=read(folder/'generator/review_failure.json',{})
    if not failure:return None
    requested=read(folder/'generator/review_resume.json',{})
    receipt=failure.get('request',{})
    reason='known_terminal_timeout'
    allowed=job.status=='FAILED_RETRYABLE' and job.error_code=='E_FAST_VERIFY'
    if not allowed:reason='job_not_failed_review'
    known_unsent=receipt.get('request_delivery')=='not_sent' and receipt.get('unknown_outcome') is False
    if not (receipt.get('terminal_upstream_timeout') or known_unsent) or receipt.get('unknown_outcome',True):
        reason='request_outcome_unknown';allowed=False
    elif int(requested.get('attempts',0))>=1:
        reason='review_resume_budget_exhausted';allowed=False
    else:
        if known_unsent:reason='known_not_sent'
        path=Path(failure.get('source_path',''))
        try:
            path.resolve().relative_to(folder.resolve())
            valid=path.is_file() and file_digest(path)==failure.get('source_sha256') and task_signature(job)==failure.get('task_signature')
        except (ValueError,OSError):valid=False
        if not valid:reason='retained_evidence_changed';allowed=False
    return {'allowed':allowed,'action':'resume' if allowed else 'wait' if job.status in ('QUEUED','RUNNING') else 'inspect_original_request',
            'reason':reason,'review_only':True,'new_generation_requests':0,
            'attempts_remaining':max(0,1-int(requested.get('attempts',0)))}


def request_resume(job_dir,job):
    card=recovery_card(job_dir,job)
    if not card or not card['allowed']:
        raise ValueError('E_CREATOR_REVIEW_RECOVERY_BLOCKED: '+(card or {}).get('reason','no_terminal_review_receipt'))
    write(Path(job_dir)/'generator/review_resume.json',{'attempts':1,'review_only':True,
          'requested_at':time.time(),'deadline_epoch':time.time()+min(600,job.budget.deadline_seconds),
          'request_id':read(Path(job_dir)/'generator/review_failure.json')['request']['request_id']})
    return card
