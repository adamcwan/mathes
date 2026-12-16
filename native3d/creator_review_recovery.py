"""One explicit review-only retry after a known terminal gateway timeout."""
import time
from pathlib import Path

from .creator_review_cache import digest, file_digest
from .storage import read, write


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
