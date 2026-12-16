"""Event-driven, once-per-reviewed-batch publication; no inference or generation."""
import hashlib
import json
import threading
import time
from .storage import locked, read, write
from .creator_stage_queues import PROTOCOL

_threads = {}
_guard = threading.Lock()


def signature(rows):
    data = [[r.get(k) for k in ('asset_id','job_id','candidate_revision','delivery_decision')]+[(r.get('published') or {}).get('version_id')] for r in rows]
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def terminal(record, rows):
    return (record.get('scheduling_protocol') == PROTOCOL and record.get('submission_complete')
            and len(rows) == len(record.get('specs', []))
            and all(r.get('status') not in {'CREATED','QUEUED','LEASED','RUNNING','REVISION_QUEUED','UNAVAILABLE'} for r in rows))


def state(folder, rows):
    value = read(folder/'batch_publication.json', {})
    if value.get('status') in ('completed','partial','blocked') and value.get('signature') != signature(rows):
        return {}
    return value


def request(batches, run_id, record, rows):
    if not terminal(record, rows):return
    folder = batches.folder(run_id,record['batch_id'])
    if state(folder, rows).get('status') in ('completed','partial','blocked'):return
    key = str(folder.resolve())
    def work():
        try:
            with locked(folder/'batch_publication.lock',timeout=0):
                current = read(folder/'batch.json', {})
                p = batches.service.paths(run_id)
                current_rows = [batches._item(p, i) for i in current.get('items', [])]
                if not terminal(current,current_rows):return
                if state(folder,current_rows).get('status') in ('completed','partial','blocked'):return
                write(folder/'batch_publication.json',{'status':'publishing','signature':signature(current_rows),'started_at':time.time()})
                errors=[]
                for row in current_rows:
                    if row.get('delivery_policy')=='binary_v1' and row.get('delivery_decision')=='keep' and row['status'] in {'REVIEW_READY','PUBLISHING','ACCEPTED'}:
                        try:
                            result=batches.service.specialists.manage(p,'accept',row['job_id'],batches.service.engine,
                                acceptance_source='creator_binary_keep')
                            if not result.get('ok'):errors.append({'asset_id':row['asset_id'],'error':'publication_incomplete'})
                        except Exception as exc:errors.append({'asset_id':row['asset_id'],'error_type':type(exc).__name__})
                # Refresh full private rows before preparing packages; this call
                # sees this live finalizer and never recursively starts another.
                result=batches.get(run_id,record['batch_id'],False,0)
                from .asset_package import deliver_batch
                delivered=deliver_batch(batches.service,run_id,result)
                delivered['publication_exceptions']=errors
                write(folder/'package_receipt.json',delivered)
                current_rows=[batches._item(p,i) for i in current['items']]
                partial=bool(errors or delivered.get('asset_package',{}).get('blocked_count'))
                write(folder/'batch_publication.json',{'status':'partial' if partial else 'completed',
                      'signature':signature(current_rows),'finished_at':time.time(),'errors':errors})
        except TimeoutError:
            return  # Another process owns the original finalizer.
        except Exception as exc:
            try:
                latest=read(folder/'batch.json',{})
                failed_rows=[batches._item(batches.service.paths(run_id),i) for i in latest.get('items',[])]
            except Exception:failed_rows=rows
            write(folder/'batch_publication.json',{'status':'blocked','signature':signature(failed_rows),
                  'error_type':type(exc).__name__,'reason':'Retained assets require local publication recovery; do not regenerate.'})
    with _guard:
        thread=_threads.get(key)
        if thread and thread.is_alive():return
        thread=threading.Thread(target=work,name='creator-batch-publish',daemon=True)
        _threads[key]=thread;thread.start()


def attach_package(folder,result):
    publication=read(folder/'batch_publication.json',{})
    if publication.get('status') not in ('completed','partial'):return result
    cached=read(folder/'package_receipt.json',{})
    return {**result,**{k:cached[k] for k in ('asset_package','contact_sheet_paths','handoff_status','scene_imported','next','publication_exceptions') if k in cached}}
