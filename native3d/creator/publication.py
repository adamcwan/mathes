"""Publish reviewed asset revisions and completed batches."""

from contextlib import contextmanager, ExitStack
from functools import wraps
import os
import time
import uuid
import hashlib
import json
import threading
from pathlib import Path

from native3d.creator.local import TrackedProcesses, _publication, process_identity, process_running
from native3d.runtime.storage import locked, read, write
from native3d.creator.queues import PROTOCOL


class PublicationBlocked(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _stopped_state(row, revision, *, publishing):
    if not row:
        return ({'state': 'blocked', 'error_code': 'E_PUBLICATION_STATE_UNKNOWN'} if publishing
                else {'state': 'not_started', 'error_code': None})
    if (row.get('schema_version') != 1 or type(row.get('attempts')) is not int or row['attempts'] < 0
            or not isinstance(row.get('children'), list) or type(row.get('spawn_pending')) is not bool):
        return {'state': 'blocked', 'error_code': 'E_PUBLICATION_STATE_UNKNOWN'}
    if row['spawn_pending']:
        return {'state': 'blocked', 'error_code': 'E_PUBLICATION_STATE_UNKNOWN'}
    try:
        if any(not isinstance(c,dict) or type(c.get('completed')) is not bool for c in row['children']):
            return {'state': 'blocked', 'error_code': 'E_PUBLICATION_STATE_UNKNOWN'}
        children = [False if c.get('completed') else process_running(c) for c in row['children']]
    except (KeyError, TypeError, ValueError):
        return {'state': 'blocked', 'error_code': 'E_PUBLICATION_STATE_UNKNOWN'}
    if any(value is True for value in children):
        return {'state': 'running', 'error_code': 'E_PUBLICATION_CHILD_RUNNING'}
    if any(value is None for value in children):
        return {'state': 'blocked', 'error_code': 'E_PUBLICATION_STATE_UNKNOWN'}
    if row.get('revision') != revision:
        return ({'state': 'blocked', 'error_code': 'E_PUBLICATION_REVISION_CHANGED'} if publishing
                else {'state': 'not_started', 'error_code': None})
    if row['attempts'] >= 2:
        return {'state': 'blocked', 'error_code': 'E_PUBLICATION_RETRY_EXHAUSTED'}
    return {'state': 'recoverable', 'error_code': None}


def publication_state(directory, revision, *, publishing=True):
    """Read-only probe. The actual accept operation rechecks under its own lock."""
    directory = Path(directory)
    with ExitStack() as stack:
        try:
            stack.enter_context(locked(directory / 'publication.lock', timeout=0))
        except TimeoutError:
            return {'state': 'running', 'error_code': None}
        try:
            with locked(directory / 'publication_state.lock', timeout=2):
                return _stopped_state(read(directory / 'publication.json'), revision, publishing=publishing)
        except (OSError, ValueError, TimeoutError):
            return {'state': 'blocked', 'error_code': 'E_PUBLICATION_STATE_UNKNOWN'}


class PublicationOperation(TrackedProcesses):
    def __init__(self, directory, revision):
        self.directory, self.revision = Path(directory), revision
        self.path = self.directory / 'publication.json'
        self.state_lock = self.directory / 'publication_state.lock'
        self.operation_id = uuid.uuid4().hex

    def update(self, fn):
        with locked(self.state_lock, timeout=10):
            row = read(self.path)
            if not row or row.get('operation_id') != self.operation_id:
                raise PublicationBlocked('E_PUBLICATION_STATE_UNKNOWN', 'Publication ownership changed; retain the candidate')
            fn(row)
            row['updated_at'] = time.time()
            write(self.path, row)

    def processing(self):
        def start(row):
            if row['status'] == 'processing':
                return
            if row['attempts'] >= 2:
                raise PublicationBlocked('E_PUBLICATION_RETRY_EXHAUSTED', 'Local publication recovery exhausted; retain the mesh for engineering recovery')
            row.update(attempts=row['attempts'] + 1, status='processing')
        self.update(start)

    @contextmanager
    def hold(self, *, publishing=False):
        with ExitStack() as stack:
            try:
                stack.enter_context(locked(self.directory / 'publication.lock', timeout=0))
            except TimeoutError as exc:
                raise PublicationBlocked('E_PUBLICATION_RUNNING', 'The original publication is running; await the same batch') from exc
            with locked(self.state_lock, timeout=10):
                old = read(self.path)
                state = _stopped_state(old, self.revision, publishing=publishing)
                if state['state'] not in ('not_started', 'recoverable'):
                    raise PublicationBlocked(state['error_code'] or 'E_PUBLICATION_RUNNING',
                                             'Publication is running or cannot be safely recovered; retain the original candidate')
                attempts = old['attempts'] if old and old.get('revision') == self.revision else 0
                history = (old.get('history', []) + [{k:v for k,v in old.items() if k!='history'}]) if old else []
                write(self.path, {'schema_version': 1, 'operation_id': self.operation_id,
                    'revision': self.revision, 'attempts': attempts, 'status': 'validating',
                    'owner': {'pid': os.getpid(), 'birth': process_identity(os.getpid())},
                    'children': [], 'spawn_pending': False, 'history': history, 'updated_at': time.time()})
            token = _publication.set(self)
            try:
                yield self
            except BaseException as exc:
                self.update(lambda row: row.update(status='failed', error_type=type(exc).__name__))
                raise
            else:
                self.update(lambda row: row.update(status='succeeded'))
            finally:
                _publication.reset(token)


def begin_processing():
    operation = _publication.get()
    if operation is not None:
        operation.processing()


def with_publication_guard(fn):
    @wraps(fn)
    def run(self, **kwargs):
        # Opt-in candidate only. Legacy behavior stays available explicitly.
        if kwargs.get('action') != 'accept' or not getattr(self, 'trusted_canonical_receipts', False):
            return fn(self, **kwargs)
        job_id = kwargs.get('job_id')
        if not job_id or not self.store.exists(job_id):
            return fn(self, **kwargs)
        from state.tool_result import ToolFailure
        job = self.store.load(job_id)
        if job.status == 'PUBLISHED':
            return self._result_from_job(tool='manage_asset', summary='Original revision already published', job=job)
        operation = PublicationOperation(self.store.job_dir(job_id), job.revision)
        try:
            with operation.hold(publishing=job.status == 'PUBLISHING'):
                # Recheck after acquiring ownership: another caller may have finished.
                job = self.store.load(job_id)
                if job.status == 'PUBLISHED':
                    return self._result_from_job(tool='manage_asset', summary='Original revision already published', job=job)
                if job.revision != operation.revision:
                    raise PublicationBlocked('E_PUBLICATION_REVISION_CHANGED', 'Candidate changed before publication; inspect the current revision')
                return fn(self, **kwargs)
        except PublicationBlocked as exc:
            raise ToolFailure.of(exc.code, str(exc)) from exc
    return run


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
                from native3d.creator.package import deliver_batch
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
