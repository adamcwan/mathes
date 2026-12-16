"""Bounded recovery of the SAME qualified revision, never a generation retry.

An OS lock proves an operation is active. A released lock is insufficient after
parent death: registered children must be confirmed stopped, and an interrupted
spawn remains unknown. Journals are private engineering state, not model input.
"""
from contextlib import contextmanager, ExitStack
from functools import wraps
import os
from pathlib import Path
import time
import uuid

from .creator_local import TrackedProcesses, _publication, process_identity, process_running
from .storage import locked, read, write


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
