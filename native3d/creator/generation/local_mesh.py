"""Machine-wide FIFO GPU admission and one deadline for local mesh jobs.

The original GPU byte-range lock remains authoritative, including for older
workers. Queue state contains only live tickets, never scene/model history.
"""
from contextlib import contextmanager
from pathlib import Path
import math
import json
import os
import subprocess
import time
import uuid

from native3d.creator.local import process_identity, process_running, _metadata_guard, LocalMetadataBusy
from native3d.runtime.execution import remaining_timeout
from native3d.runtime.storage import locked, read, write
from native3d.runtime.execution import check_cancelled, pause


LOCAL_MESH_ERRORS = frozenset({
    'E_LOCAL_MESH_QUEUE_TIMEOUT', 'E_LOCAL_MESH_TIMEOUT',
    'E_LOCAL_MESH_FAILED', 'E_LOCAL_MESH_CANCELLED',
})


class LocalMeshFailure(RuntimeError):
    def __init__(self, code, message, stage):
        self.native3d_error_code = code
        self.stage = stage
        super().__init__(code + ': ' + message)


class MeshDeadline:
    def __init__(self, seconds):
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('Local mesh timeout_seconds must be positive and finite')
        self.started = time.monotonic()
        try:
            self.until = self.started + remaining_timeout(seconds)
        except TimeoutError as exc:
            raise LocalMeshFailure('E_LOCAL_MESH_QUEUE_TIMEOUT',
                'Creator deadline expired before local admission', 'queue') from exc

    def remaining(self, stage):
        try:
            check_cancelled()
        except InterruptedError as exc:
            raise LocalMeshFailure('E_LOCAL_MESH_CANCELLED', str(exc), stage) from exc
        seconds = self.until - time.monotonic()
        try:
            seconds = remaining_timeout(seconds)
        except TimeoutError:
            seconds = 0
        if seconds <= 0:
            code = 'E_LOCAL_MESH_QUEUE_TIMEOUT' if stage == 'queue' else 'E_LOCAL_MESH_TIMEOUT'
            error = LocalMeshFailure(code, 'Local mesh total deadline exhausted during ' + stage, stage)
            error.elapsed_at_failure = self.elapsed
            raise error
        return seconds

    @property
    def elapsed(self):
        return time.monotonic() - self.started


class GPULease:
    def __init__(self, queue, key, lane='active'):
        self.lane=lane
        self.queue, self.key = queue, key
        self.completion_proof = {}

    def update(self, **values):
        with self.queue.metadata(timeout=10):
            state = self.queue.state()
            if not state.get(self.lane) or state[self.lane]['id'] != self.key:
                raise RuntimeError('Local GPU lease identity changed')
            state[self.lane].update(values)
            write(self.queue.path, state)

    def spawn(self, command, **kwargs):
        # Detached stdin is mandatory: a pending MCP stdin read can otherwise
        # block CPython initialization on Windows while this lease holds GPU.
        kwargs['stdin'] = subprocess.DEVNULL
        try:
            self.update(stage='starting', spawn_pending=True)
        except BaseException:
            self.completion_proof = {'spawn_resolved':True,'child':None}
            raise  # No Popen has occurred.
        try:
            child = subprocess.Popen(command, **kwargs)
        except BaseException:
            self.completion_proof = {'spawn_resolved':True,'child':None}
            try:self.update(spawn_pending=False)
            except TimeoutError:pass  # Preserve spawn failure; marker resolves metadata later.
            raise
        try:
            self.update(stage='running', spawn_pending=False,
                        child={'pid': child.pid, 'birth': process_identity(child.pid)})
        except BaseException:
            stop_owned_child(child)
            self.completion_proof = {'spawn_resolved':True,
                'child':{'pid':child.pid,'birth':process_identity(child.pid)}}
            raise
        return child

    def release_persistent_worker(self, proof, child):
        """Detach a live CPU cache worker only after this lease's owned IPC ack."""
        if not isinstance(proof,dict) or proof.get('released') is not True or proof.get('lease_id')!=self.key or proof.get('pid')!=child.get('pid'):
            raise ValueError('Missing or stale GPU release acknowledgement')
        with self.queue.metadata(timeout=10):
            state=self.queue.state();row=state.get(self.lane)
            if not row or row['id']!=self.key or row.get('child')!=child or row.get('spawn_pending'):
                raise RuntimeError('GPU worker/lease identity changed')
            row.update(child=None,stage='cpu_cache_only',gpu_release_proof=proof)
            write(self.queue.path,state)


class LocalGPUQueue:
    def __init__(self, lock_path, capacity=None):
        self.capacity = int(capacity or os.environ.get('MATHES_GPU_SLOTS',1))
        if not 1 <= self.capacity <= 32:
            raise ValueError('GPU concurrency must be between 1 and 32')
        self.lanes = ['active']+['active_'+str(i) for i in range(1,self.capacity)]
        self.lock_path = Path(lock_path).resolve()
        self.path = self.lock_path.with_name(self.lock_path.name + '.queue.json')
        self.guard = self.lock_path.with_name(self.lock_path.name + '.queue.lock')

    @contextmanager
    def metadata(self, timeout=2):
        # Serialize local threads before touching the cross-process byte lock.
        mutex = _metadata_guard(self.guard)
        until = time.monotonic() + max(0, timeout)
        if not mutex.acquire(timeout=max(0, timeout)):
            raise LocalMetadataBusy('GPU queue metadata busy')
        try:
            from contextlib import ExitStack
            with ExitStack() as stack:
                try:
                    stack.enter_context(locked(self.guard, timeout=max(0, until-time.monotonic())))
                except TimeoutError as exc:
                    raise LocalMetadataBusy('GPU queue metadata busy') from exc
                yield
        finally:
            mutex.release()

    def finished(self, key):
        return self.path.parent / (self.path.name + '.finished') / (key + '.json')

    def state(self):
        return read(self.path, {'sequence': 0, 'waiting': [], 'active': None})

    def prune(self, state):
        # Attempt completion is independent of service PID liveness. This
        # tombstone is published without the contended queue metadata lock.
        state['waiting'] = [r for r in state['waiting'] if not self.finished(r['id']).exists()
                            and process_running(r['owner']) is not False]
        for lane in [k for k in state if k=='active' or k.startswith('active_')]:
            row = state.get(lane)
            if row:
                proof = read(self.finished(row['id']), {})
                if proof.get('spawn_resolved'):
                    row.update(spawn_pending=False, child=proof['child'])
            # A dead owner is not proof its inference child died. An interrupted
            # spawn with unknown identity is likewise retained, with bounded waits.
            if row and (self.finished(row['id']).exists() or row.get('released') or process_running(row['owner']) is False) and not row.get('spawn_pending'):
                if not row.get('child') or process_running(row['child']) is False:
                    state[lane] = None

    @contextmanager
    def slot(self, deadline, operation):
        key = uuid.uuid4().hex
        acquired = None
        lease = None
        lane = None
        try:
            enqueued = False
            while not enqueued:
                try:
                    with self.metadata(min(2, deadline.remaining('queue'))):
                        state = self.state()
                        self.prune(state)
                        state['sequence'] += 1
                        state['waiting'].append({'id': key, 'sequence': state['sequence'],
                            'operation': operation, 'queued_epoch': time.time(),
                            'owner': {'pid': os.getpid(), 'birth': process_identity(os.getpid())}})
                        write(self.path, state)
                        enqueued = True
                except LocalMetadataBusy:
                    deadline.remaining('queue')
            while acquired is None:
                left = deadline.remaining('queue')
                try:
                    manager = self.metadata(min(2, left))
                    manager.__enter__()
                except LocalMetadataBusy:
                    deadline.remaining('queue')
                    continue
                try:
                    state = self.state()
                    before = json.dumps(state, sort_keys=True)
                    self.prune(state)
                    first = state['waiting'][0] if state['waiting'] else None
                    busy=sum(bool(v) for k,v in state.items() if k=='active' or k.startswith('active_'))
                    if busy < self.capacity and first and first['id'] == key:
                        lane=next(k for k in self.lanes if not state.get(k))
                        lock=self.lock_path if lane=='active' else self.lock_path.with_name(self.lock_path.name+'.'+lane)
                        candidate = locked(lock, timeout=0)
                        try:
                            candidate.__enter__()
                        except TimeoutError:
                            pass  # An older/non-queued worker still owns GPU.
                        else:
                            acquired = candidate
                            state[lane] = {**state['waiting'].pop(0),
                                'stage': 'admitted', 'acquired_epoch': time.time(),
                                'spawn_pending': False, 'child': None}
                    if json.dumps(state, sort_keys=True) != before:
                        write(self.path, state)
                finally:
                    manager.__exit__(None, None, None)
                if acquired is None:
                    try:
                        pause(min(.05, deadline.remaining('queue')))
                    except InterruptedError as exc:
                        raise LocalMeshFailure('E_LOCAL_MESH_CANCELLED', str(exc), 'queue') from exc
            deadline.remaining('queue')
            lease = GPULease(self, key, lane)
            yield lease
        except TimeoutError as exc:
            raise LocalMeshFailure('E_LOCAL_MESH_QUEUE_TIMEOUT', str(exc), 'queue') from exc
        finally:
            try:
                # Publish before cleanup; a failed cleanup must neither strand
                # a waiter nor replace the primary failure with TimeoutError.
                write(self.finished(key), {'id': key, 'operation': operation, 'finished_epoch': time.time(),
                                          **(lease.completion_proof if lease else {})})
                with self.metadata():
                    state = self.state()
                    self.prune(state)
                    state['waiting'] = [r for r in state['waiting'] if r['id'] != key]
                    if state.get(lane) and state[lane]['id'] == key:
                        row = state[lane]
                        if not row.get('spawn_pending') and (not row.get('child') or process_running(row['child']) is False):
                            state[lane] = None
                        else:
                            row['released'] = True
                    write(self.path, state)
                self.finished(key).unlink(missing_ok=True)
            except TimeoutError:
                pass  # Next metadata owner reaps the durable finished ticket.
            finally:
                if acquired is not None:
                    acquired.__exit__(None, None, None)


def stop_owned_child(child):
    """Stop this job's process tree and wait before releasing its GPU lease."""
    if child.poll() is not None:
        return
    if os.name == 'nt':
        result = subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=10,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode and child.poll() is None:
            raise RuntimeError('Unable to stop owned mesh process tree')
    else:
        import signal
        os.killpg(child.pid, signal.SIGKILL)
    child.wait(timeout=5)


def wait_owned_child(child, deadline):
    try:
        while child.poll() is None:
            seconds = deadline.remaining('execution')
            try:
                child.wait(timeout=min(.1, seconds))
            except subprocess.TimeoutExpired:
                pass
        deadline.remaining('execution')
    except BaseException:
        stop_owned_child(child)
        raise
