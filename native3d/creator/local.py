"""Shared local compute slots, distinct from durable remote generation quotas.

Only a proved dead owner AND proved finished children permit crash recovery.
An interrupted spawn is ambiguous and deliberately cannot expire into capacity.
"""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from functools import wraps
import os
from pathlib import Path
import subprocess
import time
import threading
import uuid

from native3d.runtime.storage import locked, read, write

_lease = ContextVar('native3d_creator_local_lease', default=None)
_pool = ContextVar('native3d_creator_local_pool', default=None)
_publication = ContextVar('native3d_creator_publication', default=None)
_metadata_guards = {}
_metadata_guards_lock = threading.Lock()


class LocalMetadataBusy(TimeoutError):
    """No metadata mutation has started; retrying acquisition is safe."""


def _metadata_guard(path):
    # Include PID so a forked child never inherits a held parent's mutex.
    key=(os.getpid(),os.path.normcase(str(Path(path).resolve())))
    with _metadata_guards_lock:
        return _metadata_guards.setdefault(key,threading.Lock())


def with_scheduler_local_pool(fn):
    """Include unguarded inspection/export subprocesses in the same machine cap."""
    @wraps(fn)
    def run(self, *args, **kwargs):
        token = _pool.set(getattr(getattr(self, 'scheduler', None), 'local_compute_pool', None))
        try:
            return fn(self, *args, **kwargs)
        finally:
            _pool.reset(token)
    return run


def process_identity(pid):
    """Return birth identity, False for a dead PID, None when not knowable."""
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4)]
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False if ctypes.get_last_error() == 87 else None
        try:
            exit_code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return None
            if exit_code.value != 259:
                return False
            values = [wintypes.FILETIME() for _ in range(4)]
            if not kernel.GetProcessTimes(handle, *[ctypes.byref(v) for v in values]):
                return None
            born = values[0]
            return str((born.dwHighDateTime << 32) | born.dwLowDateTime)
        finally:
            kernel.CloseHandle(handle)
    try:
        stat = Path('/proc') / str(int(pid)) / 'stat'
        fields = stat.read_text().rpartition(')')[2].split()
        return False if fields[0] == 'Z' else fields[19]
    except FileNotFoundError:
        return False
    except (OSError, IndexError):
        return None


def process_running(record):
    birth = process_identity(record['pid'])
    if birth is False:
        return False
    if birth is None or record.get('birth') is None:
        return None
    return birth == record['birth']


class LocalComputePool:
    def __init__(self, root, capacity, *, allow_idle_resize=False):
        self.allow_idle_resize = allow_idle_resize
        if isinstance(capacity, bool) or not isinstance(capacity, int) or not 1 <= capacity <= 32:
            raise ValueError('Local Creator capacity must be an integer between 1 and 32')
        self.root, self.capacity = Path(root), capacity
        self.path, self.lock = self.root / 'local.json', self.root / 'local.lock'

    def _state(self):
        state = read(self.path, {'capacity': self.capacity, 'leases': {}})
        # Concurrent profiles must not each choose a different machine limit.
        if self.allow_idle_resize and state['capacity'] != self.capacity and not state['leases']:
            state['capacity'] = self.capacity
        if state['capacity'] != self.capacity:
            raise ValueError('E_CREATOR_LOCAL_CONFIG: shared local capacity differs; use one machine configuration')
        return state

    @contextmanager
    def metadata(self, timeout=10):
        # Local threads must not all spin on the Windows byte-range lock.
        # Child registration/completion otherwise competes with every waiting
        # pipeline and can time out despite resource capacity being available.
        guard=_metadata_guard(self.lock);until=time.monotonic()+max(0,timeout)
        if not guard.acquire(timeout=max(0,timeout)):
            raise LocalMetadataBusy('E_CREATOR_RESOURCE_WAIT: local metadata is busy')
        try:
            with ExitStack() as stack:
                try:stack.enter_context(locked(self.lock,timeout=max(0,until-time.monotonic())))
                except TimeoutError as exc:
                    raise LocalMetadataBusy('E_CREATOR_RESOURCE_WAIT: shared local metadata is busy') from exc
                yield
        finally:guard.release()

    @staticmethod
    def _reclaimable(row):
        return (not row.get('spawn_pending') and process_running(row['owner']) is False
                and all(c.get('completed') or process_running(c) is False for c in row['children']))

    @contextmanager
    def slot(self, timeout=120):
        if _lease.get() is not None:
            raise RuntimeError('E_CREATOR_LOCAL_NESTED: local compute slots must not nest')
        until = time.monotonic() + max(0, timeout)
        key = uuid.uuid4().hex
        while True:
            try:
                with self.metadata(timeout=max(.1, min(5, until-time.monotonic()))):
                    state = self._state()
                    old_count = len(state['leases'])
                    state['leases'] = {k:v for k,v in state['leases'].items() if not self._reclaimable(v)}
                    if len(state['leases']) < self.capacity:
                        state['leases'][key] = {'owner': {'pid': os.getpid(), 'birth': process_identity(os.getpid())},
                                                'children': [], 'spawn_pending': False, 'acquired_at': time.time()}
                        write(self.path, state)
                        break
                    if len(state['leases']) != old_count:
                        write(self.path, state)
            except LocalMetadataBusy:
                # A short lock-observation timeout is not the resource deadline.
                # Only acquisition is retried; no child/process/write is replayed.
                pass
            if time.monotonic() >= until:
                raise TimeoutError('E_CREATOR_RESOURCE_WAIT: shared local compute capacity unavailable')
            time.sleep(min(.05, max(0, until-time.monotonic())))
        lease = _LocalLease(self, key)
        token = _lease.set(lease)
        try:
            yield lease
        finally:
            _lease.reset(token)
            with self.metadata(timeout=10):
                state = self._state()
                row = state['leases'].get(key)
                if row and not row['spawn_pending'] and all(c.get('completed') or process_running(c) is False for c in row['children']):
                    state['leases'].pop(key)
                write(self.path, state)


class TrackedProcesses:
    """Write-ahead child registration; subclasses provide durable row updates."""
    def spawn(self, args, kwargs):
        self.update(lambda row: row.update(spawn_pending=True))
        # A crash after Popen but before registration remains spawn_pending;
        # no dead-PID heuristic can safely guess whether a child was created.
        try:
            process = subprocess.Popen(*args, **kwargs)
        except BaseException:
            self.update(lambda row: row.update(spawn_pending=False))
            raise
        child = {'pid': process.pid, 'birth': process_identity(process.pid), 'completed': False}
        try:
            self.update(lambda row: (row['children'].append(child), row.update(spawn_pending=False)))
        except BaseException:
            process.kill()
            process.wait()
            raise
        return process

    def completed(self, process):
        def mark(row):
            for c in row['children']:
                if c['pid'] == process.pid and not c['completed']:
                    c['completed'] = True
        self.update(mark)


class _LocalLease(TrackedProcesses):
    def __init__(self, pool, key):
        self.pool, self.key = pool, key

    def update(self, fn):
        with self.pool.metadata(timeout=10):
            state = self.pool._state()
            fn(state['leases'][self.key])
            write(self.pool.path, state)


class _ProcessObservers(TrackedProcesses):
    def __init__(self, *observers):
        self.observers = observers

    def update(self, fn):
        for observer in self.observers:
            observer.update(fn)


def managed_run(*popenargs, input=None, capture_output=False, timeout=None, check=False, **kwargs):
    """subprocess.run semantics, with shared capacity and publication tracking."""
    lease = _lease.get()
    if lease is None:
        pool = _pool.get()
        if pool is not None:
            with pool.slot(timeout=120):
                return managed_run(*popenargs, input=input, capture_output=capture_output,
                                   timeout=timeout, check=check, **kwargs)
    publication = _publication.get()
    if publication is not None:
        lease = _ProcessObservers(lease, publication) if lease is not None else publication
    if lease is None:
        return subprocess.run(*popenargs, input=input, capture_output=capture_output,
                              timeout=timeout, check=check, **kwargs)
    if input is not None:
        if kwargs.get('stdin') is not None:
            raise ValueError('stdin and input arguments may not both be used')
        kwargs['stdin'] = subprocess.PIPE
    if capture_output:
        if kwargs.get('stdout') is not None or kwargs.get('stderr') is not None:
            raise ValueError('stdout and stderr arguments may not be used with capture_output')
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    process = lease.spawn(popenargs, kwargs)
    try:
        with process:
            try:
                stdout, stderr = process.communicate(input, timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                process.kill()
                exc.stdout, exc.stderr = process.communicate()
                raise
            except BaseException:
                process.kill()
                process.wait()
                raise
            if check and process.returncode:
                raise subprocess.CalledProcessError(process.returncode, process.args, output=stdout, stderr=stderr)
            return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
    finally:
        if process.poll() is not None:
            lease.completed(process)


def configured_local_pool(config):
    resources = config.get('creator_resources', {})
    if not resources.get('enabled') or 'local_blender_slots' not in resources:
        return None
    root = resources.get('local_state_root') or Path(__file__).resolve().parents[2] / 'runs/_creator_local'
    root = Path(root)
    if not root.is_absolute():
        root = Path(__file__).resolve().parents[2] / root
    return LocalComputePool(root, resources['local_blender_slots'], allow_idle_resize='mathes' in config)
