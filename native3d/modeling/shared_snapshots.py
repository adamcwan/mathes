"""Request-scoped immutable scene leases; never a path/mtime-only content cache.

Only the service may issue a live lease. Serialized task receipts are audit data,
not authority: outside the issuing request consumers fall back to a full hash.
"""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import uuid
from native3d.runtime.storage import digest, write

PROTOCOL = 'shared_snapshot_v1'
_current = ContextVar('native3d_snapshot_session', default=None)
_sessions = {}
_lock = threading.RLock()


def enabled(config):
    return config.get('verification', {}).get('snapshot_mode', 'copy_v1') == 'shared_v1'


def current():
    return _current.get()


def stamp(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def inspector_fingerprint():
    root = Path(__file__).parent
    return fingerprint({n: digest(root/n) for n in ('blender.py', 'fast_inspect.py')})


@contextmanager
def read_lease(path):
    """Windows denies write/delete while Blender and other readers share the file."""
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                           wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        create.restype = wintypes.HANDLE
        close = kernel.CloseHandle
        close.argtypes = [wintypes.HANDLE]; close.restype = wintypes.BOOL
        handle = create(str(Path(path).resolve()), 0x80000000, 1, None, 3, 0x80, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try: yield
        finally: close(handle)
    else:
        import fcntl
        with Path(path).open('rb') as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
            try: yield
            finally: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class SnapshotSession:
    def __init__(self):
        self.id = uuid.uuid4().hex
        self.stack = ExitStack()
        self.refs = {}
        self.spans = []
        self.reuses = []
        self.started = time.monotonic()
        self.preparation_seconds = None

    @contextmanager
    def span(self, stage, **fields):
        start = time.monotonic()
        try: yield
        finally:
            self.spans.append(dict(stage=stage, start_seconds=start-self.started,
                                   elapsed_seconds=time.monotonic()-start, **fields))

    def validate(self, path, expected=None, version=None, manifest=None):
        path = Path(path).resolve(); key = str(path)
        with _lock:
            if key not in self.refs:
                self.stack.enter_context(read_lease(path))
                before = stamp(path)
                with self.span('immutable_hash', path=key, bytes=before[2]): checksum = digest(path)
                if before != stamp(path): raise ValueError('E_SNAPSHOT_CHANGED_WHILE_HASHING')
                self.refs[key] = dict(protocol=PROTOCOL, lease_id=self.id, path=key,
                    sha256=checksum, stamp=before, snapshot_id='S'+checksum, scene_version=version)
            ref = self.refs[key]
            if stamp(path) != ref['stamp'] or (expected and ref['sha256'] != expected):
                raise ValueError('E_CHECKPOINT_CHANGED: immutable snapshot was modified')
            if version is not None: ref['scene_version'] = version
            if manifest is not None: ref['manifest_sha256'] = fingerprint(manifest)
            return deepcopy(ref)

    def check_all(self):
        for path, ref in self.refs.items():
            if stamp(path) != ref['stamp'] or (os.name != 'nt' and digest(Path(path)) != ref['sha256']):
                raise ValueError('E_SNAPSHOT_CHANGED_DURING_VERIFICATION')

    def receipt(self):
        return dict(protocol=PROTOCOL, preparation_seconds=self.preparation_seconds,
                    snapshots=[{k:v for k,v in r.items() if k != 'lease_id'} for r in self.refs.values()],
                    spans=deepcopy(self.spans), reuses=deepcopy(self.reuses))


def trusted_ref(task, role='target'):
    """Only a live in-process lease can avoid a hash; threads share this registry."""
    ref = task.get('snapshot_refs', {}).get(role)
    if not ref: return None
    path = str(Path(task[role]).resolve())
    with _lock:
        session = _sessions.get(ref.get('lease_id'))
        if session is None: return None
        known = session.refs.get(path)
        if known is None or known != ref or stamp(path) != known['stamp']:
            raise ValueError('E_SNAPSHOT_REFERENCE_MISMATCH')
        session.reuses.append(dict(role=role, path=path))
        return deepcopy(known)


def scene_digest(task, role='target'):
    ref = trusted_ref(task, role)
    return ref['sha256'] if ref else digest(Path(task[role]))


def decorate_verify(fn):
    @wraps(fn)
    def wrapped(service, *args, **kwargs):
        if not enabled(getattr(service.specialists, 'config', {})):
            return fn(service, *args, **kwargs)
        session = SnapshotSession(); token = _current.set(session)
        with _lock: _sessions[session.id] = session
        try:
            result = fn(service, *args, **kwargs)
            session.check_all()
            report = result.get('report', {})
            timing = session.receipt()
            timing['endpoint_seconds'] = time.monotonic()-session.started
            report['service_timings'] = timing
            if report.get('verification_id'):
                folder = service.paths(result['run_id']).root/'verifications'/report['verification_id']
                write(folder/'snapshot_io.json', timing)
            return result
        finally:
            with _lock: _sessions.pop(session.id, None)
            session.stack.close(); _current.reset(token)
    return wrapped
