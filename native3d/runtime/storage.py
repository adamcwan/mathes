"""OS-released process locks, atomic metadata, and canonical run paths."""
from __future__ import annotations
import contextlib
import hashlib
import json
import os
import time
import uuid
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path: Path, default=None):
    # Windows atomic replacement can briefly deny a reader's open. Retry the
    # same local read only; no tool/provider action is retried by this helper.
    for attempt in range(7):
        try:return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default
        except PermissionError:
            if attempt==6:raise
            time.sleep(min(.005*2**attempt,.08))


def _durable_flush(stream):
    """Flush buffers before atomic publication; no suppression of disk errors.

    Use the Windows handle directly instead of CRT _commit/os.fsync. A closed
    descriptor or failed native flush still raises and leaves the old target.
    """
    stream.flush()
    if os.name != 'nt':
        os.fsync(stream.fileno())
        return
    import ctypes
    import msvcrt
    from ctypes import wintypes
    handle = msvcrt.get_osfhandle(stream.fileno())
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    flush = kernel.FlushFileBuffers
    flush.argtypes = [wintypes.HANDLE]
    flush.restype = wintypes.BOOL
    if not flush(wintypes.HANDLE(handle)):
        raise ctypes.WinError(ctypes.get_last_error())


def write(path: Path, value, *, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the atomic sibling short: long run/task/job paths plus the original
    # filename and a full UUID can exceed Windows MAX_PATH even for valid targets.
    tmp = path.with_name('.' + uuid.uuid4().hex[:12] + '.tmp')
    try:
        with tmp.open('w', encoding='utf-8') as f:
            if compact:
                f.write(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False))
            else:json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            _durable_flush(f)
        # Windows readers and antivirus can briefly hold a destination without
        # FILE_SHARE_DELETE. Retrying an atomic replacement is safe and bounded;
        # permanent permission failures still propagate, preserving old state.
        for attempt in range(9):
            try:
                os.replace(tmp, path);break
            except PermissionError:
                if attempt==8:raise
                time.sleep(min(.02*2**attempt,.25))
    finally:
        tmp.unlink(missing_ok=True)


def write_if_changed(path: Path, value, *, compact=False):
    """Skip unchanged projections; changed metadata retains atomic durable writes."""
    text = json.dumps(value, ensure_ascii=False, allow_nan=False,
                      **({'separators': (',', ':')} if compact else {'indent': 2}))
    try:
        if path.read_text(encoding='utf-8') == text: return False
    except FileNotFoundError: pass
    write(path, value, compact=compact)
    return True


@contextlib.contextmanager
def locked(path: Path, timeout=600):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        # Windows permits locking beyond EOF. Writing a placeholder before
        # acquiring the byte-range lock races with a concurrent holder and can
        # raise PermissionError; lock the empty file without writing instead.
        until = time.monotonic() + timeout
        while True:
            try:
                f.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= until:
                    raise TimeoutError(f'Lock timeout: {path}')
                time.sleep(.05)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


class RunPaths:
    directories = ('inputs','state','scene','checkpoints','scripts','perception',
                   'assets','asset_jobs','renders','verifications','memory/builder',
                   'memory/verifier','scratch','exports')

    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def ensure(self):
        for name in self.directories:
            (self.root / name).mkdir(parents=True, exist_ok=True)

    @property
    def state(self): return self.root / 'state/run.json'
    @property
    def scene(self): return self.root / 'scene/current.blend'
    @property
    def lock(self): return self.root / 'state/run.lock'
    def checkpoint(self, version): return self.root / f'checkpoints/v{version:06d}.blend'

    def artifact(self, path, version, kind, description='', *, verified_sha256=None):
        p = Path(path).resolve()
        p.relative_to(self.root)
        if not p.is_file(): raise FileNotFoundError(p)
        return {'artifact_id': hashlib.sha256(str(p).encode()).hexdigest()[:20],
                'path': str(p), 'kind': kind, 'scene_version': version,
                'description': description, 'sha256': verified_sha256 or digest(p)}
