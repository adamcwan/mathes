"""Bounded cache preflight. The child uses only the Python standard library."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROTOCOL = 'compact_geometry3d_v1'


class CachePreparationError(RuntimeError):
    def __init__(self, code, message, diagnostics=None):
        super().__init__(message)
        self.code = code
        self.diagnostics = diagnostics or {}


def _event(stage, **fields):
    print(json.dumps({'stage': stage, **fields}), file=sys.stderr, flush=True)


def _stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _digest(path):
    before = _stamp(path)
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    if before != _stamp(path):
        raise ValueError('Input changed while hashing: ' + str(path))
    return h.hexdigest()


def signature(task, request, config=None):
    started = time.perf_counter()
    _event('signature_started')
    files = [('target', Path(task['target'])), ('reference_image', Path(task['reference_image']))]
    reference = request.get('reference', {})
    for key in ('geometry_path', 'sam3d_path', 'camera_path'):
        if reference.get(key): files.append(('reference.'+key, Path(reference[key])))
    if reference.get('sam3d_path'):
        _event('read_sam_manifest')
        data = json.loads(Path(reference['sam3d_path']).read_text('utf-8'))
        files.extend(('sam3d.'+str(i)+'.'+str(k), Path(n['raw_pose_ref']))
                     for i,j in enumerate(data.get('jobs', [])) for k,n in enumerate(j.get('nodes', [])))
    code = Path(__file__).resolve().parent
    # Cache keys retain the original measurement roles across module moves.
    files.extend([
        ('code.geometry_cache.py', Path(__file__).with_name('cache.py')),
        ('code.geometry_bridge.py', Path(__file__).with_name('bridge.py')),
        ('code.geometry_fronts.py', Path(__file__).with_name('evidence.py')),
        ('code.geometry_evidence.py', Path(__file__).with_name('evidence.py')),
        ('code.geometry_registration.py', Path(__file__).with_name('registration.py')),
        ('code.geometry_current_blender.py', Path(__file__).with_name('current_blender.py')),
        ('code.geometry_raster_blender.py', Path(__file__).with_name('raster_blender.py')),
        ('code.geometry_screen_depth.py', Path(__file__).with_name('screen_depth.py')),
        ('code.reference_bricks.py', Path(__file__).resolve().parents[2] / 'perception/reference_bricks.py'),
    ])
    # A path calculation must not import reference_bricks/SciPy in a worker.
    stack = code.parents[2] / 'backends/vision'
    files.append(('code.camera_fit.py', stack / 'pipeline/camera_fit.py'))
    hashes = []; content_by_path = {}; read_hashes = {}
    for role,path in files:
        tick = time.perf_counter()
        _event('hash_file_started', path=str(path))
        absolute = str(path.resolve())
        if absolute not in read_hashes:
            verified=task.get('_parent_verified_scene') if role=='target' else None
            if verified:
                # Internal stdin handoff only. The parent validates a live lease;
                # the worker does not accept frozen audit receipts as authority.
                if str(path.resolve())!=verified['path'] or list(_stamp(path))!=verified['stamp']:
                    raise ValueError('E_SNAPSHOT_WORKER_SOURCE_MISMATCH')
                read_hashes[absolute]=verified['sha256']
            else:read_hashes[absolute] = _digest(path)
        checksum = read_hashes[absolute]
        hashes.append((role, checksum))
        content_by_path[str(path)] = checksum
        content_by_path[absolute] = checksum
        _event('hash_file_completed', path=str(path), seconds=time.perf_counter()-tick,
               bytes=path.stat().st_size)
    _event('serialize_metadata_started')
    tick = time.perf_counter()
    manifest = task.get('manifest', {})
    def content_refs(value):
        if isinstance(value,str) and value in content_by_path:return {'content_sha256':content_by_path[value]}
        if isinstance(value,list):return [content_refs(v) for v in value]
        if isinstance(value,dict):return {k:content_refs(v) for k,v in value.items()}
        return value
    payload = {'protocol': PROTOCOL, 'cache_key_revision': 'content_roles_v2',
               'request': content_refs(request), 'config': config or {}, 'bindings': task.get('asset_bindings', []),
               'cameras': manifest.get('cameras', {}),
               'transforms': {n:o.get('matrix_world') for n,o in manifest.get('objects', {}).items()},
               'files': hashes}
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode('utf-8')
    key = hashlib.sha256(encoded).hexdigest()
    _event('serialize_metadata_completed', seconds=time.perf_counter()-tick, bytes=len(encoded))
    return key, {'signature_seconds': time.perf_counter()-started,
                 'scene_sha256': hashes[0][1], 'file_count': len(hashes)}


@contextmanager
def _worker_lock(path, timeout):
    until = time.monotonic() + timeout
    with path.open('a+b') as stream:
        while True:
            try:
                stream.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= until: raise TimeoutError('Geometry cache is busy')
                time.sleep(.05)
        try: yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def worker(payload):
    task, request, config = payload['task'], payload['request'], payload.get('config') or {}
    key, timings = signature(task, request, config)
    _event('cache_directory_started')
    root = Path(task['run_root']) / 'state/geometry3d_cache' / key
    root.mkdir(parents=True, exist_ok=True)
    tick = time.perf_counter()
    _event('cache_validation_started')
    cached = None
    with _worker_lock(root/'cache.lock', float(config.get('cache_lock_timeout_seconds', 2))):
        receipt = root/'receipt.json'
        if receipt.is_file():
            try:
                entries = json.loads(receipt.read_text('utf-8')).get('artifacts', [])
                branch = root/'branch.json'
                paths = [Path(p).resolve() for p,h in entries]
                valid = bool(entries) and branch.resolve() in paths
                valid = valid and all(p.is_relative_to(root.resolve()) for p in paths)
                if valid and all(p.is_file() and _digest(p)==h for (name,h),p in zip(entries,paths)):
                    cached = json.loads(branch.read_text('utf-8'))
            except (OSError, ValueError, TypeError, KeyError):
                cached = None  # Corrupt/incomplete receipts are misses, never passes.
    timings['cache_validation_seconds'] = time.perf_counter()-tick
    _event('cache_validation_completed', seconds=timings['cache_validation_seconds'], cache_hit=cached is not None)
    return {'key': key, 'root': str(root), 'timings': timings, 'cached_result': cached}


def _worker_command():
    # Use the real interpreter rather than the Windows venv redirector: killing
    # this PID must kill the worker itself, not leave a redirected child alive.
    return [getattr(sys, '_base_executable', None) or sys.executable,
            '-I', '-S', str(Path(__file__).resolve()), '--worker']


def preflight(task, request, config=None):
    started = time.perf_counter()
    config = config or {}
    timeout = max(.05, float(config.get('signature_timeout_seconds', 10)))
    if task.get('execution_deadline_epoch') is not None:
        timeout = min(timeout, task['execution_deadline_epoch']-time.time())
    if timeout <= 0:
        raise CachePreparationError('cache_deadline', 'No time remains for 3D cache preparation.')
    manifest = task.get('manifest', {})
    small = {k:task[k] for k in ('target','reference_image','run_root')}
    from native3d.modeling.shared_snapshots import trusted_ref
    verified=trusted_ref(task)
    if verified:small['_parent_verified_scene']={k:verified[k] for k in ('path','sha256','stamp')}
    small.update(asset_bindings=task.get('asset_bindings', []),
                 manifest={'cameras':manifest.get('cameras', {}),
                           'objects':{n:{'matrix_world':o.get('matrix_world')}
                                      for n,o in manifest.get('objects', {}).items()}})
    encoded = json.dumps({'task':small,'request':request,'config':config}, allow_nan=False).encode('utf-8')
    transport_seconds = time.perf_counter()-started
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    with subprocess.Popen(_worker_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, creationflags=flags) as process:
        budget = max(.001, timeout-(time.perf_counter()-started))
        try:
            output, trace = process.communicate(encoded, timeout=budget)
        except subprocess.TimeoutExpired:
            process.kill()
            output, trace = process.communicate()
            raise CachePreparationError('cache_timeout', '3D cache preparation exceeded its time budget; worker stopped.',
                {'elapsed_seconds':time.perf_counter()-started, 'worker_pid':process.pid,
                 'worker_stopped':process.poll() is not None, 'trace':trace.decode('utf-8', errors='replace')})
        diagnostics={'elapsed_seconds':time.perf_counter()-started, 'worker_pid':process.pid,
                     'worker_stopped':process.poll() is not None, 'trace':trace.decode('utf-8', errors='replace')}
        if process.returncode:
            raise CachePreparationError('cache_worker_failed', '3D cache preparation failed; no cached evidence used.', diagnostics)
        try: result = json.loads(output)
        except ValueError as exc:
            raise CachePreparationError('cache_worker_failed', 'Invalid 3D cache worker result.', diagnostics) from exc
    result['diagnostics'] = diagnostics
    result['input_scene_sha256'] = result['timings'].pop('scene_sha256')
    result['timings']['metadata_transport_seconds'] = transport_seconds
    result['timings']['cache_preflight_seconds'] = time.perf_counter()-started
    return result


if __name__ == '__main__':
    if sys.argv[1:] != ['--worker']: raise SystemExit('Use --worker')
    print(json.dumps(worker(json.loads(sys.stdin.buffer.read())), allow_nan=False))
