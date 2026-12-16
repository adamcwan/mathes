"""Bound review preparation independently of MCP and preserve diagnostic progress."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from native3d.runtime.storage import read, write
from native3d.runtime.execution import cancel_event


def prepare_bounded(folder, data, revision, deadline_epoch, refine_timeout_seconds=10, timeout_seconds=30, review_reserve_seconds=15):
    folder = Path(folder)
    root = folder / 'refinement_review' / f'r{revision:04d}'
    signature = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    cached = read(root / 'summary.json')
    if cached:
        if cached['source_sha256'] != signature:
            raise ValueError('E_REFINEMENT_REVISION: draft differs from cached comparison')
        return cached, read(root / 'result.json')
    started = time.time()
    budget = max(0, min(float(timeout_seconds), deadline_epoch - started - review_reserve_seconds))
    request_path = folder / 'review_worker_request.json'
    write(request_path, {'folder': str(folder.resolve()), 'data': data, 'revision': revision,
        'deadline_epoch': deadline_epoch, 'refine_timeout_seconds': refine_timeout_seconds})
    write(folder / 'review_runtime.json', {'status': 'starting', 'started_at': started, 'budget_seconds': budget})
    process = None
    failure = None
    with (folder / 'review_worker_stdout.log').open('w', encoding='utf-8') as out, \
         (folder / 'review_worker_stderr.log').open('w', encoding='utf-8') as err:
        try:
            if budget <= 0:
                raise TimeoutError('Insufficient task time for review preparation')
            env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8',
                   'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
            process = subprocess.Popen([sys.executable, '-m', 'native3d.perception.review.worker', str(request_path.resolve())],
                cwd=str(Path(__file__).resolve().parents[3]), env=env, stdout=out, stderr=err,
                stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            write(folder / 'review_runtime.json', {'status': 'running', 'pid': process.pid,
                'started_at': started, 'budget_seconds': budget})
            event = cancel_event.get()
            until = time.monotonic() + budget
            while process.poll() is None:
                if event is not None and event.is_set():
                    raise TimeoutError('Review request cancelled; original draft retained')
                remaining = until - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('Review preparation exceeded its bounded local budget')
                try:
                    process.wait(timeout=min(.2, remaining))
                except subprocess.TimeoutExpired:
                    pass
            if process.returncode != 0:
                raise RuntimeError('Review worker failed; inspect persisted stage/trace diagnostics')
            result = read(folder / 'review_worker_result.json', {})
            if not result.get('ok'):
                raise RuntimeError('Review worker exited without a complete comparison')
            comparison = read(root / 'summary.json')
            if comparison is None or comparison['source_sha256'] != signature:
                raise RuntimeError('Review worker result does not match this draft')
            write(folder / 'review_runtime.json', {'status': 'completed', 'started_at': started,
                'elapsed_seconds': time.time()-started, 'budget_seconds': budget})
            return comparison, read(root / 'result.json')
        except (OSError, RuntimeError, TimeoutError) as exc:
            failure = {'code': type(exc).__name__, 'reason': str(exc)[:350]}
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
    # No late worker may publish a candidate after this point. Preserve a review
    # failure marker, not a manufactured "after" image or adopted pose.
    comparison = {'status': 'unavailable', 'revision': revision, 'source_sha256': signature,
        'elapsed_seconds': time.time()-started, 'image_paths': [], 'changed_count': 0,
        'changed_ids': [], 'changes': [], 'error': failure, 'limits': [failure['reason']],
        'required_choice': 'Preparation failed. Submit partial; original draft retained and no BEV inspection is claimed.'}
    write(root / 'summary.json', comparison)
    write(folder / 'review_runtime.json', {'status': 'unavailable', 'started_at': started,
        'elapsed_seconds': time.time()-started, 'budget_seconds': budget, 'error': failure,
        'progress_path': str(folder / 'review_progress.json'), 'trace_path': str(folder / 'review_worker_trace.log')})
    return comparison, None
