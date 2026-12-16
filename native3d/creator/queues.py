"""Durable stage admission and timing for Creator jobs."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import os
import time
import json
from functools import wraps

from native3d.runtime.storage import locked, read, write
from native3d.creator.resources import resource_id
from native3d.runtime.execution import remaining_timeout, local_deadline, check_cancelled, pause


PROTOCOL = 'stage_queues_v1'
ADMISSION_REVISION = 'account_deadline_v2'


def enabled(config):
    return config.get('creator_batch', {}).get('scheduling_protocol') == PROTOCOL


@dataclass
class StageLease:
    queue: object
    resource: str
    operation: str
    released: bool = False

    def release(self):
        if not self.released:
            self.queue.release(self.resource, self.operation)
            self.released = True


class StageQueues:
    def __init__(self, config):
        resources = config.get('creator_resources', {})
        root = resources.get('stage_state_root')
        if not root:
            root = Path(resources.get('state_root') or Path(__file__).resolve().parents[2] / 'runs/_creator_resources') / 'stages'
        self.root = Path(root)
        cfg = config.get('creator_batch', {})
        self.limits = {name: cfg.get(name + '_stage_slots', cfg.get('max_concurrent_jobs', 3)) for name in ('image', 'mesh')}
        if any(type(v) is not int or v < 1 for v in self.limits.values()):
            raise ValueError('Stage capacities must be positive integers')

    def _paths(self, resource):
        if resource not in self.limits:
            raise ValueError('Unknown Creator stage')
        return self.root / (resource + '.json'), self.root / (resource + '.lock')

    def reserve(self, resource, operation, timeout=5400):
        path, guard = self._paths(resource)
        until = time.monotonic() + max(0, remaining_timeout(timeout))
        queued = time.time()
        try:
            while True:
                check_cancelled()
                with locked(guard, timeout=5):
                    state = read(path, {'active': {}, 'waiting': {}, 'effective_limit': self.limits[resource]})
                    # Updating the stage limit must preserve outstanding leases.
                    changed = (state.get('admission_revision') != ADMISSION_REVISION or
                               state.get('effective_limit') != self.limits[resource])
                    state.update(admission_revision=ADMISSION_REVISION, effective_limit=self.limits[resource])
                    active, waiting = state['active'], state['waiting']
                    if operation in active:
                        return StageLease(self, resource, operation)
                    # A killed wait owner cannot permanently stand at the head.
                    for key, ticket in list(waiting.items()):
                        if ticket.get('pid') != os.getpid():
                            from native3d.creator.local import process_running
                            if process_running({'pid': ticket['pid'], 'birth': ticket.get('birth')}) is False:
                                waiting.pop(key)
                                changed = True
                    if operation not in waiting:
                        from native3d.creator.local import process_identity
                        waiting[operation] = {'queued': queued, 'pid': os.getpid(), 'birth': process_identity(os.getpid())}
                        changed = True
                    order = sorted(waiting, key=lambda k: (waiting[k]['queued'], k))
                    limit = min(self.limits[resource], state['effective_limit'])
                    free = max(0, limit - len(active))
                    if operation in order[:free]:
                        active[operation] = {**waiting.pop(operation), 'started': time.time()}
                        state['peak'] = max(state.get('peak', 0), len(active))
                        write(path, state)
                        return StageLease(self, resource, operation)
                    if changed:
                        write(path, state)
                if time.monotonic() >= until:
                    raise TimeoutError('E_CREATOR_RESOURCE_WAIT: ' + resource + ' stage unavailable')
                pause(min(.1, max(0, until - time.monotonic())))
        except BaseException:
            with locked(guard, timeout=5):
                state = read(path, {})
                if state.get('waiting', {}).pop(operation, None) is not None:
                    write(path, state)
            raise

    def release(self, resource, operation):
        path, guard = self._paths(resource)
        with locked(guard, timeout=5):
            state = read(path, {})
            if state.get('active', {}).pop(operation, None) is not None:
                write(path, state)

    def snapshot(self, resource):
        path, guard = self._paths(resource)
        with locked(guard, timeout=5):
            return read(path, {'active': {}, 'waiting': {}, 'effective_limit': self.limits[resource]})


def quota_delay(config, attempt):
    cfg = config.get('creator_batch', {})
    return min(float(cfg.get('quota_backoff_max_seconds', 30)),
               float(cfg.get('quota_backoff_seconds', 2)) * 2 ** min(max(0, attempt-1), 30))


def load_quota_recovery(folder, operation):
    # Individual multiview children must not overwrite one another's retry
    # counters/deadlines. The old single file remains a compatibility summary.
    path = Path(folder) / ('quota_' + resource_id(operation) + '.json')
    row = read(path, None)
    if row is None:
        row = read(Path(folder) / 'quota_recovery.json', {})
    return row if row.get('operation') == operation else {}


def _save_quota_recovery(folder, row):
    folder = Path(folder)
    write(folder / ('quota_' + resource_id(row['operation']) + '.json'), row)
    with locked(folder / 'quota_recovery.lock', timeout=5):
        write(folder / 'quota_recovery.json', row)


def finish_quota_recovery(folder, operation, status):
    row = load_quota_recovery(folder, operation)
    if row:
        row.update(status=status, updated_at=time.time())
        _save_quota_recovery(folder, row)


def quota_timeout(folder, operation, limit=5400):
    """Apply a retained admission deadline even outside a batch context."""
    row = load_quota_recovery(folder, operation)
    # An explicitly resumed job may belong to a new handoff batch. Its owning
    # execution context is authoritative; no provider loop creates a new clock.
    deadline = local_deadline.get()
    if deadline is None:
        deadline = row.get('wait_deadline_epoch')
    if deadline is not None and row.get('status') != 'completed':
        remaining = deadline-time.time()
        if remaining <= 0:
            raise TimeoutError('E_CREATOR_RESOURCE_WAIT: provider admission deadline expired; saved images retained')
        limit = min(limit, remaining)
    try:
        return remaining_timeout(limit)
    except TimeoutError as exc:
        raise TimeoutError('E_CREATOR_RESOURCE_WAIT: provider admission deadline expired; saved images retained') from exc


def quota_backoff(config, folder, resource, attempt, message, operation=None, *, managed_wait=False):
    """Wait locally under the owning deadline, without holding cloud slots.

    Rejection explicitly proves non-admission. It is safe to queue the saved
    request again; six rejections must not abandon an otherwise live batch.
    Finite-attempt behavior is available only through an explicit legacy policy.
    """
    cfg = config.get('creator_batch', {})
    policy = cfg.get('quota_retry_policy', 'until_deadline')
    if policy not in ('until_deadline', 'attempts'):
        raise ValueError('Unknown Creator quota retry policy')
    row = load_quota_recovery(folder, operation)
    now = time.time()
    deadline = local_deadline.get()
    if deadline is None:
        deadline = row.get('wait_deadline_epoch', now+float(cfg.get('quota_wait_timeout_seconds', 5400)))
    seconds = quota_delay(config, attempt)
    row.update(stage=resource, attempt=attempt, operation=operation, retry_policy=policy,
               first_rejected_at=row.get('first_rejected_at', now), wait_deadline_epoch=deadline,
               status='waiting', next_after=min(deadline, now+seconds), updated_at=now,
               reason='explicit_provider_admission_rejected', reuses_saved_reference=True)
    if policy == 'attempts' and attempt > cfg.get('quota_max_retries', 6):
        row['status'] = 'exhausted'
        _save_quota_recovery(folder, row)
        return False
    _save_quota_recovery(folder, row)
    try:
        check_cancelled()
        # ResourcePool's durable per-account cooldown performs the waiting.
        # Do not also sleep here: another account may be ready, or a completed
        # cloud job may free this account before its cooldown timer expires.
        if not managed_wait:
            pause(min(seconds, max(0, deadline-time.time())))
        if time.time() >= deadline:
            raise TimeoutError('E_CREATOR_RESOURCE_WAIT: provider admission deadline expired; saved images retained')
    except BaseException as exc:
        row.update(status='interrupted' if isinstance(exc, InterruptedError) else 'deadline', updated_at=time.time())
        _save_quota_recovery(folder, row)
        raise
    return True


@contextmanager
def stage(folder, name, **fields):
    started=time.time();clock=time.monotonic();outcome='completed';error_type=None
    try:
        yield
    except BaseException as exc:
        outcome='raised';error_type=type(exc).__name__
        raise
    finally:
        row={'stage':name,'started_epoch':started,'ended_epoch':time.time(),
             'seconds':time.monotonic()-clock,'outcome':outcome,'error_type':error_type,**fields}
        try:
            folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
            with locked(folder/'timings.lock',timeout=2):
                with (folder/'stage_timings.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(row,ensure_ascii=False)+'\n')
        except OSError:
            # A timing receipt cannot invalidate an otherwise retained asset.
            pass


def timed_job_stage(name):
    def decorate(fn):
        @wraps(fn)
        def run(self,job,*args,**kwargs):
            # Keep the callable's validation contract usable without an
            # initialized workspace (e.g. empty/stale completion checks).
            if not callable(getattr(self,'generator_dir',None)) or not getattr(job,'job_id',None):
                return fn(self,job,*args,**kwargs)
            try:
                folder=self.generator_dir(job.job_id)
            except AttributeError:
                return fn(self,job,*args,**kwargs)
            with stage(folder,name,job_id=job.job_id):
                return fn(self,job,*args,**kwargs)
        return run
    return decorate
