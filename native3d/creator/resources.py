"""Durable, credential-free resource accounting shared by Creator runs/processes.

An operation retains its reservation after an uncertain remote outcome. There is
deliberately no lease-expiry rule that could turn a timeout into duplicate work.
Callers own an OS operation lock and release only after a known terminal result.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from native3d.runtime.storage import locked, read, write
from native3d.runtime.execution import check_cancelled, pause


def resource_id(value: str) -> str:
    return hashlib.sha256(str(value).encode('utf-8')).hexdigest()[:32]


@dataclass(frozen=True)
class Reservation:
    operation_id: str
    account_id: str
    quota_group: str
    resource: str
    acquired_at: float
    reused: bool = False


class ResourcePool:
    """Account aliases share a quota_group; their capacities never add together."""

    def __init__(self, root: Path, accounts: list[dict[str, Any]]):
        self.root = Path(root)
        self.accounts = {str(a['id']): dict(a) for a in accounts}
        if not self.accounts or len(self.accounts) != len(accounts):
            raise ValueError('Creator resource accounts require unique nonempty IDs')
        groups: dict[str, dict[str, int]] = {}
        for name, account in self.accounts.items():
            if not name:
                raise ValueError('Empty Creator account ID')
            group = str(account.get('quota_group') or name)
            account['quota_group'] = group
            limits = account.get('limits') or {}
            if not limits or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in limits.values()):
                raise ValueError('Resource capacities must be nonnegative integers')
            if group in groups and groups[group] != limits:
                raise ValueError('Aliases of one quota_group must declare identical capacities')
            groups[group] = dict(limits)
        self.groups = groups

    @contextmanager
    def operation_lock(self, operation_id: str, timeout: float = 600):
        guard=locked(self.root / 'operations' / (resource_id(operation_id) + '.lock'),timeout=timeout)
        try:
            guard.__enter__()
        except TimeoutError as exc:
            raise TimeoutError('E_CREATOR_RESOURCE_WAIT: original operation is still owned') from exc
        try:
            yield
        finally:
            guard.__exit__(None,None,None)

    @contextmanager
    def _allocation(self, timeout):
        # Serialize local metadata operations before competing for the shared
        # OS lock. Never hold either lock across a wait for provider capacity.
        from native3d.creator.local import _metadata_guard
        path = self.root / 'allocation.lock'
        deadline = time.monotonic() + timeout
        guard = _metadata_guard(path)
        if not guard.acquire(timeout=timeout):
            raise TimeoutError('Local allocation metadata busy')
        try:
            with locked(path, timeout=max(0, deadline-time.monotonic())):
                yield
        finally:
            guard.release()

    def _state(self, group: str):
        folder = self.root / 'groups' / resource_id(group)
        return folder / 'state.json', folder / 'state.lock'

    def reserve(self, resource: str, operation_id: str, *, timeout: float = 600,
                preferred_account: str | None = None) -> Reservation:
        try:
            return self._reserve(resource,operation_id,timeout=timeout,preferred_account=preferred_account)
        except TimeoutError as exc:
            raise TimeoutError('E_CREATOR_RESOURCE_WAIT: '+resource+' capacity unavailable') from exc

    def _reserve(self, resource: str, operation_id: str, *, timeout: float,
                 preferred_account: str | None) -> Reservation:
        if not operation_id:
            raise ValueError('A stable operation ID is required')
        if preferred_account is not None and preferred_account not in self.accounts:
            raise ValueError('Saved Creator account is unavailable; do not switch an existing task')
        eligible = [a for a in self.accounts.values()
                    if int(a['limits'].get(resource, 0)) > 0 and
                    (preferred_account is None or a['id'] == preferred_account)]
        if not eligible:
            raise ValueError('No configured account capacity for ' + resource)
        deadline = time.monotonic() + max(0, timeout)
        # Stable rotation distributes first arrivals across independent accounts.
        offset = int(resource_id(operation_id)[:8], 16) % len(eligible)
        eligible = eligible[offset:] + eligible[:offset]
        ticket_id = resource_id(resource + ':' + operation_id)
        waiting_path = self.root / 'waiting.json'
        queued = time.time()
        completed = False
        try:
            while True:
                check_cancelled()
                # FIFO among eligible waiters; a blocked account never prevents
                # another account's queue from making progress.
                with self._allocation(timeout=max(.1, min(5, deadline-time.monotonic()))):
                    existing = self._existing(resource, operation_id, preferred_account)
                    if existing is not None:
                        return existing
                    waiting = read(waiting_path, {})
                    changed = False
                    from native3d.creator.local import process_identity, process_running
                    for key, ticket in list(waiting.items()):
                        if ticket['pid'] != os.getpid() and process_running({'pid': ticket['pid'], 'birth': ticket.get('birth')}) is False:
                            waiting.pop(key)
                            changed = True
                    was_queued = ticket_id in waiting
                    if not was_queued:
                        waiting[ticket_id] = {'queued': queued, 'resource': resource,
                            'groups': sorted({a['quota_group'] for a in eligible}),
                            'pid': os.getpid(), 'birth': process_identity(os.getpid())}
                    # All admission decisions share this lock. Persist the
                    # reservation first. Only blocked calls need a queue record.
                    reservation = self._try_allocate(resource, operation_id, eligible, deadline, waiting)
                    if reservation is not None:
                        if changed or was_queued:
                            waiting.pop(ticket_id)
                            write(waiting_path, waiting)
                        completed = True
                        return reservation
                    if changed or not was_queued:
                        write(waiting_path, waiting)
                if time.monotonic() >= deadline:
                    raise TimeoutError('E_CREATOR_RESOURCE_WAIT: ' + resource + ' capacity unavailable')
                pause(min(.1, max(0, deadline-time.monotonic())))
        finally:
            if not completed:
                with self._allocation(timeout=5):
                    waiting = read(waiting_path, {})
                    if waiting.pop(ticket_id, None) is not None:
                        write(waiting_path, waiting)

    def _existing(self, resource, operation_id, preferred_account):
        key = resource_id(resource + ':' + operation_id)
        for group in self.groups:
            path, lock = self._state(group)
            with locked(lock, timeout=5):
                old = read(path, {'leases': {}})['leases'].get(key)
            if old:
                if old['account_id'] not in self.accounts:
                    raise ValueError('Reserved account removed; explicit recovery required')
                if preferred_account and old['account_id'] != preferred_account:
                    raise ValueError('Operation is already bound to another account')
                return Reservation(operation_id, old['account_id'], group, resource,
                                   old['acquired_at'], True)
        return None

    def _try_allocate(self, resource, operation_id, eligible, deadline, waiting):
        ticket_id = resource_id(resource + ':' + operation_id)
        order = sorted(waiting, key=lambda k: (waiting[k]['queued'], k))
        older = order[:order.index(ticket_id)]
        for account in eligible:
            group = account['quota_group']
            if any(waiting[k]['resource'] == resource and group in waiting[k]['groups'] for k in older):
                continue
            path, lock = self._state(group)
            with locked(lock, timeout=max(.1, min(5, deadline-time.monotonic()))):
                state = read(path, {'schema_version': 1, 'quota_group': group, 'leases': {}})
                leases = state['leases']
                key = resource_id(resource + ':' + operation_id)
                old = leases.get(key)
                if old:
                    # Old aliases remain bound to their original credentials.
                    if old['account_id'] not in self.accounts:
                        raise ValueError('Reserved account removed; explicit recovery required')
                    if preferred_account and old['account_id'] != preferred_account:
                        raise ValueError('Operation is already bound to another account')
                    return Reservation(operation_id, old['account_id'], group, resource,
                                       old['acquired_at'], True)
                used = sum(x['resource'] == resource for x in leases.values())
                admission = state.get('admission', {}).get(resource, {})
                limit = min(account['limits'][resource], admission.get('effective_limit', account['limits'][resource]))
                if time.time() < admission.get('cooldown_until', 0):
                    continue
                if used < limit:
                    now = time.time()
                    leases[key] = {'operation_id': operation_id, 'resource': resource,
                                   'account_id': account['id'], 'acquired_at': now,
                                   'owner_pid': os.getpid()}
                    write(path, state)
                    return Reservation(operation_id, account['id'], group, resource, now)
        return None

    def observe_quota(self, reservation: Reservation, message: str, *, cooldown_seconds: float) -> None:
        """Backpressure belongs to this quota group, never to all accounts.

        Call before releasing the definitively rejected reservation so another
        process cannot immediately refill the same unavailable cloud slot.
        """
        path, lock = self._state(reservation.quota_group)
        match = re.search(r'(?:达到|最多|上限为?)\s*(\d+)\s*个', message)
        configured = self.groups[reservation.quota_group][reservation.resource]
        with locked(lock, timeout=10):
            state = read(path, {'leases': {}})
            row = state.setdefault('admission', {}).setdefault(reservation.resource, {})
            limit = min(configured, row.get('effective_limit', configured))
            if match and int(match[1]) > 0:
                limit = min(limit, int(match[1]))
            now = time.time()
            row.update(effective_limit=limit, quota_observed_at=now,
                       cooldown_until=max(row.get('cooldown_until', 0), now+max(0, cooldown_seconds)),
                       rejections=row.get('rejections', 0)+1)
            write(path, state)

    def release(self, reservation: Reservation, *, outcome: str) -> None:
        if outcome not in {'completed', 'rejected', 'failed', 'not_submitted'}:
            raise ValueError('Uncertain outcomes must retain their resource reservation')
        path, lock = self._state(reservation.quota_group)
        with locked(lock, timeout=10):
            state = read(path, {'schema_version': 1, 'quota_group': reservation.quota_group, 'leases': {}})
            key = resource_id(reservation.resource + ':' + reservation.operation_id)
            old = state['leases'].get(key)
            if old and old['account_id'] != reservation.account_id:
                raise ValueError('Cannot release a different account reservation')
            if old:
                state['leases'].pop(key)
                history = state.setdefault('recent_terminal', [])
                history.append({**old, 'outcome': outcome, 'released_at': time.time()})
                state['recent_terminal'] = history[-64:]
                # Known completion is evidence that capacity has just become
                # free. Wake local waiters now instead of wasting the rest of
                # a provider cooldown. Rejection/unknown cannot do this.
                if outcome == 'completed':
                    admission = state.get('admission', {}).get(reservation.resource)
                    if admission is not None:
                        admission['cooldown_until'] = 0
                write(path, state)

    def snapshot(self) -> dict[str, Any]:
        groups = []
        for group, limits in self.groups.items():
            path, lock = self._state(group)
            with locked(lock, timeout=10):
                state = read(path, {'leases': {}})
            groups.append({'quota_group': group, 'limits': limits,
                           'used': {r: sum(x['resource'] == r for x in state['leases'].values()) for r in limits},
                           'admission': state.get('admission', {})})
        return {'groups': groups}


def account_key_path(account: dict) -> Path:
    root = Path(os.environ.get('NATIVE3D_KEYS_ROOT',
                str(Path(__file__).resolve().parents[2] / 'keys')))
    path = Path(account['key_file'])
    return path if path.is_absolute() else root / path


def configured_accounts(config: dict, *, default_key_env: str = 'HUNYUAN3D_API_KEY', fallback_key=None, stage=None) -> list[dict]:
    """Resolve environment references in memory. Never persist or print keys."""
    raw = (config.get('creator_resources') or {}).get('accounts')
    if stage and config.get('mathes'):
        raw=config['mathes']['pools'].get(stage,[])
    implicit_default = raw is None
    if raw is None:
        raw = [{'id': 'default', 'quota_group': 'tokenhub-default', 'key_env': default_key_env,
                'mesh_slots': 3, 'image_slots': 6}]
    resolved = []
    for a in raw:
        if stage and a.get(stage+'_slots',1)==0:
            continue
        key = (str(fallback_key or '').strip() if implicit_default and fallback_key else
               os.environ.get(str(a.get('key_env') or ('' if config.get('mathes') else default_key_env)), '').strip())
        if not key and a.get('key_file'):
            from native3d.runtime.credentials import read_credential
            path = Path(config['runtime']['NATIVE3D_KEYS_ROOT'])/a['key_file'] if config.get('mathes') else account_key_path(a)
            if path.is_file():
                key = read_credential(path)
        if not key:
            if a.get('optional', False):
                continue
            raise ValueError('Missing credential environment for Creator account ' + str(a.get('id')))
        limits={'mesh':a.get('mesh_slots',3),'image':a.get('image_slots',6)}
        if any(isinstance(v,bool) or not isinstance(v,int) or v<0 for v in limits.values()):
            raise ValueError('Creator account capacities must be nonnegative integers')
        resolved.append({'id': str(a['id']), 'quota_group': str(a.get('quota_group') or a['id']),
                         'key': key, 'limits': limits})
    if not resolved:
        raise ValueError('No available Creator account credentials are configured')
    # Same key cannot masquerade as independent capacity through different IDs.
    key_groups: dict[str, str] = {}
    for a in resolved:
        old = key_groups.setdefault(resource_id(a['key']), a['quota_group'])
        if old != a['quota_group']:
            raise ValueError('Same credential cannot declare multiple independent quota groups')
    return resolved


def provider_pool(config: dict, accounts: list[dict]) -> ResourcePool:
    root = (config.get('creator_resources') or {}).get('state_root')
    root = Path(root) if root else Path(__file__).resolve().parents[2] / 'runs/_creator_resources'
    if not root.is_absolute():
        root=Path(__file__).resolve().parents[2]/root
    # ResourcePool receives no credentials; group files are credential-free.
    return ResourcePool(root, [{k: v for k, v in a.items() if k != 'key'} for a in accounts])
