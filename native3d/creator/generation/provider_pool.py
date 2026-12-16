"""Admission to mesh providers and local fallback after confirmed failure."""
from __future__ import annotations

import copy
import hashlib
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path

from native3d.creator.resources import Reservation, configured_accounts, provider_pool, resource_id
from native3d.runtime.execution import remaining_timeout
from native3d.runtime.storage import read, write
from native3d.creator.queues import (
    stage,
    StageQueues,
    enabled,
    quota_backoff,
    quota_delay,
    quota_timeout,
    load_quota_recovery,
    finish_quota_recovery,
)


_image_group = ContextVar('native3d_image_generation_group', default=None)


class PooledGenerationProvider:
    def __init__(self, base, config):
        self.config = config
        self.accounts = configured_accounts(config, fallback_key=base.api_key,stage='mesh')
        self.pool = provider_pool(config, self.accounts)
        self.stages = StageQueues(config) if enabled(config) else None
        self.providers = {}
        for account in self.accounts:
            provider = copy.copy(base)
            provider.api_key = account['key']
            self.providers[account['id']] = provider
        self.base = next(iter(self.providers.values()))
        self.name=getattr(self.base,'name','hunyuan3d')

    def capabilities(self): return self.base.capabilities()
    def request_fingerprint(self, request): return self.base.request_fingerprint(request)
    def load_cached(self, *args, **kwargs): return self.base.load_cached(*args, **kwargs)
    def _load_pending_task(self, asset_id): return self.base._load_pending_task(asset_id)

    def generate(self, request):
        signature = self.request_fingerprint(request)
        folder = self.base._asset_dir(request.asset_id)
        operation = 'mesh:' + resource_id(str(folder.resolve()) + ':' + signature)
        path = folder / 'account_binding.json'
        retry = load_quota_recovery(folder, operation)
        attempts = retry.get('attempt', 0) if retry.get('operation') == operation else 0
        with self.pool.operation_lock(operation, remaining_timeout(5400)):
            binding = read(path, {})
            if binding and binding.get('signature') != signature and binding.get('status') not in {'completed', 'failed', 'rejected'}:
                raise RuntimeError('E_PROVIDER_PENDING: finish the retained account operation before revising it')
            cached = self.load_cached(request.asset_id, request_fingerprint=signature)
            if cached is not None:
                if binding.get('signature') == signature and binding.get('reservation'):
                    self.pool.release(Reservation(**binding['reservation']), outcome='completed')
                if self.stages: self.stages.release('mesh', operation)
                finish_quota_recovery(folder, operation, 'completed')
                return cached
            while True:
                binding = read(path, {})
                pending = self._load_pending_task(request.asset_id) or {}
                # An explicit non-admission may choose any healthy account.
                # Submitted/unknown jobs must retain their original credentials.
                unaccepted = (not pending.get('task_id') and
                              (binding.get('status') == 'rejected' or pending.get('status') == 'rejected'))
                preferred = binding.get('account_id') if binding.get('signature') == signature and not unaccepted else None
                if pending.get('status') == 'cloud_completed' and preferred:
                    if preferred not in self.providers: raise ValueError('Retained mesh account unavailable')
                    if binding.get('reservation'): self.pool.release(Reservation(**binding['reservation']), outcome='completed')
                    if self.stages: self.stages.release('mesh', operation)
                    generated = self.providers[preferred].generate(request)
                    binding['status'] = 'completed'; write(path, binding)
                    generated.metadata={**generated.metadata,'provider_account_id':preferred}
                    self.providers[preferred]._save_success(generated)
                    finish_quota_recovery(folder, operation, 'completed')
                    return generated
                lease = stage_lease = None
                completed = False
                provider_attempted = False
                try:
                    with stage(folder, 'mesh_capacity_wait'):
                        lease = self.pool.reserve('mesh', operation, timeout=quota_timeout(folder, operation), preferred_account=preferred)
                        if self.stages: stage_lease = self.stages.reserve('mesh', operation, timeout=quota_timeout(folder, operation))
                    provider = copy.copy(self.providers[lease.account_id])
                    prior = binding if binding.get('signature') == signature else {}
                    binding = {'signature': signature, 'account_id': lease.account_id,
                               'reservation': asdict(lease), 'status': 'reserved',
                               'cloud_submission_attempts':prior.get('cloud_submission_attempts',0),
                               'quota_rejections':prior.get('quota_rejections',0)}
                    write(path, binding)
                    def cloud_complete():
                        nonlocal completed
                        if not completed:
                            self.pool.release(lease, outcome='completed')
                            if stage_lease: stage_lease.release()
                            completed = True
                            binding['status'] = 'cloud_completed'; write(path, binding)
                    provider._native3d_cloud_complete = cloud_complete
                    with stage(folder, 'mesh_provider_and_download', account_id=lease.account_id):
                        provider_attempted = True
                        if not pending.get('task_id'):
                            binding['cloud_submission_attempts'] += 1
                            write(path, binding)
                        generated = provider.generate(request)
                    cloud_complete()
                    binding['status'] = 'completed'; write(path, binding)
                    generated.metadata = {**generated.metadata, 'provider_account_id': lease.account_id}
                    provider._save_success(generated)
                    finish_quota_recovery(folder, operation, 'completed')
                    return generated
                except BaseException as exc:
                    pending = self._load_pending_task(request.asset_id) or {}
                    quota = (provider_attempted and pending.get('status') == 'rejected' and not pending.get('task_id') and
                             (getattr(exc, 'quota_exceeded', False) or pending.get('error_code') == 'RequestLimitExceeded.JobNumExceed'))
                    if self.stages and quota:
                        self.pool.observe_quota(lease, str(exc), cooldown_seconds=quota_delay(self.config, attempts+1))
                    terminal = not pending or pending.get('status') in {'failed', 'rejected', 'completed', 'cloud_completed'}
                    if terminal:
                        if lease: self.pool.release(lease, outcome='rejected' if pending.get('status') == 'rejected' else 'failed' if pending.get('status') == 'failed' else 'completed' if pending.get('status') in {'completed','cloud_completed'} else 'not_submitted')
                        if stage_lease: stage_lease.release()
                    binding['status'] = ('download_pending' if completed or pending.get('status') == 'cloud_completed'
                                         else 'rejected' if pending.get('status') == 'rejected' else 'failed' if terminal else 'pending')
                    write(path, binding)
                    if quota:
                        # Admission rejection is not a generation failure. Even
                        # when local fallback is enabled, retain this request
                        # in the cloud queue under its original total deadline.
                        exc.native3d_error_code = 'E_PROVIDER_QUOTA'
                        binding['quota_rejections'] = binding.get('quota_rejections',0)+1
                        write(path, binding)
                    if not self.stages or not quota:
                        finish_quota_recovery(folder, operation, 'interrupted' if isinstance(exc, InterruptedError) else
                                              'deadline' if isinstance(exc, TimeoutError) and terminal else 'blocked')
                        raise
                    attempts += 1
                    if not quota_backoff(self.config, folder, 'mesh', attempts, str(exc), operation, managed_wait=True): raise


class PooledImageClient:
    provider = 'tokenhub_hy_image'

    def __init__(self, base, config):
        self.config = config
        self.accounts = configured_accounts(config, fallback_key=base.api_key,stage='image')
        self.provider=getattr(base,'provider',self.provider)
        self.pool = provider_pool(config, self.accounts)
        self.stages = StageQueues(config) if enabled(config) else None
        self.clients = {}
        for a in self.accounts:
            client = copy.copy(base); client.api_key = a['key']
            self.clients[a['id']] = client

    @contextmanager
    def generation_group(self, directory):
        """A multiview fanout holds ONE asset stage slot; children share it."""
        if not self.stages:
            yield; return
        operation = 'image-group:' + resource_id(str(Path(directory).resolve()))
        with self.pool.operation_lock(operation, remaining_timeout(5400)):
            lease = self.stages.reserve('image', operation)
            group = {'owner': self, 'unknown': False}
            token = _image_group.set(group)
            try: yield
            finally:
                _image_group.reset(token)
                if not group['unknown']: lease.release()

    def generate(self, **kwargs):
        path = Path(kwargs['output_path']).resolve()
        operation = 'image:' + resource_id(str(path))
        binding_path = path.with_suffix(path.suffix + '.account.json')
        metadata_path = path.with_suffix(path.suffix + '.metadata.json')
        retry = load_quota_recovery(path.parent, operation)
        attempts = retry.get('attempt', 0) if retry.get('operation') == operation else 0
        with self.pool.operation_lock(operation, remaining_timeout(5400)):
            binding = read(binding_path, {}); metadata = read(metadata_path, {})
            preferred = binding.get('account_id')
            if metadata.get('status') in {'completed', 'download_pending'}:
                if binding.get('reservation'): self.pool.release(Reservation(**binding['reservation']), outcome='completed')
                if self.stages: self.stages.release('image', operation)
                account = preferred or next(iter(self.clients))
                if account not in self.clients: raise ValueError('Saved image account removed; explicit recovery required')
                result = self.clients[account].generate(**kwargs)
                finish_quota_recovery(path.parent, operation, 'completed')
                return result
            while True:
                binding = read(binding_path, {})
                metadata = read(metadata_path, {})
                unaccepted = (not metadata.get('task_id') and
                              (binding.get('status') == 'rejected' or metadata.get('status') == 'rejected'))
                preferred = binding.get('account_id') if not unaccepted else None
                group = _image_group.get()
                if group and group['owner'] is not self: group = None
                lease = stage_lease = None
                completed = False
                provider_attempted = False
                try:
                    with stage(path.parent, 'image_capacity_wait'):
                        # Multiview owners already hold a group stage lease.
                        # Standalone images must acquire that stage FIRST, or
                        # they can occupy all account slots while waiting for
                        # a group whose children need those same slots.
                        if self.stages and not group: stage_lease = self.stages.reserve('image', operation, timeout=quota_timeout(path.parent, operation))
                        lease = self.pool.reserve('image', operation, timeout=quota_timeout(path.parent, operation), preferred_account=preferred)
                    binding = {'account_id': lease.account_id, 'reservation': asdict(lease), 'status': 'reserved'}
                    write(binding_path, binding)
                    client = copy.copy(self.clients[lease.account_id])
                    def cloud_complete():
                        nonlocal completed
                        if not completed:
                            self.pool.release(lease, outcome='completed')
                            if stage_lease: stage_lease.release()
                            completed = True
                    client._native3d_cloud_complete = cloud_complete
                    with stage(path.parent, 'image_provider_and_download', account_id=lease.account_id):
                        provider_attempted = True
                        result = client.generate(**kwargs)
                    cloud_complete()
                    binding['status'] = 'completed'; write(binding_path, binding)
                    finish_quota_recovery(path.parent, operation, 'completed')
                    return result
                except BaseException as exc:
                    metadata = read(metadata_path, {}); status = metadata.get('status')
                    # Only definitive non-admission is safe to retry. An error
                    # carrying a cloud ID is never migrated to another account.
                    quota = (provider_attempted and not metadata.get('task_id') and status == 'rejected' and
                             (metadata.get('http_status') == 429 or metadata.get('error_code') == 'RequestLimitExceeded.JobNumExceed'))
                    if self.stages and quota:
                        self.pool.observe_quota(lease, str(exc), cooldown_seconds=quota_delay(self.config, attempts+1))
                    terminal = completed or status in {'download_pending', 'completed', 'rejected'} or not metadata
                    if terminal:
                        if lease: self.pool.release(lease, outcome='completed' if completed or status in {'download_pending','completed'} else 'rejected' if status == 'rejected' else 'not_submitted')
                        if stage_lease: stage_lease.release()
                    elif group: group['unknown'] = True
                    binding['status'] = 'download_pending' if status == 'download_pending' else 'rejected' if status == 'rejected' else 'failed' if terminal else 'pending'
                    write(binding_path, binding)
                    if provider_attempted and status=='rejected' and isinstance(exc,Exception):
                        exc.native3d_error_code='E_PROVIDER_QUOTA' if quota else 'E_PROVIDER_REJECTED'
                    if not self.stages or not quota:
                        finish_quota_recovery(path.parent, operation, 'interrupted' if isinstance(exc, InterruptedError) else
                                              'deadline' if isinstance(exc, TimeoutError) and terminal else 'blocked')
                        raise
                    attempts += 1
                    if not quota_backoff(self.config, path.parent, 'image', attempts, 'provider quota rejection', operation, managed_wait=True): raise


class MeshFallbackProvider:
    def __init__(self, primary, fallback, folder):
        self.primary, self.fallback = primary, fallback
        self.folder = Path(folder)

    def __getattr__(self, name):
        return getattr(self.primary, name)

    def _receipt(self, request):
        return self._asset_folder(request.asset_id) / self.primary.request_fingerprint(request) / 'fallback.json'

    def _asset_folder(self, asset_id):
        return self.folder / hashlib.sha256(asset_id.encode()).hexdigest()[:16]

    def load_cached(self, asset_id, request_fingerprint=None):
        path = self._asset_folder(asset_id) / str(request_fingerprint) / 'fallback.json'
        record = read(path, {})
        if record.get('status') == 'completed':
            from native3d.specialists import legacy_imports
            legacy_imports()
            from providers.contracts import GeneratedAsset
            result = GeneratedAsset.model_validate(record['result'])
            if Path(result.glb_path).is_file():
                result.metadata.update(cache_hit=True, reused=True)
                return result
        return self.primary.load_cached(asset_id, request_fingerprint=request_fingerprint)

    def generate(self, request):
        return self.generate_with_budget(request, 2)

    def generate_with_budget(self, request, remaining_calls):
        path = self._receipt(request)
        cached = self.load_cached(request.asset_id, self.primary.request_fingerprint(request))
        if cached is not None:
            return cached
        record = read(path, {})
        if record.get('status') not in {'primary_failed', 'fallback_failed'}:
            try:
                return self.primary.generate(request)
            except Exception as exc:
                pending = self.primary._load_pending_task(request.asset_id) or {}
                quota = (getattr(exc, 'quota_exceeded', False) or
                         getattr(exc, 'native3d_error_code', None) in {'E_PROVIDER_QUOTA', 'E_CREATOR_RESOURCE_WAIT'} or
                         pending.get('error_code') == 'RequestLimitExceeded.JobNumExceed' or
                         'RequestLimitExceeded.JobNumExceed' in str(exc))
                terminal = not quota and not isinstance(exc, (TimeoutError, InterruptedError)) and (
                            getattr(exc, 'submission_rejected', False) or
                            getattr(exc, 'response_status', None) == 'failed' or
                            pending.get('status') in {'failed', 'rejected'})
                if (not terminal or
                        request.reference_type != 'image' or request.reference_views or remaining_calls < 2):
                    raise
                record = {'status': 'primary_failed', 'primary': 'hunyuan3d', 'fallback': 'trellis',
                          'primary_error': str(exc)[:800], 'failed_epoch': time.time(),
                          'input_image': request.reference_image_uri}
                write(path, record)
        if remaining_calls < 2:
            raise RuntimeError('Mesh fallback requires the configured two-provider budget')
        try:
            result = self.fallback.generate(request)
        except Exception as exc:
            record.update(status='fallback_failed', fallback_error=str(exc)[:800],
                          fallback_error_code=getattr(exc,'native3d_error_code',None),
                          fallback_error_stage=getattr(exc,'stage',None),failed_local_epoch=time.time())
            write(path, record)
            exc.native3d_provider_attempts = 2
            raise
        result.metadata.update(mesh_fallback={'from': 'hunyuan3d', 'to': 'trellis',
                               'reason': record['primary_error'], 'same_image': True}, provider_attempts=2)
        record.update(status='completed', completed_epoch=time.time(), result=result.model_dump(mode='json'))
        write(path, record)
        return result


def install(registry, config, folder):
    route = config.get('generation', {}).get('mesh_fallback', {})
    if route.get('enabled') and route.get('provider') == 'trellis':
        if not registry.has_generation('trellis'):
            raise ValueError('Configured TRELLIS fallback is not enabled')
        registry.register_generation('hunyuan3d', MeshFallbackProvider(
            registry.resolve_generation('hunyuan3d'), registry.resolve_generation('trellis'),
            Path(folder) / 'mesh_fallback'))
    return registry
