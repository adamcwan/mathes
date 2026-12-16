"""One configured local fallback after a confirmed cloud failure; reuse the image."""
from pathlib import Path
import hashlib
import time
from .storage import read, write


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
            from .specialists import legacy_imports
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
