"""One pinned startup configuration and cheap, fail-closed Verifier preflight.

This module uses only the standard library. Import it before the service modules
so the source fingerprint describes the code this process is about to load.
Neither status nor preflight starts gateways, Blender, models or GPU workers.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading

ROOT = Path(__file__).resolve().parents[2]
from native3d.config import DEFAULTS, config_path, load_config
DEFAULT_CONFIG = DEFAULTS
ROLES = ('visual_region_1', 'visual_region_2', 'visual_plausibility', 'visual_global',
         'visual_global_priority', 'effect', 'taxonomy', 'global_advice', 'visual_overview')
ENV_KEYS = frozenset({
    'NATIVE3D_RUNS_ROOT', 'NATIVE3D_DEPENDENCY_ROOT', 'NATIVE3D_KEYS_ROOT',
    'NATIVE3D_BLENDER', 'NATIVE3D_PERCEPTION_CACHE_ROOT', 'NATIVE3D_CURSOR_WORKSPACE',
    'NATIVE3D_VERIFIER_SHARED_ROOT', 'NATIVE3D_VERIFIER_SHARED_SLOTS',
    'PYTHONUTF8', 'PYTHONIOENCODING', 'PYTHONDONTWRITEBYTECODE','MATHES_GPU_SLOTS',
})


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _object_sha(value):
    return _sha(json.dumps(value, sort_keys=True, separators=(',', ':'),
                           ensure_ascii=True, allow_nan=False).encode('utf-8'))


def effective_verifier(config):
    """Credential-free, effective settings, including role inheritance."""
    cfg = config.get('verification', {})
    compact = cfg.get('compact', {})
    api = cfg.get('api', {})
    roles = {}
    overview = cfg.get('parallel', {}).get('visual_overview', False)
    for role in ROLES:
        if role == 'visual_overview' and not overview:
            continue
        merged = {**api, **cfg.get('observer_apis', {}).get(role, {})}
        roles[role] = {key: merged.get(key) for key in
                       ('model', 'reasoning_effort', 'max_output_tokens')}
    # Omit the opt-in field from legacy/off manifests to preserve their identity.
    similarity = cfg.get('parallel', {}).get('similarity_hints', False)
    return {**({'similarity_hints': True} if similarity is True else {}),
            **({'visual_overview': True} if overview is True else {}),
            'mode': cfg.get('mode'), 'pipeline':cfg.get('pipeline','compact_v1'), 'compact_enabled': compact.get('enabled', False),
            'strategy_policy':cfg.get('parallel',{}).get('strategy_policy','brag_v1'),
            'problem_policy':cfg.get('parallel',{}).get('problem_policy','legacy'),
            'snapshot_mode':cfg.get('snapshot_mode','copy_v1'),
            'recommendation_decay':deepcopy(cfg.get('parallel',{}).get('recommendation_decay',{'enabled':False})),
            'verify-focus-geometry_pose':cfg.get('parallel',{}).get('verify-focus-geometry_pose',False),
            'collision_merge':cfg.get('parallel',{}).get('collision_merge',False),
            'semanic_merge':cfg.get('parallel',{}).get('semanic_merge',False),
            'io_profile': compact.get('io_profile', 'legacy'),
            'advisor_mode': compact.get('advisor_mode', 'legacy'),
            'taxonomy_mode': compact.get('taxonomy_mode', 'legacy'),
            'clip_enabled': compact.get('advisor_embedding', {}).get('enabled', False),
            'standalone_memory_review': compact.get('advisor_mode') == 'mathes_v1' and
                                        compact.get('standalone_memory_review', True),
            'roles': roles}


def _validate(config, profile):
    actual = effective_verifier(config)
    if type(config.get('verification', {}).get('parallel', {}).get('visual_overview', False)) is not bool:
        raise ValueError('E_VERIFIER_PROFILE: visual_overview must be a boolean')
    similarity = config.get('verification', {}).get('parallel', {}).get('similarity_hints', False)
    if type(similarity) is not bool:
        raise ValueError('E_VERIFIER_PROFILE: similarity_hints must be a boolean')
    if similarity and (actual['pipeline'], actual['strategy_policy'], actual['problem_policy']) != (
            'parallel_v1', 'unified_v3', 'hierarchical_v1'):
        raise ValueError('E_VERIFIER_PROFILE: similarity_hints requires parallel_v1/unified_v3/hierarchical_v1')
    if type(actual['verify-focus-geometry_pose']) is not bool:
        raise ValueError('E_VERIFIER_PROFILE: verify-focus-geometry_pose must be a boolean')
    for key in ('collision_merge','semanic_merge'):
        if type(actual[key]) is not bool:
            raise ValueError('E_VERIFIER_PROFILE: '+key+' must be a boolean')
    if actual['problem_policy'] not in ('legacy','hierarchical_v1'):
        raise ValueError('E_VERIFIER_PROFILE: unknown problem_policy')
    if actual['snapshot_mode'] not in ('copy_v1','shared_v1'):
        raise ValueError('E_VERIFIER_PROFILE: unknown snapshot_mode')
    if profile != 'compact' or actual['pipeline'] != 'parallel_v1':
        raise ValueError('E_VERIFIER_PROFILE: expected compact / parallel_v1')
    expected = {'mode': 'api_fixed', 'compact_enabled': True, 'io_profile': 'compact_v1',
                'advisor_mode': 'mathes_v1', 'clip_enabled': False,
                'standalone_memory_review': False}
    mismatches = [key for key, value in expected.items() if actual[key] != value]
    cfg = config['verification']
    taxonomy = cfg.get('compact', {}).get('taxonomy_mode')
    if actual['strategy_policy'] not in ('brag_v1','calibrated_v2','unified_v3'):mismatches.append('strategy_policy')
    if taxonomy!='independent_v1':mismatches.append('taxonomy_mode')
    # Model quality and output budgets are explicit configuration, not a
    # requirement to reproduce the old low-effort performance preset.
    for role in actual['roles']:
        values=actual['roles'][role]
        budget=values['max_output_tokens']
        if (values['reasoning_effort'] not in ('low','medium','high','xhigh') or
                type(budget) is not int or budget<=0 or not values['model']):mismatches.append(role)
    if cfg.get('compact',{}).get('effect_owner')!='independent_vlm':mismatches.append('effect_owner')
    if mismatches:raise ValueError('E_VERIFIER_PROFILE: parallel contract mismatch: '+', '.join(mismatches))
    return actual


class VerifierRuntime:
    def __init__(self, path, profile):
        self.path = Path(path).expanduser().resolve()
        self.profile = profile
        raw = self.path.read_bytes()
        self.config = load_config(self.path, raw=raw)
        self.effective = _validate(self.config, profile)
        self.config_sha256 = _sha(raw)
        self.settings_sha256 = _object_sha(self.config)
        self.verifier_sha256 = _object_sha(self.config.get('verification', {}))
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.pid = os.getpid()
        self._lock = threading.Lock()
        # Track source only: never hash large weights, caches or run artifacts.
        paths = sorted(self._sources())
        self._source_paths = set(paths)
        self._files = {p: self._snapshot(p) for p in paths}
        if self.path != DEFAULTS and 'mathes' in self.config:
            self._files[DEFAULTS] = self._snapshot(DEFAULTS)
        self._files[self.path] = self._snapshot(self.path)
        if self._files[self.path][1] != self.config_sha256:
            raise RuntimeError('E_VERIFIER_RUNTIME_STALE: config changed during startup; reconnect')
        self.code_sha256 = _object_sha({str(p.relative_to(ROOT)): row[1]
                                        for p, row in self._files.items() if p != self.path})
        self._observed = dict(self._files)
        self.manifest_path = None

    @staticmethod
    def _sources():
        return {p for folder in ['native3d','backends/vision','legacy'] for p in (ROOT/folder).rglob('*.py')} | {
            ROOT/'scripts/serve_release.py', ROOT/'configs/models.json'}

    @staticmethod
    def _snapshot(path):
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns)
        return stamp, _sha(path.read_bytes())

    def apply_environment(self):
        from native3d.dependencies import apply_backend
        apply_backend(self.config)
        runtime = self.config.get('runtime', {})
        unexpected = set(runtime) - ENV_KEYS
        if unexpected:
            raise ValueError('Unexpected runtime environment keys: ' + ', '.join(sorted(unexpected)))
        for key, value in runtime.items():
            os.environ[key] = str(value)

    def _changes(self, config):
        changed = []
        with self._lock:
            present = self._sources()
            changed.extend(str(path) for path in sorted(present - self._source_paths))
            for path, original in self._files.items():
                try:
                    stat = path.stat()
                    stamp = (stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns)
                    if stamp != self._observed[path][0]:
                        self._observed[path] = self._snapshot(path)
                    if self._observed[path][1] != original[1]:
                        changed.append(str(path))
                except OSError:
                    changed.append(str(path))
            if _object_sha(config) != self.settings_sha256:
                changed.append('in_memory_config')
        return changed

    def assert_current(self, config=None):
        changed = self._changes(self.config if config is None else config)
        if changed:
            raise RuntimeError('E_VERIFIER_RUNTIME_STALE: loaded configuration/code differs from disk; '
                               'reconnect native-agent-3d before starting verification; changed=' +
                               ', '.join(changed[:4]))

    def completion_receipt(self, config):
        # Preserve completed work, but disclose a deployment changed in flight.
        changed = self._changes(config)
        return {**self.receipt(), 'consistent_at_completion': not changed,
                'changed_during_execution': changed}

    def receipt(self):
        """Pinned identity; this is not a claim that files still match at completion."""
        return {'managed': True, 'profile': self.profile, 'pid': self.pid,
                'started_at': self.started_at, 'config_path': str(self.path),
                'config_sha256': self.config_sha256, 'code_sha256': self.code_sha256,
                'verifier_sha256': self.verifier_sha256,
                'effective_verifier': deepcopy(self.effective)}

    def status(self, config=None):
        actual = self.config if config is None else config
        changed = self._changes(actual)
        return {**self.receipt(), 'consistent': not changed, 'changed_paths': changed,
                'current_effective_verifier': effective_verifier(actual),
                'manifest_path': str(self.manifest_path) if self.manifest_path else None,
                'action': 'reconnect native-agent-3d' if changed else 'none'}

    def write_manifest(self, runs_root):
        folder = Path(runs_root).resolve().parent / 'service_instances'
        folder.mkdir(parents=True, exist_ok=True)
        suffix = self.started_at.replace(':', '').replace('+', '_')
        self.manifest_path = folder / f'verifier_{self.pid}_{suffix}.json'
        self.manifest_path.write_text(json.dumps(self.receipt(), ensure_ascii=False, indent=2), encoding='utf-8')


def load_runtime(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--verifier-profile', choices=('compact',), default='compact')
    args, _ = parser.parse_known_args(argv)
    return VerifierRuntime(config_path(args.config), args.verifier_profile)
