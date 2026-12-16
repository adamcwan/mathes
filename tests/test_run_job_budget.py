"""Tests for toggleable creator_batch.run_job_budget."""
import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
import pytest
from PIL import Image

from native3d.asset_batches import configured_job_budget
from native3d.delivery import project
from native3d.server import build_server
from native3d.service import SceneService
from native3d.specialists import Specialists
from test_service import Engine, Verifier

RELEASE = Path(__file__).resolve().parents[1]


class _FakeJob:
    def __init__(self, job_id, asset_id, idempotency_key):
        self.job_id = job_id
        self.asset_id = asset_id
        self.idempotency_key = idempotency_key
        self.status = 'QUEUED'
        self.revision = 0
        self.error_code = None
        self.error_message = None
        self.verifier_reports = []
        self.constraints = SimpleNamespace(target_dimensions_m=None, required_parts=[])

    def current_revision(self):
        return None

    def compact_summary(self):
        return {
            'next_allowed_actions': ['status'],
            'usage': {'provider_calls': 0},
            'published': None,
            'visual_verdict': None,
            'review_required': False,
            'review_feedback': None,
            'latest_verifier_feedback': '',
        }


class _FakeStore:
    def __init__(self, jobs_root):
        self.jobs_root = Path(jobs_root)
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._jobs = {}
        self._by_key = {}

    def job_dir(self, job_id):
        d = self.jobs_root / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def list_jobs(self):
        return list(self._jobs.values())

    def find_by_idempotency(self, key):
        return self._by_key.get(key)

    def load(self, job_id):
        return self._jobs[job_id]

    def add(self, asset_id, idempotency_key):
        existing = self._by_key.get(idempotency_key)
        if existing:
            return existing
        job_id = f'job_{len(self._jobs) + 1:04d}'
        job = _FakeJob(job_id, asset_id, idempotency_key)
        self._jobs[job_id] = job
        self._by_key[idempotency_key] = job
        return job


def _make_service(tmp_path, creator_batch_cfg):
    tmp_path = Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    v = Verifier()
    v.config = {
        'harness_protocol': 'native_assisted_build_v1',
        'verification': {'mode': 'api_fixed'},
        'creator_batch': dict(creator_batch_cfg),
    }
    engine = Engine()
    service = SceneService(tmp_path / 'runs', engine, v)
    ref = tmp_path / 'reference.png'
    Image.new('RGB', (32, 32)).save(ref)
    init_card = service.initialize('run', 'Budget test', str(ref))

    store = _FakeStore(service.paths('run').root / 'asset_jobs')
    fake_creator = SimpleNamespace(
        store=store,
        fast_generation_single_attempt=True,
        trusted_canonical_receipts=False,
    )
    v.creator = lambda *a, **k: fake_creator
    v.creator_data = lambda *a, **k: fake_creator
    v._pump = lambda *a, **k: None

    def create(paths, items, _engine):
        out = []
        for item in items:
            job = store.add(item['asset_id'], item['idempotency_key'])
            out.append({'ok': True, 'data': {'job_id': job.job_id}})
        return out

    v.create = create
    return service, init_card, store


def _items(prefix, count, repair_of=None):
    rows = []
    for i in range(count):
        row = {
            'asset_id': f'{prefix}_{i}',
            'description': f'Asset {prefix}_{i}',
            'idempotency_key': f'k_{prefix}_{i}',
        }
        if repair_of is not None and i == count - 1:
            row['repair_of'] = repair_of
        rows.append(row)
    return rows


def test_deployed_configs_default_run_job_budget_disabled_with_cap_6_ready():
    for name in ('deployed_codex_compact.json',):
        cfg = json.loads((RELEASE / 'configs' / name).read_text(encoding='utf-8'))
        block = cfg['creator_batch']['run_job_budget']
        assert block == {'enabled': False, 'max_jobs': 6}, name
        assert configured_job_budget(cfg) is None
    assert configured_job_budget({'creator_batch': {'run_job_budget': {'enabled': True, 'max_jobs': 6}}}) == 6
    assert configured_job_budget({}) is None
    assert configured_job_budget({'creator_batch': {'run_job_budget': {'enabled': False, 'max_jobs': 6}}}) is None
    with pytest.raises(ValueError, match='max_jobs'):
        configured_job_budget({'creator_batch': {'run_job_budget': {'enabled': True, 'max_jobs': 0}}})
    with pytest.raises(ValueError, match='max_jobs'):
        configured_job_budget({'creator_batch': {'run_job_budget': {'enabled': True, 'max_jobs': True}}})


def test_disabled_toggle_is_identical_to_baseline_behavior_and_schema(tmp_path):
    base_svc, base_init, _ = _make_service(tmp_path / 'base', {'max_concurrent_jobs': 6})
    off_svc, off_init, off_store = _make_service(
        tmp_path / 'off',
        {'max_concurrent_jobs': 6, 'run_job_budget': {'enabled': False, 'max_jobs': 6}},
    )

    # 1. initialize execution_profile identical and omits creator_run_max_jobs
    base_init_proj = project(base_init, operation='initialize')
    off_init_proj = project(off_init, operation='initialize')
    assert 'creator_run_max_jobs' not in off_init_proj['execution_profile']
    assert off_init_proj['execution_profile'] == base_init_proj['execution_profile']

    # 2. MCP tool description identical when disabled
    async def tool_desc(svc):
        tools = await build_server(svc).list_tools()
        return next(t for t in tools if t.name == 'create_asset_batch').description

    base_desc = asyncio.run(tool_desc(base_svc))
    off_desc = asyncio.run(tool_desc(off_svc))
    assert off_desc == base_desc
    assert 'creator_run_max_jobs' not in off_desc

    # 3. Submitting 8 items (> max_jobs=6) succeeds when disabled, and projected receipts match baseline schema
    base_create = project(base_svc.create_asset_batch('run', _items('a', 8), 'b1'), operation='create_asset_batch')
    off_create = project(off_svc.create_asset_batch('run', _items('a', 8), 'b1'), operation='create_asset_batch')
    assert len(off_store.list_jobs()) == 8
    assert 'job_budget' not in off_create['batch']
    assert set(off_create['batch'].keys()) == set(base_create['batch'].keys())
    assert off_create['omitted_fields'] == base_create['omitted_fields']

    bid = off_create['batch']['batch_id']
    base_get = project(base_svc.get_asset_batch('run', base_create['batch']['batch_id']), operation='get_asset_batch')
    off_get = project(off_svc.get_asset_batch('run', bid), operation='get_asset_batch')
    assert 'job_budget' not in off_get['batch']
    assert set(off_get['batch'].keys()) == set(base_get['batch'].keys())


def test_specialists_scheduler_run_max_jobs_respects_toggle(tmp_path):
    engine = Engine()
    engine.executable = str(tmp_path / 'fake_blender.exe')
    cache_cfg = {'enabled': True, 'root': str(tmp_path / 'cache')}
    p_off = SimpleNamespace(root=tmp_path / 'off_run')
    (p_off.root / 'assets').mkdir(parents=True)
    sp_off = Specialists({
        'harness_protocol': 'native_assisted_build_v1',
        'asset_cache': cache_cfg,
        'creator_batch': {'scheduling_protocol': 'stage_queues_v1', 'run_job_budget': {'enabled': False, 'max_jobs': 6}},
    })
    assert sp_off.creator_data(p_off, engine).scheduler.config.run_max_jobs == 32

    p_legacy = SimpleNamespace(root=tmp_path / 'legacy_run')
    (p_legacy.root / 'assets').mkdir(parents=True)
    sp_legacy = Specialists({
        'harness_protocol': 'native_assisted_build_v1',
        'asset_cache': cache_cfg,
        'creator_batch': {'scheduling_protocol': 'stage_queues_v1', 'run_max_jobs': 8, 'run_job_budget': {'enabled': False, 'max_jobs': 6}},
    })
    assert sp_legacy.creator_data(p_legacy, engine).scheduler.config.run_max_jobs == 8

    p_on = SimpleNamespace(root=tmp_path / 'on_run')
    (p_on.root / 'assets').mkdir(parents=True)
    sp_on = Specialists({
        'harness_protocol': 'native_assisted_build_v1',
        'asset_cache': cache_cfg,
        'creator_batch': {'scheduling_protocol': 'stage_queues_v1', 'run_job_budget': {'enabled': True, 'max_jobs': 6}},
    })
    assert sp_on.creator_data(p_on, engine).scheduler.config.run_max_jobs == 6


def test_enabled_toggle_enforces_preflight_budget_and_reports_live_remaining(tmp_path):
    svc, init_card, store = _make_service(
        tmp_path,
        {'max_concurrent_jobs': 6, 'run_job_budget': {'enabled': True, 'max_jobs': 6}},
    )

    # 1. initialize exposes creator_run_max_jobs=6 through delivery projection
    init_proj = project(init_card, operation='initialize')
    assert init_proj['execution_profile']['creator_run_max_jobs'] == 6

    # 2. MCP tool description mentions hard cap
    async def tool_desc():
        tools = await build_server(svc).list_tools()
        return next(t for t in tools if t.name == 'create_asset_batch').description

    desc = asyncio.run(tool_desc())
    assert 'creator_run_max_jobs' in desc and 'over-budget' in desc

    # 3. Single over-budget batch of 7 fails fast with 0 jobs burned and does NOT poison batch idempotency_key
    with pytest.raises(ValueError, match='E_ASSET_JOB_BUDGET_EXCEEDED'):
        svc.create_asset_batch('run', _items('hero', 7), 'batch_1')
    assert len(store.list_jobs()) == 0

    # 4. Retry SAME batch_1 key trimmed to 4 items succeeds and reports remaining=2
    r1 = project(svc.create_asset_batch('run', _items('hero', 4), 'batch_1'), operation='create_asset_batch')
    assert r1['batch']['job_budget'] == {'max_jobs': 6, 'used_jobs': 4, 'remaining_jobs': 2}
    g1 = project(svc.get_asset_batch('run', r1['batch']['batch_id']), operation='get_asset_batch')
    assert g1['batch']['job_budget'] == {'max_jobs': 6, 'used_jobs': 4, 'remaining_jobs': 2}

    # 5. Second batch requesting 3 new items is rejected without burning slots
    with pytest.raises(ValueError, match='E_ASSET_JOB_BUDGET_EXCEEDED'):
        svc.create_asset_batch('run', _items('extra', 3), 'batch_2')
    assert len(store.list_jobs()) == 4

    # 6. Second batch trimmed to 2 new items (including a repair_of) succeeds and hits remaining=0
    r2 = project(
        svc.create_asset_batch('run', _items('extra', 2, repair_of='hero_0'), 'batch_2'),
        operation='create_asset_batch',
    )
    assert r2['batch']['job_budget'] == {'max_jobs': 6, 'used_jobs': 6, 'remaining_jobs': 0}

    # 7. Any 7th new job (including repair_of) is rejected
    with pytest.raises(ValueError, match='E_ASSET_JOB_BUDGET_EXCEEDED'):
        svc.create_asset_batch('run', _items('rep', 1, repair_of='hero_1'), 'batch_3')
    assert len(store.list_jobs()) == 6

    # 8. Idempotent replay of existing batch or existing item idempotency keys does NOT double-count
    replay_batch = project(svc.create_asset_batch('run', _items('hero', 4), 'batch_1'), operation='create_asset_batch')
    assert replay_batch['batch']['job_budget'] == {'max_jobs': 6, 'used_jobs': 6, 'remaining_jobs': 0}
    replay_item = project(svc.create_asset_batch('run', _items('hero', 1), 'batch_replay_item'), operation='create_asset_batch')
    assert replay_item['batch']['job_budget'] == {'max_jobs': 6, 'used_jobs': 6, 'remaining_jobs': 0}
    assert len(store.list_jobs()) == 6


def test_dual_mirror_skills_budget_branching_and_cleanliness(installed_skills):
    rel_root = RELEASE / 'skills/agentic-3d-reconstruction'
    inst_root = installed_skills / 'agentic-3d-reconstruction'
    jargon = [
        r'compact_v1', r'parallel_v1', r'mechanism_v2', r'reference_only',
        r'3D-gen', r'AGENTS\.md', r'(?i:[a-z]:/users/)', r'bridge\.py',
    ]
    for sub in ('SKILL.md', 'references/generation.md', 'references/assets.md'):
        rt = (rel_root / sub).read_text(encoding='utf-8')
        it = (inst_root / sub).read_text(encoding='utf-8')
        assert rt == it, f'Mirror mismatch: {sub}'
        for sec in ('## [Core Objective & Principles]', '## [Format & Explicit Prohibitions]', '## [Examples]'):
            assert sec in rt, f'{sub} missing {sec}'
        for pat in jargon:
            assert not re.search(pat, rt), f'{sub} leaked jargon {pat}'

    skill = (rel_root / 'SKILL.md').read_text(encoding='utf-8')
    gen = (rel_root / 'references/generation.md').read_text(encoding='utf-8')
    assets = (rel_root / 'references/assets.md').read_text(encoding='utf-8')

    for txt in (skill, gen, assets):
        assert 'creator_run_max_jobs' in txt
    assert '6–10' in skill and '6–10' in assets
    assert 'remaining_jobs == 0' in skill and 'remaining_jobs == 0' in assets
    assert 'E_ASSET_JOB_BUDGET_EXCEEDED' in gen and 'E_ASSET_JOB_BUDGET_EXCEEDED' in assets
    for tier in ('P0', 'P1', 'P2', 'P3'):
        assert tier in gen
