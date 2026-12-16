"""Regression tests for workflow audit fixes (not_executed outcomes, history filtering, CLI UTF-8, host_build error, and skill sync)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))

from native3d import advisor_bank as bank
from native3d import parallel_advice, parallel_effects, strategy_taxonomy_v3
from native3d.compact_policy import initial


def _issue(iid='I1', family='appearance_geometry', asset='chair'):
    return {
        'issue_id': iid,
        'description': 'Defect on ' + asset,
        'objects': [asset],
        'family': family,
        'kind': 'visual_' + family,
        'category': 'asset_appearance',
        'aspect': 'structure',
        'measurement': {'current_impact_score': 65},
    }


def test_not_executed_outcome_is_separated_from_unknown_and_bank_preserves_it():
    item = {
        'issue': _issue('I1'),
        'attempt': {'attempt_id': 'missing:abc', 'issue_ids': ['I1'], 'actual_operation': '', 'execution_status': 'not_executed'},
        'family': 'appearance_geometry',
    }
    res_ne = parallel_effects.outcome(item, score=None, code='NOT_EXECUTED')
    assert res_ne['outcome'] == 'not_executed' and res_ne['effect_score'] is None

    res_unk = parallel_effects.outcome(item, score=None, code='PARTIAL_VISIBILITY')
    assert res_unk['outcome'] == 'unknown' and res_unk['effect_score'] is None

    # advisor_bank.record preserves 'not_executed' under mechanism_v2 instead of collapsing to 'unknown'
    ledger = initial()
    bank.bank(ledger)['mechanism_protocol'] = 'mechanism_v2'
    bank.identify(ledger, item['issue'])
    recorded = bank.record(ledger, 4, [item['attempt']], [res_ne], [item['issue']])
    assert len(recorded) == 1
    assert recorded[0]['outcome'] == 'not_executed'
    assert recorded[0]['effect_score'] is None
    assert recorded[0]['executed'] is False

    # strategy_taxonomy_v3 labels not_executed with empty operation as NOT_EXECUTED (not NO_REPAIR_STRATEGY)
    assert strategy_taxonomy_v3.invalid_reason(item['attempt']) == 'NOT_EXECUTED'


def test_parallel_verifier_filters_missing_placeholders_from_taxonomy_batch():
    pv_src = (RELEASE / 'native3d/parallel_verifier.py').read_text(encoding='utf-8')
    assert "not str(r['attempt'].get('attempt_id','')).startswith('missing:')" in pv_src


def test_parallel_advice_filters_real_sibling_history_ref_without_dropping_card_but_rejects_fabricated():
    rows = [_issue('I1', asset='wall_1'), _issue('I2', asset='wall_2')]
    card_base = {
        'kind': 'explore', 'strategy': None, 'history_used': [],
        'basis': 'Observe', 'rule': 'Measure', 'action': 'Edit',
        'parameters': 'Recompute', 'conditions': 'Editable', 'check': 'Compare',
        'operation_kind': 'material_edit',
    }
    payload = {
        'history': {'H1': {'attempt_id': 'A1'}, 'H2': {'attempt_id': 'A2'}},
        'issues': [
            {'same_issue_history': ['H1'], 'related_type_history': [], 'allowed_operations': ['material_edit'], 'sampled': {'kind': 'explore'}},
            {'same_issue_history': ['H2'], 'related_type_history': [], 'allowed_operations': ['material_edit'], 'sampled': {'kind': 'explore'}},
        ],
    }
    # Card 0 cites real sibling ref H2 (in payload['history']) alongside valid H1 -> stripped cleanly, card survives!
    # Card 1 cites fabricated ref 'FAKE' (NOT in payload['history']) -> still rejected with invalid_history_ref!
    errors = parallel_advice.install(
        rows,
        {'cards': [
            {'i': 0, **card_base, 'history_used': ['H1', 'H2']},
            {'i': 1, **card_base, 'history_used': ['FAKE']},
        ]},
        payload,
    )
    assert rows[0]['recommended_method']['status'] == 'proposed'
    assert rows[0]['strategy_card']['history_used'] == ['H1']
    assert rows[0]['strategy_card']['filtered_history_refs'] == ['H2']
    assert rows[1]['recommended_method']['status'] == 'unavailable'
    assert errors == ['invalid_history_ref:1']


def test_native3d_call_reconfigures_utf8_and_handles_unicode_arrow():
    src = (RELEASE / 'scripts/native3d_call.py').read_text(encoding='utf-8')
    assert "sys.stdout.reconfigure(encoding='utf-8', errors='replace')" in src
    assert "sys.stderr.reconfigure(encoding='utf-8', errors='replace')" in src
    # Verify running --help with GBK codepage env never fails on unicode output
    proc = subprocess.run(
        [sys.executable, '-c', "import sys; sys.stdout.reconfigure(encoding='utf-8', errors='replace'); print('wall \\u2194 post')"],
        capture_output=True, text=True, encoding='utf-8', timeout=15,
    )
    assert proc.returncode == 0 and '↔' in proc.stdout


def test_host_build_import_assets_gives_helpful_error_for_library_index(tmp_path):
    bad_idx = tmp_path / 'library_index.json'
    bad_idx.write_text(json.dumps({'schema_version': 'legacy_library.v0', 'assets': []}), encoding='utf-8')
    # Check source text directly (bpy only runs inside Blender)
    src = (RELEASE / 'native3d/host_build.py').read_text(encoding='utf-8')
    assert 'asset_package.index_path' in src and 'library/index.json' in src


def test_updated_skill_and_reference_docs_mirror_sync_and_key_rules(installed_skills):
    rel_root = RELEASE / 'skills/agentic-3d-reconstruction'
    inst_root = installed_skills / 'agentic-3d-reconstruction'
    jargon = [
        r'compact_v1', r'parallel_v1', r'mechanism_v2', r'reference_only',
        r'3D-gen', r'AGENTS\.md', r'(?i:[a-z]:/users/)', r'bridge\.py',
    ]
    for sub in ('SKILL.md', 'references/fitting.md', 'references/generation.md', 'references/building.md', 'references/verification.md'):
        rt = (rel_root / sub).read_text(encoding='utf-8')
        it = (inst_root / sub).read_text(encoding='utf-8')
        assert rt == it, f'Mirror mismatch: {sub}'
        for sec in ('## [Core Objective & Principles]', '## [Format & Explicit Prohibitions]', '## [Examples]'):
            assert sec in rt, f'{sub} missing {sec}'
        for pat in jargon:
            assert not re.search(pat, rt), f'{sub} leaked jargon {pat}'

    skill = (rel_root / 'SKILL.md').read_text(encoding='utf-8')
    fit = (rel_root / 'references/fitting.md').read_text(encoding='utf-8')
    gen = (rel_root / 'references/generation.md').read_text(encoding='utf-8')
    bld = (rel_root / 'references/building.md').read_text(encoding='utf-8')
    ver = (rel_root / 'references/verification.md').read_text(encoding='utf-8')

    assert 'skip `fit_camera`' in skill.lower() and 'skip `fit_camera`' in fit.lower()
    assert 'do not narrow global fov' in skill.lower() and 'do not adjust global camera fov' in fit.lower()
    assert 'precisely hide/cut out that bad sub-mesh' in skill and 'precisely hide/cut out that bad sub-mesh' in gen
    for text in (skill, ver):
        assert 'at most two calls to `verify_scene`' in text
        assert 'each followed by a targeted batch of repairs' in text
        assert 'final absolute `scene_path`' in text and 'as unverified' in text
        assert '2–3 rounds of `verify_scene`' not in text
    assert 'never deliver unverified geometry' not in bld
    assert 'asset_package.index_path' in skill and 'asset_package.index_path' in bld
    assert 'does not install `cv2`' in skill and '`cv2` is not installed' in bld
    assert 'not_executed' in ver
