"""Regression tests for harness cleanup, prompt bounds, primary-op attribution, and Blender helpers."""
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

from native3d import (
    advisor_bank,
    advisor_taxonomy,
    compact_service,
    dhs_delivery,
    external_scene,
    parallel_advice,
    parallel_effects,
    perception_wire,
    quality_candidates,
    strategy_taxonomy_v3,
)
from native3d.compact_policy import initial
from native3d.storage import digest, write


RELEASE = Path(__file__).resolve().parents[1]
from native3d.config import _blender
import os
BLENDER = Path(os.getenv('NATIVE3D_TEST_BLENDER') or _blender())


def test_shared_ops_include_procedural_rebuild_preserving_legacy_indices():
    expected_prefix = [
        'root_pose', 'uniform_scale', 'quality_replacement', 'geometry_edit',
        'material_edit', 'camera', 'lighting', 'combined', 'unknown',
    ]
    assert advisor_taxonomy.KINDS[:9] == expected_prefix
    assert advisor_taxonomy.KINDS[9] == 'procedural_rebuild'
    assert parallel_advice.OPS == advisor_taxonomy.KINDS
    assert strategy_taxonomy_v3.OPS == advisor_taxonomy.KINDS


def test_formal_batch_auto_detects_asset_replaced_from_manifest_sha():
    ledger = initial()
    issue = {'issue_id': 'I_piano', 'objects': ['piano'], 'family': 'appearance_geometry', 'description': 'Piano shape wrong'}
    ledger['recommendations'] = [issue]
    task = {
        'version': 6,
        'baseline_asset_bindings': [{'instance_id': 'piano', 'objects': ['piano'], 'source_asset_id': 'piano_set'}],
        'asset_bindings': [{'instance_id': 'piano', 'objects': ['piano'], 'source_asset_id': 'piano_corrected'}],
        'baseline_manifest': {'objects': {'piano': {'native3d_is_root': True, 'native3d_asset_sha256': 'sha_old', 'native3d_source_asset_id': 'piano_set'}}},
        'manifest': {'objects': {'piano': {'native3d_is_root': True, 'native3d_asset_sha256': 'sha_new', 'native3d_source_asset_id': 'piano_corrected'}}},
        'compact_attempts': [{
            'attempt_id': 'music_piano_v6',
            'issue_ids': ['I_piano'],
            'actual_operation': 'Replaced old piano with corrected package and re-aligned',
            'motivation': 'Local edits failed',
            'mechanism': 'Whole replacement',
            'execution_status': 'executed',
            'execution_ref': 'E1',
        }],
    }
    batch = parallel_effects.formal_batch(task, ledger)
    assert len(batch) == 1
    assert batch[0]['attempt'].get('asset_replaced') is True


def test_perception_wire_normalizes_flat_binding_pair_and_preserves_layout():
    nodes = [{'id': f'n{i}', 'label': f'node {i}', 'candidates': []} for i in range(1, 31)]
    cands = [{'id': 'c1'}]
    chain = {'nodes': [{'id': 'b1', 'brick': 'get_mask', 'targets': ['n1']}], 'proposed': {'nodes': []}}
    packet = {
        'identities': {'nodes': nodes},
        'geometry': {'candidate_measurements': cands},
        'completed_plan': chain,
        'chain_result': [],
        'remaining_revisions': 0,
    }
    raw_l = [[i, [0.1 * i, -1.0, 0.0], [0.5, 0.5, 0.8], [0.0, 1.0]] for i in range(1, 31)]
    raw = {'l': raw_l, 'g': [[1, 'on', 2]], 'b': [29, 0], 'r': [0, ['b1'], 'ok']}
    decoded = perception_wire.prepare('spatial', packet, False)['decode'](raw)
    assert len(decoded['layout']) == 30
    assert decoded['layout']['n1']['position_xyz'] == [0.1, -1.0, 0.0]
    assert decoded['bindings'] == {'n29': None}
    assert decoded['scene_graph'] == [['n1', 'on', 'n2']]
    assert 'normalized_flat_binding_pair' in decoded['chain_review'].get('decode_warnings', [])


def test_cross_version_journal_aggregation_recovers_all_intermediate_repairs(tmp_path):
    # Simulate scene_v3 -> scene_v4 (repairs r1..r3) -> scene_v5 (repairs r4)
    v3 = tmp_path / 'scene_v3.blend'; v3.write_bytes(b'blend-v3')
    v4 = tmp_path / 'scene_v4.blend'; v4.write_bytes(b'blend-v4')
    v5 = tmp_path / 'scene_v5.blend'; v5.write_bytes(b'blend-v5')
    s3, s4, s5 = digest(v3), digest(v4), digest(v5)
    shared = tmp_path / 'native3d_repair_journal.jsonl'
    rows = [
        {'scene_path': str(v3), 'sha256': s3, 'saved_at': 100.0, 'addresses_issue_ids': [], 'repair_attempts': []},
        {'scene_path': str(v4), 'sha256': s4, 'saved_at': 200.0, 'addresses_issue_ids': ['I1', 'I2'],
         'repair_attempts': [{'attempt_id': 'a1', 'issue_ids': ['I1'], 'actual_operation': 'root_pose'},
                             {'attempt_id': 'a2', 'issue_ids': ['I2'], 'actual_operation': 'material_edit'}]},
        {'scene_path': str(v5), 'sha256': s5, 'saved_at': 300.0, 'addresses_issue_ids': ['I3'],
         'repair_attempts': [{'attempt_id': 'a3', 'issue_ids': ['I3'], 'actual_operation': 'lighting'}]},
    ]
    shared.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    # Re-use exact slice logic from external_scene.py via a minimal stub service
    class DummyPaths:
        def __init__(self, root):
            self.root = root
            self.lock = root / 'lock'
            self.scene = root / 'scene.blend'
        def checkpoint(self, v):
            p = self.root / f'cp_{v}.blend'; p.write_bytes(b'cp'); return p

    class DummyService:
        def __init__(self, root):
            self._p = DummyPaths(root)
            self.specialists = None
            self.engine = type('E', (), {
                'inspect': lambda _, p: {'objects': {}, 'cameras': {}, 'external_dependencies': []},
                'inspect_fast': lambda _, p: {'objects': {}, 'cameras': {}, 'external_dependencies': []},
            })()
            self.state = {
                'version': 1, 'scene_sha256': s3, 'reference_image': str(ref_img),
                'manifest': {}, 'issues': {},
                'target_graph': {'inventory': [], 'relations': []}, 'asset_bindings': [], 'events': [],
                'external_scene': {'path': str(v3), 'sha256': s3, 'dependencies': []},
            }
            self.committed = None
        def paths(self, _): return self._p
        def _load(self, _): return self.state
        def _save(self, _, s): self.state = s
        def _check_scene(self, *_): pass
        def _commit(self, p, state, frozen, manifest, kind, msg, ids, key, fp, extra=None):
            state['version'] += 1
            state['events'].append({'after_version': state['version'], 'ok': True, **(extra or {})})
            self.committed = (ids, extra)

    ref_img = tmp_path / 'ref.png'; ref_img.write_bytes(b'png')
    run_root = tmp_path / 'run'; (run_root / 'state/native_saves').mkdir(parents=True)
    svc = DummyService(run_root)
    external_scene.ingest(svc, 'r1', str(v5))
    saved_journal = json.loads((run_root / 'state/native_saves' / f'{s5}.json').read_text(encoding='utf-8'))
    all_aids = [a['attempt_id'] for rec in saved_journal['records'] for a in rec.get('repair_attempts', [])]
    assert all_aids == ['a1', 'a2', 'a3']

    # Also verify legacy sibling *.native3d.jsonl fallback when native3d_repair_journal.jsonl is absent
    shared.unlink()
    for p_blend, row in ((v3, rows[0]), (v4, rows[1]), (v5, rows[2])):
        p_blend.with_suffix('.native3d.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    run_root2 = tmp_path / 'run2'; (run_root2 / 'state/native_saves').mkdir(parents=True)
    svc2 = DummyService(run_root2)
    external_scene.ingest(svc2, 'r2', str(v5))
    saved_journal2 = json.loads((run_root2 / 'state/native_saves' / f'{s5}.json').read_text(encoding='utf-8'))
    all_aids2 = [a['attempt_id'] for rec in saved_journal2['records'] for a in rec.get('repair_attempts', [])]
    assert all_aids2 == ['a1', 'a2', 'a3']


def test_compact_commit_populates_external_scene_sha_for_dhs_delivery(tmp_path):
    run_root = tmp_path / 'run'
    (run_root / 'exports').mkdir(parents=True)
    (run_root / 'memory/verifier').mkdir(parents=True)
    scene_file = tmp_path / 'scene.blend'; scene_file.write_bytes(b'scene-bytes')
    ref_file = tmp_path / 'ref.png'; ref_file.write_bytes(b'ref-bytes')
    render_file = tmp_path / 'render.png'; render_file.write_bytes(b'render-bytes')
    scene_sha = digest(scene_file)

    class Paths:
        root = run_root
        lock = run_root / 'lock'
        scene = scene_file

    state = {
        'version': 2, 'scene_sha256': scene_sha, 'graph_version': 1,
        'reference_image': str(ref_file),
        'manifest': {'cameras': {'Cam': {'lens': 35}}, 'active_camera': 'Cam'},
        'external_scene': {'path': str(scene_file), 'sha256': scene_sha},
        'issues': {}, 'reports': [], 'compact_verifier': initial(),
    }

    class Svc:
        def _load(self, _): return state
        def _save(self, _, s): pass
        def _card(self, p, s, ok, report, artifacts): return {'ok': ok, 'report': report}

    folder = run_root / 'verifications/V1'; folder.mkdir(parents=True)
    report = {
        'verification_id': 'V1', 'verified_version': 2, 'status': 'completed',
        'execution_status': 'completed', 'coverage_status': 'partial',
        'issues': [], 'evidence': [{'evidence_id': 'visual_current', 'path': str(render_file)}],
        'compact_verifier': {'ledger': initial()},
    }
    task = {'graph_version': 1, 'external_scene': {'path': str(scene_file), 'sha256': scene_sha}}
    compact_service.commit(Svc(), Paths(), report, task, folder)
    assert report['external_scene_sha256'] == scene_sha
    receipt = dhs_delivery.snapshot_receipt(Paths(), state, report, scene_file)
    assert receipt['verification_status'] == 'completed'
    assert receipt['image_is_current_verified_snapshot'] is True
    assert receipt['image_path'] and Path(receipt['image_path']).is_file()


def test_prompt_snowballing_bounds_across_six_rounds():
    # 1. quality_candidates bounds facets & historical_only backlog
    backlog = []
    for i in range(30):
        facets = [{'description': f'Old wording {r} ' + ('x' * 250), 'member_ref': 'self', 'measurement': {}} for r in range(8)]
        backlog.append({
            'issue_id': f'I_{i}', 'objects': [f'obj_{i}'], 'family': 'appearance_geometry', 'subtype': 'shape',
            'description': 'x' * 300, 'severity_score': 80 - i, 'facets': facets, 'persistent_rounds': 5,
        })
    cand = quality_candidates.Candidates([f'obj_{i}' for i in range(30)], backlog, autonomous=True)
    picked, audit, _ = cand.candidate_pool({'visual_region_1': []}, 3, 6)
    pkt = cand.packet(picked, [])
    assert audit['_dedup']['historical_only_added'] <= 12
    assert all(len(p['facets']) <= 2 for p in pkt)
    assert all(len(f['description']) <= 280 for p in pkt for f in p['facets'])
    assert len(json.dumps(pkt, ensure_ascii=False)) < 25000

    # 2. parallel_advice caps related history to <= 3 & strips noisy script paths
    ledger = initial()
    b = advisor_bank.bank(ledger)
    b['problem_types']['P_pose'] = {'problem_type_id': 'P_pose', 'label': 'pose'}
    b['instances']['I_target'] = {'issue_instance_id': 'I_target', 'objects': ['chair'], 'problem_type_id': 'P_pose'}
    b['instances']['I_other'] = {'issue_instance_id': 'I_other', 'objects': ['table'], 'problem_type_id': 'P_pose'}
    for idx in range(12):
        b['attempts'][f'C_{idx}'] = {
            'case_id': f'C_{idx}', 'attempt_id': f'A_{idx}', 'issue_instance_id': 'I_other',
            'motivation': 'm' * 400, 'mechanism': 'k' * 400, 'actual_operation': 'root_pose',
            'parameters': {'script': '/very/long/path/script.py', 'dx': idx * 0.1},
            'execution_status': 'executed', 'executed': True,
            'effect_score': -0.5 if idx == 11 else idx * 0.08,
        }
    row = {'issue_id': 'I_target', 'issue_instance_id': 'I_target', 'problem_type_id': 'P_pose',
           'family': 'pose', 'objects': ['chair'], 'description': 'd' * 400, 'severity_score': 70, 'persistent_rounds': 1}
    payload = parallel_advice.prepare(ledger, [row], {'version': 4, 'construction_policy': {'revision_policy': 'evidence_revision_v1'}}, {}, set())
    assert len(payload['issues'][0]['related_type_history']) == 3
    assert all('script' not in h['parameters'] for h in payload['history'].values())
    assert len(payload['issues'][0]['issue']) <= 240

    # 3. parallel_effects spatial_packet strips positive_rechecks & bounds neighbors/evidence
    probe = {
        'assets': {f'a{i}': {'center': [float(i), 0.0, 0.0], 'dimensions': [1.0, 1.0, 1.0]} for i in range(10)},
        'supports': [{'subject': 'a0', 'target': f'a{i}', 'gap_m': 0.01, 'huge_blob': 'z' * 5000} for i in range(1, 10)],
        'pairs': [{'a': 'a0', 'b': f'a{i}', 'status': 'confirmed', 'penetration_lower_bound_m': 0.02, 'huge_blob': 'z' * 5000} for i in range(1, 10)],
    }
    branches = {
        'physics': {
            'issues': [{'issue_id': f'P{i}', 'kind': 'physics_penetration', 'objects': ['a0', f'a{i}'],
                        'description': 'd' * 400, 'recommendation': 'r' * 2000} for i in range(1, 10)],
            'positive_rechecks': [{'issue_id': f'OK{i}', 'objects': ['a0'], 'explanation': 'ok' * 500} for i in range(20)],
        }
    }
    sp = parallel_effects.spatial_packet(['a0'], probe, branches, family_name='collision')
    assert len(sp['poses']) <= 3
    assert len(sp['evidence']) <= 4
    assert all('recommendation' not in e for e in sp['evidence'])
    assert len(json.dumps(sp, ensure_ascii=False)) < 8000

    # 4. parallel_verifier does not replay previous_turns=[first_turn] in global_round2
    pv_src = (RELEASE / 'native3d/parallel_verifier.py').read_text(encoding='utf-8')
    assert 'previous_turns=[first_turn]' not in pv_src


def test_main_agent_skill_sync_and_helper_directory_match(installed_skills):
    rel_skill = RELEASE / 'skills/agentic-3d-reconstruction/SKILL.md'
    inst_skill = installed_skills / 'agentic-3d-reconstruction/SKILL.md'
    rel_text = rel_skill.read_text(encoding='utf-8')
    assert inst_skill.read_text(encoding='utf-8') == rel_text
    for heading in ('## [Core Objective & Principles]', '## [Format & Explicit Prohibitions]', '## [Examples]'):
        assert heading in rel_text
    assert '{{MATHES_PYTHON}}' in rel_text
    assert 'never review' not in rel_text
    assert 'six distinct visual' not in rel_text

    # Every helper named in SKILL.md must exist in host_helpers.py and its top-25-line quick reference
    helper_file = RELEASE / 'native3d/host_helpers.py'
    helper_lines = helper_file.read_text(encoding='utf-8').splitlines()
    top25 = '\n'.join(helper_lines[:25])
    from native3d import host_helpers
    imported_names = []
    for m in re.finditer(r'from native3d\.host_helpers import ([^\n`]+)', rel_text):
        imported_names.extend([x.strip() for x in m.group(1).split(',') if x.strip()])
    assert len(imported_names) >= 12
    for fn in imported_names:
        assert hasattr(host_helpers, fn), f'Missing helper function: {fn}'
        assert fn in top25, f'Helper missing from top-25 quick reference: {fn}'
    assert (RELEASE / 'scripts/native3d_call.py').is_file()


def test_p0_prompts_three_part_consistency_and_zero_jargon(installed_skills):
    from native3d import advice_policy, strategy_context_v3

    jargon = [
        r'\bS0[1-9]\b', r'\bS1[0-9]\b', r'\bS20\b',
        r'compact_v1', r'parallel_v1', r'mechanism_v2', r'reference_only',
        r'\bALT\b', r's1/s5', r'AGENTS\.md', r'Top-half',
    ]
    runtime_prompts = {
        'ADVICE_PROMPT_V2': advice_policy.ADVICE_PROMPT_V2,
        'strategy_context_v3.CORE': strategy_context_v3.CORE,
        'quality_candidates.LOCAL_PROMPT': quality_candidates.LOCAL_PROMPT,
        'quality_candidates.GLOBAL_PROMPT': quality_candidates.GLOBAL_PROMPT,
    }
    for name, text in runtime_prompts.items():
        for sec in ('[Core Objective & Principles]', '[Format & Explicit Prohibitions]', '[Examples]'):
            assert sec in text, f'{name} missing {sec}'
        for pat in jargon:
            assert not re.search(pat, text), f'{name} leaked jargon pattern {pat}'

    assert '9=procedural_rebuild' in advice_policy.ADVICE_PROMPT_V2
    assert 'procedural_rebuild' in strategy_context_v3.CORE
    assert 'S_whole_asset_regeneration_v3' in strategy_context_v3.CORE
    assert 'minor details' in quality_candidates.LOCAL_PROMPT
    assert 'observe = marginal cosmetic difference' in quality_candidates.GLOBAL_PROMPT
    assert 'variations belong in observe even on large assets' in quality_candidates.GLOBAL_PROMPT
    pv_src = (RELEASE / 'native3d/parallel_verifier.py').read_text(encoding='utf-8')
    assert 'if autonomous and unified:\n                    advice_prompt=advice_policy.ADVICE_PROMPT_V2' in pv_src

    # Verify all 3 P0 Skill/Reference docs match across release and installed mirrors
    inst_root = installed_skills
    rel_root = RELEASE / 'skills'
    for sub in (
        'agentic-3d-reconstruction/references/verification.md',
        'agentic-3d-reconstruction/references/perception.md',
        'native3d-verifier/SKILL.md',
    ):
        rel_text = (rel_root / sub).read_text(encoding='utf-8')
        inst_text = (inst_root / sub).read_text(encoding='utf-8')
        assert rel_text == inst_text, f'Mirror mismatch for {sub}'
        for sec in ('## [Core Objective & Principles]', '## [Format & Explicit Prohibitions]', '## [Examples]'):
            assert sec in rel_text, f'{sub} missing {sec}'
        for pat in jargon:
            assert not re.search(pat, rel_text), f'{sub} leaked jargon pattern {pat}'
        for stale in ('major_errors_only', 'never review', 'six distinct visual', 'low reasoning for inventory'):
            assert stale not in rel_text, f'{sub} still has stale text {stale}'

    perc_text = (rel_root / 'agentic-3d-reconstruction/references/perception.md').read_text(encoding='utf-8')
    assert 'GPT-6.1-Sol' in perc_text and '{{MATHES_CONFIG}}' in perc_text
    assert not re.search(r'(?i)[a-z]:/users/', perc_text)
    ver_skill = (rel_root / 'native3d-verifier/SKILL.md').read_text(encoding='utf-8')
    assert 'coverage_status="partial"' in ver_skill


def test_p1_prompts_three_part_consistency_and_zero_jargon(installed_skills):
    from native3d import creator_correction, strategy_context_v3

    jargon = [
        r'compact_v1', r'parallel_v1', r'mechanism_v2', r'reference_only',
        r'draft/refine/two-BEV', r'3D-gen', r'AGENTS\.md', r'(?i:[a-z]:/users/)',
    ]

    # 1. Main SKILL.md cleaned of remaining jargon
    rel_root = RELEASE / 'skills'
    inst_root = installed_skills
    main_skill = (rel_root / 'agentic-3d-reconstruction/SKILL.md').read_text(encoding='utf-8')
    assert (inst_root / 'agentic-3d-reconstruction/SKILL.md').read_text(encoding='utf-8') == main_skill
    for pat in (*jargon, r'bridge\.py'):
        assert not re.search(pat, main_skill), f'SKILL.md leaked {pat}'

    # 2. Perception wire 5 roles
    pw_samples = {
        'inventory': {'provider_defaults': {}, 'provider_constraints': {}, 'pose_allowed': True},
        'plan_revise': {'inventory': {'nodes': [{'id': 'n1', 'query': 'chair', 'role': 'object'}]}, 'previous_plan': {'nodes': []}, 'completion_error': 'err'},
        'assets': {'nodes': [{'id': 'n1', 'label': 'chair'}]},
        'fronts': {'possible_target_nodes': [{'id': 'n1', 'label': 'chair'}], 'card_node_order': ['n1'], 'crop_node_order': ['n1']},
        'spatial': {'identities': {'nodes': [{'id': 'n1', 'label': 'chair'}]}, 'geometry': {'candidate_measurements': []}, 'completed_plan': {'nodes': [], 'proposed': {'nodes': []}}, 'chain_result': [], 'remaining_revisions': 1},
    }
    for role, src in pw_samples.items():
        sys_txt = perception_wire.prepare(role, src)['system']
        for sec in ('[Core Objective & Principles]', '[Format & Explicit Prohibitions]', '[Examples]'):
            assert sec in sys_txt, f'perception_wire.{role} missing {sec}'
        for pat in jargon:
            assert not re.search(pat, sys_txt), f'perception_wire.{role} leaked {pat}'
    spatial_txt = perception_wire.prepare('spatial', pw_samples['spatial'])['system']
    assert '"b":[[29,0]]' in spatial_txt and 'remaining_revisions > 0' in spatial_txt

    # 3. Verifier remaining (APPLICABILITY + parallel_effects.PROMPT) + Creator correction
    for name, txt in (
        ('strategy_context_v3.APPLICABILITY', strategy_context_v3.APPLICABILITY),
        ('parallel_effects.PROMPT', parallel_effects.PROMPT),
        ('creator_correction.PROMPT', creator_correction.PROMPT),
    ):
        for sec in ('[Core Objective & Principles]', '[Format & Explicit Prohibitions]', '[Examples]'):
            assert sec in txt, f'{name} missing {sec}'
        for pat in jargon:
            assert not re.search(pat, txt), f'{name} leaked {pat}'
    assert '不新建策略类型' not in creator_correction.PROMPT

    # 4. P1 Skill & Reference docs (all 4 pairs byte-identical across mirrors)
    for sub in (
        'agentic-3d-reconstruction/references/building.md',
        'agentic-3d-reconstruction/references/generation.md',
        'agentic-3d-reconstruction/references/assets.md',
        'native3d-perception/SKILL.md',
    ):
        rel_txt = (rel_root / sub).read_text(encoding='utf-8')
        inst_txt = (inst_root / sub).read_text(encoding='utf-8')
        assert rel_txt == inst_txt, f'Mirror mismatch for {sub}'
        for sec in ('## [Core Objective & Principles]', '## [Format & Explicit Prohibitions]', '## [Examples]'):
            assert sec in rel_txt, f'{sub} missing {sec}'
        for pat in jargon:
            assert not re.search(pat, rel_txt), f'{sub} leaked {pat}'

    b_txt = (rel_root / 'agentic-3d-reconstruction/references/building.md').read_text(encoding='utf-8')
    assert 'host_helpers' in b_txt and 'native3d_call.py' in b_txt
    np_txt = (rel_root / 'native3d-perception/SKILL.md').read_text(encoding='utf-8')
    assert 'submit_perception' not in np_txt and 'run_bricks_perception.py' in np_txt


def test_host_helpers_end_to_end_in_blender(tmp_path):
    if not BLENDER.is_file():
        pytest.skip('Blender executable unavailable')
    script = tmp_path / 'run_helper_test.py'
    out_json = tmp_path / 'helper_result.json'
    script.write_text(f"""
import hashlib, json, math, sys
from pathlib import Path
from mathutils import Vector
import bpy

sys.path.insert(0, r'{str(RELEASE)}')
from native3d.host_build import save_scene, tag_instance
from native3d.host_primitives import box
from native3d.host_helpers import (
    add_aimed_area_light, cylinder_mesh, detach_independent_instance,
    make_group, make_pbr_material, make_wood_material, mesh_world_bounds,
    probe_pair_clearance, render_isolated_ortho, replace_instance_package,
    retag_hierarchy, ring_mesh, setup_cycles_scene, snap_bottom_to_z,
    snap_onto_host, tube_between,
)

tmp = Path(r'{str(tmp_path)}')

def make_package(name, width, height):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new('PKG_' + name)
    bpy.context.scene.collection.children.link(col)
    root = bpy.data.objects.new(name + '_root', None)
    col.objects.link(root)
    b = box(name + '_mesh', [0, 0, height / 2.0], [width, width, height], collection=col)
    b.parent = root
    path = tmp / (name + '.blend')
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return {{
        'asset_id': name, 'blend_path': str(path), 'sha256': sha, 'collection': col.name,
        'quality_status': 'keep', 'size_wdh': [width, width, height], 'front_axis': '+Y',
        'semantic_front_evidence': {{'choice': 'A'}}, 'members': [],
    }}

pkg1 = make_package('asset_v1', 1.0, 0.8)
pkg2 = make_package('asset_v2', 1.4, 0.9)
idx_path = tmp / 'index.json'
idx_path.write_text(json.dumps({{'schema_version': 'native3d_asset_package.v1', 'assets': [pkg1, pkg2]}}), encoding='utf-8')

bpy.ops.wm.read_factory_settings(use_empty=True)
wood = make_wood_material('Oak', (0.35, 0.22, 0.12), (0.18, 0.11, 0.06))
glass = make_pbr_material('Glass', (0.85, 0.92, 0.95), roughness=0.05, transmission=0.9)
table_top = box('TableTop', [0, 0, 0.75], [1.6, 0.9, 0.06], material=wood)
leg = tube_between('Leg1', [-0.7, -0.35, 0.0], [-0.7, -0.35, 0.72], 0.03, material=wood)
table = make_group('table', [table_top, leg])

# Test snap_onto_host on an 8-vertex procedural tabletop (vase centered away from corners!)
vase_body = cylinder_mesh('VaseBody', [0.0, 0.0, 1.5], 0.08, 0.24, material=glass)
vase_ring = ring_mesh('VaseRim', [0.0, 0.0, 1.62], 0.08, 0.01, material=glass)
vase = make_group('phys_vase', [vase_body, vase_ring])
dz = snap_onto_host(vase, table, clearance=0.002)
v_lo, v_hi = mesh_world_bounds(vase)
t_lo, t_hi = mesh_world_bounds(table)
assert abs(v_lo.z - (t_hi.z + 0.002)) < 1e-4, (v_lo.z, t_hi.z)

# Test z_range bounds & clearance probe
clearance = probe_pair_clearance(vase, table)
assert abs(clearance['gap_xyz_m'][2] - 0.002) < 1e-4

# Test nested independent detach & retag_hierarchy skipping independent child
vase.parent = table
vase.matrix_world.translation = Vector((0.2, 0.1, 0.782))
extra_bar = box('ExtraBar', [0, 0, 0.4], [0.5, 0.04, 0.04], material=wood)
extra_bar.parent = table
retag_hierarchy(table, 'table', skip_other_instances=True)
assert extra_bar.get('native3d_instance_id') == 'table'
assert vase.get('native3d_instance_id') == 'phys_vase'
before_mw = vase.matrix_world.copy()
detach_independent_instance(vase)
assert vase.parent is None
err = max(abs(vase.matrix_world[r][c] - before_mw[r][c]) for r in range(4) for c in range(4))
assert err < 1e-6, err

# Test replace_instance_package preserving detached child & aligning old bottom center
r1 = replace_instance_package(str(idx_path), 'piano', 'asset_v1', position_xyz=[2.0, -1.0, 0.0], yaw_deg=15.0)
piano_old = bpy.data.objects[r1['root_object']]
vase.parent = piano_old
bpy.context.view_layer.update()
vase_mw = vase.matrix_world.copy()
r2 = replace_instance_package(str(idx_path), 'piano', 'asset_v2', target_size_wdh=[1.5, 1.5, 0.9])
assert 'phys_vase' in r2['detached_independent']
assert vase.parent is None
assert max(abs(vase.matrix_world[r][c] - vase_mw[r][c]) for r in range(4) for c in range(4)) < 1e-6
assert abs(r2['after_bounds'][0][2] - 0.0) < 1e-4

# Test snap_bottom_to_z, Cycles setup, area light, and shared repair journal via save_scene
snap_bottom_to_z(vase, 0.0, clearance=0.0)
assert abs(mesh_world_bounds(vase)[0].z) < 1e-4
setup_cycles_scene(samples=4, resolution=(128, 128))
add_aimed_area_light('Key', [2.0, 2.0, 3.0], [0.0, 0.0, 0.5], 200.0)
s1 = save_scene(tmp / 'scene_a.blend', intent='save a', repair_attempts=[{{'issue_ids':['I1'],'actual_operation':'root_pose'}}])
s2 = save_scene(tmp / 'scene_b.blend', intent='save b', repair_attempts=[{{'issue_ids':['I2'],'actual_operation':'material_edit'}}])
shared_lines = (tmp / 'native3d_repair_journal.jsonl').read_text(encoding='utf-8').splitlines()
assert len(shared_lines) == 2

Path(r'{str(out_json)}').write_text(json.dumps({{'ok': True, 'dz': dz, 'r2': r2}}, indent=2), encoding='utf-8')
""", encoding='utf-8')
    proc = subprocess.run(
        [str(BLENDER), '--background', '--factory-startup', '--python-exit-code', '1', '--python', str(script)],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=120,
    )
    assert proc.returncode == 0, f'STDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-800:]}'
    assert json.loads(out_json.read_text(encoding='utf-8'))['ok'] is True
