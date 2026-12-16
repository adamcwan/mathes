"""Regression tests for visual_plausibility, parallel split Global adjudication, and lightweight binding audit."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from native3d import hierarchical_issues as h
from native3d import host_helpers
from native3d import parallel_verifier as pv
from native3d import quality_candidates as qc

RELEASE = Path(__file__).resolve().parents[1]


def test_plausibility_checks_construction_without_inventing_absence():
    assert 'intersecting openings' in qc.PLAUSIBILITY_PROMPT
    assert 'physical form' in qc.PLAUSIBILITY_PROMPT
    assert 'hidden supports' in qc.PLAUSIBILITY_PROMPT
    assert 'A gap alone cannot prove a missing object' in qc.PLAUSIBILITY_PROMPT


def test_plausibility_prompt_and_global_schema_alignment():
    for sec in ('[Core Objective & Principles]', '[Format & Explicit Prohibitions]', '[Examples]'):
        assert sec in qc.PLAUSIBILITY_PROMPT
        assert sec in qc.GLOBAL_PROMPT
    assert not re.search(r'\bALT\b|s1/s5|AGENTS\.md|Top-half', qc.PLAUSIBILITY_PROMPT)

    api = qc.Candidates(['dining_table', 'wood_chair_left'], [], autonomous=True)
    # Local & plausibility share the exact 8-column schema
    ls = api.local_schema(['dining_table', 'wood_chair_left'], 6)
    assert ls['properties']['f']['items']['minItems'] == 8
    # Global schema is pure adjudication only (no 'new' discovery field)
    gs = api.global_schema(4)
    assert set(gs['properties'].keys()) == {'r'}
    assert gs['required'] == ['r']


def test_plausibility_merges_with_physics_under_same_asset_subtype():
    api = qc.Candidates(['dining_table', 'wood_chair_left', 'table_runner'], [], autonomous=True)
    si_col = list(h.CATALOG).index('collision')
    plaus_rows = api.visual_rows(
        {'f': [[1, si_col, 'seat_cushion', 1, '餐桌左前腿直接插穿左侧木椅白色座垫内部', 86, 1, 1]], 'new': []},
        'visual_plausibility',
        ['dining_table', 'wood_chair_left', 'table_runner'],
    )
    phys_row = {
        'issue_id': 'Iphys_chair_table',
        'kind': 'physics_penetration',
        'objects': ['dining_table', 'wood_chair_left'],
        'family': 'collision',
        'description': 'Sampled points lie inside closed parts of another asset.',
        'severity': 'major',
        'status': 'open',
        'actionability': 'repair',
        'measurement': {
            'a': 'dining_table',
            'b': 'wood_chair_left',
            'status': 'confirmed',
            'penetration_lower_bound_m': 0.014,
            'triangle_hits': 137,
            'witnesses': [{'subject': 'wood_chair_left', 'inside': 'dining_table'}],
        },
    }
    pool, stats, _ = api.candidate_pool({'visual_plausibility': plaus_rows, 'physics': [phys_row]}, 3, 6)
    assert len(pool) == 1
    merged = pool[0]
    assert merged['objects'] == ['wood_chair_left']
    assert merged['subtype'] == 'collision'
    assert len(merged['facets']) == 2
    assert stats['_dedup']['duplicates_removed'] == 1


def test_partition_global_candidates_routes_priority_and_standard_without_drops():
    rows = []
    # 4 high-priority items: collision, support, plausibility, dominant+clear
    rows.append({'issue_id': 'p1', 'family': 'collision', 'subtype': 'collision', 'source_modules': ['physics']})
    rows.append({'issue_id': 'p2', 'family': 'pose', 'subtype': 'support', 'source_modules': ['visual_region_1']})
    rows.append({'issue_id': 'p3', 'family': 'appearance_geometry', 'subtype': 'structure', 'report_source_modules': ['visual_plausibility']})
    rows.append({'issue_id': 'p4', 'family': 'appearance_geometry', 'subtype': 'pattern', 'visual_subject': True, 'clear_error': True, 'source_modules': ['visual_region_2']})
    # 6 routine/secondary appearance items
    for i in range(6):
        rows.append({'issue_id': f's{i}', 'family': 'appearance_geometry', 'subtype': 'pattern', 'visual_subject': False, 'clear_error': False, 'source_modules': ['visual_region_1']})

    pri, std = pv._partition_global_candidates(rows, max_priority=8)
    assert [r['issue_id'] for r in pri] == ['p1', 'p2', 'p3', 'p4']
    assert [r['issue_id'] for r in std] == [f's{i}' for i in range(6)]
    assert len(pri) + len(std) == len(rows)

    # Cap enforcement spills overflow cleanly to standard
    pri2, std2 = pv._partition_global_candidates(rows, max_priority=2)
    assert [r['issue_id'] for r in pri2] == ['p1', 'p2']
    assert len(std2) == 8


@pytest.mark.parametrize("overview", ["on", "off", "timeout", "diagnostics"])
def test_parallel_verifier_runs_plausibility_current_only_and_splits_global(tmp_path, monkeypatch, overview):
    ref_p = tmp_path / 'reference.png'
    cur_p = tmp_path / 'current.png'
    Image.new('RGB', (256, 256), (220, 215, 205)).save(ref_p)
    Image.new('RGB', (256, 256), (210, 210, 200)).save(cur_p)

    inv = [{'instance_id': f'obj_{i}', 'label': f'object {i}'} for i in range(10)]
    si_col = list(h.CATALOG).index('collision')
    si_str = list(h.CATALOG).index('structure')
    si_pat = list(h.CATALOG).index('pattern')

    calls = {}

    def fake_official_image(task, engine, folder, cfg):
        return {'path': str(cur_p), 'component_gaps': {}}

    def fake_prepare_numeric(task, engine, folder, cfg, root_cfg):
        return {
            'physics': {'status': 'completed', 'issues': [], 'positive_rechecks': []},
            'semantic': {'status': 'completed', 'issues': [], 'positive_rechecks': []},
            'geometry3d': {'status': 'partial', 'issues': [], 'observations': [], 'positive_rechecks': []},
        }

    def fake_structured_request(system, payload, schema, images, dest, api):
        name = Path(dest).name.removesuffix('_api')
        calls[name] = {
            'images': [str(p) for p in images],
            'image_roles': list(payload.get('image_roles', [])),
            'effort': api.get('reasoning_effort'),
            'model': api.get('model'),
            'candidate_count': len(payload.get('candidates', [])),
            'schema_keys': sorted(schema.get('properties', {}).keys()),
        }
        Path(dest).mkdir(parents=True, exist_ok=True)
        if name == 'visual_region_1':
            res = {'f': [
                [0, si_pat, 'self', 1, 'obj_0 纹理偏差', 55, 0, 0],
                [1, si_pat, 'self', 1, 'obj_1 纹理偏差', 52, 0, 0],
                [2, si_pat, 'self', 1, 'obj_2 纹理偏差', 50, 0, 0],
                [3, si_pat, 'self', 1, 'obj_3 纹理偏差', 48, 0, 0],
            ], 'new': []}
        elif name == 'visual_region_2':
            res = {'f': [
                [4, si_pat, 'self', 1, 'obj_4 纹理偏差', 46, 0, 0],
                [5, si_pat, 'self', 1, 'obj_5 纹理偏差', 44, 0, 0],
                [6, si_pat, 'self', 1, 'obj_6 纹理偏差', 42, 0, 0],
            ], 'new': []}
        elif name == 'visual_overview':
            assert schema['properties']['f']['maxItems'] == 3
            assert set(schema['properties']) == {'f'}
            if overview == 'timeout':
                raise TimeoutError('test')
            res = {'f': [], 'new': []}
        elif name == 'visual_plausibility':
            res = {'scan': 'Support and contact anomalies', 'f': [
                [7, si_col, 'leg', 1, '桌腿直接插穿椅垫内部', 86, 1, 1],
                [8, si_str, 'door_handle', 1, '门把手悬空脱出门边', 84, 1, 1],
            ], 'new': []}
        elif name in ('global_round1_priority', 'global_round1_standard', 'global_round1'):
            n = len(payload.get('candidates', []))
            res = {'r': [[i, 1, 80 - i, 'confirmed', 1 if i < 2 else 0, 1, 'primary'] for i in range(n)]}
            if overview == 'diagnostics' and name == 'global_round1_standard':
                for row in res['r']:
                    row[6] = 'observe'
        elif name == 'global_round2':
            n = len(payload.get('issues', []))
            res = {'cards': [[i, 1, 0, [], 'evidence', 'rule', 'op', 'probe', 'pre', 'check'] for i in range(n)], 'identity': []}
        else:
            res = {}
        (Path(dest) / 'result.json').write_text(json.dumps({'state': 'completed', 'model_requests': 1, 'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}), encoding='utf-8')
        (Path(dest) / 'response.json').write_text(json.dumps({'content': json.dumps(res)}), encoding='utf-8')
        return {'result': res, 'state': 'completed'}

    monkeypatch.setattr(pv, 'official_image', fake_official_image)
    monkeypatch.setattr(pv, 'prepare_numeric', fake_prepare_numeric)
    monkeypatch.setattr(pv, 'structured_request', fake_structured_request)
    monkeypatch.setattr(pv.taxonomy, 'run', lambda *a, **k: {'status': 'skipped', 'attempt_bindings': 0})

    cfg = json.loads((RELEASE / 'configs/deployed_codex_compact.json').read_text(encoding='utf-8'))
    cfg['verification']['parallel']['strategy_policy'] = 'brag_v1'
    cfg['verification']['parallel']['visual_overview'] = overview != 'off'
    task = {
        'run_id': 'test_split_run',
        'version': 1,
        'folder': str(tmp_path / 'vrun'),
        'reference_image': str(ref_p),
        'target_graph': {'inventory': inv},
        'asset_bindings': [],
        'manifest': {'objects': {}},
        'snapshot': {'scene_sha256': 'abc123'},
        'checks': ['physics', 'semantic', 'geometry3d', 'visual'],
    }
    report = pv.verify(SimpleNamespace(config=cfg), task, engine=None)

    # 1. visual_plausibility ran with CURRENT ONLY (zero reference image!)
    assert 'visual_plausibility' in calls
    assert calls['visual_plausibility']['images'] == [str(cur_p)]
    assert calls['visual_plausibility']['image_roles'] == ['CURRENT']
    assert calls['visual_plausibility']['effort'] == 'low'

    # 2. Global round 1 split into parallel priority (medium) + standard (low), no 'new' in schema
    assert 'global_round1_priority' in calls and 'global_round1_standard' in calls
    assert calls['global_round1_priority']['effort'] == 'medium'
    assert calls['global_round1_standard']['effort'] == 'low'
    assert calls['global_round1_priority']['schema_keys'] == ['r']
    assert calls['global_round1_standard']['schema_keys'] == ['r']
    assert calls['global_round1_priority']['candidate_count'] == 2
    assert calls['global_round1_standard']['candidate_count'] == 7

    # 3. Overall visual branch completed and plausibility issues surfaced into recommendations
    assert report['branches']['visual']['status'] == ('partial' if overview == 'timeout' else 'completed')
    assert ('visual_overview' in calls) == (overview != 'off')
    if overview != 'off':
        assert [Path(p).name for p in calls['visual_overview']['images']] == ['reference_overview.png','current_overview.png']
        assert report['branches']['visual']['coverage']['visual_overview'] == ('unavailable' if overview == 'timeout' else 'completed')
        assert calls['visual_overview']['effort'] == 'high'
        assert not calls['visual_overview']['candidate_count']
    rec_objs = [o for r in report['compact_verifier']['recommendations'] for o in r.get('objects', [])]
    assert 'obj_7' in rec_objs and 'obj_8' in rec_objs
    if overview == 'diagnostics':
        assert len(rec_objs) == 2
        assert report['branches']['visual']['coverage']['observation_only'] == 7
        assert not any(r.get('global_decision') == 'observe' for r in report['compact_verifier']['ledger']['unresolved_findings'])
        assert 'global_refill' not in calls
        assert len(report['issues']) == 2


def test_audit_bindings_detects_all_four_binding_hygiene_defects():
    class FakeObj(dict):
        def __init__(self, name, otype='MESH', parent=None, **tags):
            super().__init__(tags)
            self.name = name
            self.type = otype
            self.parent = parent
            self.children = []
            self.hide_render = False
            self.hide_viewport = False
            if parent is not None:
                parent.children.append(self)

    wall_root = FakeObj('BackWallRoot', 'EMPTY', native3d_instance_id='back_wall', native3d_is_root=True)
    wall_slab = FakeObj('BackWallSlab', 'MESH', parent=wall_root, native3d_instance_id='back_wall')
    slat_untagged = FakeObj('BeadboardSlat_01', 'MESH', parent=wall_root)  # unmapped_with_tagged_parent
    orphan_trim = FakeObj('StrayBaseboard', 'MESH', parent=None)           # unmapped_orphan_meshes
    stale_empty = FakeObj('OldWovenTrayRoot', 'EMPTY', native3d_instance_id='woven_tray')  # empty_instance_roots
    table_root = FakeObj('TableRoot', 'EMPTY', native3d_instance_id='dining_table')
    table_top = FakeObj('TableTop', 'MESH', parent=table_root, native3d_instance_id='dining_table')
    nested_bowl = FakeObj('TableBowl', 'MESH', parent=table_root, native3d_instance_id='table_bowl')  # nested conflict

    objs = [wall_root, wall_slab, slat_untagged, orphan_trim, stale_empty, table_root, table_top, nested_bowl]
    res = host_helpers.audit_bindings(objects=objs)
    assert res['summary']['ok'] is False
    assert res['summary']['parent_inheritable_count'] == 1
    assert res['unmapped_with_tagged_parent'][0] == {'object': 'BeadboardSlat_01', 'suggested_instance_id': 'back_wall', 'parent': 'BackWallRoot'}
    assert res['unmapped_orphan_meshes'] == ['StrayBaseboard']
    assert res['empty_instance_roots'] == [{'object': 'OldWovenTrayRoot', 'instance_id': 'woven_tray'}]
    assert res['nested_instance_conflicts'] == [{'child': 'TableBowl', 'child_id': 'table_bowl', 'parent': 'TableRoot', 'parent_id': 'dining_table'}]

    # Once cleaned, summary['ok'] is True
    slat_untagged['native3d_instance_id'] = 'back_wall'
    nested_bowl.parent = None
    table_root.children.remove(nested_bowl)
    clean_objs = [wall_root, wall_slab, slat_untagged, table_root, table_top, nested_bowl]
    assert host_helpers.audit_bindings(objects=clean_objs)['summary']['ok'] is True


def test_dual_mirror_skills_include_binding_audit_rules_and_match_bytes(installed_skills):
    rel_skill = RELEASE / 'skills/agentic-3d-reconstruction'
    home_skill = installed_skills / 'agentic-3d-reconstruction'
    for sub in ('SKILL.md', 'references/building.md'):
        b1 = (rel_skill / sub).read_bytes()
        b2 = (home_skill / sub).read_bytes()
        assert b1 == b2, f'Skill mirror mismatch: {sub}'
        txt = b1.decode('utf-8')
        assert 'audit_bindings' in txt and 'sync_and_clean_bindings' in txt


def test_english_prompt_and_skill_purity_and_replace_hooks():
    """All active prompts and 9 dual-mirror skills must be pure English (except whitelisted bilingual parsers)."""
    from native3d import parallel_advice, perception_fixed_flow, perception_inventory_flow
    whitelist = {
        'creator_resources.py', 'asset_cache.py', 'asset_cache_identity.py',
        'hierarchical_issues.py', 'perception_fixed_flow.py', 'reference_bricks.py',
    }
    cjk_or_fullwidth = re.compile(r'[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]')
    for p in sorted((RELEASE / 'native3d').glob('*.py')):
        if p.name in whitelist:
            continue
        source=p.read_text(encoding='utf-8')
        if p.name=='verifier_routes.py':
            from native3d.verifier_routes import phases
            for category,terms in [('appearance','材质|颜色|光照'),('contact','接触|悬空|碰撞'),('layout','旋转|大小|移动|布局')]:
                assert all(phases([{'intent':word}],True)==[category] for word in terms.split('|'))
                source=source.replace(terms,'',1)
        assert not cjk_or_fullwidth.search(source), f'Chinese or fullwidth punctuation left in {p.name}'
    assert '\uff1b' not in (RELEASE / 'native3d/hierarchical_issues.py').read_text(encoding='utf-8')
    for p in sorted((RELEASE / 'skills').rglob('*.md')):
        txt = p.read_text(encoding='utf-8')
        assert not cjk_or_fullwidth.search(txt), f'Chinese or fullwidth punctuation left in {p}'
        for sec in ('## [Core Objective & Principles]', '## [Format & Explicit Prohibitions]', '## [Examples]'):
            assert sec in txt, f'{p} missing {sec}'
    # Verify all runtime .replace() targets exist verbatim
    assert 'do not regenerate once replacement allowance is exhausted.' in parallel_advice.PROMPT
    assert 'Confirm current evidence before preserving structure; use needs_probe when prerequisites are unknown.' in h.ADVICE_CONTEXT
    assert 'seating/sofa' in perception_fixed_flow.TARGET_FRONT_PROMPT
    assert 'do not request tools' in perception_inventory_flow.INVENTORY_PROMPT
    assert ', or tool plans' in perception_inventory_flow.LAYOUT_PROMPT


def test_perception_wire_clean_box_normalizes_0_to_1000_and_prompt_specifies_normalized():
    from native3d import perception_wire
    assert '[0.0, 1.0]' in perception_wire.DETECT_INVENTORY_SYSTEM
    assert perception_wire._clean_box([0.1, 0.2, 0.8, 0.9]) == [0.1, 0.2, 0.8, 0.9]
    assert perception_wire._clean_box([225, 593, 736, 855]) == [0.225, 0.593, 0.736, 0.855]
    assert perception_wire._clean_box([0, 0, 1000, 1000]) == [0.0, 0.0, 1.0, 1.0]
    assert perception_wire._clean_box([1200, 100, 1500, 500]) is None
    assert perception_wire._clean_box([0.8, 0.2, 0.1, 0.9]) is None


def test_visual_rows_drops_invalid_global_non_global_subtypes():
    idx = {t[0]: i for i, t in enumerate(h.TYPES)}
    ids = ['left_wall', 'right_wall']
    res = {'f': [
        [-1, idx['pattern'], 'self', 1, 'Invalid global wallpaper pattern', 88],
        [-1, idx['base_color'], 'self', 1, 'Invalid global wall base color', 82],
        [-1, idx['background_structure'], 'self', 1, 'Missing wall opening', 86],
        [-1, idx['brightness'], 'self', 1, 'Scene too dark overall', 70],
        [-1, idx['framing'], 'self', 1, 'Camera cropped top ceiling', 75],
        [0, idx['pattern'], 'self', 1, 'Left wall brick pattern', 83],
    ], 'new': []}
    rows = h.visual_rows(res, 'visual_region_1', ids)
    got = [(r['objects'], r['subtype']) for r in rows]
    assert got == [
        ([], 'background_structure'),
        ([], 'brightness'),
        ([], 'framing'),
        (['left_wall'], 'pattern'),
    ]


def test_select_wall_surface_dedup_shares_one_slot_without_merging_furniture(monkeypatch):
    from native3d import parallel_advice, recommendation_priority
    from native3d.compact_policy import initial
    monkeypatch.setattr(parallel_advice, 'allowed_for', lambda *a: (['material_edit', 'geometry_edit'], 'test'))
    ledger = initial(); ledger.update(problem_policy=h.VERSION, scene_identity='s_wall')
    recommendation_priority.configure(ledger, {'parallel': {'recommendation_decay': {'enabled': True, 'weight': 10}}})
    task = {'manifest': {'objects': {
        'LeftWall': {'instance_id': 'left_wall', 'structural_role': 'wall'},
        'RightWall': {'instance_id': 'right_wall', 'structural_role': 'wall'},
        'ChairL': {'instance_id': 'slot_chair_left', 'structural_role': None},
        'ChairM': {'instance_id': 'slot_chair_middle', 'structural_role': None},
    }}}
    def mk(asset, sub, sev):
        fam = h.CATALOG[sub][1]
        r = dict(issue_id=f'{asset}_{sub}', objects=[asset], family=fam, subtype=sub,
                 member_ref='self', presence=1, description=f'{asset} {sub}', kind='visual_' + fam,
                 measurement={'current_impact_score': sev}, global_decision='keep',
                 severity_score=sev, impact_score=sev, priority_score=sev, status='open')
        h.bind(ledger, r, observe='1')
        return r
    rows = [
        mk('left_wall', 'pattern', 83),
        mk('right_wall', 'pattern', 82),
        mk('left_wall', 'structure', 79),
        mk('slot_chair_left', 'shape', 64),
        mk('slot_chair_middle', 'shape', 63),
    ]
    selected, _ = h.select(ledger, rows, task, {}, set(), 6)
    picked = [(r['objects'][0], r['subtype']) for r in selected]
    # left_wall & right_wall share 1 wall-surface slot; left_wall does not take a second slot; chairs remain separate
    assert picked == [('left_wall', 'pattern'), ('slot_chair_left', 'shape'), ('slot_chair_middle', 'shape')]


def test_decode_global_refreshes_severity_and_description_only_on_decision_1():
    from native3d import quality_candidates as q
    old = dict(issue_id='old_wall', objects=['left_wall'], family='appearance_geometry', subtype='pattern',
               member_ref='self', description='Current left wall shows large red brick courses',
               severity='major', severity_score=83, measurement={'current_impact_score': 83},
               global_decision='keep', status='open')
    api = q.Candidates(['left_wall'], [old])
    rows, _, _ = api.candidate_pool({}, 3, 6)
    # decision=1 (re-evaluated & improved): updates both severity label and description
    out1, err1 = api.decode_global({'r': [[0, 1, 35, 'Brick courses gone; slight residual texture seam', 1, 0]]}, rows, [])
    assert not err1 and out1[0]['severity'] == 'minor' and out1[0]['severity_score'] == 35
    assert out1[0]['description'] == 'Brick courses gone; slight residual texture seam'
    # decision=3 (unchanged): keeps prior severity & original description
    out3, err3 = api.decode_global({'r': [[0, 3, 0, 'still unchanged', 1, 1]]}, rows, [])
    assert not err3 and out3[0]['severity'] == 'major' and out3[0]['severity_score'] == 83
    assert out3[0]['description'] == 'Current left wall shows large red brick courses'
    # decision=2 (review/occluded): keeps prior severity & original description
    out2, err2 = api.decode_global({'r': [[0, 2, 10, 'occluded by furniture', 0, 0]]}, rows, [])
    assert not err2 and out2[0]['severity'] == 'major' and out2[0]['severity_score'] == 83
    assert out2[0]['description'] == 'Current left wall shows large red brick courses'
