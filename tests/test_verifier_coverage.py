"""Independent full-frame observations and bounded evidence routing."""
from native3d import hierarchical_issues as h
from native3d.compact_policy import initial
from native3d.quality_candidates import Candidates, identity


def test_overview_preserves_whole_frame_lighting_and_camera_discovery():
    api = Candidates([], [], True)
    options = api.overview_schema()['properties']['f']['items']['prefixItems'][0]['enum']
    assert {'continuity', 'openings', 'framing', 'brightness'} <= set(options)
    result = {'f': [['framing','reference shows more space above',55],
                    ['brightness','current is much darker across all surfaces',66]]}
    rows = api.visual_rows(result, 'visual_overview', [])
    assert [row['family'] for row in rows] == ['camera', 'lighting']
    assert all(not row['objects'] and not h.shell_scope(row) for row in rows)


def test_distinct_shell_scopes_preserve_history_and_known_host():
    api = Candidates(['host'], [], True)
    sub = list(h.CATALOG).index('background_structure')
    rows = api.visual_rows({'f': [
        [-1, sub, 'continuity', 1, 'broken boundary', 67, 1, 1],
        [-1, sub, 'openings', 1, 'overlap', 80, 1, 1],
        [0, sub, 'self', 1, 'unsupported section', 70, 1, 1]],
        'new': []}, 'visual_region_2', api.ids)
    scene = api.visual_rows({'f': [['continuity', 'broken boundary', 67]]}, 'visual_overview', api.ids)
    assert identity(scene[0]) == identity(rows[0])
    other = dict(rows[0], issue_id='weak', visual_subject=False, clear_error=False)
    picked, _, _ = api.candidate_pool({'visual_region_1': [other], 'visual_overview': rows}, 3, 6)
    assert len(picked) == len({identity(r) for r in picked}) == 3
    assert any(r['objects'] == ['host'] for r in picked)
    assert all(r['clear_error'] and r['visual_subject'] for r in picked)
    ledger = initial()
    ledger['scene_identity'] = 'test'
    assert len({h.bind(ledger, r) for r in picked}) == 3
    assert h.bind(ledger, other) == h.bind(ledger, rows[0])
    assert len({h._selection_keys(r, set()) for r in picked}) == 3


def test_external_witness_survives_contact_with_support_under_load():
    def contact(target, distance):
        return dict(issue_id='i_'+target, objects=['part', target], kind='physics_penetration',
                    family='collision', severity='major', measurement=dict(
                        a='part', b=target, triangle_hits=12, status='confirmed',
                        witnesses=[dict(subject='part', inside=target, depth_lower_bound_m=distance)],
                        penetration_lower_bound_m=distance))
    task = {'target_graph': {'relations': [dict(subject='part', relation='on', target='base')]},
            'asset_bindings': [{'instance_id': s} for s in ('part', 'base', 'side')]}
    raw = {'physics': [contact('base', .08), contact('side', .03)],
           'visual_region_1': [dict(issue_id=str(i), kind='visual_pose', objects=[str(i)], clear_error=True,
                                   measurement={'current_impact_score':72}) for i in range(12)]}
    api = Candidates([], [], True)
    p, a, r = api.candidate_pool(raw, 3, 6, task=task, probe={}, scene_sha='test')
    assert len(p) == 12 and len(r) == 1
    assert a['_dedup']['coverage_swaps'][0]['reason'] == 'external_contact'
    row = next(v for v in p if v['family'] == 'collision')
    facets = api.packet([row], [])[0]['facets']
    assert [v['measurement']['b'] for v in facets] == ['side', 'base']
    assert 'global_decision' not in row
    raw['physics'][1]['measurement']['witnesses'] = []
    assert not api.candidate_pool(raw, 3, 6, task=task, probe={}, scene_sha='new')[1]['_dedup']['coverage_swaps']
