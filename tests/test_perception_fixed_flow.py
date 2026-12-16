"""Meaningful coordinate/identity boundaries; no API/GPU or scene edits."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native3d.perception_fixed_flow import unit_yaw, canonical_layout, validate_nodes, merge_result, unique_json, run_flow


@pytest.mark.parametrize('front,yaw', [([0, 1], 0), ([-1, 0], 90), ([1, 0], -90), ([0, -1], -180), (None, None)])
def test_front_convention(front, yaw):
    assert unit_yaw(front) == yaw


@pytest.mark.parametrize('front', [[0, 0], [float('nan'), 1], [True, 1], [1, 0, 0]])
def test_no_fabricated_front(front):
    with pytest.raises(ValueError):
        unit_yaw(front)


def test_parallel_identity_drift_fails_instead_of_silently_remapping():
    with pytest.raises(ValueError, match='identities'):
        merge_result({'chair_other': '椅子'}, {'layout': {}, 'scene_graph': []}, {'nodes': [{'id': 'chair'}]})


def test_unknown_and_multiply_bound_masks_rejected():
    bundle = {'candidates': [{'id': 'c00'}]}
    for cid in ['c01', 'c00']:
        nodes = {'nodes': [{'id': 'chair1', 'label': '椅子', 'candidates': ['c00']},
                           {'id': 'chair2', 'label': '椅子', 'candidates': [cid]}], 'anchor_id': 'chair1'}
        with pytest.raises(ValueError):
            validate_nodes(nodes, bundle)


def test_attachments_never_promoted_to_layout():
    with pytest.raises(ValueError):
        merge_result({'table': {'description': '桌子', 'attached': {'cup': '杯子'}}},
                     {'scene_graph': [], 'layout': {'table': None, 'cup': None}})


def test_rounding_unknown_front_and_graph_merge():
    result = merge_result({'chair': '椅子', 'table': '桌子'}, {'scene_graph': [['chair', 'near', 'table']] * 2,
        'layout': {'chair': {'position_xyz': [1.234567, 0, 0], 'size_wdh': [.5, .5, .8], 'front_xy': None}, 'table': None}})
    assert result['layout']['chair']['position_xyz'][0] == 1.235
    assert result['layout']['chair']['yaw_deg'] is None
    assert len(result['scene_graph']) == 1


def test_duplicate_public_json_ids_not_silently_lost():
    with pytest.raises(ValueError):
        unique_json('{"chair":1,"chair":2}')


def test_cannot_supply_two_front_conventions():
    with pytest.raises(ValueError):
        canonical_layout({'chair': {'front_xy': [1, 0], 'yaw_deg': -90}})


def test_parallel_calls_have_frozen_identity_and_no_merge_model(tmp_path, monkeypatch):
    import json
    import threading
    import native3d.perception_fixed_flow as flow
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    (bundle / 'bundle.json').write_text(json.dumps({'candidates': [], 'limits': [], 'camera': {}}))
    (bundle / 'bundle_private.json').write_text(json.dumps({'image': 'unused.png', 'candidates': {}}))
    barrier = threading.Barrier(2, timeout=3)
    calls = []
    nodes = {'nodes': [{'id': 'chair', 'label': 'chair', 'candidates': []}], 'anchor_id': 'chair'}
    def fake(config, role, prompt, packet, images, out, **kwargs):
        calls.append(role)
        if role == 'anchor':
            return nodes
        barrier.wait()  # Fails if B,C accidentally become sequential.
        if role == 'assets':
            return {'assets': {'chair': 'A chair'}}
        return {'layout': {'chair': {'front_xy': [-1, 0]}}, 'scene_graph': []}
    monkeypatch.setattr(flow, 'api_call', fake)
    result = run_flow({}, bundle, tmp_path / 'result', 'split')
    assert sorted(calls) == ['anchor', 'assets', 'spatial']
    assert result['submission_accepted']
    actual = json.loads((tmp_path / 'result/perception.json').read_text())
    assert actual['layout']['chair']['yaw_deg'] == 90


def test_sidecar_only_large_bound_furniture_not_shell_or_small_props(tmp_path, monkeypatch):
    import json
    from PIL import Image
    import native3d.reference_bricks as reference
    from native3d.perception_fixed_flow import prepare_bound_sidecar
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    image = tmp_path / 'reference.png'
    Image.new('RGB', (16, 16)).save(image)
    private = {'image': str(image), 'geometry': None, 'candidates': {
        'c0': {'mask_path': str(image), 'label': 'chair'},
        'c1': {'mask_path': str(image), 'label': 'floor'},
        'c2': {'mask_path': str(image), 'label': 'plant'},
        'c3': {'mask_path': str(image), 'label': 'shelving unit'}}}
    (bundle / 'bundle_private.json').write_text(json.dumps(private))
    (bundle / 'bundle.json').write_text(json.dumps({'candidates': [
        {'id': 'c0', 'label': 'chair'}, {'id': 'c1', 'label': 'floor'}, {'id': 'c2', 'label': 'plant'}, {'id': 'c3', 'label': 'shelving unit'}],
        'limits': [], 'camera': {}}))
    monkeypatch.setattr(reference, 'prepare', lambda path, cfg: {'pose_coverage': {}})
    nodes = {'nodes': [{'id': 'chair', 'label': 'Chair', 'candidates': ['c0']},
                       {'id': 'floor', 'label': 'Floor', 'candidates': ['c1']},
                       {'id': 'plant', 'label': 'Plant', 'candidates': ['c2']},
                       {'id': 'bookcase', 'label': 'Bookcase', 'candidates': ['c3']}], 'anchor_id': 'chair'}
    prepare_bound_sidecar(nodes, bundle, tmp_path / 'sidecar', {})
    bindings = json.loads((tmp_path / 'sidecar/reference_mask_bindings.json').read_text())
    assert set(bindings) == {'chair', 'bookcase'}


def test_scale_proposal_is_explicit_and_visible_bounds_not_used_as_full_size():
    from native3d.perception_fixed_flow import metric_bundle
    raw = {'frame': {'axes': 'test'}, 'limits': [], 'camera': {}, 'candidates': [
        {'id': 'c0', 'label': 'dining table', 'box': [.1, .2, .5, .8],
         'visible_relative': [[0, -4, .4], [.5, -3, .5], [1, -2, 1.5]]}]}
    result = metric_bundle(raw)
    assert result['frame']['scale_assumption']['scale_factor'] == .5
    assert result['frame']['units'] == 'estimated_metres'
    assert 'visible_bounds_xyz' in result['candidates'][0]
    assert 'size_wdh' not in result['candidates'][0]
    assert 'visible_relative' in raw['candidates'][0]  # Raw measurement immutable.


def test_projected_front_choice_conversion_has_no_direction_inference():
    from native3d.perception_fixed_flow import apply_front_choices
    spatial = {'layout': {'chair': {'position_xyz': [1, 2, 0]}}, 'scene_graph': []}
    result = apply_front_choices(spatial, {'fronts': {'chair': {'choice': 6, 'cue': 'visible opening'}}}, [{'node_id': 'chair'}])
    assert result['layout']['chair']['yaw_deg'] == 135
    assert spatial['layout']['chair'] == {'position_xyz': [1, 2, 0]}
    unknown = apply_front_choices(spatial, {'fronts': {'chair': {'choice': None, 'cue': 'occluded'}}}, [{'node_id': 'chair'}])
    assert unknown['layout']['chair']['yaw_deg'] is None
    with pytest.raises(ValueError):
        apply_front_choices(spatial, {'fronts': {'chair': {'choice': True}}}, [{'node_id': 'chair'}])


def test_projected_arrows_use_camera_geometry_not_an_assumed_front(tmp_path):
    from PIL import Image
    from native3d.perception_fixed_flow import front_choice_cards
    import json
    image = tmp_path / 'source.png'
    Image.new('RGB', (100, 100)).save(image)
    camera = {'frame': {'camera_to_relative': [[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 1], [0, 0, 0, 1]]},
              'K_pixels': [[100, 0, 50], [0, 100, 50], [0, 0, 1]]}
    bundle = {'candidates': [{'id': 'c0', 'label': 'chair', 'box': [.1, .1, .9, .9],
                             'visible_relative': [[-.1, -3.1, .4], [0, -3, .5], [.1, -2.9, .6]]}]}
    nodes = {'nodes': [{'id': 'chair', 'label': 'chair', 'candidates': ['c0']}]}
    front_choice_cards(bundle, {'camera': camera, 'image': str(image)}, nodes, tmp_path / 'cards')
    row = json.loads((tmp_path / 'cards/manifest.json').read_text())[0]
    choices = row['choices']
    assert choices[4]['projected_direction_xy'][0] > .99  # yaw+90 -> scene -X -> image-right.
    assert choices[12]['projected_direction_xy'][0] < -.99
    assert choices[0]['projected_direction_xy'][1] > .99
    assert choices[8]['projected_direction_xy'][1] < -.99
    assert 'choice' not in row  # Harness drew candidates, never chose a front.


def test_description_layout_and_direction_are_parallel_without_final_llm(tmp_path, monkeypatch):
    import json
    import threading
    import native3d.perception_fixed_flow as flow
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    (bundle / 'bundle.json').write_text(json.dumps({'candidates': [], 'limits': [], 'camera': {}}))
    (bundle / 'bundle_private.json').write_text(json.dumps({'image': 'unused.png', 'candidates': {}}))
    nodes = {'nodes': [{'id': 'chair', 'label': 'chair', 'candidates': []}], 'anchor_id': 'chair'}
    barrier = threading.Barrier(3, timeout=3)
    calls = []
    def cards(b, private, n, out, **kwargs):
        out.mkdir()
        (out / 'manifest.json').write_text('[{"node_id":"chair"}]')
        return [out / 'fake.jpg']
    def fake(config, role, prompt, packet, images, out, **kwargs):
        calls.append(role)
        if role == 'anchor':
            return nodes
        barrier.wait()
        if role == 'assets':
            return {'assets': {'chair': 'A chair'}}
        if role == 'fronts':
            return {'fronts': {'chair': {'choice': 6, 'cue': 'seat opening'}}}
        return {'layout': {'chair': {'position_xyz': [0, 0, 0]}}, 'scene_graph': []}
    monkeypatch.setattr(flow, 'front_choice_cards', cards)
    monkeypatch.setattr(flow, 'api_call', fake)
    run_flow({}, bundle, tmp_path / 'result', 'split_pose')
    assert sorted(calls) == ['anchor', 'assets', 'fronts', 'spatial']
    result = json.loads((tmp_path / 'result/perception.json').read_text())
    assert result['layout']['chair']['yaw_deg'] == 135


def test_null_axis_placeholder_is_not_a_conflicting_direction():
    from native3d.perception_fixed_flow import apply_front_choices
    result = apply_front_choices({'layout': {'chair': {'axis_xy': None}, 'table': None}, 'scene_graph': []},
                                {'fronts': {'chair': {'choice': 6, 'faces_node': 'table'}}}, [{'node_id': 'chair'}])
    assert result['layout']['chair'] == {'yaw_deg': 135}
    assert result['scene_graph'] == [['chair', 'facing', 'table']]


def test_only_explicit_centred_front_relation_drives_numeric_look_at():
    from native3d.perception_fixed_flow import apply_front_targets
    source = {'layout': {'chair': {'position_xyz': [1, 1, 0], 'front_xy': [0, 1]},
                         'table': {'position_xyz': [0, 0, 0]}}, 'scene_graph': []}
    for alignment in ('roughly_toward', 'uncertain'):
        result = apply_front_targets(source, {'fronts': {'chair': {'alignment': alignment, 'target_id': 'table'}}}, ['chair'])
        assert result['layout']['chair']['front_xy'] == [0, 1]  # No assumption that every chair aims at table.
    result = apply_front_targets(source, {'fronts': {'chair': {'alignment': 'centered', 'target_id': 'table'}}}, ['chair'])
    assert result['layout']['chair']['yaw_deg'] == 135
    assert 'front_xy' not in result['layout']['chair']
    assert source['layout']['chair']['front_xy'] == [0, 1]


def test_semantic_target_flow_parallel_and_same_public_contract(tmp_path, monkeypatch):
    import json
    import threading
    from PIL import Image
    import native3d.perception_fixed_flow as flow
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    (bundle / 'bundle.json').write_text(json.dumps({'candidates': [], 'limits': [], 'camera': {}}))
    (bundle / 'bundle_private.json').write_text(json.dumps({'image': 'unused.png', 'candidates': {}}))
    nodes = {'nodes': [{'id': 'chair', 'label': 'chair', 'candidates': []},
                       {'id': 'table', 'label': 'table', 'candidates': []}], 'anchor_id': 'table'}
    barrier = threading.Barrier(3, timeout=3)
    roles = []
    def cards(b, private, n, out, **kwargs):
        out.mkdir()
        Image.new('RGB', (700, 430)).save(out / '00.jpg')
        (out / 'manifest.json').write_text('[{"node_id":"chair"}]')
        return [out / '00.jpg']
    def fake(config, role, prompt, packet, images, out, **kwargs):
        roles.append(role)
        if role == 'anchor':
            return nodes
        barrier.wait()
        if role == 'assets':
            return {'assets': {'chair': 'A chair', 'table': 'A table'}}
        if role == 'fronts':
            return {'fronts': {'chair': {'alignment': 'centered', 'target_id': 'table', 'cue': 'visible centre alignment'}}}
        return {'layout': {'chair': {'position_xyz': [1, 1, 0], 'front_xy': [0, 1]},
                           'table': {'position_xyz': [0, 0, 0]}}, 'scene_graph': []}
    monkeypatch.setattr(flow, 'front_choice_cards', cards)
    monkeypatch.setattr(flow, 'api_call', fake)
    run_flow({}, bundle, tmp_path / 'result', 'split_targets')
    result = json.loads((tmp_path / 'result/perception.json').read_text())
    assert set(result) == {'assets', 'scene_graph', 'layout'}
    assert result['layout']['chair']['yaw_deg'] == 135
    assert result['scene_graph'] == [['chair', 'facing', 'table']]
    assert sorted(roles) == ['anchor', 'assets', 'fronts', 'spatial']


def test_explicit_bindings_do_not_promote_shells_into_sam3d_targets(tmp_path):
    import json
    import numpy as np
    from native3d.reference_bricks import automatic_targets, kind
    data = {'assets': {'floor': '地面', 'wall': '墙面', 'bookcase': 'Bookcase', 'chair': 'Chair'}, 'layout': {}}
    (tmp_path / 'perception.json').write_text(json.dumps(data))
    (tmp_path / 'reference_mask_bindings.json').write_text(json.dumps({i: 'bound.png' for i in data['assets']}))
    np.savez(tmp_path / 'geometry.npz', points_camera=np.zeros((2, 2, 3)), valid_mask=np.ones((2, 2), bool))
    rows = automatic_targets(tmp_path / 'perception.json', [], tmp_path / 'geometry.npz', {'camera_to_relative': np.eye(4).tolist()})
    assert {r['instance_id'] for r in rows} == {'chair', 'bookcase'}
    assert kind('sideboard') == kind('dresser') == 'cabinet'
