"""Inventory-first ordering, provider provenance and advisory-only delivery."""
import copy
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native3d import perception_inventory_flow as flow
from native3d.storage import read, write, digest


def inventory():
    return {'nodes': [
        {'id': 'piano', 'label': '红色三角钢琴', 'query': 'red grand piano', 'bbox_xyxy': [.5, 0, 1, .5],
         'role': 'object', 'orientation_check': True, 'has_attached': True},
        {'id': 'ground', 'label': '地面', 'query': 'stone ground', 'bbox_xyxy': [0, .5, 1, 1],
         'role': 'ground', 'orientation_check': False}], 'anchor_id': 'piano'}


@pytest.mark.parametrize('provider', flow.GEOMETRY_PROVIDERS)
def test_dynamic_queries_and_geometry_replacement(provider):
    selected = flow.providers({'geometry_provider': provider})
    requests = flow.build_requests(flow.validate_inventory(inventory()), selected)
    assert requests[0]['prompt'] == 'red grand piano'
    assert 'chair' not in json.dumps(requests)
    assert requests[1]['provider'] == provider
    assert requests[2]['prompt'] == 'stone ground'
    assert requests[2]['provider'] == provider


def test_same_class_instances_one_query_but_keep_ids():
    inv = inventory()
    inv['nodes'].insert(1, {**inv['nodes'][0], 'id': 'piano2', 'bbox_xyxy': [0, 0, .5, .5]})
    assert flow.build_requests(inv, flow.providers({}))[0]['prompt'] == 'red grand piano'
    assert len(flow.validate_inventory(inv)['nodes']) == 3


@pytest.mark.parametrize('field,value', [('id', 'ground'), ('bbox_xyxy', [.8, .2, .1, .5]), ('orientation_check', 'yes')])
def test_inventory_transport_validation(field, value):
    data = inventory()
    data['nodes'][0][field] = value
    with pytest.raises(ValueError):
        flow.validate_inventory(data)


def test_sam2_detector_parameter_is_preserved():
    requests = flow.build_requests(inventory(), flow.providers({'mask_provider': 'sam2', 'detector_provider': 'yolo_world'}))
    assert requests[0]['provider'] == 'sam2'
    assert all(r.get('detector') == 'yolo_world' for r in requests)


def test_wrong_provider_not_silently_fallback():
    with pytest.raises(ValueError):
        flow.providers({'geometry_provider': 'unknown'})


def raw_fixture(folder, provider):
    folder.mkdir(parents=True, exist_ok=True)
    yy, xx = np.indices((32, 32))
    points = np.stack([(xx-16)/10, np.ones_like(xx), 1+yy/10], axis=-1)
    geometry = folder / (provider + '_geometry.npz')
    np.savez(geometry, points_camera=points, depth=points[..., 2], valid_mask=np.ones((32, 32), bool),
             K=np.array([[50, 0, 16], [0, 50, 16], [0, 0, 1]]))
    Image.new('RGB', (32, 32), 'grey').save(folder / (provider + '_depth.png'))
    a = np.zeros((32, 32), np.uint8)
    a[:16, 16:] = 255
    b = np.zeros((32, 32), np.uint8)
    b[16:] = 255
    Image.fromarray(a).save(folder / 'piano.png')
    Image.fromarray(b).save(folder / 'ground.png')
    masks = [{'instance_id': 's0', 'label': 'red grand piano', 'bbox_xyxy': [.5, 0, 1, .5], 'mask_path': str(folder/'piano.png')}]
    shell = [{'instance_id': 's0', 'label': 'stone ground', 'bbox_xyxy': [0, .5, 1, 1], 'mask_path': str(folder/'ground.png')}]
    return {'results': [{'recipe': 'segment', 'status': 'completed', 'masks': masks},
        {'recipe': 'objects_spatial', 'status': 'completed', 'geometry_path': str(geometry),
         'scale_status': 'predicted_metric' if provider == 'moge2' else 'up_to_scale'},
        {'recipe': 'room_structure', 'status': 'completed', 'geometry_path': str(geometry),
         'scale_status': 'predicted_metric' if provider == 'moge2' else 'up_to_scale', 'shell_masks': shell,
         'planes': [{'instance_id': 's0', 'label': 'stone ground', 'normal_camera': [0, -1, 0], 'point_camera': [0, 1, 3],
                     'residual': .01, 'inlier_fraction': .9}]}]}


@pytest.mark.parametrize('provider', flow.GEOMETRY_PROVIDERS)
def test_adapter_keeps_provider_and_scale_and_canonicalizes_ground(tmp_path, provider):
    image = tmp_path / 'source.png'
    Image.new('RGB', (64, 64)).save(image)
    raw = raw_fixture(tmp_path / 'raw', provider)
    write(tmp_path / 'measurements.json', raw)
    bundle, private = flow.adapt_measurements(image, tmp_path/'measurements.json', inventory(), flow.providers({'geometry_provider': provider}), tmp_path/'bundle')
    assert Path(private['geometry']).name == provider + '_geometry.npz'
    assert private['geometry_provider'] == provider
    assert bundle['geometry_scale_status'] == ('predicted_metric' if provider == 'moge2' else 'up_to_scale')
    assert private['camera']['frame']
    assert read(tmp_path/'measurements.json')['results'][2]['shell_masks'][0]['label'] == 'stone ground'
    nodes = flow.bind_inventory(inventory(), bundle, private)
    evidence = flow.geometry_evidence(bundle, private, nodes)
    assert evidence['camera']['K_pixels'] and evidence['room']['primary_planes']
    assert evidence['room']['additional_plane_fits'][0]['label'] == 'stone ground'


def test_binding_can_be_corrected_without_new_model_round():
    nodes = {'nodes': [{'id': 'a', 'candidates': ['c0']}, {'id': 'b', 'candidates': ['c1']}], 'anchor_id': 'a'}
    bundle = {'candidates': [{'id': 'c0'}, {'id': 'c1'}]}
    updated = flow.apply_binding_updates(nodes, {'a': 'c1', 'b': 'c0'}, bundle)
    assert updated['nodes'][0]['candidates'] == ['c1']
    assert nodes['nodes'][0]['candidates'] == ['c0']
    with pytest.raises(ValueError):
        flow.apply_binding_updates(nodes, {'a': 'c1'}, bundle)


def test_wall_angle_is_not_forced_to_ninety(tmp_path):
    raw = tmp_path / 'raw.json'
    write(raw, {'results': []})
    bundle = {'candidates': [], 'limits': [], 'camera': {}, 'geometry_scale_status': 'up_to_scale', 'providers': {'geometry': 'vggt'}}
    normal2 = [float(np.cos(np.radians(60))), float(np.sin(np.radians(60))), 0]
    planes = [{'plane_id': 'wall0', 'kind': 'wall', 'normal_camera': [1, 0, 0], 'point_camera': [0, 0, 0], 'mask_path': 'a'},
              {'plane_id': 'wall1', 'kind': 'wall', 'normal_camera': normal2, 'point_camera': [1, 0, 0], 'mask_path': 'b'}]
    private = {'camera': {'planes': planes}, 'candidates': {}, 'raw_report_path': str(raw)}
    result = flow.geometry_evidence(bundle, private, {'nodes': [{'id': 'anchor', 'label': 'anchor', 'candidates': []}], 'anchor_id': 'anchor'})
    pair = result['room']['primary_plane_pairs'][0]
    assert pair['normal_angle_deg'] == 60
    assert pair['supplement_deg'] == 120
    assert pair['interior_angle_status'] == 'requires_topology_confirmation'


def test_pose_cache_requires_same_frame_provider_and_remaps_by_mask(tmp_path):
    mask = tmp_path/'mask.png'
    Image.new('L', (8, 8), 255).save(mask)
    geometry = tmp_path/'geo.npz'
    np.savez(geometry, v=np.array([1]))
    private = {'geometry_provider': 'vggt', 'geometry': str(geometry), 'camera': {'frame': {'id': 'f'}},
               'candidates': {'c0': {'mask_path': str(mask)}}}
    nodes = {'nodes': [{'id': 'new_name', 'candidates': ['c0']}]}
    frame = {'relative_origin_xyz': [0, 0, 0], 'metric_scale_assumption': {'scale_factor': 2}}
    data = {'provenance': {'reference_sha256': 'image', 'geometry_provider': 'vggt', 'geometry_sha256': digest(geometry),
                           'frame_sha256': flow.frame_hash(private)},
            'nodes': [{'instance_id': 'old_name', 'mask_sha256': digest(mask), 'anchor_xyz': [1, 2, 0], 'front_status': 'ambiguous'}]}
    write(tmp_path/'cache.json', data)
    cached = flow.cached_pose(tmp_path/'cache.json', 'image', private, nodes, frame)
    assert cached[0]['instance_id'] == 'new_name' and cached[0]['anchor_xyz_estimate'] == [2, 4, 0]
    private['camera']['frame']['id'] = 'different'
    assert flow.cached_pose(tmp_path/'cache.json', 'image', private, nodes, frame) is None


def test_inventory_before_bricks_three_parallel_roles_and_advisory_delivery(tmp_path):
    image = tmp_path/'reference.png'
    Image.new('RGB', (64, 64)).save(image)
    started = threading.Event()
    barrier = threading.Barrier(3, timeout=5)
    order = []
    class Worker:
        ready = {'startup_seconds': .01}
        def start(self):
            started.set()
        def close(self):
            pass
        def run(self, requests):
            assert order == ['inventory']
            early = read(tmp_path/'run/inventory_ready.json')
            assert early['status']=='inventory_ready' and early['layout_status']=='not_ready'
            assert early['creator_dispatch_owner']=='main_agent'
            assert early['nodes'][0]['id']=='piano'
            assert Path(early['nodes'][0]['crop_path']).is_file()
            order.append('bricks')
            return {'packet': raw_fixture(tmp_path/'raw', 'vggt'), 'transport': {'cache_hit': False}}
    def call(config, role, prompt, packet, images, out, **kwargs):
        assert kwargs['effort'] == 'high'
        order.append(role)
        if role == 'inventory':
            assert started.wait(2) and packet['image_only'] and 'candidates' not in packet
            return inventory()
        barrier.wait()
        if role == 'assets':
            return {'assets': {'piano': {'description': '红色三角钢琴', 'attached': {'sheet': '琴上的乐谱'}}, 'ground': '石地面'}}
        if role == 'fronts':
            return {'fronts': {'piano': {'alignment': 'uncertain', 'target_id': None, 'cue': '没有目标关系'}}}
        assert packet['geometry']['room']['primary_planes']
        assert packet['geometry']['camera']['K_pixels']
        assert 'cached_sam3d' not in packet['geometry']
        assert any(Path(p).name == 'vggt_depth.png' for p in images)
        return {'scene_graph': [['piano', 'on', 'ground']], 'layout': {'piano': {'position_xyz': [0, 0, 0], 'size_wdh': [1.5, .8, 1], 'front_xy': [0, 1]}, 'ground': None},
                'layout_sources': {'piano': 'geometry_assisted'}}
    cfg = {'perception': {'model': 'gpt-6.1-sol', 'reasoning_effort': 'high', 'geometry_provider': 'vggt'}, 'verification': {}}
    out = tmp_path/'run'
    receipt = flow.run_pipeline(image, out, cfg, with_sam=False, worker_factory=lambda *args: Worker(), call=call)
    assert receipt['submission_accepted']
    report = read(out/'perception.json')
    assert set(report) == {'assets', 'scene_graph', 'layout'}
    assert report['layout']['piano']['yaw_deg'] == 0
    evidence = read(out/'perception_evidence.json')
    assert evidence['layout_is_advisory'] and not evidence['layout_received_fresh_sam3d']
    assert evidence['providers']['geometry'] == 'vggt'
    assert not list(out.rglob('*.blend'))


def test_pose_preparation_excludes_structure_even_when_label_mentions_furniture(tmp_path, monkeypatch):
    from native3d import perception_fixed_flow as base
    from native3d import reference_bricks
    image = tmp_path/'source.png'
    Image.new('RGB', (8, 8)).save(image)
    geometry = tmp_path/'vggt_geometry.npz'
    np.savez(geometry, v=[1])
    bundle = tmp_path/'bundle'
    write(bundle/'bundle_private.json', {'image':str(image),'geometry':str(geometry),'candidates':{
        'c0':{'mask_path':str(image),'label':'painted wall','source_query_label':'painted wall behind cabinet','surface_role':'wall'},
        'c1':{'mask_path':str(image),'label':'wooden chest of drawers','source_query_label':'wooden chest of drawers','surface_role':'object'}}})
    write(bundle/'bundle.json', {'candidates':[{'id':'c0'},{'id':'c1'}],'limits':[],'camera':{}})
    nodes={'nodes':[{'id':'right_wall','label':'Wall behind cabinet','candidates':['c0']},
                    {'id':'drawer_chest','label':'Wooden chest of drawers','candidates':['c1']}], 'anchor_id':'drawer_chest'}
    def prepare(path, cfg):
        assert cfg['explicit_only']
        assert set(read(path.parent/'reference_mask_bindings.json')) == {'drawer_chest'}
        assert (path.parent/'inference/evidence/vggt_geometry.npz').exists()
        assert not (path.parent/'inference/evidence/moge2_geometry.npz').exists()
        return {'pose_coverage':{}}
    monkeypatch.setattr(reference_bricks,'prepare',prepare)
    base.prepare_bound_sidecar(nodes,bundle,tmp_path/'out',{'explicit_only':True})


def test_pose_delivery_tracks_final_masks_when_node_bindings_change(tmp_path):
    masks=[]
    for i in range(2):
        path=tmp_path/f'mask{i}.png';Image.new('L',(8,8),i*255).save(path);masks.append(str(path))
    geometry=tmp_path/'geo.npz';np.savez(geometry,v=[1])
    raw={'jobs':[{'nodes':[{'instance_id':'a','mask_path':masks[0],'anchor_xyz':[1,0,0]},
                          {'instance_id':'b','mask_path':masks[1],'anchor_xyz':[2,0,0]}]}]}
    write(tmp_path/'sam.json',raw)
    sidecar={'request':{'reference':{'sam3d_path':str(tmp_path/'sam.json')},'current':{'seating_ids':['a','b']}},
             'pose_coverage':{'requested_ids':['a','b'],'unmapped_major_ids':['false_wall']}}
    private={'reference_sha256':'image','geometry_provider':'vggt','geometry':str(geometry),'camera':{'frame':{}},
             'candidates':{'c0':{'mask_path':masks[0]},'c1':{'mask_path':masks[1]}}}
    nodes={'nodes':[{'id':'a','candidates':['c1']},{'id':'b','candidates':['c0']}]}
    delivered,card=flow.pose_delivery(sidecar,nodes,private,tmp_path,
        {'relative_origin_xyz':[1,0,0],'metric_scale_assumption':{'scale_factor':2}})
    assert [(n['instance_id'],n['anchor_xyz'][0]) for n in card['nodes']] == [('b',1),('a',2)]
    assert delivered['pose_coverage']['unmapped_major_ids'] == []
    assert card['nodes'][0]['anchor_xyz_layout_estimate'] == [0,0,0]
    assert card['nodes'][1]['anchor_xyz_layout_estimate'] == [2,0,0]
    assert read(tmp_path/'sam.json') == raw


def test_shortened_detector_surface_label_uses_inventory_role(tmp_path):
    image=tmp_path/'image.png';Image.new('RGB',(64,64)).save(image)
    raw=raw_fixture(tmp_path/'raw','moge2')
    raw['results'][2]['shell_masks'][0]['label']='ground'
    write(tmp_path/'measurements.json',raw)
    bundle,private=flow.adapt_measurements(image,tmp_path/'measurements.json',inventory(),flow.providers({}),tmp_path/'evidence')
    assert private['camera']['frame']
    assert any(r.get('surface_role')=='ground' for r in private['candidates'].values())
    assert read(tmp_path/'measurements.json')['results'][2]['shell_masks'][0]['label']=='ground'


def load_launcher():
    import importlib.util
    spec=importlib.util.spec_from_file_location('inventory_launcher_test',Path(__file__).resolve().parents[1]/'scripts/run_bricks_perception.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_launcher_does_not_silently_reuse_different_provider(tmp_path, monkeypatch):
    launcher=load_launcher()
    write(tmp_path/'reference/receipt.json',{'submission_accepted':True,'protocol':flow.PROTOCOL,'providers':{'geometry':'moge2'}})
    monkeypatch.setattr(sys,'argv',['launcher','--image','unused.png','--out',str(tmp_path),'--flow','inventory','--geometry-provider','vggt'])
    with pytest.raises(RuntimeError,match='different provider'):
        launcher.main()
