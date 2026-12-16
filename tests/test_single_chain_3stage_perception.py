"""Tests for single-chain 3-stage serial Perception, VP camera calibration, physics OBB solver, and Skill updates."""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))

from native3d import (
    fitting_inputs,
    perception_adapter,
    perception_inventory_flow as flow,
    perception_solver as solver,
    perception_wire as wire,
    vp_camera_fit as vpcam,
)
from native3d.storage import read, write


def test_camera0_zup_projection_and_ray_plane_roundtrip():
    cam = {
        'position_m': [0.0, 0.0, 1.8],
        'yaw_deg': 0.0,
        'pitch_deg': -16.5,
        'roll_deg': 1.2,
        'fov_x_deg': 60.0,
        'image_size_wh': [1200, 800],
    }
    pts = np.array([[0.0, 3.5, 0.0], [1.2, 4.0, 0.0], [-0.9, 2.8, 0.0], [0.5, 3.2, 1.1]])
    uv, z = vpcam.project_world_points(pts, cam)
    assert (z > 0).all()
    # Points on z=0 must round-trip exactly through ray_plane_intersection
    hit = vpcam.ray_plane_intersection(uv[:3], cam, np.array([0.0, 0.0, 1.0]), 0.0)
    assert np.allclose(hit, pts[:3], atol=1e-5)
    # +X world is image-right (u > cx), -X world is image-left (u < cx)
    assert uv[1, 0] > 600.0 and uv[2, 0] < 600.0


def test_vp_probe_recovers_fov_and_pitch_on_synthetic_box_room(tmp_path):
    cam = {
        'position_m': [0.0, 0.0, 1.85],
        'yaw_deg': 0.0,
        'pitch_deg': -15.0,
        'roll_deg': 0.0,
        'fov_x_deg': 62.0,
        'image_size_wh': [900, 600],
    }
    # Render 2x supersampled anti-aliased architectural wireframe (matches real camera/render edges)
    im2 = Image.new('RGB', (1800, 1200), (235, 235, 235))
    dr = ImageDraw.Draw(im2)

    def draw_3d(p0, p1):
        uv, z = vpcam.project_world_points(np.array([p0, p1], dtype=float), cam)
        if z.min() > 0.2:
            dr.line([(uv[0, 0] * 2, uv[0, 1] * 2), (uv[1, 0] * 2, uv[1, 1] * 2)], fill=(20, 20, 20), width=6)

    # Vertical posts along back & side walls
    for x in (-1.8, -1.0, -0.2, 0.6, 1.4, 1.6):
        draw_3d([x, 4.2, 0.0], [x, 4.2, 2.5])
    for y in (1.8, 2.4, 3.0, 3.6):
        draw_3d([1.6, y, 0.0], [1.6, y, 2.5])
        draw_3d([-1.8, y, 0.0], [-1.8, y, 2.5])
    # Horizontal lines along +Y (depth) on both side walls (converge to VP_h1)
    for z in (0.1, 0.5, 0.9, 1.3, 1.7, 2.1, 2.4):
        draw_3d([1.6, 1.6, z], [1.6, 4.2, z])
        draw_3d([-1.8, 1.6, z], [-1.8, 4.2, z])

    im = im2.resize((900, 600), Image.Resampling.LANCZOS)
    img_p = tmp_path / 'synthetic_room.png'
    im.save(img_p)
    res = vpcam.probe_vanishing_points(img_p, moge_fov_deg=68.5, out_dir=tmp_path)
    assert res['status'] == 'ok'
    assert abs(res['fov_x_deg'] - 62.0) < 1.5
    assert abs(res['vp_pitch_deg'] - (-15.0)) < 1.5
    assert Path(res['overlay_path']).is_file()


def test_vp_probe_real_indoor_and_outdoor_sv_accuracy():
    import os
    if not os.getenv('MATHES_TEST_CAMERA_FIXTURES'):
        pytest.skip('Optional calibrated camera fixtures not configured')
    base = Path(os.environ['MATHES_TEST_CAMERA_FIXTURES'])
    i01 = base / 'indoor.png'
    o01 = base / 'outdoor.png'
    if not (i01.is_file() and o01.is_file()):
        pytest.skip('Missing calibrated camera views')
    r_i01 = vpcam.probe_vanishing_points(i01, moge_fov_deg=66.31)
    assert r_i01['status'] == 'ok'
    assert abs(r_i01['fov_x_deg'] - 60.28) < 1.0
    assert abs(r_i01['vp_pitch_deg'] - (-16.57)) < 1.0

    r_o01 = vpcam.probe_vanishing_points(o01, moge_fov_deg=74.27)
    assert r_o01['status'] == 'ok'
    assert abs(r_o01['fov_x_deg'] - 68.00) < 1.0
    assert abs(r_o01['vp_pitch_deg'] - (-10.80)) < 0.8


def _make_synthetic_scene_fixture(tmp_path: Path):
    """Synthesize a clean indoor room image + MoGe2-style biased depth + masks."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    w, h = 600, 400
    gt_cam = {
        'position_m': [0.0, 0.0, 1.6],
        'yaw_deg': 0.0,
        'pitch_deg': -14.0,
        'roll_deg': 0.0,
        'fov_x_deg': 60.0,
        'image_size_wh': [w, h],
    }
    im = Image.new('RGB', (w, h), (180, 180, 185))
    img_p = tmp_path / 'ref.png'
    im.save(img_p)

    # Compute exact depth for floor (z=0) and back wall (y=4.0), then apply MoGe2-like affine bias
    dh, dw = 100, 150
    yy, xx = np.mgrid[:dh, :dw]
    uv = np.stack([(xx + 0.5) * (w / dw), (yy + 0.5) * (h / dh)], axis=-1)
    rays = vpcam.unproject_pixel_rays(uv, gt_cam)
    C = np.array(gt_cam['position_m'])
    t_floor = np.where(rays[..., 2] < -1e-4, (0.0 - C[2]) / np.where(rays[..., 2] < -1e-4, rays[..., 2], -1.0), 999.0)
    t_wall = np.where(rays[..., 1] > 1e-4, (4.0 - C[1]) / np.where(rays[..., 1] > 1e-4, rays[..., 1], 1.0), 999.0)
    t_true = np.minimum(t_floor, t_wall)
    is_floor = t_floor <= t_wall
    is_wall = ~is_floor

    # MoGe2 bias: +6 deg FOV & 0.88x scale - 0.05m offset
    raw_depth = np.clip((t_true - 0.05) / 0.88, 0.2, 20.0).astype(np.float32)
    f_biased = vpcam.camera_focal_px(dw, 66.0)
    K_biased = np.array([[f_biased, 0, dw * 0.5], [0, f_biased, dh * 0.5], [0, 0, 1.0]], dtype=np.float32)
    rays_c = np.stack([(xx + 0.5 - dw * 0.5) / f_biased, (yy + 0.5 - dh * 0.5) / f_biased, np.ones_like(xx)], axis=-1)
    pts_c = (rays_c * raw_depth[..., None]).astype(np.float32)

    geo_p = tmp_path / 'moge2_geometry.npz'
    np.savez(geo_p, points_camera=pts_c, depth=raw_depth, valid_mask=np.ones((dh, dw), bool), K=K_biased)
    Image.new('RGB', (dw, dh), (100, 120, 150)).save(tmp_path / 'moge2_depth.png')

    floor_mask_p = tmp_path / 'mask_floor.png'
    wall_mask_p = tmp_path / 'mask_wall.png'
    Image.fromarray((is_floor.astype(np.uint8) * 255)).resize((w, h), Image.Resampling.NEAREST).save(floor_mask_p)
    Image.fromarray((is_wall.astype(np.uint8) * 255)).resize((w, h), Image.Resampling.NEAREST).save(wall_mask_p)
    return gt_cam, img_p, geo_p, {'floor': str(floor_mask_p), 'back_wall': str(wall_mask_p)}


def test_fit_camera_depth_calibration_and_indoor_outdoor_solver(tmp_path):
    gt_cam, img_p, geo_p, bg_masks = _make_synthetic_scene_fixture(tmp_path)
    w, h = gt_cam['image_size_wh']
    # Project a known 1.6m x 0.75m x 0.80m table on floor and a 0.12m x 0.12m x 0.26m bottle on table
    table_pts = solver.obb_corners(np.array([0.0, 3.2, 0.0]), np.array([1.6, 0.75, 0.80]), 0.0)
    uv_t, _ = vpcam.project_world_points(table_pts, gt_cam)
    bb_t = [float(uv_t[:, 0].min() / w), float(uv_t[:, 1].min() / h), float(uv_t[:, 0].max() / w), float(uv_t[:, 1].max() / h)]

    bottle_pts = solver.shape_envelope_points(np.array([0.3, 3.1, 0.80]), np.array([0.12, 0.12, 0.26]), 0.0, 'rotational', 'bottle')
    uv_b, _ = vpcam.project_world_points(bottle_pts, gt_cam)
    bb_b = [float(uv_b[:, 0].min() / w), float(uv_b[:, 1].min() / h), float(uv_b[:, 0].max() / w), float(uv_b[:, 1].max() / h)]

    # Simulate VP probe delivering exact 60 deg FOV & -14 deg pitch
    R_gt = vpcam.camera_rotation_c2w(0.0, -14.0, 0.0)
    vp_probe = {
        'status': 'ok',
        'fov_x_deg': 60.0,
        'selected_pair': 'h1_v',
        'vp_pitch_deg': -14.0,
        'vp_roll_deg': 0.0,
        'vp_up_camera': R_gt[2, :].tolist(),
        'vp_horiz_1': None,
        'image_size_wh': [w, h],
    }
    api1_spec = {
        'topology': 'enclosed_indoor',
        'vp_trust': True,
        'scale_anchor': {'label': 'table', 'bbox_xyxy': bb_t, 'axis': 'height', 'length_m': 0.80},
        'surfaces': [
            {'id': 'floor', 'query': 'floor', 'bbox_xyxy': [0.0, 0.55, 1.0, 1.0], 'role': 'floor', 'z_hint_m': 0.0},
            {'id': 'back_wall', 'query': 'back wall', 'bbox_xyxy': [0.0, 0.0, 1.0, 0.55], 'role': 'wall', 'z_hint_m': 0.0},
        ],
    }
    bg_data = vpcam.fit_camera_and_background(img_p, geo_p, bg_masks, api1_spec, vp_probe, tmp_path / 'bg')
    assert abs(bg_data['camera']['fov_x_deg'] - 60.0) < 0.1
    assert abs(bg_data['camera']['pitch_deg'] - (-14.0)) < 1.0
    assert Path(bg_data['wireframe_path']).is_file()
    assert Path(bg_data['details_2x2_path']).is_file()
    assert Path(bg_data['depth_calibration']['calibrated_depth_path']).is_file()

    # Run solver Pass 1 (bottle initially misassigned to floor), then Pass 2 with override moving bottle onto table
    nodes = [
        {'id': 'table', 'label': 'wooden table', 'query': 'wooden table', 'bbox_xyxy': bb_t, 'role': 'object', 'support_id': 'floor', 'geom_kind': 'furniture_box', 'flags': 0},
        {'id': 'bottle', 'label': 'glass bottle', 'query': 'glass bottle', 'bbox_xyxy': bb_b, 'role': 'object', 'support_id': 'floor', 'geom_kind': 'rotational', 'flags': 0},
    ]
    mask_stats = solver.extract_mask_depth_stats(nodes, {}, Path(bg_data['depth_calibration']['calibrated_depth_path']), bg_data['camera'])
    p1 = solver.solve_scene_objects(bg_data, nodes, mask_stats, overrides={})
    assert abs(p1['solved']['bottle']['bottom_center_m'][2] - 0.0) < 1e-4

    p2 = solver.solve_scene_objects(bg_data, nodes, mask_stats, overrides={'bottle': {'support_id': 'table'}})
    table_h = p2['solved']['table']['size_wdh'][2]
    assert abs(p2['solved']['bottle']['bottom_center_m'][2] - table_h) < 1e-4
    assert p2['audit']['median_shape_iou'] > 0.70

    arts = solver.render_audit_artifacts(img_p, bg_data, p2, tmp_path / 'audit')
    assert Path(arts['reprojection_overlay_path']).is_file()
    assert Path(arts['bev_overview_path']).is_file()
    assert Path(arts['audit_report_path']).is_file()

    # Outdoor 3-channel topology smoke test (road + sidewalk + facade)
    out_bg = {
        'scene_topology': 'open_outdoor_street',
        'main_yaw_deg': 0.0,
        'camera': {**gt_cam, 'position_m': [0.0, 0.0, 2.5], 'pitch_deg': -10.0},
        'primitives': [
            {'primitive_id': 'main_road', 'role': 'ground', 'shape': 'sloped_plane', 'polygon_xyz': [[-4, 2, 0], [4, 2, 0], [4, 50, 0], [-4, 50, 0]]},
            {'primitive_id': 'left_sidewalk', 'role': 'ground', 'shape': 'sloped_plane', 'polygon_xyz': [[-7, 2, 0.15], [-4, 2, 0.15], [-4, 50, 0.15], [-7, 50, 0.15]]},
        ],
        'wall_planes': [
            {'primitive_id': 'left_facade', 'normal_inward': [1.0, 0.0, 0.0], 'tangent': [0.0, 1.0, 0.0], 'plane_d': -6.5, 'u_range': [2.0, 50.0], 'z_range': [0.15, 14.0], 'yaw_deg': -90.0},
        ],
    }
    out_nodes = [
        {'id': 'car', 'label': 'red sedan car', 'query': 'red sedan car', 'bbox_xyxy': [0.38, 0.50, 0.56, 0.66], 'role': 'object', 'support_id': 'main_road', 'geom_kind': 'vehicle', 'flags': 1},
        {'id': 'ped', 'label': 'standing woman', 'query': 'woman', 'bbox_xyxy': [0.15, 0.52, 0.22, 0.68], 'role': 'object', 'support_id': 'left_sidewalk', 'geom_kind': 'human', 'flags': 1},
        {'id': 'awning', 'label': 'shop awning', 'query': 'awning', 'bbox_xyxy': [0.05, 0.30, 0.20, 0.42], 'role': 'object', 'support_id': 'left_facade', 'geom_kind': 'facade_projecting', 'flags': 0},
    ]
    out_res = solver.solve_scene_objects(out_bg, out_nodes, {}, overrides={})
    assert abs(out_res['solved']['car']['bottom_center_m'][2] - 0.0) < 1e-4
    assert abs(out_res['solved']['ped']['bottom_center_m'][2] - 0.15) < 1e-4
    # Awning center must be snapped on interior side of left_facade (-6.5 + d/2)
    awn = out_res['solved']['awning']
    assert abs(awn['bottom_center_m'][0] - (-6.5 + awn['size_wdh'][1] * 0.5)) < 0.05


def test_new_3stage_wire_prompts_and_decoders():
    jargon = [r'compact_v1', r'parallel_v1', r'mechanism_v2', r'reference_only', r'3D-gen', r'AGENTS\.md', r'(?i:[a-z]:/users/)']
    # 1. bg_camera
    w1 = wire.prepare('bg_camera', {'image_size_wh': [1500, 1000], 'moge_fov_deg': 66.3, 'vp_probe': {'status': 'ok', 'fov_x_deg': 60.5}})
    for sec in ('[Core Objective & Principles]', '[Format & Explicit Prohibitions]', '[Examples]'):
        assert sec in w1['system']
    for pat in jargon:
        assert not re.search(pat, w1['system'])
    d1 = w1['decode']({
        'topology': 'enclosed_indoor',
        'vp_trust': True,
        'vp_axis_note': 'lines match shelves',
        'scale_anchor': {'label': 'table', 'bbox_xyxy': [0.1, 0.5, 0.7, 0.9], 'axis': 'height', 'length_m': 0.8},
        'surfaces': [['floor', 'stone floor', [0.0, 0.7, 1.0, 1.0], 'floor', 0.0], ['back_wall', 'stone wall', [0.0, 0.0, 1.0, 0.7], 'wall', 0.0]],
    })
    assert d1['topology'] == 'enclosed_indoor' and d1['vp_trust'] is True and len(d1['surfaces']) == 2

    # 2. detect_inventory
    w2 = wire.prepare('detect_inventory', {'scene_topology': 'enclosed_indoor', 'bg_primitives': [['floor', 'ground', 'sloped_plane']]})
    for sec in ('[Core Objective & Principles]', '[Format & Explicit Prohibitions]', '[Examples]'):
        assert sec in w2['system']
    for pat in jargon:
        assert not re.search(pat, w2['system'])
    d2 = w2['decode']({
        'n': [
            ['bookcase', 'wooden bookcase', [0.6, 0.1, 0.98, 0.85], 'object', 'floor', 'furniture_box', 2, 'whole_composite_3dgen'],
            ['chair_1', 'wooden chair', [0.1, 0.5, 0.35, 0.9], 'object', 'floor', 'chair_seat', 1, 'prototype_reuse'],
        ],
        'a': 1,
    })
    assert d2['anchor_id'] == 'bookcase'
    assert d2['nodes'][0]['route_hint'] == 'whole_composite_3dgen'
    assert d2['nodes'][1]['orientation_check'] is True

    # 3. pose_audit_spatial (including flat binding pair tolerance)
    w3 = wire.prepare('pose_audit_spatial', {
        'frame_convention': 'camera0_zup',
        'scene_topology': 'enclosed_indoor',
        'nodes': d2['nodes'],
        'candidates': [{'id': 'c00'}, {'id': 'c01'}],
    })
    for sec in ('[Core Objective & Principles]', '[Format & Explicit Prohibitions]', '[Examples]'):
        assert sec in w3['system']
    for pat in jargon:
        assert not re.search(pat, w3['system'])
    d3 = w3['decode']({
        'o': [[2, {'support_id': 'floor', 'yaw_deg': -90.0}]],
        'g': [[2, 'left_of', 1]],
        'b': [1, 0],
        'scale_adj': 1.05,
        'notes': 'adjusted chair yaw',
    })
    assert d3['overrides'] == {'chair_1': {'support_id': 'floor', 'yaw_deg': -90.0}}
    assert d3['scene_graph'] == [['chair_1', 'left_of', 'bookcase']]
    assert d3['bindings'] == {'bookcase': None}
    assert 'normalized_flat_binding_pair' in d3['decode_warnings']


def test_single_chain_3stage_end_to_end_offline_and_downstream_contracts(tmp_path):
    gt_cam, img_p, geo_p, bg_masks = _make_synthetic_scene_fixture(tmp_path / 'src')
    w, h = gt_cam['image_size_wh']
    # Build fake table mask matching image size
    table_mask_p = tmp_path / 'src/mask_table.png'
    tm = np.zeros((h, w), np.uint8)
    tm[int(h * 0.50) : int(h * 0.85), int(w * 0.25) : int(w * 0.75)] = 255
    Image.fromarray(tm).save(table_mask_p)

    role_order: list[str] = []

    class FakeWorker:
        ready = {'startup_seconds': 0.01}
        def start(self):
            pass
        def close(self):
            pass
        def release_models(self, **_):
            pass
        def run(self, requests):
            results = []
            for r in requests:
                rec = r['recipe']
                if rec == 'geometry':
                    results.append({'request_id': r['request_id'], 'recipe': rec, 'status': 'completed', 'geometry_path': str(geo_p), 'scale_status': 'predicted_metric'})
                elif rec == 'segment':
                    masks = []
                    for t in r.get('targets', []):
                        mp = bg_masks.get(t['instance_id'], str(table_mask_p))
                        masks.append({'instance_id': t['instance_id'], 'label': t['label'], 'bbox_xyxy': t['bbox_xyxy'], 'mask_path': mp})
                    results.append({'request_id': r['request_id'], 'recipe': rec, 'status': 'completed', 'masks': masks})
            return {'packet': {'results': results}, 'transport': {'cache_hit': False}}

    def fake_call(cfg, role, prompt, packet, images, out, **kwargs):
        assert kwargs['effort'] == 'high'
        role_order.append(role)
        write(Path(out) / 'telemetry.json', {'role': role, 'usage': {'input_tokens': 10, 'output_tokens': 5}})
        if role == 'bg_camera':
            return {
                'topology': 'enclosed_indoor',
                'vp_trust': False,
                'vp_axis_note': 'blank synthetic test image',
                'scale_anchor': {'label': 'table', 'bbox_xyxy': [0.25, 0.50, 0.75, 0.85], 'axis': 'height', 'length_m': 0.80},
                'surfaces': [
                    ['floor', 'stone floor', [0.0, 0.55, 1.0, 1.0], 'floor', 0.0],
                    ['back_wall', 'stone back wall', [0.0, 0.0, 1.0, 0.55], 'wall', 0.0],
                ],
            }
        if role == 'detect_inventory':
            assert len(images) == 3  # original + wireframe + details_2x2
            return {
                'n': [
                    ['table', 'wooden table', [0.25, 0.50, 0.75, 0.85], 'object', 'floor', 'furniture_box', 3, 'whole_composite_3dgen'],
                ],
                'a': 1,
            }
        if role == 'assets':
            return {'a': [[1, 'Wooden table with props'], [2, 'Stone floor'], [3, 'Stone back wall']]}
        if role == 'fronts':
            return {'f': [[1, 0, 3, 'faces camera']]}
        if role == 'pose_audit_spatial':
            # Verify inventory_ready.json was already published with camera & bg_primitives before Stage 3!
            early = read(tmp_path / 'run/inventory_ready.json')
            assert early['frame_convention'] == 'camera0_zup'
            assert early['camera']['fov_x_deg'] > 10.0
            assert len(early['bg_primitives']) >= 2
            return {'o': [], 'g': [[1, 'on', 2]], 'b': [], 'scale_adj': 1.0, 'notes': 'clean'}
        raise AssertionError(f'Unexpected role: {role}')

    cfg = {
        'perception': {'model': 'gpt-6.1-sol', 'reasoning_effort': 'high', 'planning_mode': 'single_chain_3stage', 'geometry_provider': 'moge2', 'mask_provider': 'sam3', 'detector_provider': 'dino', 'io_profile': 'compact_v1'},
        'verification': {},
    }
    out_dir = tmp_path / 'run'
    receipt = flow.run_pipeline(img_p, out_dir, cfg, with_sam=False, worker_factory=lambda *a: FakeWorker(), call=fake_call)

    assert receipt['submission_accepted'] is True
    assert receipt['planning_mode'] == 'single_chain_3stage'
    assert receipt['frame_convention'] == 'camera0_zup'
    assert role_order[:2] == ['bg_camera', 'detect_inventory']
    assert 'pose_audit_spatial' in role_order[2:]

    perc = read(out_dir / 'perception.json')
    assert perc['frame_convention'] == 'camera0_zup'
    assert perc['scene_topology'] == 'enclosed_indoor'
    assert perc['camera']['position_m'][0] == 0.0 and perc['camera']['position_m'][1] == 0.0
    assert len(perc['primitives']) >= 2
    assert perc['layout']['table']['position_xyz'][2] == 0.0
    assert (out_dir / 'reprojection_overlay.png').is_file()
    assert (out_dir / 'bev_overview.png').is_file()

    # Downstream Verifier & Fitting contract checks
    adapted = perception_adapter.adapt(perc)
    assert len(adapted['inventory']) == 3
    fit_cfg = fitting_inputs.resolve_inputs(out_dir / 'perception.json')
    assert Path(fit_cfg['depth']).is_file()
    assert 'table' in fit_cfg['masks'] and 'floor' in fit_cfg['masks']


def test_deployed_configs_and_skill_updates_follow_policy():
    for name in ('deployed_codex_compact.json',):
        cfg = read(RELEASE / 'configs' / name)
        p = cfg['perception']
        assert p['planning_mode'] in ('single_chain_3stage', 'subagent_chain')
        assert p['model'] == 'gpt-6.1-sol' and p['reasoning_effort'] == 'high'
        for role in ('bg_camera', 'detect_inventory', 'relations_fronts', 'pose_audit_spatial'):
            assert p['role_options'][role]['effort'] == 'high'
        # Verify authorized Verifier exception is untouched
        obs = cfg['verification']['observer_apis']
        assert obs['visual_global']['model'] == 'gpt-6.1-sol' and obs['visual_global']['reasoning_effort'] == 'low'
        assert obs['taxonomy']['model'] == 'gpt-5.6-sol' and obs['taxonomy']['reasoning_effort'] == 'low'

    skill = (RELEASE / 'skills/agentic-3d-reconstruction/SKILL.md').read_text(encoding='utf-8')
    gen = (RELEASE / 'skills/agentic-3d-reconstruction/references/generation.md').read_text(encoding='utf-8')
    perc = (RELEASE / 'skills/agentic-3d-reconstruction/references/perception.md').read_text(encoding='utf-8')
    assert 'Camera-0 Z-up' in skill and 'Camera-0 Z-up' in perc
    assert '1.1–1.2' in skill and '1.1–1.2' in gen
    assert 'multi-tier open bookcases' in skill and 'multi-tier open bookcases' in gen
    assert 'do not stay locked to initial perception estimates' in skill and 'do not stay locked to initial perception estimates' in perc
