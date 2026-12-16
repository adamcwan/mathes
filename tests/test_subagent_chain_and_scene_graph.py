"""Tests for Blender friction fixes, Scene Graph orientation constraints, and Subagent-Brick Chain."""
from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from native3d import perception_inventory_flow as flow
from native3d import perception_solver as solver
from native3d import perception_wire as wire
from native3d import vp_camera_fit as vpcam
from native3d.brick_chain import PlanError, resolve_recommended_chain
from native3d.storage import read, write

RELEASE = Path(__file__).resolve().parents[1]


def test_blender_friction_fixes_pythonpath_material_and_instance_root(tmp_path, monkeypatch):
    # 1. run_blender_build.py prepends script.parent and RELEASE root to PYTHONPATH
    import importlib.util
    spec = importlib.util.spec_from_file_location('run_blender_build', RELEASE / 'scripts/run_blender_build.py')
    rbb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rbb)

    script = tmp_path / 'work' / 'build_shell.py'
    script.parent.mkdir(parents=True)
    script.write_text('print("ok")\n', encoding='utf-8')
    fake_blender = tmp_path / 'blender.exe'
    fake_blender.write_bytes(b'')
    captured = {}

    class FakeProc:
        pid = 12345
        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kwargs):
        captured['env'] = kwargs['env']
        return FakeProc()

    monkeypatch.setattr(rbb.subprocess, 'Popen', fake_popen)
    res = rbb.run(script, blender=str(fake_blender), timeout=30)
    assert res['status'] == 'completed'
    pp_parts = captured['env']['PYTHONPATH'].split(os.pathsep)
    assert str(script.parent.resolve()) == pp_parts[0]
    assert str(RELEASE.resolve()) == pp_parts[1]

    # 2. host_primitives.mesh_object accepts singular material= alongside materials=
    fake_bpy = ModuleType('bpy')
    created_meshes = []

    class FakeMatList(list):
        pass

    class FakePoly:
        material_index = 0

    class FakeMesh:
        def __init__(self, name):
            self.name = name
            self.materials = FakeMatList()
            self.polygons = [FakePoly()]
        def from_pydata(self, verts, edges, faces):
            self.verts, self.faces = verts, faces
        def update(self):
            pass

    class FakeObj:
        def __init__(self, name, data=None, parent=None, props=None):
            self.name = name
            self.data = data
            self.parent = parent
            self._props = dict(props or {})
        def get(self, k, default=None):
            return self._props.get(k, default)

    class FakeCollObjs:
        def __init__(self):
            self.linked = []
        def link(self, ob):
            self.linked.append(ob)

    class FakeDataObjs(list):
        def new(self, name, mesh):
            ob = FakeObj(name, mesh)
            self.append(ob)
            return ob
        def __contains__(self, key):
            return any(o.name == key for o in self)
        def __getitem__(self, key):
            for o in self:
                if o.name == key:
                    return o
            raise KeyError(key)

    class FakeMeshes:
        def new(self, name):
            m = FakeMesh(name)
            created_meshes.append(m)
            return m

    fake_bpy.data = SimpleNamespace(meshes=FakeMeshes(), objects=FakeDataObjs())
    fake_bpy.context = SimpleNamespace(scene=SimpleNamespace(collection=SimpleNamespace(objects=FakeCollObjs())))
    monkeypatch.setitem(sys.modules, 'bpy', fake_bpy)

    from native3d.host_primitives import mesh_object
    ob = mesh_object('Quad', [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1, 2, 3)], material='MatA')
    assert ob.data.materials == ['MatA']

    # 3. host_helpers.instance_root resolves top-level root regardless of _root suffix
    from native3d.host_helpers import instance_root
    cab_root = FakeObj('wood_cabinet_root', parent=None, props={'native3d_instance_id': 'wood_cabinet', 'native3d_is_root': True})
    cab_child = FakeObj('wood_cabinet_door', parent=cab_root, props={'native3d_instance_id': 'wood_cabinet'})
    fake_bpy.data.objects.extend([cab_root, cab_child])
    assert instance_root('wood_cabinet') is cab_root
    with pytest.raises(KeyError):
        instance_root('nonexistent_id')


def test_vp_fallback_recovers_main_yaw_from_45deg_walls(tmp_path):
    w, h = 160, 160
    img_p = tmp_path / 'ref.png'
    Image.new('RGB', (w, h), (90, 80, 80)).save(img_p)

    # Camera at [0, 0, 2.0], looking along +Y, pitch=-15 deg, fov=53 deg
    cam_gt = {'position_m': [0.0, 0.0, 2.0], 'yaw_deg': 0.0, 'pitch_deg': -15.0, 'roll_deg': 0.0, 'fov_x_deg': 53.0, 'image_size_wh': [w, h]}
    f_px = vpcam.camera_focal_px(w, 53.0)
    R_c2w = vpcam.camera_rotation_c2w(0.0, -15.0, 0.0)
    C = np.array(cam_gt['position_m'])

    yy, xx = np.mgrid[:h, :w]
    rays_c = np.stack([(xx + 0.5 - w * 0.5) / f_px, (yy + 0.5 - h * 0.5) / f_px, np.ones_like(xx, dtype=np.float64)], axis=-1)
    rays_w = rays_c @ R_c2w.T

    # 45-degree diagonal corner room: right_wall normal = [-0.7071, -0.7071, 0], plane_d = -7.0 (yaw = +135 deg)
    # left_wall normal = [0.7071, -0.7071, 0], plane_d = -7.0 (yaw = -135 deg)
    n_r = np.array([-math.sqrt(0.5), -math.sqrt(0.5), 0.0])
    n_l = np.array([math.sqrt(0.5), -math.sqrt(0.5), 0.0])
    d_floor = np.where(rays_w[..., 2] < -1e-4, -C[2] / np.minimum(rays_w[..., 2], -1e-4), 100.0)
    d_rw = np.where((rays_w @ n_r) < -1e-4, (-7.0 - float(C @ n_r)) / np.minimum(rays_w @ n_r, -1e-4), 100.0)
    d_lw = np.where((rays_w @ n_l) < -1e-4, (-7.0 - float(C @ n_l)) / np.minimum(rays_w @ n_l, -1e-4), 100.0)
    depth = np.minimum(np.minimum(d_floor, d_rw), d_lw)
    pts_c = rays_c * depth[..., None]
    K = np.array([[f_px, 0.0, w * 0.5], [0.0, f_px, h * 0.5], [0.0, 0.0, 1.0]])
    geo_p = tmp_path / 'geo.npz'
    np.savez(geo_p, points_camera=pts_c.astype(np.float32), depth=depth.astype(np.float32), valid_mask=(depth < 30.0), K=K.astype(np.float32))

    bg_masks = {}
    for name, cond in [('floor', depth == d_floor), ('left_wall', depth == d_lw), ('right_wall', depth == d_rw)]:
        mp = tmp_path / f'{name}.png'
        Image.fromarray((cond.astype(np.uint8) * 255)).save(mp)
        bg_masks[name] = str(mp)

    api1 = {
        'topology': 'enclosed_indoor',
        'vp_trust': True,
        'vp_axis_note': 'fallback',
        'scale_anchor': None,
        'surfaces': [
            {'id': 'floor', 'query': 'floor', 'bbox_xyxy': [0.0, 0.5, 1.0, 1.0], 'role': 'floor', 'z_hint_m': 0.0},
            {'id': 'left_wall', 'query': 'left wall', 'bbox_xyxy': [0.0, 0.0, 0.5, 0.6], 'role': 'wall', 'z_hint_m': 0.0},
            {'id': 'right_wall', 'query': 'right wall', 'bbox_xyxy': [0.5, 0.0, 1.0, 0.6], 'role': 'wall', 'z_hint_m': 0.0},
        ],
    }
    vp_probe = {'status': 'unavailable', 'fov_x_deg': None, 'vp_horiz_1': None, 'vp_vertical': None}
    bg_data = vpcam.fit_camera_and_background(img_p, geo_p, bg_masks, api1, vp_probe, tmp_path / 'out')
    assert bg_data['main_yaw_source'] == 'wall_plane_fallback'
    assert abs(abs(bg_data['main_yaw_deg']) - 45.0) < 3.0


def test_scene_graph_orientation_constraints_rug_guard_and_distance_gate(tmp_path):
    # Synthetic Camera-0 Z-up 45-degree corner room with an oblique camera
    w, h = 640, 640
    cam = {'position_m': [0.0, 0.0, 2.8], 'yaw_deg': 0.0, 'pitch_deg': -15.0, 'roll_deg': 0.0, 'fov_x_deg': 52.0, 'image_size_wh': [w, h]}
    n_r = np.array([-math.sqrt(0.5), -math.sqrt(0.5), 0.0])
    t_r = np.array([-math.sqrt(0.5), math.sqrt(0.5), 0.0])
    plane_d = -7.0  # x + y = 7*sqrt(2) ~= 9.90
    right_wall = {
        'primitive_id': 'right_wall',
        'normal_inward': n_r.tolist(),
        'tangent': t_r.tolist(),
        'plane_d': plane_d,
        'u_range': [2.0, 9.0],
        'z_range': [0.0, 4.0],
        'yaw_deg': 135.0,
        'residual_p50_m': 0.02,
    }
    bg_data = {
        'scene_topology': 'enclosed_indoor',
        'main_yaw_deg': 45.0,
        'camera': cam,
        'primitives': [{'primitive_id': 'floor', 'role': 'ground', 'shape': 'sloped_plane', 'polygon_xyz': [[-4, 2, 0], [4, 2, 0], [4, 10, 0], [-4, 10, 0]]}],
        'wall_planes': [right_wall],
    }

    def project_box(bc, sz, yaw):
        pts = solver.obb_corners(np.array(bc), np.array(sz), yaw)
        uv, _ = vpcam.project_world_points(pts, cam)
        return [
            float(np.clip(uv[:, 0].min() / w, 0.0, 1.0)),
            float(np.clip(uv[:, 1].min() / h, 0.0, 1.0)),
            float(np.clip(uv[:, 0].max() / w, 0.0, 1.0)),
            float(np.clip(uv[:, 1].max() / h, 0.0, 1.0)),
        ]

    # Place 3 blue slots against right_wall (yaw=135 deg), center table at [-0.4, 4.8, 0] (far from wall), chair facing table, flat rug on floor
    slots_true = [
        ('blue_slot_1', [-0.35, 8.85, 0.0], [0.85, 0.55, 2.0], 135.0),
        ('blue_slot_2', [0.35, 8.15, 0.0], [0.85, 0.55, 2.0], 135.0),
        ('blue_slot_3', [1.05, 7.45, 0.0], [0.85, 0.55, 2.0], 135.0),
    ]
    table_bc, table_sz, table_yaw = [-0.4, 4.8, 0.015], [1.2, 1.8, 0.82], -20.0
    chair_bc, chair_sz, chair_yaw = [-1.4, 4.8, 0.015], [0.58, 0.60, 0.90], -90.0  # faces +X toward table!
    rug_bc, rug_sz, rug_yaw = [-0.4, 4.8, 0.0], [3.0, 3.2, 0.015], 0.0

    nodes = []
    mask_stats = {}
    C = np.array(cam['position_m'])
    fwd = vpcam.camera_rotation_c2w(0.0, -15.0, 0.0)[:, 2]
    all_objs = [
        *[(sid, 'blue slot machine', 'floor', 'furniture_box', bc, sz, yw) for sid, bc, sz, yw in slots_true],
        ('area_rug', 'area rug', 'floor', 'flat_rect', rug_bc, rug_sz, rug_yaw),
        ('gaming_table', 'gaming table', 'area_rug', 'furniture_box', table_bc, table_sz, table_yaw),
        ('chair_left', 'ornate chair', 'area_rug', 'chair_seat', chair_bc, chair_sz, chair_yaw),
    ]
    for iid, lbl, sup, gk, bc, sz, yw in all_objs:
        bx = project_box(bc, sz, yw)
        nodes.append({'id': iid, 'label': lbl, 'query': lbl, 'bbox_xyxy': bx, 'role': 'object', 'support_id': sup, 'geom_kind': gk, 'flags': 0})
        mid = np.array([bc[0], bc[1], bc[2] + sz[2] * 0.5])
        d_f = max(0.5, float((mid - C) @ fwd) - 0.25)
        mask_stats[iid] = {'valid': True, 'count': 200, 'depth_median': d_f, 'world_median': mid.tolist(), 'world_p10': bc, 'world_p90': [bc[0], bc[1], bc[2] + sz[2]]}

    # Only blue_slot_1 is tagged against right_wall; row_groups propagates to 2 & 3!
    # Also inject a HALLUCINATED edge [gaming_table, 'against', 'right_wall'] (table is >3.5m away from wall!)
    sg = [
        ['blue_slot_1', 'against', 'right_wall'],
        ['gaming_table', 'against', 'right_wall'],  # hallucination -> must be rejected by distance gate!
    ]
    rows = [['blue_slot_1', 'blue_slot_2', 'blue_slot_3']]
    fronts = {'chair_left': {'alignment': 'centered', 'target_id': 'gaming_table', 'cue': 'seat faces table'}}

    out = solver.solve_scene_objects(bg_data, nodes, mask_stats, scene_graph=sg, fronts=fronts, row_groups=rows)
    solved = out['solved']

    # 1) All 3 blue slot machines aligned to right_wall (135 deg)!
    for sid in ('blue_slot_1', 'blue_slot_2', 'blue_slot_3'):
        diff = abs(vpcam.wrap_deg(solved[sid]['yaw_deg'] - 135.0))
        assert diff < 12.0, f'{sid} yaw={solved[sid]["yaw_deg"]} expected ~135'

    # 2) Floor rug stays thin (<= 0.05m), never inflated into a 1m platform!
    assert solved['area_rug']['size_wdh'][2] <= 0.05
    assert solved['gaming_table']['bottom_center_m'][2] <= 0.06

    # 3) Chair faces gaming_table (+X => yaw ~= -90 deg)!
    assert abs(vpcam.wrap_deg(solved['chair_left']['yaw_deg'] - (-90.0))) < 22.0

    # 4) Hallucinated [gaming_table, against, right_wall] rejected by distance gate!
    rejected = [r for r in out['audit']['constraint_audit'] if r.get('node') == 'gaming_table' and r.get('status') == 'rejected_distance_gate']
    assert len(rejected) == 1


def test_recommended_chain_resolution_and_subagent_chain_revise(tmp_path):
    # 1. Recommended chain DAG resolves cleanly & supports provider override
    plan = resolve_recommended_chain('camera0_constrained_3stage')
    assert plan['recommended_chain'] == 'camera0_constrained_3stage'
    assert plan['providers']['geometry'] == 'moge2'
    assert plan['providers']['scene_graph'] == 'vlm_relations_fronts'
    assert len(plan['nodes']) == 8
    plan_vggt = resolve_recommended_chain('camera0_constrained_3stage', provider_overrides={'geometry': 'vggt'})
    assert plan_vggt['providers']['geometry'] == 'vggt'
    with pytest.raises(PlanError):
        resolve_recommended_chain('camera0_constrained_3stage', provider_overrides={'geometry': 'bad_model'})

    # 2. Subagent chain direct healthy pass + localized SAM3 mask repair + crash fallback Revise
    from test_single_chain_3stage_perception import _make_synthetic_scene_fixture
    gt_cam, img_p, geo_p, bg_masks = _make_synthetic_scene_fixture(tmp_path / 'src')
    w, h = gt_cam['image_size_wh']
    table_mask_p = tmp_path / 'src/mask_table.png'
    tm = np.zeros((h, w), np.uint8)
    tm[int(h * 0.50):int(h * 0.85), int(w * 0.25):int(w * 0.75)] = 255
    Image.fromarray(tm).save(table_mask_p)

    seen_roles = []
    seen_sam3_repairs = []
    geo_providers_seen = []

    class FakeWorker:
        ready = {'startup_seconds': 0.01}
        def __init__(self, fail_moge=False):
            self.fail_moge = fail_moge
        def start(self): pass
        def close(self): pass
        def release_models(self, **_): pass
        def run(self, requests):
            results = []
            for r in requests:
                rec = r['recipe']
                if rec == 'geometry':
                    geo_providers_seen.append(r['provider'])
                    if self.fail_moge and r['provider'] == 'moge2':
                        raise RuntimeError('Simulated MoGe2 OOM')
                    results.append({'request_id': r['request_id'], 'recipe': rec, 'status': 'completed', 'geometry_path': str(geo_p), 'scale_status': 'predicted_metric'})
                elif rec == 'segment':
                    if r.get('provider') == 'sam3' and r.get('request_id') == 'repair_masks_sam3':
                        seen_sam3_repairs.append(r['prompt'])
                        results.append({'request_id': r['request_id'], 'recipe': rec, 'status': 'completed',
                                        'masks': [{'label': 'wooden table', 'bbox_xyxy': [0.25, 0.50, 0.75, 0.85], 'mask_path': str(table_mask_p)}]})
                    else:
                        masks = [{'instance_id': t['instance_id'], 'label': t['label'], 'bbox_xyxy': t['bbox_xyxy'],
                                  'mask_path': bg_masks.get(t['instance_id'], str(table_mask_p))} for t in r.get('targets', [])]
                        results.append({'request_id': r['request_id'], 'recipe': rec, 'status': 'completed', 'masks': masks})
            return {'packet': {'results': results}, 'transport': {'cache_hit': False}}

    def fake_call(cfg, role, prompt, packet, images, out, **kwargs):
        seen_roles.append(role)
        write(Path(out) / 'telemetry.json', {'role': role, 'usage': {'input_tokens': 10, 'output_tokens': 5}})
        if role == 'bg_camera':
            return {
                'topology': 'enclosed_indoor', 'vp_trust': False, 'vp_axis_note': 'blank',
                'scale_anchor': {'label': 'table', 'bbox_xyxy': [0.25, 0.50, 0.75, 0.85], 'axis': 'height', 'length_m': 0.80},
                'surfaces': [
                    ['floor', 'stone floor', [0.0, 0.55, 1.0, 1.0], 'floor', 0.0],
                    ['back_wall', 'stone back wall', [0.0, 0.0, 1.0, 0.55], 'wall', 0.0],
                ],
            }
        if role == 'detect_inventory':
            return {'n': [['table', 'wooden table', [0.25, 0.50, 0.75, 0.85], 'object', 'floor', 'furniture_box', 1, 'whole_composite_3dgen']], 'a': 1}
        if role == 'relations_fronts':
            return {'g': [[1, 'against', 3]], 'rows': [], 'f': [[1, 0, 3, 'front faces room']]}
        if role == 'assets':
            return {'a': [[1, 'Wooden table'], [2, 'Stone floor'], [3, 'Stone back wall']]}
        if role == 'pose_audit_spatial':
            return {'o': [], 'g': [[1, 'on', 2]], 'b': [], 'rm': [1], 'scale_adj': 1.0, 'notes': 'trigger sam3 mask repair'}
        raise AssertionError(f'Unexpected role: {role}')

    cfg = {
        'perception': {
            'model': 'gpt-6.1-sol', 'reasoning_effort': 'high', 'planning_mode': 'subagent_chain',
            'geometry_provider': 'moge2', 'mask_provider': 'sam3', 'detector_provider': 'dino', 'io_profile': 'compact_v1',
        },
        'verification': {},
    }

    # Case 1: Healthy Attempt 1 with localized SAM3 mask repair triggered by Stage 3 rm=[1]
    out1 = tmp_path / 'run_healthy'
    rec1 = flow.run_pipeline(img_p, out1, cfg, with_sam=False, worker_factory=lambda *a: FakeWorker(False), call=fake_call)
    assert rec1['planning_mode'] == 'subagent_chain'
    assert rec1['chain_attempts'] == 1
    assert rec1['chain_review']['decision'] == 'accept'
    assert rec1['mask_repair']['triggered'] is True and 'table' in rec1['mask_repair']['repaired_nodes']
    assert 'relations_fronts' in seen_roles and seen_sam3_repairs == ['wooden table']
    assert (out1 / 'chain/chain_trace.json').is_file() and (out1 / 'chain/attempt_1/completed_plan.json').is_file()

    # Case 2: Attempt 1 crashes on moge2 -> Algorithm 1 Revise swaps geometry provider to vggt and succeeds!
    geo_providers_seen.clear()
    out2 = tmp_path / 'run_fallback'
    rec2 = flow.run_pipeline(img_p, out2, cfg, with_sam=False, worker_factory=lambda *a: FakeWorker(True), call=fake_call)
    assert rec2['chain_attempts'] == 2
    assert rec2['fallback_geometry_used'] == 'vggt'
    assert geo_providers_seen == ['moge2', 'vggt']
    assert (out2 / 'perception.json').is_file()
    trace2 = read(out2 / 'chain/chain_trace.json')
    assert trace2['selected_attempt'] == 2 and trace2['attempts'][0]['status'] == 'failed'


def test_relations_fronts_prompt_and_dual_mirror_skills_clean(installed_skills):
    jargon = [r'compact_v1', r'parallel_v1', r'mechanism_v2', r'reference_only', r'3D-gen', r'AGENTS\.md', r'(?i:[a-z]:/users/)', r'bridge\.py']
    for sec in ('[Core Objective & Principles]', '[Format & Explicit Prohibitions]', '[Examples]'):
        assert sec in wire.BG_CAMERA_SYSTEM
        assert sec in wire.DETECT_INVENTORY_SYSTEM
        assert sec in wire.RELATIONS_FRONTS_SYSTEM
        assert sec in wire.POSE_AUDIT_SYSTEM
    for pat in jargon:
        assert not re.search(pat, wire.BG_CAMERA_SYSTEM), pat
        assert not re.search(pat, wire.DETECT_INVENTORY_SYSTEM), pat
        assert not re.search(pat, wire.RELATIONS_FRONTS_SYSTEM), pat
        assert not re.search(pat, wire.POSE_AUDIT_SYSTEM), pat

    rel_root = RELEASE / 'skills'
    # The deployment script also supports isolated installation directories.
    inst_root = installed_skills
    for sub in (
        'native3d-perception/SKILL.md',
        'agentic-3d-reconstruction/references/perception.md',
        'agentic-3d-reconstruction/references/building.md',
    ):
        rt = (rel_root / sub).read_text(encoding='utf-8')
        it = (inst_root / sub).read_text(encoding='utf-8')
        assert rt == it, f'Mirror mismatch: {sub}'
        for pat in jargon:
            assert not re.search(pat, rt), f'{sub} leaked {pat}'
    assert 'instance_root' in (rel_root / 'agentic-3d-reconstruction/references/building.md').read_text(encoding='utf-8')
    assert 'subagent_chain' in (rel_root / 'native3d-perception/SKILL.md').read_text(encoding='utf-8')


def test_deheuristic_pointcloud_extents_clipped_sofa_against_depth_guard_and_diagnostics():
    # 1. Check that depth ratios are inferred.
    for k, pr in solver.GEOM_PRIORS.items():
        assert 'depth_ratio' not in pr, f'{k} should not hardcode depth_ratio'

    # 2. Verify point-cloud height + xy_hull prevents overhead table from inflating height or squashing depth,
    #    clipped sofa respects VLM approx_wdh, against armchair does NOT inflate depth to 1.9m, and diagnostics fire.
    w, h = 640, 640
    cam = {'position_m': [0.0, 0.0, 2.5], 'yaw_deg': 0.0, 'pitch_deg': -18.0, 'roll_deg': 0.0, 'fov_x_deg': 52.0, 'image_size_wh': [w, h]}
    n_r = np.array([-math.sqrt(0.5), -math.sqrt(0.5), 0.0])
    t_r = np.array([-math.sqrt(0.5), math.sqrt(0.5), 0.0])
    right_wall = {
        'primitive_id': 'right_wall',
        'normal_inward': n_r.tolist(),
        'tangent': t_r.tolist(),
        'plane_d': -6.2,
        'u_range': [1.0, 9.0],
        'z_range': [0.0, 1.75],
        'yaw_deg': 135.0,
        'residual_p50_m': 0.02,
    }
    bg_data = {
        'scene_topology': 'enclosed_indoor',
        'main_yaw_deg': 45.0,
        'main_yaw_source': 'vp_horiz',
        'camera': cam,
        'primitives': [
            {'primitive_id': 'floor', 'role': 'ground', 'shape': 'sloped_plane', 'polygon_xyz': [[-4, 2, 0], [4, 2, 0], [4, 10, 0], [-4, 10, 0]]},
            {'primitive_id': 'ceiling', 'role': 'ceiling', 'shape': 'sloped_plane', 'polygon_xyz': [[-4, 2, 1.78], [4, 2, 1.78], [4, 10, 1.78], [-4, 10, 1.78]]},
            {'primitive_id': 'right_wall', 'role': 'wall', 'shape': 'quad_patch', 'bottom_center_m': [2.0, 6.7, 0.0], 'width_m': 5.0, 'height_m': 1.75, 'thickness_m': 0.15, 'yaw_deg': 135.0},
        ],
        'wall_planes': [right_wall],
    }

    def project_box(bc, sz, yaw):
        pts = solver.obb_corners(np.array(bc), np.array(sz), yaw)
        uv, _ = vpcam.project_world_points(pts, cam)
        return [
            float(np.clip(uv[:, 0].min() / w, 0.0, 1.0)),
            float(np.clip(uv[:, 1].min() / h, 0.0, 1.0)),
            float(np.clip(uv[:, 0].max() / w, 0.0, 1.0)),
            float(np.clip(uv[:, 1].max() / h, 0.0, 1.0)),
        ]

    # Long overhead table (true 1.15 x 2.0 x 0.78m at yaw=45)
    t_bc, t_sz, t_yaw = [-0.2, 4.6, 0.0], [1.15, 2.0, 0.78], 45.0
    t_pts = solver.obb_corners(np.array(t_bc), np.array(t_sz), t_yaw)
    # Clipped 3-seat sofa at bottom-right frame edge (approx_wdh=[2.25, 0.95, 0.88])
    s_bc, s_sz, s_yaw = [1.4, 2.8, 0.0], [2.25, 0.95, 0.88], -45.0
    # Armchair against right_wall (true depth=0.90m, intentionally placed 0.45m off wall to test depth-inflation guard!)
    a_bc, a_sz, a_yaw = [0.9, 6.5, 0.0], [0.95, 0.90, 0.95], 135.0
    a_pts = solver.obb_corners(np.array(a_bc), np.array(a_sz), a_yaw)

    nodes = [
        {'id': 'long_table', 'label': 'gaming table', 'query': 'gaming table', 'bbox_xyxy': project_box(t_bc, t_sz, t_yaw),
         'role': 'object', 'support_id': 'floor', 'geom_kind': 'furniture_box', 'flags': 0, 'approx_wdh': [1.2, 2.1, 0.80]},
        {'id': 'clipped_sofa', 'label': 'three seat sofa', 'query': 'sofa', 'bbox_xyxy': [0.58, 0.55, 1.0, 1.0],
         'role': 'object', 'support_id': 'floor', 'geom_kind': 'chair_seat', 'flags': 4, 'approx_wdh': [2.25, 0.95, 0.88]},
        {'id': 'wall_armchair', 'label': 'armchair', 'query': 'armchair', 'bbox_xyxy': project_box(a_bc, a_sz, a_yaw),
         'role': 'object', 'support_id': 'floor', 'geom_kind': 'chair_seat', 'flags': 0, 'approx_wdh': [0.95, 0.90, 0.95]},
    ]
    C = np.array(cam['position_m'])
    fwd = vpcam.camera_rotation_c2w(0.0, -18.0, 0.0)[:, 2]
    mask_stats = {
        'long_table': {
            'valid': True, 'count': 400,
            'depth_median': float((np.array([t_bc[0], t_bc[1], 0.78]) - C) @ fwd) - 0.3,
            'world_median': [t_bc[0], t_bc[1], 0.72], 'world_p10': [t_bc[0] - 0.6, t_bc[1] - 0.8, 0.65], 'world_p90': [t_bc[0] + 0.6, t_bc[1] + 0.8, 0.78],
            'xy_hull': t_pts[:4, :2].tolist(), 'edge_clipped': [False, False, False, False],
        },
        'clipped_sofa': {
            'valid': True, 'count': 300,
            'depth_median': 2.6, 'world_median': [0.85, 2.55, 0.65], 'world_p10': [0.4, 2.3, 0.3], 'world_p90': [1.1, 2.8, 0.88],
            'xy_hull': [[0.4, 2.3], [1.1, 2.3], [1.1, 2.8], [0.4, 2.8]], 'edge_clipped': [False, False, True, True],
        },
        'wall_armchair': {
            'valid': True, 'count': 300,
            'depth_median': float((np.array([a_bc[0], a_bc[1], 0.5]) - C) @ fwd) - 0.3,
            'world_median': [a_bc[0], a_bc[1], 0.55], 'world_p10': [a_bc[0] - 0.4, a_bc[1] - 0.4, 0.1], 'world_p90': [a_bc[0] + 0.4, a_bc[1] + 0.4, 0.95],
            'xy_hull': a_pts[:4, :2].tolist(), 'edge_clipped': [False, False, False, False],
        },
    }
    out = solver.solve_scene_objects(bg_data, nodes, mask_stats, scene_graph=[['wall_armchair', 'against', 'right_wall']])
    s_tab = out['solved']['long_table']
    s_sofa = out['solved']['clipped_sofa']
    s_arm = out['solved']['wall_armchair']

    # 1) Long overhead table keeps true height (~0.78m, NOT 1.29m!) and full length (>=1.6m, NOT 0.78m!) and stays aligned to 45 deg
    assert 0.62 <= s_tab['size_wdh'][2] <= 0.96, s_tab
    assert max(s_tab['size_wdh'][:2]) >= 1.60, s_tab
    assert abs(vpcam.wrap_deg(s_tab['yaw_deg'] - 45.0)) <= 24.0, s_tab
    # 2) Clipped 3-seat sofa preserves full VLM width (>= 1.8m, NOT locked to 1.2m!)
    assert s_sofa['size_wdh'][0] >= 1.80, s_sofa
    # 3) Armchair against right_wall does NOT inflate depth past 1.15m (never 1.92m!)
    assert s_arm['size_wdh'][1] <= 1.20, s_arm
    # 4) Diagnostics accurately detect abnormal low ceiling (1.78m) and edge_clipped_check on sofa
    diag = out['audit']['scene_diagnostics']
    assert any('abnormal_ceiling_height' in a for a in diag['room_summary']['room_alerts'])
    assert any(a['id'] == 'clipped_sofa' and 'edge_clipped_check' in a['flags'] for a in diag['anomalies'])


def test_stage3_intra_chain_fov_choice_recalibration_and_atomic_receipt(tmp_path):
    from test_single_chain_3stage_perception import _make_synthetic_scene_fixture
    gt_cam, img_p, geo_p, bg_masks = _make_synthetic_scene_fixture(tmp_path / 'src')
    w, h = gt_cam['image_size_wh']
    table_mask_p = tmp_path / 'src/mask_table.png'
    tm = np.zeros((h, w), np.uint8)
    tm[int(h * 0.50):int(h * 0.85), int(w * 0.25):int(w * 0.75)] = 255
    Image.fromarray(tm).save(table_mask_p)

    # Mock probe_vanishing_points to expose two distinct candidates (h1_h2=38 deg vs h2_v=58 deg)
    orig_probe = vpcam.probe_vanishing_points

    def fake_probe(img, moge_fov_deg=None, out_dir=None):
        ov = Path(out_dir) / 'vp_lines.jpg' if out_dir else None
        if ov:
            ov.parent.mkdir(parents=True, exist_ok=True)
            Image.open(img).save(ov)
        return {
            'status': 'ok',
            'image_size_wh': [w, h],
            'moge_fov_deg': moge_fov_deg,
            'fov_x_deg': 38.0,
            'selected_pair': 'h1_h2',
            'candidates': [
                {'pair': 'h1_h2', 'focal_px': vpcam.camera_focal_px(w, 38.0), 'fov_x_deg': 38.0, 'min_inliers': 15, 'min_length_px': 900.0, 'max_err_px': 0.7, 'quality_score': 1285.0},
                {'pair': 'h2_v', 'focal_px': vpcam.camera_focal_px(w, 58.0), 'fov_x_deg': 58.0, 'min_inliers': 15, 'min_length_px': 900.0, 'max_err_px': 0.2, 'quality_score': 4500.0},
            ],
            'vp_horiz_1': None, 'vp_horiz_2': None, 'vp_vertical': None,
            'vp_pitch_deg': None, 'vp_roll_deg': None, 'vp_up_camera': None,
            'overlay_path': str(ov) if ov else None,
        }

    class FakeWorker:
        ready = {'startup_seconds': 0.01}
        def start(self): pass
        def close(self): pass
        def release_models(self, **_): pass
        def run(self, requests):
            results = []
            for r in requests:
                if r['recipe'] == 'geometry':
                    results.append({'request_id': r['request_id'], 'recipe': 'geometry', 'status': 'completed', 'geometry_path': str(geo_p), 'scale_status': 'predicted_metric'})
                elif r['recipe'] == 'segment':
                    masks = [{'instance_id': t['instance_id'], 'label': t['label'], 'bbox_xyxy': t['bbox_xyxy'],
                              'mask_path': bg_masks.get(t['instance_id'], str(table_mask_p))} for t in r.get('targets', [])]
                    results.append({'request_id': r['request_id'], 'recipe': 'segment', 'status': 'completed', 'masks': masks})
            return {'packet': {'results': results}, 'transport': {'cache_hit': False}}

    def fake_call(cfg, role, prompt, packet, images, out, **kwargs):
        write(Path(out) / 'telemetry.json', {'role': role, 'usage': {'input_tokens': 10, 'output_tokens': 5}})
        if role == 'bg_camera':
            # Stage 1 picks h1_h2 (38 deg) initially
            return {
                'topology': 'enclosed_indoor', 'fov_choice': 'h1_h2', 'vp_trust': True, 'vp_axis_note': 'initial pick',
                'scale_anchors': [{'label': 'table', 'bbox_xyxy': [0.25, 0.50, 0.75, 0.85], 'axis': 'height', 'length_m': 0.80}],
                'surfaces': [['floor', 'floor', [0.0, 0.55, 1.0, 1.0], 'floor', 0.0], ['back_wall', 'wall', [0.0, 0.0, 1.0, 0.55], 'wall', 0.0]],
            }
        if role == 'detect_inventory':
            return {'n': [['table', 'wooden table', [0.25, 0.50, 0.75, 0.85], 'object', 'floor', 'furniture_box', 1, 'whole_composite_3dgen', [1.2, 0.8, 0.8]]], 'a': 1}
        if role == 'relations_fronts':
            return {'g': [[1, 'on', 2]], 'rows': [], 'f': [[1, 0, 3, 'faces camera']]}
        if role == 'assets':
            return {'a': [[1, 'Wooden table'], [2, 'Floor'], [3, 'Wall']]}
        if role == 'pose_audit_spatial':
            # Stage 3 inspects scene_diagnostics and switches fov_choice to h2_v (58 deg)!
            assert 'scene_diagnostics' in packet
            choices = [c['choice'] for c in packet['scene_diagnostics']['room_summary']['available_fov_choices']]
            assert 'h2_v' in choices and 'moge2' in choices
            return {'o': [], 'g': [[1, 'on', 2]], 'b': [], 'fov_choice': 'h2_v', 'scale_adj': 1.0, 'notes': 'switch to cleaner h2_v'}
        raise AssertionError(f'Unexpected role: {role}')

    cfg = {
        'perception': {
            'model': 'gpt-6.1-sol', 'reasoning_effort': 'high', 'planning_mode': 'subagent_chain',
            'geometry_provider': 'moge2', 'mask_provider': 'sam3', 'detector_provider': 'dino', 'io_profile': 'compact_v1',
        },
        'verification': {},
    }
    vpcam.probe_vanishing_points = fake_probe
    try:
        out_dir = tmp_path / 'run_fov_switch'
        rec = flow.run_pipeline(img_p, out_dir, cfg, with_sam=False, worker_factory=lambda *a: FakeWorker(), call=fake_call)
    finally:
        vpcam.probe_vanishing_points = orig_probe

    # Verify 2s CPU intra-chain re-calibration switched FOV from 38 -> 58 and receipt has atomic chain_attempts=1
    assert rec['camera_summary']['fov_source'] == 'vp_h2_v'
    assert abs(rec['camera_summary']['fov_x_deg'] - 58.0) < 0.2
    assert rec['chain_attempts'] == 1
    assert any(r['kind'] == 'camera_to_scene_fov_switch' for r in rec['intra_chain_revisions'])
    saved_rec = read(out_dir / 'receipt.json')
    assert saved_rec['chain_attempts'] == 1 and saved_rec['camera_summary']['fov_source'] == 'vp_h2_v'


def test_scale_adj_syncs_layout_bg_walls_and_bev_primitives(tmp_path):
    """Stage 3 scale_adj must scale BOTH perception.json['primitives'] AND layout[wall_id] + BEV bg_data."""
    cam = {'position_m': [0.0, 0.0, 2.0], 'yaw_deg': 0.0, 'pitch_deg': -10.0, 'roll_deg': 0.0, 'fov_x_deg': 50.0, 'image_size_wh': [512, 512]}
    bg_data = {
        'scene_topology': 'enclosed_indoor',
        'main_yaw_deg': 0.0,
        'camera': cam,
        'primitives': [
            {'primitive_id': 'floor', 'role': 'ground', 'shape': 'sloped_plane', 'polygon_xyz': [[-4, 1, 0], [4, 1, 0], [4, 10, 0], [-4, 10, 0]]},
            {'primitive_id': 'back_wall', 'role': 'wall', 'shape': 'quad_patch', 'bottom_center_m': [0.0, 10.0, 0.0], 'width_m': 6.0, 'height_m': 4.5, 'thickness_m': 0.15, 'yaw_deg': 0.0},
        ],
        'wall_planes': [
            {'primitive_id': 'back_wall', 'normal_inward': [0.0, -1.0, 0.0], 'tangent': [1.0, 0.0, 0.0], 'plane_d': -10.0, 'u_range': [-3.0, 3.0], 'z_range': [0.0, 4.5], 'yaw_deg': 0.0, 'residual_p50_m': 0.01},
        ],
    }
    nodes = [
        {'id': 'desk', 'label': 'wooden desk', 'bbox_xyxy': [0.35, 0.45, 0.65, 0.72], 'support_id': 'floor', 'geom_kind': 'furniture_box', 'approx_wdh': [1.4, 0.7, 0.76]},
        {'id': 'back_wall', 'label': 'back wall', 'bbox_xyxy': [0.0, 0.0, 1.0, 0.55], 'is_bg_surface': True},
    ]
    mask_stats = {
        'desk': {'valid': True, 'depth_median': 6.0, 'world_median': [0.0, 6.0, 0.4], 'world_p10': [-0.7, 5.6, 0.02], 'world_p90': [0.7, 6.4, 1.25], 'edge_clipped': [False, False, False, False]},
    }
    out = solver.solve_scene_objects(bg_data, nodes, mask_stats, scale_adj=0.6)
    # layout['back_wall'] MUST be scaled by 0.6 (y: 10.0 -> 6.0, h: 4.5 -> 2.7), matching _scale_primitives
    bw_lay = out['layout']['back_wall']
    assert abs(bw_lay['position_xyz'][1] - 6.0) < 1e-3
    assert abs(bw_lay['size_wdh'][0] - 3.6) < 1e-3
    assert abs(bw_lay['size_wdh'][2] - 2.7) < 1e-3


def test_short_alcove_reveal_wall_does_not_teleport_adjacent_bay_furniture():
    """Short 0.29m alcove reveal walls must clamp objects straddling them, never teleport furniture in adjacent bays."""
    wall_planes = [
        # 0.29m short left alcove return at x=-0.80, y in [5.84, 6.13], inward normal +X
        {'primitive_id': 'left_reveal', 'normal_inward': [1.0, 0.0, 0.0], 'tangent': [0.0, 1.0, 0.0], 'plane_d': -0.80, 'u_range': [5.84, 6.13], 'z_range': [0.0, 2.9]},
        # 0.29m short right alcove return at x=+0.80, y in [5.84, 6.13], inward normal -X
        {'primitive_id': 'right_reveal', 'normal_inward': [-1.0, 0.0, 0.0], 'tangent': [0.0, 1.0, 0.0], 'plane_d': -0.80, 'u_range': [5.84, 6.13], 'z_range': [0.0, 2.9]},
        # Back wall of alcove at y=6.09, inward normal -Y
        {'primitive_id': 'back_wall', 'normal_inward': [0.0, -1.0, 0.0], 'tangent': [1.0, 0.0, 0.0], 'plane_d': -6.09, 'u_range': [-0.86, 0.86], 'z_range': [0.0, 2.9]},
    ]
    # Wardrobe standing in left room bay beside alcove (x=-1.65, y=5.55) -> must NOT teleport across x=-0.80!
    bc_w, pen_w = solver._clamp_inside_walls(np.array([-1.65, 5.55, 0.0]), np.array([1.06, 0.67, 1.90]), 0.0, wall_planes)
    assert pen_w == 0.0
    assert abs(bc_w[0] - (-1.65)) < 1e-4

    # Floor lamp in right room bay (x=+1.55, y=5.70) -> must NOT teleport across x=+0.80!
    bc_l, pen_l = solver._clamp_inside_walls(np.array([1.55, 5.70, 0.0]), np.array([0.55, 0.55, 1.45]), 0.0, wall_planes)
    assert pen_l == 0.0
    assert abs(bc_l[0] - 1.55) < 1e-4

    # Bed inside alcove slightly penetrating left_reveal (x=-0.10, w=1.50 -> x_min=-0.85 < -0.80, x_max=+0.65 < +0.80, y=5.2 -> overlaps y=5.9) -> MUST clamp!
    bc_b, pen_b = solver._clamp_inside_walls(np.array([-0.10, 5.20, 0.0]), np.array([1.50, 1.80, 0.80]), 0.0, wall_planes)
    assert pen_b > 0.04
    assert bc_b[0] - 0.75 >= -0.80


def test_outdoor_review_health_tolerates_curved_facade_wall_residual():
    """Outdoor street scenes with distant curved facades should not trip the tight indoor 0.15m drywall residual gate."""
    from native3d import perception_subagent_chain as subchain
    outdoor_rec = {'scene_topology': 'open_outdoor_street', 'wall_residual_median_m': 0.869, 'median_shape_iou': 0.909, 'low_iou_count': 4}
    rev_out = subchain._review_attempt_health(outdoor_rec, wall_residual_limit=0.15, min_median_iou=0.65)
    assert rev_out['decision'] == 'accept'

    indoor_rec = {'scene_topology': 'enclosed_indoor', 'wall_residual_median_m': 0.25, 'median_shape_iou': 0.90, 'low_iou_count': 1}
    rev_in = subchain._review_attempt_health(indoor_rec, wall_residual_limit=0.15, min_median_iou=0.65)
    assert rev_in['decision'] == 'revise'
