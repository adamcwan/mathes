"""Advisory checks use only the geometry and identities supplied for this request."""
from copy import deepcopy

from native3d import perception_routes, perception_wire as wire
from native3d import spatial_structure as spatial


def scene():
    surfaces = [{'id': key, 'role': 'facade'} for key in ('a', 'b', 'c')]
    planes = [dict(primitive_id=s['id'], width_m=6, height_m=5, yaw_deg=90,
                   bottom_center_m=[1, 14+6*i, 0]) for i, s in enumerate(surfaces)]
    return ({'surfaces': surfaces, 'structure_groups': [['row', 'a', 'b', 'c']]},
            {'scene_topology': 'open_outdoor_general', 'primitives': planes,
             'camera': {'position_m': [0, 0, 1.7]}, 'wall_planes': [
                 {'primitive_id': 'a', 'normal_inward': [-1, 0, 0], 'residual_p50_m': .01}]})


def test_indoor_partial_and_original_contract():
    surfaces = [['s', 'plaster', [0, 0, 1, 1], 'wall', None]]
    prepared = wire.prepare('bg_camera', {})
    assert prepared['system'] == wire.BG_CAMERA_SYSTEM
    assert wire.prepare('detect_inventory', {})['system'] == wire.DETECT_INVENTORY_SYSTEM
    plain = prepared['decode']({'surfaces': surfaces})
    assert 'structure_groups' not in plain
    original = wire.prepare('pose_audit_spatial', {'nodes': []})
    assert original['system'] == wire.POSE_AUDIT_SYSTEM
    assert 'spatial_review' not in original['payload']
    assert 'modeling_constraints' not in original['decode']({'modeling_constraints': [['s','Any']]})
    spec, bg = scene()
    bg['scene_topology'] = 'partial_surface'
    assert not spatial.assess(spec, bg)
    bg.update(scene_topology='enclosed_indoor', primitives=[
        {'primitive_id':'s', 'role':'floor', 'polygon_xyz': [[0,0,0],[2,0,0],[0,2,0]]}])
    obj = {'position_xyz':[6, 1, 0], 'size_wdh':[1, 1, 1]}
    assert not spatial.assess(plain, bg, layout={'o':obj}, relations=[['o','on','s']])


def test_row_evidence_requires_corroboration_and_does_not_mutate_geometry():
    spec, bg = scene()
    review = spatial.assess(spec, bg)
    assert review['overview'] and review['alerts'] == []
    bg['wall_planes'][0]['residual_p50_m'] = .2
    bg['primitives'][1]['height_m'] = 1.2
    snapshot = deepcopy((spec, bg))
    review = spatial.assess(spec, bg)
    assert (spec, bg) == snapshot
    assert {a['type'] for a in review['alerts']} == {'uncertain_plane', 'check_row'}
    for p in bg['primitives']:
        p['bottom_center_m'] = [v*2 for v in p['bottom_center_m']]
        p['height_m'] *= 2
        p['width_m'] *= 2
    assert spatial.assess(spec, bg, scale=2)['alerts'] == review['alerts']
    bg['primitives'][2]['yaw_deg'] = 32
    assert 'check_row' not in [a['type'] for a in spatial.assess(spec, bg, scale=2)['alerts']]


def test_group_validation_and_optional_provider_extension():
    rows = [['a','plane',[0,0,.3,1],'facade',None],
            ['b','plane',[.3,0,1,1],'facade',None],
            ['c','span',[0,.2,1,.3],'structure',None]]
    groups = [['row','a','b'], ['connects','c','a','b'], ['building','a','b']]
    bad = [['row','a','x'], ['row','b','b'], ['connects','a','b','c'], ['row',{}], None]
    surfaces = wire.prepare('bg_camera', {})['decode']({'surfaces':rows})['surfaces']
    fg = wire.prepare('detect_inventory', {'structural_surfaces':surfaces})
    nodes = [['obj','flower',[0,0,.1,.1],'object','c','furniture_box']]
    for packet in (fg, perception_routes.alternate_wire('detect_inventory', fg, 'alternative')):
        assert 'structure_groups' in packet['system']
        raw = dict(n=nodes, structure_groups=bad + groups + groups)
        assert packet['decode'](raw)['structure_groups'] == groups
        assert 'structure_groups' not in packet['decode'](dict(n=nodes, structure_groups=bad))
    task = wire.prepare('pose_audit_spatial', {'nodes':[dict(id='a', label='mount')],
                                               'spatial_review':{'overview':True}})
    for packet in (task, perception_routes.alternate_wire('pose_audit_spatial', task, 'alternative')):
        assert 'modeling_constraints' in packet['system']
        assert packet['payload']['spatial_review']['overview']
        out = packet['decode']({'modeling_constraints':[['a', ' check  contact  '], ['x','bad']]})
        assert out['modeling_constraints'] == [['a','check contact']]
        assert not out['repair_masks'] and not out['overrides']


def test_disjoint_spans_and_supported_objects_have_bounded_advisory_coverage():
    spec, bg = scene()
    spec['structure_groups'].append(['connects','span','a','c'])
    bg['primitives'].append(dict(primitive_id='span', bottom_center_m=[1,14,1], size_m=[4,2,1]))
    layout = {str(i):dict(position_xyz=[100,10*i,1], size_wdh=[1,1,1]) for i in range(15)}
    relations = [[i, 'on', 'span'] for i in layout]
    alerts = spatial.assess(spec, bg, layout=layout, relations=relations)['alerts']
    assert len(alerts) == 5
    assert [a['ids'] for a in alerts if a['type']=='check_connection'] == [['span','c']]
    assert any(a['type']=='check_support' for a in alerts)


def test_frontage_requires_both_visual_and_metric_evidence():
    spec, bg = scene()
    spec['surfaces'][0]['bbox_xyxy'] = [0, 0, .25, 1]
    spec['surfaces'][1]['bbox_xyxy'] = [.25, 0, .5, 1]
    assert spatial.assess(spec, bg)['alerts'] == []
    p = bg['primitives'][0]
    p['bottom_center_m'][1] -= 6
    assert spatial.assess(spec, bg)['alerts'][0]['gap_m'] == 6
    p['bottom_center_m'][1] += 11
    assert spatial.assess(spec, bg)['alerts'][0]['overlap_m'] == 5
    spec['surfaces'][1]['bbox_xyxy'][0] += .1
    assert spatial.assess(spec, bg)['alerts'] == []
    spec['surfaces'][1]['bbox_xyxy'][0] -= .1
    p['bottom_center_m'][0] += 10
    assert spatial.assess(spec, bg)['alerts'] == []
