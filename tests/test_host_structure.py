"""Structural geometry invariants and an optional Blender integration check."""
import pytest

from native3d.host_helpers import build_building_mass


@pytest.mark.parametrize('footprint,roof,rise', [
    ([(0, 0), (2, 2), (0, 2), (2, 0)], 'flat', 0),
    ([(0, 0), (0, 1), (1, 1)], 'gable', 1),
    ([(0, 0), (0, 1), (1, 1)], 'flat', 1),
    ([(0, 0), (0, 1), (1, 1), (1, 0)], 'gable', 0),
    ([(0, 0), (.1, .1), (1, 0), (0, 1)], 'hip', 1),
    ([(0, 0), (float('nan'), 1), (1, 1)], 'flat', 0),
])
def test_reject_degenerate_mass_before_mesh_allocation(footprint, roof, rise):
    with pytest.raises(ValueError):
        build_building_mass('bad', footprint, base_z=1, eave_z=5, roof=roof, rise=rise)


def test_shared_eaves_and_isolated_overview(tmp_path):
    from test_host_plane_helpers import BLENDER, check_in_blender
    if not BLENDER:
        pytest.skip('Real Blender opt-in')
    checks = """
from pathlib import Path
import bmesh
from native3d.host_helpers import build_building_mass, render_structure_overview, make_group
wall, tile = [bpy.data.materials.new(key) for key in ('Wall', 'Tile')]
scene = bpy.context.scene
roots = []
for index, (roof, rise) in enumerate([('flat', 0), ('gable', 2), ('hip', 1)]):
    for hand in (-1, 1):
        x = 8*index
        points = [(x, 0), (x+6, 0), (x+6, 4*hand), (x, 4*hand), (x, 0)]
        obj = build_building_mass('Shell', points, base_z=.5, eave_z=6.5, roof=roof,
                                  rise=rise, material=wall, roof_material=tile)
        mesh = bmesh.new()
        mesh.from_mesh(obj.data)
        assert all(e.is_manifold and e.is_contiguous for e in mesh.edges)
        vol = mesh.calc_volume(signed=True)
        assert abs(vol-144) < 1e-4 if not rise else vol > 144
        if roof == 'gable':
            assert abs(vol-168) < 1e-4
        assert sum(p.material_index for p in obj.data.polygons) == {'flat':1,'gable':2,'hip':4}[roof]
        mesh.free()
        roots.append(make_group('root_' + str(len(roots)), [obj], structural_role='structure'))
def state():
    return (scene.camera, scene.render.engine, scene.render.filepath, scene.render.resolution_x,
            scene.frame_current, len(bpy.data.cameras), len(bpy.data.scenes), len(bpy.data.objects),
            [(obj.name, len(obj.users_collection), obj.hide_render) for obj in scene.objects])
before = state()
out = render_structure_overview('overview.png', objects=roots, resolution=320)
assert Path(out).stat().st_size > 1500
assert state() == before
im = bpy.data.images.load(out)
assert tuple(im.size) == (320, 320)
assert max(im.pixels[:][0::4]) - min(im.pixels[:][0::4]) > .05
try:
    render_structure_overview('bad.png', objects=roots, resolution=None)
except TypeError:
    pass
else:
    raise AssertionError('Invalid resolution accepted')
assert state() == before
"""
    check_in_blender(tmp_path, checks)
