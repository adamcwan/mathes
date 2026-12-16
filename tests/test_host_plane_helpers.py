"""Exercise local placement and lighting controls in a real Blender process."""
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLENDER = os.environ.get('NATIVE3D_TEST_BLENDER')
pytestmark = pytest.mark.skipif(not BLENDER, reason='Real Blender opt-in')


def check_in_blender(tmp_path, test):
    script = tmp_path / 'check.py'
    script.write_text(f'import sys, bpy\nsys.path.insert(0, {str(ROOT)!r})\n' + test, encoding='utf-8')
    result = subprocess.run([BLENDER, '-b', '--factory-startup', '--disable-autoexec',
                             '--python-exit-code', '1', '--python', str(script)],
                            cwd=tmp_path, capture_output=True, text=True, errors='replace', timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def test_preserve_bottom_independent_children_and_plane_contact(tmp_path):
    check_in_blender(tmp_path, """
from native3d.host_helpers import make_group, transform_about, mesh_world_bounds, plane_frame, snap_to_plane
from mathutils import Vector
part = bpy.data.objects['Cube']
part.location = (4, -3, 2)
part.scale = (1, .5, 1)
group = make_group('piece', [part])
bpy.ops.mesh.primitive_cube_add(size=.2, location=(12, 23, 32))
other = make_group('separate', [bpy.context.object])
other.parent = group
bpy.context.view_layer.update()
original = other.children[0].matrix_world.copy()
def check(a, b):
    assert (Vector(a)-Vector(b)).length < 1e-5, (a,b)
transform_about(group, pivot='bottom_center', rotation_deg=(0,0,90), scale=2)
lo, hi = mesh_world_bounds(group)
check(lo, (3, -5, 1))
check(hi, (5, -1, 5))
transform_about(group, translation=(.5,0,0), space='LOCAL')
lo, hi = mesh_world_bounds(group)
check((lo+hi)/2, (4, -2.5, 3))
wall = plane_frame((0, 1, 0), (0, -3, 0))
before = group.matrix_world.copy()
try:
    snap_to_plane(group, wall, align_rotation=True)
    raise AssertionError('Missing front evidence allowed')
except ValueError:
    assert group.matrix_world == before
group['native3d_front_local'] = (0, -1, 0)
group['native3d_front_evidence'] = 'signed face from mesh'
dist = snap_to_plane(group, wall, clearance=.01, align_rotation=True)
lo, hi = mesh_world_bounds(group)
check(hi, (6, .99, 5))
assert abs(dist+2.49) < 1e-5
assert abs(snap_to_plane(group, wall, clearance=.01)) < 1e-5
check(other.children[0].matrix_world.translation, original.translation)
assert abs(snap_to_plane(group, wall, clearance=.02)-.01) < 1e-5
""")


def test_reproject_shifted_camera_and_ignore_parallel_or_rear_rays(tmp_path):
    check_in_blender(tmp_path, """
from native3d.host_helpers import plane_frame, project_uv_to_plane
from bpy_extras.object_utils import world_to_camera_view
s = bpy.context.scene
cam = s.camera
cam.location = (0,0,5)
cam.rotation_euler = (0,0,0)
cam.data.shift_x, cam.data.shift_y = .15, -.17
s.render.resolution_x, s.render.resolution_y = 1360, 760
s.render.pixel_aspect_y = 1.25
bpy.context.view_layer.update()
for kind in ('PERSP','ORTHO'):
    cam.data.type = kind
    for uv in ((.13,.22),(.68,.84)):
        point = project_uv_to_plane(cam, uv, plane_frame((0,0,0),(0,0,1)))
        x, y, z = world_to_camera_view(s,cam,point)
        assert abs(x-uv[0]) < 1e-5 and abs(1-y-uv[1]) < 1e-5 and z > 0
        assert project_uv_to_plane(cam, uv, plane_frame((0,0,6),(0,0,1))) is None
assert project_uv_to_plane(cam, (.5,.5), plane_frame((1,0,0),(1,0,0))) is None
""")


def test_active_world_output_and_linked_controls(tmp_path):
    check_in_blender(tmp_path, """
from native3d.fitting_world import lighting_controls, lighting_preflight
s = bpy.context.scene
tree = s.world.node_tree
bg = tree.get_output_node('CYCLES').inputs['Surface'].links[0].from_node
bg.name = 'Environment'
unused = tree.nodes.new('ShaderNodeBackground')
assert lighting_controls(s)[1:] == (bg, 'constant')
tree.links.new(tree.nodes.new('ShaderNodeRGB').outputs[0], bg.inputs['Color'])
assert lighting_controls(s)[1:] == (bg, 'strength_only')
tree.links.new(tree.nodes.new('ShaderNodeValue').outputs[0], bg.inputs['Strength'])
assert lighting_controls(s)[1:] == (bg, 'fixed')
assert lighting_preflight(s) is None
s.objects['Light'].data.energy = 0.
assert lighting_preflight(s)['status'] == 'skipped'
assert bg.inputs['Color'].is_linked and bg.inputs['Strength'].is_linked
s.world = None
assert lighting_preflight(s)['status'] == 'skipped'
""")


def test_documented_building_examples_in_blender(tmp_path):
    import re
    from textwrap import dedent
    guide = ROOT/'skills/agentic-3d-reconstruction/references/building.md'
    text = guide.read_text(encoding='utf8')
    code = []
    for i in (7, 8, 9):
        section = text.split(f'**Example {i} (', 1)[1]
        code.append(dedent(re.search(r'```python\n(.*?)\n *```', section, re.S)[1]))
    check_in_blender(tmp_path, '\n'.join(code) + """
import math
from native3d.host_helpers import make_group, mesh_world_bounds
fixture = bpy.data.objects['Cube']
make_group('fixture', [fixture])
resize_in_place('fixture', 2., 1.)
correct_yaw('fixture', 90., 0.)
lo, hi = mesh_world_bounds(instance_root('fixture'))
assert abs(hi.z-lo.z-1) < 1e-5 and abs(lo.z-.001) < 1e-5
cam = bpy.context.scene.camera
cam.location = (0,-4,2)
cam.rotation_euler = (math.pi/2,0,0)
bpy.context.view_layer.update()
wall, pane = (bpy.data.materials.new(k) for k in ('wall','pane'))
parts = []
rim = add_recess(cam,(0,1,0),(0,-1,0),[(.2,.8),(.8,.8),(.8,.2),(.2,.2)],.10,wall,pane,parts)
assert len(parts)==1 and all(abs(p.y-1)<1e-5 for p in rim)
assert [p.material_index for p in parts[0].data.polygons]==[0,0,0,0,1]
oblique = add_recess(cam,(0,1,0),(.6,-.8,0),[(.25,.8),(.75,.74),(.73,.22),(.24,.18)],.1,wall,pane,parts)
bl, br, tr, tl = oblique
assert all(abs(.6*p.x-.8*(p.y-1))<1e-5 for p in oblique)
assert abs(bl.z-br.z)<1e-5 and abs(tr.z-tl.z)<1e-5
assert (tr-br).xy.length<1e-5 and (tl-bl).xy.length<1e-5
bpy.ops.mesh.primitive_cube_add(location=(0,3,1))
wall_obj = bpy.context.object
wall_obj.scale = (1,.8,1)
bpy.context.view_layer.update()
face = min(wall_obj.data.polygons, key=lambda p:p.normal.y)
seat_fixture('fixture',wall_obj,face.index)
_, hi = mesh_world_bounds(instance_root('fixture'))
assert abs(hi.y-2.199)<1e-5
""")


def test_preflight_can_skip_before_loading_camera_worker(tmp_path):
    from types import SimpleNamespace
    from native3d.scene_fitting import _worker

    def run(source, folder, body, spec, timeout):
        check_in_blender(tmp_path, f"spec={spec!r}\n" + """
bpy.context.scene.world = None
bpy.data.objects['Light'].data.energy = 0
""" + body + """
assert manifest['status'] == 'skipped' and manifest['model_calls'] == 0
""")

    _worker(SimpleNamespace(_run=run), 'ignored', tmp_path, 'fitting_camera_blender.py',
            dict(probe_only=True), SimpleNamespace(remaining=lambda phase: 20))
