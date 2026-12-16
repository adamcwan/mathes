"""Real, local Blender smoke. No model/provider calls. Explicit opt-in executable."""
import os
from pathlib import Path
import pytest
from native3d.blender import BlenderEngine
from native3d.service import SceneService
from native3d.specialists import Specialists
from native3d.storage import digest
from test_specialists import Backend

@pytest.mark.skipif(not os.environ.get('NATIVE3D_TEST_BLENDER'),reason='Set NATIVE3D_TEST_BLENDER for local Blender integration')
def test_real_transaction_camera_render_rollback(tmp_path):
    engine=BlenderEngine(os.environ['NATIVE3D_TEST_BLENDER'])
    specialists=Specialists(backend_factory=lambda *a:Backend([('submit',{'status':'completed','summary':'Offline scripted evaluation','issues':[]})]))
    service=SceneService(tmp_path,engine,specialists)
    service.initialize('smoke','local integration')
    code='''import bpy
from mathutils import Vector
bpy.ops.mesh.primitive_cube_add(size=1)
bpy.context.object.name='Cube'
bpy.ops.object.light_add(type='AREA', location=(2,-2,4))
bpy.context.object.data.energy=400
bpy.ops.object.camera_add(location=(3,-3,2))
cam=bpy.context.object
cam.name='Camera'
cam.rotation_euler=(Vector((0,0,0))-cam.location).to_track_quat('-Z','Y').to_euler()
bpy.context.scene.camera=cam
bpy.context.scene.render.resolution_x=1200
bpy.context.scene.render.resolution_y=600
'''
    r=service.execute_code('smoke',code,'Create cube and camera',0,'one')
    assert r['ok'],r
    p=service.paths('smoke');before=digest(p.scene)
    result=service.verify_scene('smoke',1,views=[{'mode':'exact','position':[2,0,2],'look_at':[0,0,0],'up':[0,0,1],'projection':'orthographic','ortho_scale':3}],view_policy='requested_only')
    assert result['ok'],result
    assert digest(p.scene)==before
    assert len([a for a in result['artifacts'] if a['kind']=='image'])==2
    from PIL import Image
    assert all(Image.open(a['path']).size==(512,256) for a in result['artifacts'] if a['kind']=='image')
    assert service.finish('smoke','Local smoke')['ok']
    fail=service.execute_code('smoke','raise ValueError("test failure")','Invalid edit',1,'bad')
    assert not fail['ok'] and digest(p.scene)==before
    service.rollback('smoke',0,1,'rollback','Reset')
    assert not service.finish('smoke','stale')['ok']
