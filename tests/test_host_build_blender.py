"""Opt-in real Blender contract test, with synthetic geometry and zero APIs."""
import json,os
from pathlib import Path
import pytest
from native3d.blender import BlenderEngine
from native3d.asset_package import prepare_asset,contact_sheets,PACKAGE_VERSION
from native3d.storage import write,digest

ROOT=Path(__file__).resolve().parents[1]
BLENDER=os.environ.get('NATIVE3D_TEST_BLENDER')
pytestmark=pytest.mark.skipif(not BLENDER,reason='Real Blender opt-in')


def test_real_package_and_native_import_are_rigid_idempotent_and_rollback_safe(tmp_path):
    engine=BlenderEngine(BLENDER);source=tmp_path/'source.blend'
    engine._run(None,tmp_path/'source_build',r'''
from mathutils import Matrix
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
collection=bpy.data.collections.new('ASSET__prototype');bpy.context.scene.collection.children.link(collection)
root=bpy.data.objects.new('PrototypeRoot',None);collection.objects.link(root);root.location=(.3,-.2,.1);root.rotation_euler.z=.2
bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,.5));a=bpy.context.object
for c in list(a.users_collection):c.objects.unlink(a)
collection.objects.link(a);a.parent=root;a.scale=(2,1,1)
b=a.copy();b.data=a.data;collection.objects.link(b);b.location.z=1.5;b.scale=(1,.5,.5)
bpy.ops.wm.save_as_mainfile(filepath=spec['source'])
''',{'source':str(source)})
    meta=tmp_path/'manifest.json';write(meta,{'root_collection':'ASSET__prototype'})
    published={'blend_path':str(source),'sha256':digest(source),'asset_key':'prototype','version_id':'v1','manifest_path':str(meta),
        'pose_descriptor':{'up_axis':'+Z','front_axis_candidates':[{'axis':'+Y','confidence':.9,'evidence':'offline_verified'}]}}
    before=digest(source)
    a=prepare_asset(engine,published,'prototype',tmp_path/'package',members=['embedded'],requested_size=[9,8,7])
    assert a['size_wdh']!=[9,8,7] and a['size_source']=='measured_packaged_geometry'
    assert a['front_axis']=='+Y' and a['host_anchor_local'] is None and digest(source)==before
    assert len(a['preview_paths'])==2
    assert prepare_asset(engine,published,'prototype',tmp_path/'package',members=['embedded'],requested_size=[9,8,7])==a
    bad={**a,'asset_id':'bad','collection':'does_not_exist'}
    index=tmp_path/'index.json';write(index,{'schema_version':PACKAGE_VERSION,'assets':[a,bad]})
    sheet=contact_sheets(tmp_path,[a]);assert len(sheet)==1
    output=tmp_path/'native.blend'
    receipt=engine._run(None,tmp_path/'native_build',r'''
import sys,math
sys.path.insert(0,spec['project'])
from native3d.host_build import import_assets,tag_instance,save_scene
from mathutils import Vector
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
bpy.ops.object.camera_add(location=(0,-7,5));camera=bpy.context.object;bpy.context.scene.camera=camera
request={'asset_id':'prototype','instance_id':'first','position_xyz':[2,1,0],'yaw_deg':90,
         'target_size_wdh':[spec['width']*1.5,50,50]}
result=import_assets(spec['index'],[request,{'asset_id':'prototype','instance_id':'second','position_xyz':[-2,1,0],'yaw_deg':0}])
first=bpy.data.objects['first'];second=bpy.data.objects['second']
assert all(abs(float(x)-1.5)<1e-5 for x in first.scale)
front=first.matrix_world.to_3x3()@Vector((0,1,0));assert front.x<0 and abs(front.y)<1e-5
members=list(first.children_recursive);meshes=[o for o in members if o.type=='MESH']
assert len(meshes)==2 and meshes[0].data==meshes[1].data
tag_instance([first,*members],'first')
assert first['native3d_source_asset_id']=='prototype'
assert json.loads(first['native3d_members_json'])==['embedded']
first.location.x+=.2
again=import_assets(spec['index'],[request]);assert again[0]['replayed'] and abs(first.location.x-2.2)<1e-5
count=len(bpy.data.objects)
try:
    import_assets(spec['index'],[{'asset_id':'prototype','instance_id':'transient','position_xyz':[0,0,0],'yaw_deg':0},
                                {'asset_id':'bad','instance_id':'broken','position_xyz':[0,0,0],'yaw_deg':0}])
    raise AssertionError('Expected missing collection')
except ValueError as error:assert 'COLLECTION_MISSING' in str(error)
assert len(bpy.data.objects)==count and bpy.data.objects.get('transient') is None
assert bpy.context.scene.camera==camera and tuple(camera.location)==(0.,-7.,5.)
try:
    import_assets(spec['index'],[{'asset_id':'prototype','instance_id':'host','position_xyz':[0,0,0],'yaw_deg':0,'anchor':'host'}])
    raise AssertionError('Expected unknown host anchor')
except ValueError as error:assert 'HOST_ANCHOR_UNKNOWN' in str(error)
tag_instance([camera],'camera_tag')
saved=save_scene(spec['output'],intent='Native package test',addresses_issue_ids=['I_test'],
                 repair_attempts=[{'issue_ids':['I_test'],'instance_ids':['first'],'method':'Move the whole root, preserving shared mesh hierarchy'}])
assert saved['repair_attempts'][0]['instance_ids']==['first']
manifest={'ok':True,'imported':len(result),'saved':saved,'camera_unchanged':True,'shared_mesh':True,'rollback':True}
''',{'project':str(ROOT),'index':str(index),'width':a['size_wdh'][0],'output':str(output)})
    assert receipt['rollback'] and receipt['imported']==2 and output.is_file()
    assert digest(source)==before
    frozen=tmp_path/'frozen.blend';manifest=engine.snapshot_external(output,frozen)
    assert manifest['objects']['first']['native3d_front_local']==[0,1,0]
    assert manifest['objects']['first']['native3d_import_signature']
    assert manifest['objects']['first']['native3d_asset_sha256']
    assert digest(output)==receipt['saved']['sha256']
    assert json.loads(output.with_suffix('.native3d.jsonl').read_text(encoding='utf-8').splitlines()[-1])['repair_attempts'][0]['issue_ids']==['I_test']
