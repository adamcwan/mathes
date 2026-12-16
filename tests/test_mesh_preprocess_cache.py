import os
from pathlib import Path
import shutil
import numpy as np
import pytest
from native3d import geometry_cache


def test_geometry_signature_ignores_relocated_identical_inputs(tmp_path):
    from test_geometry_cache import task
    first=task(tmp_path);second={**first};request=first['geometry3d_request']
    relocated=tmp_path/'new_snapshot';relocated.mkdir()
    for field in ('target','reference_image'):
        target=relocated/Path(first[field]).name;shutil.copyfile(first[field],target);second[field]=str(target)
    ref=relocated/'depth.npz';shutil.copyfile(request['reference']['geometry_path'],ref)
    second_request={'reference':{'geometry_path':str(ref)}}
    assert geometry_cache.signature(first,request)[0]==geometry_cache.signature(second,second_request)[0]
    ref.write_bytes(b'changed reference')
    assert geometry_cache.signature(first,request)[0]!=geometry_cache.signature(second,second_request)[0]


@pytest.mark.skipif(not os.environ.get('NATIVE3D_TEST_BLENDER'),reason='Real Blender required')
def test_blender_cold_warm_transform_modifier_and_corruption(tmp_path):
    from native3d.blender import BlenderEngine
    from native3d.scene_probe import probe
    engine=BlenderEngine(os.environ['NATIVE3D_TEST_BLENDER']);empty=tmp_path/'empty.blend'
    engine.initialize(None,empty);scene=tmp_path/'scene.blend'
    engine.execute(empty,scene,"""import bpy
for name,loc,scale in [('table',(0,0,.5),(1,1,.5)),('top',(0,0,1.1),(.1,.1,.1))]:
 bpy.ops.mesh.primitive_cube_add(size=2,location=loc)
 obj=bpy.context.object;obj.name=name;obj.scale=scale
""")
    graph={'inventory':[{'instance_id':'table'},{'instance_id':'top','parent_id':'table'}],
           'relations':[{'subject':'top','relation':'supported_by','target':'table'}]}
    bindings=[{'instance_id':n,'objects':[n]} for n in ('table','top')]
    cache={'enabled':True,'root':str(tmp_path/'geometry')}
    old=probe(engine,scene,tmp_path/'legacy',bindings,graph)
    cold=probe(engine,scene,tmp_path/'cold',bindings,graph,mesh_cache=cache)
    warm=probe(engine,scene,tmp_path/'warm',bindings,graph,mesh_cache=cache)
    assert cold['local_mesh_cache']['misses']==1 and cold['local_mesh_cache']['memory_hits']==1
    assert warm['local_mesh_cache']['misses']==0 and warm['local_mesh_cache']['hits']==2
    for name in ('table','top'):
        assert np.allclose(old['assets'][name]['samples'],cold['assets'][name]['samples'],atol=1e-6)
        assert cold['assets'][name]==warm['assets'][name]
    assert cold['supports']==warm['supports']
    moved=tmp_path/'moved.blend'
    engine.execute(scene,moved,"import bpy\nbpy.data.objects['top'].location.x=4\nbpy.data.objects['top'].scale=(.3,.1,.15)\nbpy.data.objects['top'].rotation_euler.z=.4")
    current=probe(engine,moved,tmp_path/'moved_probe',bindings,graph,mesh_cache=cache)
    assert current['local_mesh_cache']['misses']==0
    assert current['assets']['top']['bbox_min'][0]>3
    assert current['supports'][0]['gap_lower_bound_m']>1
    modified=tmp_path/'modified.blend'
    engine.execute(moved,modified,"import bpy\nm=bpy.data.objects['top'].modifiers.new('bevel','BEVEL');m.width=.1;m.segments=2")
    changed=probe(engine,modified,tmp_path/'modified_probe',bindings,graph,mesh_cache=cache)
    assert changed['local_mesh_cache']['evaluated']==1 and changed['local_mesh_cache']['misses']==1
    for file in (tmp_path/'geometry').glob('*/*/arrays.npz'):file.write_bytes(b'bad data')
    recovered=probe(engine,scene,tmp_path/'recovered',bindings,graph,mesh_cache=cache)
    assert recovered['local_mesh_cache']['misses']==1
    assert recovered['assets']==warm['assets']
