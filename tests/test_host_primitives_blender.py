"""Synthetic real Blender build: batch geometry, rigid placement and owned run."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
BLENDER=os.environ.get('NATIVE3D_TEST_BLENDER')
pytestmark=pytest.mark.skipif(not BLENDER,reason='Real Blender opt-in')


def launcher():
    spec=importlib.util.spec_from_file_location('owned_build_test',ROOT/'scripts/run_blender_build.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_real_bulk_geometry_root_pose_and_saved_scene(tmp_path):
    script=tmp_path/'build.py'
    script.write_text('''import bpy,sys,json,time,math
from pathlib import Path
sys.path.insert(0,PROJECT)
from native3d.host_primitives import box,quad_batch,place_root,world_bounds,build_stage
from native3d.host_build import tag_instance,save_scene
from mathutils import Vector
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
dest=Path(DEST);progress=dest/'build_progress.jsonl'
materials=[bpy.data.materials.new('dark'),bpy.data.materials.new('red')]
with build_stage('repeated_geometry',progress):
    started=time.monotonic()
    pattern=quad_batch('pattern',([i%100*.1,i//100*.1,.001,.096,.096,i%2] for i in range(10000)),materials=materials)
    batch_seconds=time.monotonic()-started
    assert len(pattern.data.polygons)==10000 and len(pattern.data.vertices)==40000
    assert len([o for o in bpy.context.scene.objects if o.data==pattern.data])==1
    assert pattern.data.polygons[1].material_index==1 and pattern.data.polygons[0].normal.z>0.99
    started=time.monotonic()
    solids=[box('slat'+str(i),(i*.02,0,.1),(.01,.1,.2)) for i in range(500)]
    solids_seconds=time.monotonic()-started
    assert all(tuple(o.scale)==(1.,1.,1.) and len(o.data.polygons)==6 for o in solids)
    count=len(bpy.data.objects)
    try:quad_batch('invalid',[(0,0,0,1,1,3)],materials=materials)
    except ValueError:pass
    else:raise AssertionError('Invalid material must fail')
    assert len(bpy.data.objects)==count
with build_stage('placement',progress):
    parent=bpy.data.objects.new('parent',None);bpy.context.scene.collection.objects.link(parent)
    parent.location=(5,6,2);parent.scale=(1.3,.8,2);parent.rotation_euler.z=.2
    root=bpy.data.objects.new('root',None);bpy.context.scene.collection.objects.link(root);root.parent=parent
    child=box('body',(0,0,.5),(1,.6,1));child.parent=root
    tag_instance([root,child],'asset')
    local=child.matrix_basis.copy()
    place_root(root,[2,-1,.75],width=2,yaw_deg=25)
    lo,hi=world_bounds(root)
    assert abs(hi.x-lo.x-2)<1e-4 and abs(lo.z-.75)<1e-4
    assert abs((hi.x+lo.x)/2-2)<1e-4 and abs((hi.y+lo.y)/2+1)<1e-4
    assert child.parent==root and root.parent==parent
    assert max(abs(local[i][j]-child.matrix_basis[i][j]) for i in range(4) for j in range(4))<1e-6
    assert child['native3d_instance_id']=='asset' and 'native3d_front_local' not in root
with build_stage('save',progress):save_scene(dest/'test.blend',intent='Synthetic helper test only')
(dest/'metrics.json').write_text(json.dumps({'batch_faces':10000,'batch_seconds':batch_seconds,'solid_boxes':500,'solids_seconds':solids_seconds,'hierarchy_preserved':True,'pose_correct':True}))
'''.replace('PROJECT',repr(str(ROOT))).replace('DEST',repr(str(tmp_path))),encoding='utf-8')
    result=launcher().run(script,blender=BLENDER,timeout=60,factory_startup=True)
    assert result['status']=='completed',Path(result['log']).read_text('utf-8',errors='replace')[-3000:]
    metrics=json.loads((tmp_path/'metrics.json').read_text())
    assert metrics['hierarchy_preserved'] and metrics['pose_correct']
    rows=[json.loads(x) for x in (tmp_path/'build_progress.jsonl').read_text().splitlines()]
    assert [r['state'] for r in rows]==['started','completed']*3
    assert (tmp_path/'test.blend').is_file()


def test_python_exception_is_nonzero_and_is_not_retried(tmp_path):
    script=tmp_path/'error.py'
    script.write_text("from pathlib import Path\np=Path(__file__).with_suffix('.runs');p.write_text(p.read_text()+'x' if p.exists() else 'x')\nraise RuntimeError('synthetic script error')\n")
    result=launcher().run(script,blender=BLENDER,timeout=30,factory_startup=True)
    assert result['status']=='failed' and result['exit_code']==1
    assert script.with_suffix('.runs').read_text()=='x'
    assert 'synthetic script error' in Path(result['log']).read_text('utf-8')


def test_deadline_stops_owned_child_and_preserves_stage_log(tmp_path):
    script=tmp_path/'timeout.py'
    script.write_text("import time\nfrom pathlib import Path\nPath(__file__).with_suffix('.entered').touch()\ntime.sleep(30)\n")
    result=launcher().run(script,blender=BLENDER,timeout=3,factory_startup=True)
    assert result['status']=='failed' and result['error_code']=='E_BUILD_DEADLINE'
    assert result['owned_child_stopped'] and Path(result['log']).exists()
    from native3d.creator_local import process_identity
    assert process_identity(result['pid']) is False
