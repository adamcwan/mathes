"""Blender subprocess execution on candidates and immutable verification snapshots."""
from __future__ import annotations
import json
import os
import subprocess
import shutil
import uuid
from pathlib import Path
from native3d.runtime.storage import read, write

INSPECT = r'''
from mathutils import Vector
import math
import hashlib
bpy.context.view_layer.update()
objects, cameras = {}, {}
for o in bpy.context.scene.objects:
    if any(not math.isfinite(float(x)) for row in o.matrix_world for x in row):
        raise ValueError('Non-finite transform: ' + o.name)
    points = [o.matrix_world @ Vector(c) for c in o.bound_box]
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    objects[o.name] = {'type':o.type, 'center':[(a+b)/2 for a,b in zip(lo,hi)],
        'bbox_min':lo,'bbox_max':hi,'location':list(o.matrix_world.translation),
        'dimensions':list(o.dimensions),'matrix_world':[list(row) for row in o.matrix_world],
        'visible':not o.hide_render}
    objects[o.name].update(parent=o.parent.name if o.parent else None,
        collections=[c.name for c in o.users_collection],
        creator_job_id=o.get('native3d_creator_job_id'), instance_id=o.get('native3d_instance_id'), assembly_id=o.get('native3d_assembly_id'),
        asset_id=o.get('ca3d_asset_id'), structural_role=o.get('ca3d_structural_role'))
    for key in ('native3d_is_root','native3d_source_asset_id','native3d_members_json','native3d_front_evidence',
                'native3d_import_signature','native3d_asset_sha256'):
        objects[o.name][key]=o.get(key)
    if o.get('native3d_segmented_assembly') and o.get('native3d_decomposition_id'):
        objects[o.name]['native3d_decomposition_id']=o['native3d_decomposition_id']
    objects[o.name]['native3d_front_local']=list(o['native3d_front_local']) if o.get('native3d_front_local') is not None else None
    if o.type == 'MESH':
        geometry = [[list(v.co) for v in o.data.vertices], [list(p.vertices) for p in o.data.polygons]]
        objects[o.name]['geometry_sha256'] = hashlib.sha256(json.dumps(geometry).encode()).hexdigest()
    materials=[]
    for slot in o.material_slots:
        m=slot.material
        if not m: continue
        nodes=[]
        if m.use_nodes:
            for n in m.node_tree.nodes:
                inputs={}
                for socket in n.inputs:
                    if hasattr(socket,'default_value'):
                        value=socket.default_value
                        if isinstance(value,(int,float,str,bool)): inputs[socket.name]=value
                        elif hasattr(value,'__iter__'): inputs[socket.name]=list(value)
                nodes.append({'name':n.name,'type':n.type,'inputs':inputs,
                              'image':getattr(getattr(n,'image',None),'filepath',None)})
        materials.append({'name':m.name,'color':list(m.diffuse_color),'nodes':nodes,
                          'links':[(l.from_node.name,l.from_socket.name,l.to_node.name,l.to_socket.name) for l in m.node_tree.links] if m.use_nodes else []})
    objects[o.name]['materials']=materials
    if o.type=='LIGHT': objects[o.name]['light']={'energy':o.data.energy,'color':list(o.data.color),'type':o.data.type}
    if o.type == 'CAMERA':
        cameras[o.name] = {'mode':'resolved', 'matrix_world':[list(row) for row in o.matrix_world],
            'projection':'orthographic' if o.data.type == 'ORTHO' else 'perspective',
            'lens_mm':o.data.lens, 'ortho_scale':o.data.ortho_scale,
            'sensor_width':o.data.sensor_width,'sensor_height':o.data.sensor_height,
            'sensor_fit':o.data.sensor_fit, 'shift_x':o.data.shift_x,'shift_y':o.data.shift_y,
            'clip_start':o.data.clip_start,'clip_end':o.data.clip_end}
world=bpy.context.scene.world
world_data={'color':list(world.color),'use_nodes':world.use_nodes,'nodes':[],'links':[]} if world else None
if world and world.use_nodes:
    for node in world.node_tree.nodes:
        inputs={}
        for socket in node.inputs:
            if hasattr(socket,'default_value'):
                value=socket.default_value
                if isinstance(value,(int,float,str,bool)):inputs[socket.name]=value
                elif hasattr(value,'__iter__'):inputs[socket.name]=list(value)
        world_data['nodes'].append({'name':node.name,'type':node.type,'inputs':inputs,
            'image':getattr(getattr(node,'image',None),'filepath',None)})
    world_data['links']=[(l.from_node.name,l.from_socket.name,l.to_node.name,l.to_socket.name) for l in world.node_tree.links]
scene=bpy.context.scene
manifest = {'objects':objects,'cameras':cameras,'world':world_data,
    'native_change_meta':scene.get('native3d_change_meta'),
    'render_settings':{'engine':scene.render.engine,'resolution_x':scene.render.resolution_x,
        'resolution_y':scene.render.resolution_y,'resolution_percentage':scene.render.resolution_percentage,
        'view_transform':scene.view_settings.view_transform,'look':scene.view_settings.look,
        'exposure':scene.view_settings.exposure,'gamma':scene.view_settings.gamma},
    'active_camera':scene.camera.name if scene.camera else None}
'''

RENDER = r'''
from mathutils import Vector, Matrix
c = spec['camera']
scene = bpy.context.scene
data = bpy.data.cameras.new('Native3D_Diagnostic')
cam = bpy.data.objects.new('Native3D_Diagnostic', data)
scene.collection.objects.link(cam)
if 'matrix_world' in c:
    cam.matrix_world = Matrix(c['matrix_world'])
else:
    position = Vector(c['position'])
    forward = (Vector(c['look_at']) - position).normalized()
    right = forward.cross(Vector(c['up'])).normalized()
    up = right.cross(forward).normalized()
    rot = Matrix((right,up,-forward)).transposed().to_4x4()
    rot.translation = position
    cam.matrix_world = rot
data.type = 'ORTHO' if c['projection']=='orthographic' else 'PERSP'
for key in ('lens_mm','ortho_scale','sensor_width','sensor_height','sensor_fit','shift_x','shift_y','clip_start','clip_end'):
    if key in c: setattr(data,'lens' if key=='lens_mm' else key,c[key])
scene.camera = cam
aspect=scene.render.resolution_y/max(1,scene.render.resolution_x)
scene.render.resolution_x = spec['resolution']
scene.render.resolution_y = max(1,round(spec['resolution']*aspect))
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
if hasattr(scene,'cycles'):
    scene.cycles.samples=min(scene.cycles.samples,16)
    scene.cycles.use_denoising=True
scene.render.filepath = spec['image']
bpy.ops.render.render(write_still=True)
'''


class BlenderEngine:
    def __init__(self, executable=None):
        self.executable = str(executable or os.environ.get('NATIVE3D_BLENDER',''))

    def _run(self, source, folder, body, spec=None, timeout=300):
        from native3d.runtime.execution import remaining_timeout
        timeout=remaining_timeout(timeout)
        if not Path(self.executable).is_file():
            raise FileNotFoundError('Set NATIVE3D_BLENDER to a Blender executable')
        folder = Path(folder); folder.mkdir(parents=True,exist_ok=True)
        script = folder / ('b_' + uuid.uuid4().hex[:12] + '.py')
        result = script.with_suffix('.json')
        code = ('import bpy, json\nfrom pathlib import Path\n'
                + 'spec = json.loads(' + repr(json.dumps(spec or {})) + ')\n' + body
                + '\nPath(' + repr(str(result)) + ').write_text(json.dumps(manifest if "manifest" in globals() else {"ok":True}),encoding="utf-8")\n')
        script.write_text(code,encoding='utf-8')
        args = [self.executable,'--background']
        args += [str(source)] if source else ['--factory-startup']
        args += ['--python-exit-code','1','--python',str(script)]
        timeout=remaining_timeout(timeout)
        try:
            from native3d.creator.local import managed_run
            p = managed_run(args,stdin=subprocess.DEVNULL,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=timeout,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        except subprocess.TimeoutExpired as exc:
            script.with_suffix('.log').write_text('Blender timeout; partial outputs are not a completed measurement.\n'+str(exc),encoding='utf-8')
            raise
        script.with_suffix('.log').write_text(p.stdout+'\n'+p.stderr,encoding='utf-8')
        if p.returncode or not result.is_file():
            raise RuntimeError(f'Blender failed ({p.returncode}): {(p.stderr+p.stdout)[-5000:]}')
        return read(result)

    def initialize(self, source, target):
        target = Path(target)
        body = '' if source else 'bpy.ops.object.select_all(action="SELECT")\nbpy.ops.object.delete(use_global=False)\n'
        body += '\nbpy.context.scene.unit_settings.system="METRIC"\nbpy.context.scene.unit_settings.scale_length=1.0\n'
        body += 'bpy.ops.wm.save_as_mainfile(filepath='+repr(str(target))+')\n'+INSPECT
        return self._run(source,target.parent,body)

    def inspect(self, source):
        return self._run(source,Path(source).parent/'inspection',INSPECT)

    def inspect_fast(self, source):
        from .fast_inspect import source as optimized_source
        return self._run(source,Path(source).parent/'inspection',optimized_source(INSPECT),
                         {'project_root':str(Path(__file__).resolve().parents[2])})

    def snapshot_external(self,source,target,fast=False,mesh_cache_root=None):
        """Resolve/pack relative textures while opening the original read-only."""
        body='''
dependencies=[]
import hashlib
import time
capture_started=time.perf_counter()
if bpy.data.libraries:
    raise ValueError('E_SNAPSHOT_LINKED_LIBRARY: make linked assets local in your native build script before snapshotting')
for image in bpy.data.images:
    if image.source=='FILE' and image.filepath and not image.packed_file:
        path=Path(bpy.path.abspath(image.filepath)).resolve()
        if not path.is_file():raise ValueError('E_SNAPSHOT_TEXTURE_MISSING: '+image.name)
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
        dependencies.append({'path':str(path),'sha256':h.hexdigest()})
        image.pack()
'''+INSPECT+'''
manifest['external_dependencies']=dependencies
transport_started=time.perf_counter()
if spec.get('fast_snapshot') and not dependencies:
    import shutil
    shutil.copyfile(spec['source'],spec['target'])
    manifest['snapshot_transport']='exact_byte_copy_all_dependencies_embedded'
else:
    bpy.ops.wm.save_as_mainfile(filepath=spec['target'])
    manifest['snapshot_transport']='packed_blender_save'
manifest['snapshot_timing']={'inspect_and_pack_seconds':transport_started-capture_started,
    'transport_seconds':time.perf_counter()-transport_started}
'''
        if fast:
            from .fast_inspect import source as optimized_source
            body=body.replace(INSPECT,optimized_source(INSPECT))
        return self._run(source,Path(target).parent/'capture',body,{'source':str(source),'target':str(target),'fast_snapshot':fast,
            'project_root':str(Path(__file__).resolve().parents[2]),'mesh_cache_root':mesh_cache_root})

    def execute(self, source, target, code, timeout=300):
        working=Path(target).parent/'working.blend'
        shutil.copyfile(source,working)
        body = 'exec(compile('+repr(code)+',"agent_action.py","exec"))\n'+INSPECT
        body += '\nbpy.ops.wm.save_as_mainfile(filepath='+repr(str(target))+')\n'
        return self._run(working,Path(target).parent,body,timeout=timeout)

    def render(self, source, target, camera, resolution=512):
        self._run(source,Path(target).parent,RENDER,{'camera':camera,'image':str(target),'resolution':resolution})
        if not Path(target).is_file(): raise RuntimeError('Render did not produce an image')
        return str(target)


def geometry_checks(manifest):
    """Conservative AABB hints, not claims of exact mesh collision."""
    meshes = [(n,o) for n,o in manifest['objects'].items() if o['type']=='MESH' and o['visible']]
    hints=[]
    for i,(a,x) in enumerate(meshes):
        for b,y in meshes[i+1:]:
            overlap=[min(x['bbox_max'][k],y['bbox_max'][k])-max(x['bbox_min'][k],y['bbox_min'][k]) for k in range(3)]
            if all(v>1e-4 for v in overlap):
                hints.append({'objects':[a,b],'kind':'aabb_overlap','penetration_m':overlap,
                              'note':'Broad-phase hint only; may be intended or a false positive.'})
    return {'objects':len(meshes),'overlap_hints':hints}
