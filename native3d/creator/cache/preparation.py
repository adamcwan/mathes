"""One-time front preparation for kept packages, outside the reuse path.

Canonical presentation axes and measured semantic fronts are distinct evidence.
Original published assets and immutable library blobs are never rewritten.
"""
from copy import deepcopy
from pathlib import Path
import math,time
from native3d.runtime.storage import read,write,digest,locked
from native3d.creator.cache.identity import key
from native3d.creator.cache.identity import prepared_package
VERSION='cache_front_preparation.v1'

VIEWS=r'''
from mathutils import Vector
import math
scene=bpy.context.scene
meshes=[o for o in scene.objects if o.type=='MESH']
points=[o.matrix_world@Vector(c) for o in meshes for c in o.bound_box]
lo=Vector([min(p[i] for p in points) for i in range(3)])
hi=Vector([max(p[i] for p in points) for i in range(3)])
center=(lo+hi)/2;extent=max(hi-lo)
for o in list(scene.objects):
    if o.type in ('LIGHT','CAMERA'):bpy.data.objects.remove(o,do_unlink=True)
scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=8
scene.render.threads_mode='FIXED';scene.render.threads=2
scene.render.resolution_x=256;scene.render.resolution_y=256;scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG';scene.render.film_transparent=False
scene.world=bpy.data.worlds.new('Canonical front studio');scene.world.use_nodes=True
scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.8,.8,.8,1)
scene.world.node_tree.nodes['Background'].inputs[1].default_value=.7
for i,vec in enumerate(((2,2,3),(-2,-2,3))):
    data=bpy.data.lights.new('FrontLight','AREA');data.energy=300;data.size=extent*3
    o=bpy.data.objects.new(data.name,data);scene.collection.objects.link(o)
    o.location=center+Vector(vec)*extent;o.rotation_euler=(center-o.location).to_track_quat('-Z','Y').to_euler()
data=bpy.data.cameras.new('FrontCamera');cam=bpy.data.objects.new(data.name,data);scene.collection.objects.link(cam)
scene.camera=cam;data.type='ORTHO';data.ortho_scale=extent*1.35
images=[]
for label,vec in zip('ABCD',((0,1,.22),(1,0,.22),(0,-1,.22),(-1,0,.22))):
    cam.location=center+Vector(vec).normalized()*extent*4
    cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler()
    path=str(Path(spec['folder'])/(label+'.png'));scene.render.filepath=path
    bpy.ops.render.render(write_still=True);images.append(path)
manifest={'images':images}
'''

NORMALIZE=r'''
from mathutils import Vector,Matrix
import math
root=bpy.data.objects.get(spec['root'])
if root is None:raise ValueError('E_CACHE_ROOT_MISSING')
root.matrix_world=Matrix.Rotation(math.radians(spec['yaw']),4,'Z')@root.matrix_world
bpy.context.view_layer.update()
objects=list(bpy.data.collections[spec['collection']].all_objects)
points=[o.matrix_world@Vector(c) for o in objects if o.type=='MESH' for c in o.bound_box]
lo=Vector([min(p[i] for p in points) for i in range(3)])
hi=Vector([max(p[i] for p in points) for i in range(3)])
root.location-=Vector(((lo.x+hi.x)/2,(lo.y+hi.y)/2,lo.z))
bpy.context.view_layer.update()
children=[(o,o.matrix_world.copy()) for o in root.children]
root.matrix_world=Matrix.Identity(4)
for o,world in children:o.matrix_world=world
bpy.context.view_layer.update()
size=list(hi-lo)
bpy.ops.file.pack_all();bpy.context.scene.camera=None
bpy.ops.wm.save_as_mainfile(filepath=spec['target'])
manifest={'size_wdh':size,'bbox_min':[-size[0]/2,-size[1]/2,0],'bbox_max':[size[0]/2,size[1]/2,size[2]]}
'''

def front_choice(result):
    if not result.get('valid') or result.get('result') not in tuple('ABCDS'):
        raise ValueError('E_CACHE_FRONT_UNRESOLVED')
    choice=result['result']
    return {'choice':choice,'view':'A' if choice=='S' else choice,
            'yaw_deg':{'A':0.,'B':90.,'C':180.,'D':-90.,'S':0.}[choice],
            'kind':'presentation_convention' if choice=='S' else 'semantic_front'}

def ensure_prepared(engine,package,config,folder):
    if prepared_package(package):return package
    if package.get('up_axis')!='+Z':raise ValueError('E_CACHE_UP_UNRESOLVED')
    source=Path(package['blend_path']);sha=digest(source)
    if sha!=package['sha256']:raise ValueError('E_CACHE_PACKAGE_CHANGED')
    from native3d.providers.language import role_api
    cfg=config.get('asset_cache',{})
    api=role_api(config.get('asset_generator',{}),cfg.get('api',{}))
    from native3d.creator.cache.matching import judge,FRONT_PROMPT
    api.update(_task='canonical_front_v1',image_long_edge=256,
               max_output_tokens=int(api.get('max_output_tokens',16)))
    signature=key([VERSION,digest(Path(__file__)),sha,api.get('model'),api.get('base_url'),
                   api.get('reasoning_effort'),api['max_output_tokens'],FRONT_PROMPT])
    folder=Path(folder)/signature[:24];folder.mkdir(parents=True,exist_ok=True)
    with locked(folder/'prepare.lock',timeout=180):
        old=read(folder/'asset.json',{})
        if old and digest(Path(old['blend_path']))==old['sha256']:return old
        started=time.monotonic()
        views=read(folder/'views.json',{})
        if len(views.get('images',[]))!=4 or len(views.get('hashes',[]))!=4 or any(not Path(p).is_file() or digest(Path(p))!=h for p,h in zip(views.get('images',[]),views.get('hashes',[]))):
            views=engine._run(source,folder/'render',VIEWS,{'folder':str(folder)})
            views['hashes']=[digest(Path(p)) for p in views['images']];write(folder/'views.json',views)
        decision=read(folder/'decision.json',{})
        if not decision:
            from native3d.runtime.inference import inference_slot
            cache_root=Path(cfg['root'])
            with inference_slot(cache_root/'judge_slots',int(cfg.get('max_concurrent_judges',8)),float(cfg.get('judge_queue_timeout_seconds',120))):
                decision=judge(views['images'],api,float(cfg.get('judge_timeout_seconds',25)))
            write(folder/'decision.json',decision)
        evidence=front_choice(decision)
        target=folder/'asset.blend'
        measurement=engine._run(source,folder/'normalize',NORMALIZE,{'root':package['root_object'],
            'collection':package['collection'],'yaw':evidence['yaw_deg'],'target':str(target)})
        if digest(source)!=sha:raise ValueError('E_CACHE_PACKAGE_CHANGED')
        evidence.update(protocol=VERSION,source_sha256=sha,decision_ref=str(folder/'decision.json'),
                        view_ref=views['images']['ABCD'.index(evidence['view'])])
        row={**deepcopy(package),**measurement,'blend_path':str(target),'sha256':digest(target),
             'front_axis':'+Y','canonical_front_evidence':evidence,
             'semantic_front_evidence':({'axis':'+Y','confidence':.9,'evidence':'verified canonical front view selection'} if evidence['kind']=='semantic_front' else None),
             'preview_paths':[evidence['view_ref']],
             'baked_corrections':{**package.get('baked_corrections',{}),'canonical_front':evidence,'repeat_on_import':False},
             'preparation_seconds':time.monotonic()-started}
        if not prepared_package(row):raise ValueError('E_CACHE_PACKAGE_UNPREPARED')
        write(folder/'asset.json',row);return row
