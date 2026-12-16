"""Read-only-to-source, measured asset packages for ordinary bpy import."""
from pathlib import Path
import hashlib,json,shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from PIL import Image,ImageDraw,ImageOps
from native3d.runtime.storage import read,write,digest,locked

PACKAGE_VERSION='native3d_asset_package.v1'
NATIVE_BUILD_GUIDANCE='You own final visual reconstruction. Procedural is a full-quality native modeling method, not a low-detail placeholder tier. Use ordinary reference/render comparisons to choose sufficient shape, material and internal detail. Keep usable packages; terminal unavailability does not lower the reconstruction target. Preserve unknown cloud jobs; do not duplicate generation.'


def current_prepared_package(paths,job_id):
    package=read(paths.root/'asset_jobs'/job_id/'delivery/asset.json',{})
    current=read(paths.root/'asset_jobs'/job_id/'job.json',{})
    published=current.get('published') or {}
    if (current.get('status')!='PUBLISHED' or not package or not published
        or package.get('version')!=published.get('version_id')
        or package.get('source_sha256')!=published.get('sha256')):return None
    return package


def build_package_import_code(package,published,placement,**fit):
    """Append the complete measured assembly without reapplying pose corrections."""
    from assets.importer import normalize_placement_hint
    from assets.canonical_pose import normalize_size_wdh
    if digest(Path(package['blend_path']))!=package['sha256']:raise ValueError('E_PACKAGE_CHANGED')
    hint=normalize_placement_hint(placement,staging=bool(fit.get('staging')))
    size=package['size_wdh'];target=fit.get('target_size_wdh')
    if fit.get('fit_to_plan_size',True) and target:
        target=normalize_size_wdh(list(target))
        scale=[target[i]/size[i] for i in range(3)]
        if fit.get('fit_mode')=='uniform_width':scale=[scale[0]]*3
        hint['scale']=scale
    data={'path':package['blend_path'],'source_collection':package['collection'],'source_root':package['root_object'],
          'asset_id':published.asset_key,'version':published.version_id,'sha256':published.sha256,'placement':hint,
          'pose':published.pose_descriptor.model_dump(mode='json') if published.pose_descriptor else {}}
    return 'import bpy,json\n_spec=json.loads('+repr(json.dumps(data))+')\n'+r'''
_name='ASSET__'+_spec['asset_id']
_old=bpy.data.collections.get(_name)
if _old:
    for _o in list(_old.all_objects):bpy.data.objects.remove(_o,do_unlink=True)
    bpy.data.collections.remove(_old)
with bpy.data.libraries.load(_spec['path'],link=False) as (_from,_to):
    if _spec['source_collection'] not in _from.collections:raise ValueError('E_PACKAGE_COLLECTION_MISSING')
    _to.collections=[_spec['source_collection']]
_collection=_to.collections[0];_collection.name=_name
bpy.context.scene.collection.children.link(_collection)
_root=next((_o for _o in _collection.all_objects if _o.parent is None and _o.type=='EMPTY' and _o.name.split('.')[0]==_spec['source_root']),None)
if _root is None:raise ValueError('E_PACKAGE_ROOT_MISSING')
_root.name=_spec['asset_id'];_root['ca3d_scene_root']=True
_root['ca3d_pose_descriptor']=json.dumps(_spec['pose'])
_root['ca3d_transform_provenance']=json.dumps({'source':'import','placement':_spec['placement']})
_root.location=_spec['placement']['location'];_root.rotation_euler=_spec['placement']['rotation_euler'];_root.scale=_spec['placement']['scale']
for _o in _collection.all_objects:
    _o['ca3d_asset_id']=_spec['asset_id'];_o['ca3d_library_asset_key']=_spec['asset_id']
    _o['ca3d_library_version_id']=_spec['version'];_o['ca3d_library_sha256']=_spec['sha256']
bpy.context.view_layer.update()
'''

PREPARE=r'''
from mathutils import Vector,Matrix
import math
collection=bpy.data.collections.get(spec['source_collection'])
if collection is None:raise ValueError('E_PACKAGE_COLLECTION_MISSING')
members=list(collection.all_objects)
if not any(o.type=='MESH' for o in members):raise ValueError('E_PACKAGE_EMPTY')
for o in list(bpy.data.objects):
    if o not in members:bpy.data.objects.remove(o,do_unlink=True)
package=bpy.data.collections.new('N3D_ASSET');bpy.context.scene.collection.children.link(package)
root=bpy.data.objects.new('N3D_ROOT',None);package.objects.link(root)
for o in members:
    if o.parent not in members:
        world=o.matrix_world.copy();o.parent=root;o.matrix_world=world
    for c in list(o.users_collection):c.objects.unlink(o)
    package.objects.link(o)
# Never infer up or semantic front from PCA/bounds. Apply only declared axes.
axis={'+X':Vector((1,0,0)),'-X':Vector((-1,0,0)),'+Y':Vector((0,1,0)),
      '-Y':Vector((0,-1,0)),'+Z':Vector((0,0,1)),'-Z':Vector((0,0,-1))}
up=spec['up'];front=spec['front'];rotation=Matrix.Identity(4)
if up in axis:rotation=axis[up].rotation_difference(Vector((0,0,1))).to_matrix().to_4x4()
front_out='unknown'
if front in axis and up in axis:
    f=rotation.to_3x3()@axis[front]
    if abs(f.z)<.01 and f.xy.length>.9:
        rotation=Matrix.Rotation(math.atan2(f.x,f.y),4,'Z')@rotation;front_out='+Y'
root.matrix_world=rotation;bpy.context.view_layer.update()
points=[o.matrix_world@Vector(c) for o in members if o.type in ('MESH','CURVE','SURFACE','FONT') for c in o.bound_box]
lo=[min(p[i] for p in points) for i in range(3)];hi=[max(p[i] for p in points) for i in range(3)]
origin=Vector(((lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]))
root.location-=origin;bpy.context.view_layer.update()
# Bake the package adjustment into top-level transforms, not into shared meshes.
for o in members:
    if o.parent==root:
        world=o.matrix_world.copy();o.parent=None;o.matrix_world=world
root.matrix_world=Matrix.Identity(4)
for o in members:
    if o.parent is None:
        world=o.matrix_world.copy();o.parent=root;o.matrix_world=world
size=[hi[i]-lo[i] for i in range(3)]
for image in bpy.data.images:
    if image.source=='FILE' and image.filepath:
        try:image.pack()
        except Exception:raise ValueError('E_PACKAGE_TEXTURE_UNAVAILABLE: '+image.name)
bpy.context.scene.unit_settings.system='METRIC';bpy.context.scene.unit_settings.scale_length=1
bpy.context.scene.camera=None
bpy.ops.wm.save_as_mainfile(filepath=spec['target'])
preview_paths=[]
if spec.get('previews'):
    # Preview studio exists only after the package is saved; never imported.
    scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=8
    scene.render.resolution_x=320;scene.render.resolution_y=320;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.world=bpy.data.worlds.new('Package preview world')
    scene.world.use_nodes=True;scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.35,.35,.35,1)
    extent=max(size);center=Vector((0,0,size[2]/2))
    for j,position in enumerate(((extent*2,extent*2,extent*3),(-extent*2,extent,extent*2))):
        light=bpy.data.lights.new('Preview light','AREA');light.energy=400;light.size=extent*3
        obj=bpy.data.objects.new(light.name,light);scene.collection.objects.link(obj);obj.location=position
        obj.rotation_euler=(center-obj.location).to_track_quat('-Z','Y').to_euler()
    data=bpy.data.cameras.new('Preview camera');cam=bpy.data.objects.new(data.name,data);scene.collection.objects.link(cam)
    scene.camera=cam;data.type='ORTHO';data.ortho_scale=extent*1.65
    for label,direction in [('beauty',Vector((1,1,.6))),('front',Vector((0,1,.05)))]:
        if label=='front' and front_out=='unknown':continue
        cam.location=center+direction.normalized()*extent*4;cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler()
        path=str(Path(spec['target']).parent/(label+'.png'));scene.render.filepath=path;bpy.ops.render.render(write_still=True);preview_paths.append(path)
manifest={'collection':package.name,'root_object':root.name,'size_wdh':size,
 'bbox_min':[-size[0]/2,-size[1]/2,0],'bbox_max':[size[0]/2,size[1]/2,size[2]],
 'up_axis':'+Z' if up in axis else 'unknown','front_axis':front_out,
 'package_rotation':[list(row) for row in rotation],'source_bottom_center':list(origin),'preview_paths':preview_paths}
'''


def prepare_asset(engine,published,asset_id,folder,*,members=None,requested_size=None):
    """Only published keep candidates reach this function. Originals never change."""
    source=Path(published['blend_path']).resolve();source_hash=digest(source)
    if published.get('sha256') and published['sha256']!=source_hash:raise ValueError('E_PACKAGE_SOURCE_CHANGED')
    descriptor=published.get('pose_descriptor') or {}
    verified=[x for x in descriptor.get('front_axis_candidates',[]) if x.get('confidence',0)>=.8 and 'verified' in x.get('evidence','').lower()]
    front=max(verified,key=lambda x:x['confidence']) if verified else None
    source_manifest=read(Path(published['manifest_path']),{})
    signature=hashlib.sha256(json.dumps([PACKAGE_VERSION,digest(Path(__file__)),asset_id,source_hash,descriptor,members or [],requested_size],sort_keys=True).encode()).hexdigest()
    folder=Path(folder)/signature[:24];folder.mkdir(parents=True,exist_ok=True)
    with locked(folder/'package.lock'):
        old=read(folder/'asset.json')
        if old:
            if digest(Path(old['blend_path']))!=old['sha256']:raise ValueError('E_PACKAGE_CHANGED')
            return old
        target=folder/'asset.blend'
        measurement=engine._run(source,folder/'prepare',PREPARE,{'source_collection':source_manifest.get('root_collection','ASSET__'+published['asset_key']),
            'up':descriptor.get('up_axis','unknown'),'front':front['axis'] if front else 'unknown','target':str(target),'previews':True})
        if digest(source)!=source_hash:raise ValueError('E_PACKAGE_SOURCE_CHANGED')
        row={'asset_id':asset_id,'schema_version':PACKAGE_VERSION,'version':published.get('version_id'),
            'blend_path':str(target),'sha256':digest(target),'source_sha256':source_hash,
            **measurement,'units':'m','origin':'assembly_bottom_center','host_anchor_local':None,
            'size_source':'measured_packaged_geometry','requested_size_wdh':requested_size,
            'semantic_front_evidence':front if measurement['front_axis']!='unknown' else None,
            'baked_corrections':{'source_descriptor':descriptor,'package_rotation':measurement['package_rotation'],
                                 'repeat_on_import':False},
            'members':members or [],'unmeasured_members':members or [],'host_anchor_status':'unavailable',
            'preview_paths':measurement['preview_paths'],'quality_status':'keep'}
        write(folder/'asset.json',row);return row


def contact_sheets(folder,assets):
    paths=[]
    for page in range(0,len(assets),6):
        group=assets[page:page+6];sheet=Image.new('RGB',(1000,300*((len(group)+1)//2)),'white');draw=ImageDraw.Draw(sheet)
        for j,a in enumerate(group):
            x=(j%2)*500;y=(j//2)*300
            draw.text((x+8,y+8),a['asset_id'][:65],fill='black')
            draw.text((x+8,y+25),'W,D,H (m): '+', '.join(f'{v:.3f}' for v in a['size_wdh']),fill='black')
            draw.text((x+8,y+43),'front: '+a['front_axis']+' | measured package',fill='black')
            images=[Path(p) for p in a.get('preview_paths',[]) if Path(p).is_file()]
            for col,p in enumerate(images[:2]):
                draw.text((x+8+col*245,y+61),'Beauty' if col==0 else 'Verified front view',fill='black')
                with Image.open(p) as im:sheet.paste(ImageOps.contain(im.convert('RGB'),(235,213)),(x+8+col*245,y+78))
            if not images:draw.text((x+8,y+90),'Preview unavailable; inspect package before placement.',fill='black')
            # Old quality previews are not guaranteed front-facing. Do not mislabel them.
        path=Path(folder)/f'contact_{page//6+1}.png';sheet.save(path);paths.append(str(path))
    return paths


def deliver_batch(service,run_id,result):
    """Publish an index incrementally even if another item is still blocked."""
    p=service.paths(run_id);folder=Path(result['manifest_path']).parent
    full=read(Path(result['manifest_path']),{});specs={x['asset_id']:x for x in read(folder/'batch.json',{}).get('specs',[])}
    assets=[];blocked=[]
    rejected=[{'asset_id':r['asset_id'],'status':'rejected','reasons':r.get('rejection_reasons',[])} for r in full.get('items',[]) if r.get('delivery_decision')=='reject']
    from native3d.creator.local import configured_local_pool
    pool=configured_local_pool(getattr(service.specialists,'config',{}))
    def package(item):
        published=item.get('published')
        if item.get('delivery_policy')!='binary_v1' or item.get('delivery_decision')!='keep' or item.get('status')!='PUBLISHED' or not published:
            return None,{'asset_id':item['asset_id'],'status':item['status'],'error_code':item.get('error_code'),
                            'recovery':item.get('review_recovery')}
        try:
            spec=specs.get(item['asset_id'],{})
            cache=None
            from native3d.creator.cache.library import enabled as cache_enabled
            if cache_enabled(getattr(service.specialists,'config',{})):
                cache=service.specialists.asset_cache()
                if cache is not None:
                    try:
                        cached=cache.delivered_package(p,item['job_id'],folder/'package',spec)
                        if cached:return cached,None
                    except (OSError,ValueError) as exc:
                        cache.audit(run_id,item['job_id'],'delivery_fallback',error_type=type(exc).__name__)
            with pool.slot() if pool else nullcontext():
                asset=prepare_asset(service.engine,published,item['asset_id'],folder/'package',
                    members=spec.get('members',[]),requested_size=spec.get('size_wdh'))
                if cache is not None:
                    from native3d.creator.cache.preparation import ensure_prepared
                    asset=ensure_prepared(service.engine,asset,service.specialists.config,folder/'canonical'/item['job_id'])
            asset['non_blocking_differences']=item.get('non_blocking_differences',[])
            if cache is not None:
                try:
                    record=read(p.root/'asset_jobs'/item['job_id']/'request_scope.json',{})
                    job=service.specialists.creator_data(p,service.engine).store.load(item['job_id'])
                    cache.admit(p.root,job,record.get('spec') or spec,asset,record.get('context'))
                except Exception as exc:cache.audit(run_id,item['job_id'],'writeback_failed',error_type=type(exc).__name__)
            return asset,None
        except Exception as exc:return None,{'asset_id':item['asset_id'],'status':'package_blocked','error_code':str(exc)[:300]}
    with ThreadPoolExecutor(max_workers=3) as workers:
        for asset,error in workers.map(package,[r for r in full.get('items',[]) if r.get('delivery_decision')!='reject']):
            if asset:assets.append(asset)
            if error:blocked.append(error)
    index={'schema_version':PACKAGE_VERSION,'batch_id':result['batch_id'],'assets':assets,'blocked':blocked,'rejected':rejected,
           'placement_automatic':False,'scene_edited':False,'scale_note':'Packaged dimensions are measured; physical scale is not independently established.'}
    from native3d.creator.queues import enabled as stage_queues_enabled
    if stage_queues_enabled(getattr(service.specialists,'config',{})):
        present={a['asset_id'] for a in assets}
        index['missing_asset_ids']=[r['asset_id'] for r in full.get('items',[]) if r['asset_id'] not in present]
        index['missing_asset_policy']='Recover retained local candidates when supported; otherwise complete native reconstruction from reference at the same visual target, not a proxy downgrade. Preserve unknown remote tasks; do not submit duplicate generation.'
    with locked(folder/'package.lock'):
        path=folder/'asset_index.json';write(path,index)
        images=contact_sheets(folder,assets)
    delivered={**result,'handoff_status':'assets_ready' if assets else 'assets_unavailable','scene_imported':False,
        'asset_package':{'index_path':str(path),'package_root':str(folder/'package'),'ready_count':len(assets),'native_build_guidance':NATIVE_BUILD_GUIDANCE,
            'blocked_count':len(blocked),'rejected_count':len(rejected),'rejected':rejected[:6],
            'assets':[{k:a[k] for k in ('asset_id','version','size_wdh','front_axis','up_axis')} for a in assets],
            'blocked':blocked[:6],'blocked_list_path':str(path),'scene_edited':False},
        'contact_sheet_paths':images,'next':'Use import_assets in your own bpy build script; choose placements explicitly. No scene import occurred.'}
    if 'missing_asset_ids' in index:
        delivered['asset_package'].update(missing_asset_ids=index['missing_asset_ids'][:12],
            missing_asset_count=len(index['missing_asset_ids']),missing_asset_policy=index['missing_asset_policy'])
    return delivered
