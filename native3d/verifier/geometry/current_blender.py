"""One read-only Blender export for optional geometry evidence; no model calls."""
import json
import time
from pathlib import Path
import numpy as np
import bpy
from native3d.verifier.geometry.raster_blender import probe,resolve_assets
from native3d.verifier.geometry.evidence import seating_front


def export_current(request,out):
    start=time.perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    bindings=request.get('bindings',[])
    mode=request.get('membership_mode','roots')
    if request.get('use_native_tags'):
        groups={}
        for obj in bpy.context.scene.objects:
            if obj.get('native3d_instance_id'):groups.setdefault(obj['native3d_instance_id'],[]).append(obj.name)
        bindings=[{'instance_id':k,'objects':v} for k,v in sorted(groups.items())]
        mode='exact'
    assets={};names={}
    for index,row in enumerate(bindings,1):
        objects=set(row.get('objects',[]))
        if mode=='roots' and row.get('root_object'):objects.add(row['root_object'])
        assets[str(index)]=sorted(objects);names[str(index)]=row['instance_id']
    assets,_=resolve_assets(assets,mode,names)
    for index,row in enumerate(bindings,1):row['resolved_objects']=assets[str(index)]
    timings={};tick=time.perf_counter()
    metadata=probe({'width':request.get('width',384),'assets':assets,'membership_mode':'exact','asset_names':names,
                    'vectorized_mesh':request.get('vectorized_mesh',False)},out/'current.npz')
    timings['raster_seconds']=time.perf_counter()-tick
    deps=bpy.context.evaluated_depsgraph_get();poses={};manifest={'objects':{}}
    tick=time.perf_counter()
    rng=np.random.default_rng(42)
    for row in bindings:
        iid=row['instance_id']
        if iid not in request.get('orientation_asset_ids',[]):continue
        objects=[bpy.data.objects[n] for n in row['resolved_objects'] if bpy.data.objects[n].type=='MESH']
        for obj in objects:manifest['objects'][obj.name]={'matrix_world':[list(r) for r in obj.matrix_world]}
        if row.get('front_local') is not None and row.get('front_evidence'):
            m=manifest['objects'].get(row.get('front_object'),{}).get('matrix_world')
            front=None
            if m is not None:
                f=np.array(m)[:3,:3]@row['front_local']
                if np.linalg.norm(f)>1e-8:front=(f/np.linalg.norm(f)).tolist()
            poses[iid]={'status':'completed' if front else 'unavailable','front_world':front,'binding':row,'source':'existing_front_binding'}
            continue
        if iid not in request.get('seating_ids',[]):
            poses[iid]={'status':'unavailable','reason':'semantic_front_binding_missing'};continue
        samples=[];weights=[]
        for obj in objects:
            ev=obj.evaluated_get(deps);mesh=ev.to_mesh();mesh.calc_loop_triangles()
            try:
                v=np.asarray([list(ev.matrix_world@v.co) for v in mesh.vertices]);tri=np.asarray([list(t.vertices) for t in mesh.loop_triangles],int)
                if not len(tri):continue
                triangles=v[tri];area=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)/2
                keep=area>1e-10;samples.append(triangles[keep]);weights.append(area[keep])
            finally:ev.to_mesh_clear()
        if not samples:
            poses[iid]={'status':'unavailable','reason':'no_surface_samples'};continue
        triangles=np.concatenate(samples);area=np.concatenate(weights)
        chosen=triangles[rng.choice(len(triangles),12000,p=area/area.sum())]
        uv=rng.random((len(chosen),2));flip=uv.sum(1)>1;uv[flip]=1-uv[flip]
        points=chosen[:,0]+uv[:,0:1]*(chosen[:,1]-chosen[:,0])+uv[:,1:2]*(chosen[:,2]-chosen[:,0])
        _,vectors=np.linalg.eigh(np.cov(points[:,:2].T));x=np.r_[vectors[:,-1],0.];z=np.array([0.,0.,1.]);y=np.cross(z,x);basis=np.stack([x,y,z],1)
        cue=seating_front(points@basis)
        if cue['status']!='estimated':
            poses[iid]={'status':'unavailable','reason':'seating_front_ambiguous','cue':cue};continue
        front=basis@cue['front_local'];anchor=objects[0]
        local=np.linalg.solve(np.array(anchor.matrix_world)[:3,:3],front);local/=np.linalg.norm(local)
        binding={'instance_id':iid,'objects':[o.name for o in objects],'front_object':anchor.name,
                 'front_local':local.tolist(),'front_evidence':'Area-sampled actual seating geometry: high back versus low opening; category-specific estimate.'}
        poses[iid]={'status':'completed','front_world':front.tolist(),'binding':binding,
                    'source':'actual_mesh_seating_cue','cue':cue}
    for iid,pose in poses.items():
        row=next(r for r in bindings if r['instance_id']==iid)
        objects=[bpy.data.objects[n] for n in row['resolved_objects'] if bpy.data.objects[n].type=='MESH']
        if objects:
            corners=np.concatenate([np.c_[np.array(o.bound_box),np.ones(8)]@np.array(o.matrix_world).T for o in objects])[:,:3]
            lo,hi=corners.min(0),corners.max(0);anchor=(lo+hi)/2;anchor[2]=lo[2]
            pose['anchor_world']=anchor.tolist();pose['size_world_aabb']=(hi-lo).tolist()
    timings['semantic_front_seconds']=time.perf_counter()-tick
    result={'metadata':metadata,'poses':poses,'manifest':manifest,'timings':timings,'total_seconds':time.perf_counter()-start}
    (out/'instance_names.json').write_text(json.dumps(names),encoding='utf-8')
    (out/'pose_assets.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result
