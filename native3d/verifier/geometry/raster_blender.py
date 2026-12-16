"""Blender background probe: actual camera-Z, normals and stable asset IDs.

Uses evaluated scene ray intersections, independent of materials/lighting.
Run: blender --background file.blend --python THIS -- --request JSON --out NPZ
Request: {width:128, assets:{"1":["sofa_root"],"2":["wall_root"]}}.
The loaded scene is never saved. Default roots include descendant objects;
membership_mode=exact treats the supplied object lists as authoritative.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def resolve_assets(assets,mode='roots',asset_names=None):
    """Resolve once, rejecting real ownership conflicts before mesh evaluation."""
    if mode not in ('roots','exact'):raise ValueError('Unknown asset membership mode: '+str(mode))
    resolved={};mapping={};asset_names=asset_names or {}
    for key,names in assets.items():
        owner=int(key)
        if owner<=0:raise ValueError('Asset IDs must be positive; zero is unmapped')
        members=set()
        for name in names:
            root=bpy.data.objects.get(name)
            if root is None:raise ValueError(f'Unknown asset object: {name}')
            for obj in ([root,*root.children_recursive] if mode=='roots' else [root]):
                previous=mapping.get(obj.name)
                if previous is not None and previous!=owner:
                    a=asset_names.get(str(previous),str(previous));b=asset_names.get(str(owner),str(owner))
                    raise ValueError(f'Overlapping asset bindings: object {obj.name!r} belongs to {a!r} and {b!r}')
                mapping[obj.name]=owner;members.add(obj.name)
        resolved[key]=sorted(members)
    return resolved,mapping


def probe(request,out):
    start=time.perf_counter();scene=bpy.context.scene;camera=scene.camera
    _,mapping=resolve_assets(request['assets'],request.get('membership_mode','roots'),request.get('asset_names'))
    if camera is None:raise ValueError('Scene needs an active camera')
    if scene.render.use_border:raise ValueError('Disable render border for full-frame geometry evidence')
    if camera.data.type not in ('PERSP','ORTHO'):raise ValueError('Perspective/orthographic cameras only')
    width=int(request.get('width',128))
    height=round(width*scene.render.resolution_y*scene.render.pixel_aspect_y/
                 (scene.render.resolution_x*scene.render.pixel_aspect_x))
    frame=camera.data.view_frame(scene=scene)
    left,right=min(v.x for v in frame),max(v.x for v in frame)
    bottom,top=min(v.y for v in frame),max(v.y for v in frame)
    plane_z=float(frame[0].z)
    matrix=camera.matrix_world.copy();inverse=matrix.inverted();rotation=matrix.to_3x3()
    depsgraph=bpy.context.evaluated_depsgraph_get();depsgraph.update()
    # Build evaluated world geometry once. Repeated scene.ray_cast incurred
    # dependency-graph overhead on every pixel in large reconstruction files.
    build_start=time.perf_counter();vertices=[];triangles=[];triangle_ids=[];vertex_offset=0
    for instance in depsgraph.object_instances:
        obj=instance.object
        if obj.type!='MESH' or obj.hide_render or not getattr(obj,'visible_camera',True):continue
        mesh=obj.to_mesh()
        try:
            mesh.calc_loop_triangles();offset=vertex_offset if request.get('vectorized_mesh') else len(vertices)
            if request.get('vectorized_mesh'):
                xyz=np.empty((len(mesh.vertices),3),dtype=np.float32);mesh.vertices.foreach_get('co',xyz.ravel())
                faces=np.empty((len(mesh.loop_triangles),3),dtype=np.int32);mesh.loop_triangles.foreach_get('vertices',faces.ravel())
                matrix_array=np.array(instance.matrix_world,dtype=np.float32)
                world=((xyz[:,None,:]*matrix_array[None,:3,:3]).astype(np.float64).sum(2)+matrix_array[:3,3]).astype(np.float32)
                vertices.append(world);triangles.append(faces+offset);vertex_offset+=len(xyz)
            else:
                vertices.extend(instance.matrix_world@v.co for v in mesh.vertices)
                triangles.extend(tuple(offset+i for i in triangle.vertices) for triangle in mesh.loop_triangles)
            triangle_ids.extend([mapping.get(obj.original.name,0)]*len(mesh.loop_triangles))
        finally:obj.to_mesh_clear()
    if not triangles:raise ValueError('No visible mesh geometry')
    if request.get('vectorized_mesh'):
        vertices=np.concatenate(vertices);triangles=np.concatenate(triangles)
        bvh=BVHTree.FromPolygons(vertices.tolist(),triangles.tolist(),all_triangles=True)
    else:bvh=BVHTree.FromPolygons(vertices,triangles,all_triangles=True)
    bvh_seconds=time.perf_counter()-build_start
    depth=np.full((height,width),np.nan,dtype='float32')
    normals=np.full((height,width,3),np.nan,dtype='float32');ids=np.zeros((height,width),dtype='int32')
    for y in range(height):
        for x in range(width):
            local=Vector((left+(x+.5)*(right-left)/width,top-(y+.5)*(top-bottom)/height,plane_z))
            if camera.data.type=='PERSP':origin=matrix.translation;direction=rotation@local.normalized()
            else:origin=matrix@Vector((local.x,local.y,0));direction=rotation@Vector((0,0,-1))
            # Start at near clip so geometry behind it does not hide valid surfaces.
            near=origin+direction*(camera.data.clip_start/max(-local.normalized().z,1e-8) if camera.data.type=='PERSP' else camera.data.clip_start)
            location,normal,face,distance=bvh.ray_cast(near,direction,camera.data.clip_end)
            if location is not None:
                camera_point=inverse@location
                if -camera_point.z>camera.data.clip_end:continue
                depth[y,x]=-camera_point.z
                nc=rotation.inverted()@normal;normals[y,x]=(nc.x,-nc.y,-nc.z)
                ids[y,x]=triangle_ids[face]
    K=None
    if camera.data.type=='PERSP':
        K=np.array([[-plane_z*width/(right-left),0,-left*width/(right-left)],
                    [0,-plane_z*height/(top-bottom),top*height/(top-bottom)],[0,0,1]])
    metadata={'projection':camera.data.type,'units':'metres','depth_kind':'camera_z',
              'camera_matrix_world':[list(row) for row in matrix], 'K':None if K is None else K.tolist(),
              'assets':request['assets'],'membership_mode':request.get('membership_mode','roots'),'raster_wh':[width,height],
              'raycast_seconds':time.perf_counter()-start,'bvh_build_seconds':bvh_seconds,
              'triangle_count':len(triangles),'source':'actual_evaluated_blender_geometry'}
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,depth=depth,normals_camera=normals,instance_ids=ids)
    out.with_suffix('.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return metadata
