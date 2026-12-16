"""Blender-native projection must use the raster's actual aspect and pixels."""

BLENDER_RASTER_PROJECTION = r'''
import numpy as np
deps=bpy.context.evaluated_depsgraph_get()
projection_width=max(1,round(scene.render.resolution_x*scene.render.resolution_percentage/100))
projection_height=max(1,round(scene.render.resolution_y*scene.render.resolution_percentage/100))
proj=np.asarray(cam.calc_matrix_camera(deps,x=projection_width,y=projection_height,
    scale_x=scene.render.pixel_aspect_x,scale_y=scene.render.pixel_aspect_y),dtype=float)
view=np.asarray(cam.matrix_world.inverted(),dtype=float)
raster_projection={'protocol':'native_raster_projection_v2','width':projection_width,'height':projection_height,
    'pixel_aspect':[float(scene.render.pixel_aspect_x),float(scene.render.pixel_aspect_y)],
    'camera_type':cam.data.type,'projection_matrix':proj.tolist(),'view_matrix':view.tolist()}
'''

BLENDER_BOUNDS_ONLY = BLENDER_RASTER_PROJECTION + r'''
rects={}
for binding in spec.get('bindings',[]):
    points=[]
    for name in binding.get('objects',[]):
        obj=bpy.data.objects.get(name)
        if obj is None or obj.type!='MESH' or obj.hide_render:continue
        ev=obj.evaluated_get(deps);mesh=ev.to_mesh()
        try:
            xyz=np.empty(len(mesh.vertices)*3,dtype=float);mesh.vertices.foreach_get('co',xyz);xyz=xyz.reshape(-1,3)
            if len(xyz)==0:continue
            matrix=np.asarray(ev.matrix_world,dtype=float);world=xyz@matrix[:3,:3].T+matrix[:3,3]
            sample=world[::max(1,len(world)//2000)];h=np.c_[sample,np.ones(len(sample))]
            clip=h@view.T@proj.T;clip=clip[clip[:,3]>1e-6]
            if len(clip):points.append(clip[:,:2]/clip[:,3,None])
        finally:ev.to_mesh_clear()
    if points:
        xy=np.concatenate(points);uv=np.c_[(xy[:,0]+1)/2,(1-xy[:,1])/2]
        lo,hi=np.percentile(uv,[.5,99.5],axis=0)
        rects[binding['instance_id']]=[float(lo[0]),float(lo[1]),float(hi[0]),float(hi[1])]
manifest={'projected_assets':rects,'raster_projection':raster_projection}
'''
