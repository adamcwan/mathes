"""Immutable render evidence and entry point for the parallel verifier."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import shutil

import numpy as np
from native3d.runtime.storage import read,write,digest
from native3d.verifier.reporting.issue_protocol import fingerprint


def official_image(task,engine,folder,config):
    """Exact scene+camera render cache. No reuse merely by version number."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    root=Path(task['run_root']);camera=task['manifest']['cameras'][task['manifest']['active_camera']]
    from native3d.modeling.shared_snapshots import scene_digest
    resolution=int(config.get('resolution',1024));sha=scene_digest(task)
    measure=config.get('measure_components',True)
    approved={}
    if config.get('decomposition_enabled'):
        from native3d.creator.decomposition.scope import approved_instances
        approved=approved_instances(task)
    scope=[approved,digest(Path(__file__).resolve().parents[1] / 'creator/decomposition/scope.py')] if approved else []
    key=fingerprint([sha,camera,resolution,task['asset_bindings'],measure,'official-render-v4',*scope,
                     digest(Path(__file__)),digest(Path(__file__).resolve().parents[1] / 'verifier/geometry/fixed_geometry.py'),
                     digest(Path(__file__).resolve().parents[1] / 'verifier/visual/projection.py')]);cache=root/'state/render_cache'/key
    receipt=read(cache/'receipt.json');image=cache/'current.png'
    if not measure and not receipt:
        # A previous full check already rendered these exact pixels. Reuse its
        # pixel evidence for an ancestor; do not repeat component measurements.
        richer_key=fingerprint([sha,camera,resolution,task['asset_bindings'],True,'official-render-v4',*scope,
                                digest(Path(__file__)),digest(Path(__file__).resolve().parents[1] / 'verifier/geometry/fixed_geometry.py'),
                                digest(Path(__file__).resolve().parents[1] / 'verifier/visual/projection.py')])
        richer=root/'state/render_cache'/richer_key
        if (richer/'receipt.json').is_file():
            cache=richer;receipt=read(cache/'receipt.json');image=cache/'current.png'
    if not config.get('force_render') and receipt and image.is_file() and digest(image)==receipt.get('sha256'):
        target=folder/'current.png';shutil.copy2(image,target)
        if receipt.get('projected_assets') is not None:write(folder/'render_bounds.json',receipt['projected_assets'])
        if receipt.get('raster_projection'):write(folder/'render_projection.json',receipt['raster_projection'])
        if measure:write(folder/'component_checks.json',receipt.get('component_checks',{}))
        return {'path':str(target),'cache_hit':True,'scene_sha256':sha,'resolution':resolution,'component_gaps':receipt.get('component_gaps',{})}
    target=folder/'current.png';bounds={};components={};checks={};raster_projection=None
    if hasattr(engine,'_run') and measure:
        from native3d.modeling.blender import RENDER
        from native3d.verifier.visual.projection import BLENDER_RASTER_PROJECTION
        extra='''
import numpy as np,sys
sys.path.insert(0,spec['project_root'])
from native3d.verifier.geometry.fixed_geometry import inspect_components,component_summary
from mathutils import Vector
from mathutils.bvhtree import BVHTree
''' + BLENDER_RASTER_PROJECTION + '''
def nearest_factory(vertices, triangles):
    tree=BVHTree.FromPolygons(vertices.tolist(),triangles.tolist(),all_triangles=True)
    return lambda p:tree.find_nearest(Vector(p))[3]
rects={};connections={};checks={}
for binding in spec.get('bindings',[]):
    points=[];triangle_parts=[];connectors=set()
    members=frozenset()
    receipt=spec.get('decompositions',{}).get(binding['instance_id'])
    if receipt:
        from native3d.creator.decomposition.scope import assembly_members
        members=assembly_members(binding,bpy.data.objects,receipt)
    rebuilt=bool(members) and len(members)==receipt['count']
    assembly=bool(members) and not rebuilt and not (set(binding['objects']) - members - {receipt['root']})
    for name in binding.get('objects',[]):
        obj=bpy.data.objects.get(name)
        if obj is None or obj.type not in ('MESH','CURVE','SURFACE','FONT') or obj.hide_render:continue
        ev=obj.evaluated_get(deps);mesh=ev.to_mesh()
        try:
            xyz=np.empty(len(mesh.vertices)*3,dtype=float);mesh.vertices.foreach_get('co',xyz);xyz=xyz.reshape(-1,3)
            if len(xyz)==0:continue
            matrix=np.asarray(ev.matrix_world,dtype=float);world=xyz@matrix[:3,:3].T+matrix[:3,3]
            # Keep the entire projection. Only the new support and edits
            # participate in internal component checks after a rebuild.
            if not assembly and not (rebuilt and name in members):
                mesh.calc_loop_triangles()
                indices=np.empty((len(mesh.loop_triangles),3),dtype=np.int32)
                mesh.loop_triangles.foreach_get('vertices',indices.ravel())
                triangle_parts.append((name,world,indices))
            if obj.type!='MESH':
                connectors.add(name)
                continue
            sample=world[::max(1,len(world)//2000)]
            h=np.c_[sample,np.ones(len(sample))]
            clip=h@view.T@proj.T
            clip=clip[clip[:,3]>1e-6]
            if len(clip):points.append(clip[:,:2]/clip[:,3,None])
        finally:ev.to_mesh_clear()
    if points:
        xy=np.concatenate(points);uv=np.c_[(xy[:,0]+1)/2,(1-xy[:,1])/2]
        lo,hi=np.percentile(uv,[.5,99.5],axis=0)
        rects[binding['instance_id']]=[float(lo[0]),float(lo[1]),float(hi[0]),float(hi[1])]
        if binding.get('structural_role') not in ('floor','wall','ceiling','shell'):
            iid=binding['instance_id']
            if assembly:
                checks[iid]={'state':'assembly_parts_exempt'}
                continue
            check=inspect_components(triangle_parts,nearest_factory=nearest_factory,connectors=connectors,
                                     assembly_members=members)
            if members:
                check['exempt_members']=sorted(members)
                if rebuilt:check['support_replaced']=True
            checks[iid]=check
            gap=component_summary(check)
            if gap:
                gap['assembly_scope']=binding.get('measurement_scope')=='assembly' or binding.get('representation') in ('composite','host_with_attached_props')
                connections[iid]=gap
manifest={'projected_assets':rects,'component_gaps':connections,'component_checks':checks,'raster_projection':raster_projection}
'''
        render_code=RENDER
        if config.get('pipeline')=='parallel_v1':
            render_code="bpy.context.scene.render.threads_mode='FIXED'\nbpy.context.scene.render.threads=8\n"+RENDER
        rendered=engine._run(task['target'],folder,render_code+extra,{'camera':camera,'image':str(target),'resolution':resolution,'bindings':task['asset_bindings'],**({'decompositions':approved} if approved else {}),'project_root':str(Path(__file__).resolve().parents[2])})
        bounds=rendered.get('projected_assets',{});components=rendered.get('component_gaps',{});write(folder/'render_bounds.json',bounds)
        checks=rendered.get('component_checks',{});write(folder/'component_checks.json',checks)
        raster_projection=rendered.get('raster_projection')
        if raster_projection:write(folder/'render_projection.json',raster_projection)
    else:engine.render(task['target'],target,camera,resolution=resolution)
    cache.mkdir(parents=True,exist_ok=True);shutil.copy2(target,image)
    write(cache/'receipt.json',{'sha256':digest(image),'scene_sha256':sha,'camera':camera,'resolution':resolution,'projected_assets':bounds,'component_gaps':components,'component_checks':checks,'raster_projection':raster_projection})
    return {'path':str(target),'cache_hit':False,'scene_sha256':sha,'resolution':resolution,'component_gaps':components}


def normalized_probe(probe,graph):
    """Recover explicit structural identity without changing mesh geometry."""
    result=deepcopy(probe);nodes={x['instance_id']:x for x in graph.get('inventory',[])};changes=[]
    for iid,a in result.get('assets',{}).items():
        n=nodes.get(iid,{})
        if a.get('structural_role')=='shell' and n.get('role')=='shell' and n.get('category') in ('floor','wall','ceiling'):
            a['structural_role']=n['category'];changes.append({'instance_id':iid,'from':'shell','to':n['category']})
        # Only an already established instance ID may supply missing structure
        # metadata. Never match labels or treat an entire room shell as a floor.
        aliases={'floor':'floor','ground':'floor','ground plane':'floor','wall':'wall','ceiling':'ceiling'}
        role=aliases.get(str(n.get('category','')).lower())
        normal=(a.get('plane') or {}).get('normal');valid=False
        if normal and len(normal)==3:
            vector=np.asarray(normal,dtype=float);length=float(np.linalg.norm(vector))
            if np.isfinite(vector).all() and length>1e-8:
                vertical=abs(float(vector[2]))/length
                valid=vertical>.9 if role in ('floor','ceiling') else vertical<.5 if role=='wall' else False
        if a.get('structural_role') in (None,'shell') and role and valid and a.get('samples'):
            before=a.get('structural_role');a['structural_role']=role
            changes.append({'instance_id':iid,'from':before,'to':role,
                'basis':'exact_reference_instance_id_and_actual_mesh_plane'})
    result['structural_normalizations']=changes
    return result


def verify_fixed(specialists, task, engine):
    if specialists.config.get('verification', {}).get('pipeline') != 'parallel_v1':
        raise ValueError("Expected the parallel_v1 verifier. Use configs/deployed_codex_compact.json")
    from native3d.verifier.pipeline import verify
    return verify(specialists, task, engine)
