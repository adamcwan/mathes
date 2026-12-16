"""One evaluated-mesh probe shared by semantic, physical and 3D checks."""
from pathlib import Path

EXTRACT = r'''
import numpy as np,sys,time
sys.path.insert(0,spec['project_root'])
from native3d.verifier.geometry.contact_metrics import uniform_surface_points,measure_surface
from native3d.verifier.geometry.contact_metrics import assess_supports,mesh_support_evidence
# support_stability_v2_mesh_contact_6mm_contact_union: invalidate old probe cache semantics.
from collections import Counter
from mathutils import Vector
from mathutils.bvhtree import BVHTree
deps=bpy.context.evaluated_depsgraph_get()
assets={};trees={};closed_parts={};sample_points={};uniform_points={};world_vertices={};world_faces={}
metric_used=0.;metric_budget=float(spec.get('contact_metrics',{}).get('budget_seconds',0))
metric_count=int(spec.get('contact_metrics',{}).get('samples',128))
extract_started=time.perf_counter()
for binding in spec['bindings']:
    iid=binding['instance_id'];verts=[];faces=[];area_points=[];area_weights=[];parts=[];closed=[]
    for name in binding['objects']:
        obj=bpy.data.objects.get(name)
        if obj is None or obj.hide_render or obj.type not in ('MESH','CURVE','SURFACE','FONT'):continue
        ev=obj.evaluated_get(deps);me=ev.to_mesh()
        if me is None:continue
        me.calc_loop_triangles()
        vs=[ev.matrix_world@v.co for v in me.vertices];fs=[tuple(t.vertices) for t in me.loop_triangles]
        if not vs or not fs:ev.to_mesh_clear();continue
        offset=len(verts);verts.extend(vs);faces.extend([tuple(k+offset for k in f) for f in fs])
        edges=Counter(tuple(sorted(e)) for f in fs for e in ((f[0],f[1]),(f[1],f[2]),(f[2],f[0])))
        is_closed=bool(edges) and all(v==2 for v in edges.values())
        if is_closed:
            va=np.asarray(vs);closed.append((BVHTree.FromPolygons(vs,fs,all_triangles=True),va.min(0),va.max(0)))
        for f in fs:
            a,b,c=[vs[k] for k in f];area=(b-a).cross(c-a).length*.5
            if area>1e-12:area_points.append(list((a+b+c)/3));area_weights.append(area)
        va=np.asarray(vs)
        parts.append({'name':name,'vertices':len(vs),'triangles':len(fs),'closed':is_closed,'bbox_min':va.min(0).tolist(),'bbox_max':va.max(0).tolist()})
        ev.to_mesh_clear()
    if not verts or not faces:continue
    arr=np.asarray(verts);lo=arr.min(0);hi=arr.max(0)
    rng=np.random.default_rng(7);pp=np.asarray(area_points);ww=np.asarray(area_weights)
    if len(pp)>600:pp=pp[rng.choice(len(pp),600,replace=False,p=ww/ww.sum())]
    center=pp.mean(0);cov=(pp-center).T@(pp-center);eig,basis=np.linalg.eigh(cov);normal=basis[:,0]
    plane_error=np.abs((pp-center)@normal)
    bottom=arr[arr[:,2]<=lo[2]+.002]
    if len(bottom)>80:bottom=bottom[np.linspace(0,len(bottom)-1,80,dtype=int)]
    front=binding.get('front_world')
    if binding.get('front_local') is not None:
        anchor=bpy.data.objects.get(binding.get('front_object',''))
        direction=anchor.matrix_world.to_3x3()@Vector(binding['front_local']) if anchor else None
        front=list(direction.normalized()) if direction is not None and direction.length>1e-8 else None
    assets[iid]={'bbox_min':lo.tolist(),'bbox_max':hi.tolist(),'center':((lo+hi)/2).tolist(),'target_status':binding.get('target_status','matched'),'measurement_scope':binding.get('measurement_scope','instance'),
        'dimensions':(hi-lo).tolist(),'bottom_center':np.asarray([(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]]).tolist(),
        'samples':pp.tolist(),'bottom_samples':bottom.tolist(),'parts':parts,'structural_role':binding.get('structural_role'),
        'front_world':front,'front_evidence':binding.get('front_evidence',''),
        'plane':{'point':center.tolist(),'normal':normal.tolist(),'p95_residual':float(np.percentile(plane_error,95))},
        'closed_parts':len(closed),'part_count':len(parts)}
    trees[iid]=BVHTree.FromPolygons(verts,faces,all_triangles=True);closed_parts[iid]=closed
    world_vertices[iid]=arr
    world_faces[iid]=np.asarray(faces,dtype=int)
    if metric_budget>0:uniform_points[iid]=uniform_surface_points(arr,faces,metric_count)
    vi=np.linspace(0,len(arr)-1,min(40,len(arr)),dtype=int)
    pi=np.linspace(0,len(pp)-1,min(40,len(pp)),dtype=int)
    sample_points[iid]=np.vstack((arr[vi],pp[pi]))

'''

CONTACTS = r'''
extract_seconds=time.perf_counter()-extract_started
contact_started=time.perf_counter()
def inside(tree,p):
    votes=0
    for direction in (Vector((.939,.213,.270)).normalized(),Vector((.173,.957,.232)).normalized(),Vector((.239,.181,.954)).normalized()):
        origin=Vector(p);hits=0
        for _ in range(80):
            hit,n,idx,dist=tree.ray_cast(origin,direction,10000)
            if hit is None:break
            hits+=1;origin=hit+direction*1e-5
        votes+=hits%2
    return votes>=2

def _clip_edge_mid(p0,p1,lo,hi):
    d=p1-p0;t0,t1=0.,1.
    for k in range(3):
        if abs(d[k])<1e-12:
            if p0[k]<lo[k] or p0[k]>hi[k]:return None
        else:
            a,b=(lo[k]-p0[k])/d[k],(hi[k]-p0[k])/d[k]
            if a>b:a,b=b,a
            t0=max(t0,a);t1=min(t1,b)
            if t0>t1:return None
    return p0+0.5*(t0+t1)*d

facts=spec.get('facts') or {}
targets=set(facts.get('targets',[]))
contact_pairs={tuple(sorted(pair)) for pair in facts.get('contact_pairs',[])}
pairs=[];names=list(trees) if facts.get('collision',spec.get('include_physics',True)) or contact_pairs else []
for i,a in enumerate(names):
    aa=assets[a]
    for b in names[i+1:]:
        if targets and not targets.intersection((a,b)):continue
        if not facts.get('collision',True) and tuple(sorted((a,b))) not in contact_pairs:continue
        bb=assets[b]
        if aa.get('structural_role') and bb.get('structural_role') and not spec.get('contact_metrics',{}).get('warn_structural_contacts'):continue
        overlap=[min(aa['bbox_max'][k],bb['bbox_max'][k])-max(aa['bbox_min'][k],bb['bbox_min'][k]) for k in range(3)]
        if min(overlap)<-1e-4:continue
        hits=trees[a].overlap(trees[b]);witnesses=[];depth=0.
        for side,(subject,target) in enumerate(((a,b),(b,a))):
            # Surface intersections without an interior witness get a localized
            # hit-triangle pass before the global surface samples. Open target
            # parts still cannot prove containment.
            local_pts=[]
            if hits and closed_parts[target]:
                wf=world_faces[subject];wv=world_vertices[subject]
                fidx=sorted({h[side] for h in hits if 0<=h[side]<len(wf)})
                if len(fidx)>48:fidx=[fidx[j] for j in np.linspace(0,len(fidx)-1,48,dtype=int)]
                if fidx:
                    tri=wv[wf[fidx]]
                    vpts=tri.reshape(-1,3);cpts=tri.mean(axis=1)
                    hlo=vpts.min(axis=0)-0.02;hhi=vpts.max(axis=0)+0.02
                    in_box=wv[np.all((wv>=hlo)&(wv<=hhi),axis=1)]
                    if len(in_box)>64:in_box=in_box[np.linspace(0,len(in_box)-1,64,dtype=int)]
                    if len(vpts)>64:vpts=vpts[np.linspace(0,len(vpts)-1,64,dtype=int)]
                    edge_pts=[]
                    for _,blo,bhi in closed_parts[target]:
                        for t in tri:
                            for u,v in ((0,1),(1,2),(2,0)):
                                m=_clip_edge_mid(t[u],t[v],blo,bhi)
                                if m is not None:edge_pts.append(m)
                            if len(edge_pts)>=64:break
                        if len(edge_pts)>=64:break
                    local_pts=list(in_box)+edge_pts+list(vpts)+list(cpts)
            coarse=sample_points[subject]
            dense=np.asarray(assets[subject]['samples']) if hits and closed_parts[target] else []
            for point in local_pts+list(coarse)+list(dense):
                for tree,blo,bhi in closed_parts[target]:
                    if np.any(point<blo) or np.any(point>bhi):continue
                    if inside(tree,point):
                        near=tree.find_nearest(Vector(point))
                        if near and near[3]>0.003:
                            depth=max(depth,float(near[3]));witnesses.append({'subject':subject,'inside':target,'point':point.tolist(),'depth_lower_bound_m':float(near[3])});break
                if len(witnesses)>=8:break
        pairs.append({'a':a,'b':b,'triangle_hits':len(hits),'penetration_lower_bound_m':depth,'witnesses':witnesses,'contact_metrics':[],
                      'adaptive_surface_pass':bool(hits and (closed_parts[a] or closed_parts[b])),
                      'status':'confirmed' if witnesses else ('uncertain' if hits else 'broadphase_only')})
penetration_seconds=time.perf_counter()-contact_started
surface_started=time.perf_counter()
# Isolated Creator acceptance does not inspect imported assemblies' scene contact.
# Allocate bounded extra measurements there first; this is not a verdict/rank bias.
imported={r['instance_id'] for r in spec['bindings'] if r.get('source_asset_id')}
metric_pairs=[p for p in pairs if p['triangle_hits'] or p['witnesses']]
metric_pairs.sort(key=lambda p:(not bool(imported.intersection((p['a'],p['b']))),-p['penetration_lower_bound_m']))
if metric_budget>0:
    for pair in metric_pairs:
        a,b=pair['a'],pair['b']
        for subject,target in ((a,b),(b,a)):
            started=time.monotonic()
            pair['contact_metrics'].append(measure_surface(subject,target,uniform_points[subject],world_vertices[subject],closed_parts[target],inside,
                lambda tree,p:tree.find_nearest(Vector(p)),time.monotonic()+max(0,metric_budget-metric_used)))
            metric_used+=time.monotonic()-started
surface_seconds=time.perf_counter()-surface_started
support_started=time.perf_counter()
supports=[]
for edge in (spec.get('relations',[]) if facts.get('support',spec.get('include_physics',True)) else []):
    if targets and not targets.intersection((edge['subject'],edge['target'])):continue
    a=edge.get('subject');b=edge.get('target');rel=edge.get('relation','')
    rel={'hangs_on':'mounted_on','hangs_from':'hang','attached_to':'against'}.get(rel,rel)
    if a not in assets or b not in assets or rel not in ('on','on_top_of','supported_by','inside','hang','mounted_on','against'):continue
    aa=assets[a];bb=assets[b]
    if rel in ('on','on_top_of','supported_by'):
        bottom=np.asarray(aa['bottom_samples'])
        gaps=[];rejected_normals=0;negative_gaps=0
        for point in bottom:
            origin=Vector(point)+Vector((0,0,.02));hit,n,idx,dist=trees[b].ray_cast(origin,Vector((0,0,-1)),100)
            if hit is not None:
                signed=float(point[2]-hit.z)
                if n is None or n.z<.5:rejected_normals+=1;continue
                if signed<-.005:negative_gaps+=1;continue
                gaps.append(max(0.,signed))
        gap=min(gaps) if gaps else None
    else:
        distances=[trees[b].find_nearest(Vector(p)) for p in aa['samples'][::10]]
        gap=min((float(x[3]) for x in distances if x and x[3] is not None),default=None)
    separated=np.maximum(np.maximum(np.asarray(aa['bbox_min'])-bb['bbox_max'],np.asarray(bb['bbox_min'])-aa['bbox_max']),0)
    lower=float(np.linalg.norm(separated))
    supports.append({'subject':a,'target':b,'relation':rel,'gap_m':gap,'gap_lower_bound_m':lower,
                     'measurement_basis':'bottom_rays' if rel in ('on','on_top_of','supported_by') else 'sampled_nearest_surface',
                     **({'support_contact_valid':bool(gaps),'accepted_top_face_hits':len(gaps),
                         'rejected_downward_or_side_hits':rejected_normals,'negative_gap_hits':negative_gaps}
                        if rel in ('on','on_top_of','supported_by') else {}),
                     'distance_bound_note':'Sampled gap is an upper bound on closest contact; separated AABBs supply a conservative lower bound.'})
def support_ray(iid,origin,direction,distance):
    hit,n,idx,dist=trees[iid].ray_cast(Vector(origin),Vector(direction),distance)
    return (list(hit),list(n)) if hit is not None else None
stability=(assess_supports(assets,{'inventory':spec.get('inventory',[]),'relations':spec.get('relations',[])},support_ray,world_vertices,
           budget_seconds=float(spec.get('contact_metrics',{}).get('support_budget_seconds',4)))
           if facts.get('stability',spec.get('include_physics',True)) else {'measurements':[],'coverage':{'candidates':0,'sampled':0,'unavailable':0}})
manifest={'status':'completed','assets':assets,'pairs':pairs,'supports':supports,'support_stability':stability,
          'limitations':['Finite sampled containment witnesses give a penetration lower bound, not an exact intersection volume.','No witness is not proof of no penetration. Open parts retain uncertainty.','Static contacts do not establish dynamic stability.']}
manifest['timings']={'extract_bvh_samples_seconds':extract_seconds,'penetration_seconds':penetration_seconds,'surface_metrics_seconds':surface_seconds,'support_checks_seconds':time.perf_counter()-support_started}
for support in supports:
    if support['relation'] not in ('on','on_top_of','supported_by'):continue
    row=next((r for r in stability.get('measurements',[]) if r['subject']==support['subject'] and support['target'] in r.get('required_support_targets',[])),None)
    if row is not None:support['mesh_support_evidence']=mesh_support_evidence(row,support)
'''


EXTRACT_CACHED = EXTRACT.replace("from collections import Counter", "from collections import Counter\nfrom native3d.verifier.geometry.mesh_preprocess_cache import world_data\nmesh_memory={}\nmesh_cache_stats={'hits':0,'misses':0,'memory_hits':0,'evaluated':0,'errors':0}")
_OLD_PART = EXTRACT[EXTRACT.index('        ev=obj.evaluated_get(deps)'):EXTRACT.index('    if not verts or not faces:continue')]
_CACHED_PART = r'''
        prepared=world_data(obj,deps,spec['mesh_cache'],mesh_memory)
        if prepared is None:continue
        info=prepared['cache'];mesh_cache_stats['hits' if info['hit'] else 'misses']+=1
        mesh_cache_stats['memory_hits']+=int(info['memory_hit']);mesh_cache_stats['evaluated']+=int(info['evaluated'])
        mesh_cache_stats['errors']+=int(bool(info.get('cache_error')))
        vs=prepared['vertices'];fs=prepared['faces']
        if not len(vs) or not len(fs):continue
        offset=len(verts);verts.extend(vs);faces.extend(fs+offset)
        is_closed=prepared['closed']
        if is_closed:closed.append((BVHTree.FromPolygons(vs,fs,all_triangles=True),vs.min(0),vs.max(0)))
        area_points.extend(prepared['centers']);area_weights.extend(prepared['areas'])
        parts.append({'name':name,'vertices':len(vs),'triangles':len(fs),'closed':is_closed,'bbox_min':vs.min(0).tolist(),'bbox_max':vs.max(0).tolist()})
'''
EXTRACT_CACHED = EXTRACT_CACHED.replace(_OLD_PART, _CACHED_PART)
PROBE = EXTRACT + CONTACTS
PROBE_CACHED = EXTRACT_CACHED + CONTACTS + "\nmanifest['local_mesh_cache']=mesh_cache_stats\n"


def probe(engine, source, folder, bindings, graph, include_physics=True,contact_metrics=None,mesh_cache=None,facts=None):
    enabled=bool(mesh_cache and mesh_cache.get('enabled') and mesh_cache.get('root'))
    code=PROBE_CACHED if enabled else PROBE
    if enabled and mesh_cache.get('parallel', False):
        from .parallel_mesh import extraction_source
        code=extraction_source(EXTRACT_CACHED)+CONTACTS+"\nmanifest['local_mesh_cache']=mesh_cache_stats\nmanifest['timings']['parallel']=parallel_timings\n"
    return engine._run(Path(source),Path(folder),code,{'bindings':bindings,'relations':graph.get('relations',[]),'inventory':graph.get('inventory',[]),'include_physics':include_physics,**({'facts':facts} if facts is not None else {}),
        'project_root':str(Path(__file__).resolve().parents[3]),'contact_metrics':contact_metrics or {},'mesh_cache':mesh_cache or {}},timeout=600)
