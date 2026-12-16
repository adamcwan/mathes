"""Bounded physical evidence. No relation is a geometric collision exemption."""
import math
import time
import numpy as np


def uniform_surface_points(vertices,faces,count,seed=7):
    tri=np.asarray(vertices,float)[np.asarray(faces,int)]
    areas=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5
    if not len(areas) or areas.sum()<=1e-12:return np.empty((0,3))
    rng=np.random.default_rng(seed);chosen=tri[rng.choice(len(tri),count,p=areas/areas.sum())]
    u=np.sqrt(rng.random(count));v=rng.random(count)
    return (1-u[:,None])*chosen[:,0]+(u*(1-v))[:,None]*chosen[:,1]+(u*v)[:,None]*chosen[:,2]


def measure_surface(subject,target,points,vertices,closed,inside,nearest,until,tolerance=.005):
    if not closed:return {'subject':subject,'target':target,'status':'unavailable_open_target'}
    depths=[];normal=None;maximum=0.;tested=0
    for point in points:
        if time.monotonic()>until:return {'subject':subject,'target':target,'status':'unavailable_budget','tested_samples':tested}
        depth=0.
        for tree,lo,hi in closed:
            if np.any(point<lo) or np.any(point>hi):continue
            if inside(tree,point):
                hit=nearest(tree,point)
                if hit and hit[3] is not None:
                    depth=max(depth,float(hit[3]))
                    if depth>maximum:maximum=depth;normal=np.asarray(hit[1],float)
        depths.append(depth);tested+=1
    if not tested:return {'subject':subject,'target':target,'status':'unavailable_samples'}
    n=tested;k=sum(d>tolerance for d in depths);p=k/n;z=1.96
    center=(p+z*z/(2*n))/(1+z*z/n);half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    positive=[d for d in depths if d>tolerance]
    extent=float(np.ptp(np.asarray(vertices)@normal)) if normal is not None else None
    return {'subject':subject,'target':target,'status':'sampled','surface_intrusion_ratio_estimate':p,
        'surface_intrusion_ratio_interval':[max(0,center-half),min(1,center+half)],'sample_count':n,'inside_samples':k,
        'sampling_basis':'iid_triangle_area_uniform_surface','tolerance_m':tolerance,
        'depth_p95_inside_estimate_m':float(np.percentile(positive,95)) if positive else 0.,
        'normal_extent_m':extent,'normalized_depth_lower_bound':maximum/extent if extent and extent>1e-8 else None,
        'target_scope':'topologically_closed_parts_only_not_certified_solid',
        'interval_scope':'sampling_error_only_excludes_geometry_or_containment_errors','volume_intrusion_ratio':None}


def preserve_mesh_warnings(decisions,candidates):
    byid={c['issue_id']:c for c in candidates};result=[]
    for raw in decisions:
        row=dict(raw);c=byid.get(row.get('issue_id'),{});m=c.get('measurement',{})
        confirmed=c.get('kind')=='physics_penetration' and m.get('penetration_lower_bound_m',0)>.005 and (m.get('status')=='confirmed' or m.get('witnesses'))
        surface=c.get('kind')=='physics_surface_intersection' and m.get('triangle_hits',0)>0
        stability=c.get('kind')=='physics_support_stability' and m.get('status')=='sampled' and bool(m.get('risk_flags'))
        if stability and row.get('decision')=='reject':
            row.update(decision='uncertain',reason='Sampled support risk remains for local review; relation labels and no penetration do not prove stability. Reviewer: '+str(row.get('reason',''))[:180],
                       mesh_warning_preserved=True)
        elif (confirmed or surface) and row.get('decision')=='reject':
            row.update(decision='uncertain',reason='Mesh intersection remains a warning; no relationship label establishes legal intersection. Reviewer: '+str(row.get('reason',''))[:240],
                       mesh_warning_preserved=True)
        result.append(row)
    return result


def separated_contact_rechecks(probe,history):
    """Positive separation proof, never closure from absent sampled witnesses."""
    out=[];assets=probe.get('assets',{})
    for old in history:
        if old.get('kind') not in ('physics_penetration','physics_surface_intersection') or len(old.get('objects',[]))!=2:continue
        a,b=[assets.get(i,{}) for i in old['objects']]
        def bounds(asset):
            rows=[p for p in asset.get('parts',[]) if 'bbox_min' in p and 'bbox_max' in p]
            return rows or ([asset] if 'bbox_min' in asset else [])
        aa,bb=bounds(a),bounds(b)
        if aa and bb and all(any(max(x['bbox_min'][k]-y['bbox_max'][k],y['bbox_min'][k]-x['bbox_max'][k])>.001 for k in range(3)) for x in aa for y in bb):
            out.append({'issue_id':old['issue_id'],'satisfied':True,'explanation':'Every evaluated mesh-part pair has separated bounds with >1mm clearance.',
                        'evidence_ids':['physics'],'measurement':{'basis':'all_evaluated_part_bounds_separated','objects':old['objects']}})
    return out
