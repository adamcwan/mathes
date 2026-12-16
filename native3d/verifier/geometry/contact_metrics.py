"""Surface contact and stability evidence for static scenes."""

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


VERSION = 'support_stability_v2_mesh_contact'
LIMITATION = ('Finite base samples and a bounding-box centre proxy cannot certify '
              'stability; mass distribution, fasteners, friction and dynamics are unknown.')


def hull(points):
    points = sorted(set(tuple(map(float, p[:2])) for p in points))
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    if len(points) < 3:return points
    lower=[];upper=[]
    for p in points:
        while len(lower)>1 and cross(lower[-2],lower[-1],p)<=1e-12:lower.pop()
        lower.append(p)
    for p in reversed(points):
        while len(upper)>1 and cross(upper[-2],upper[-1],p)<=1e-12:upper.pop()
        upper.append(p)
    return lower[:-1]+upper[:-1]


def signed_margin(point, polygon):
    """Inside-positive distance to convex support boundary; degenerate is unknown."""
    if len(polygon)<3:return None
    p=np.asarray(point[:2],float); distances=[]; signs=[]
    for a,b in zip(polygon,polygon[1:]+polygon[:1]):
        a=np.asarray(a);b=np.asarray(b);v=b-a;length=np.linalg.norm(v)
        if length<1e-10:continue
        delta=p-a;signs.append(float(v[0]*delta[1]-v[1]*delta[0])/length)
        q=a+np.clip(np.dot(p-a,v)/(length*length),0,1)*v
        distances.append(float(np.linalg.norm(p-q)))
    if not distances:return None
    return min(distances)*(1 if min(signs)>=-1e-8 else -1)


def support_candidates(assets, graph, maximum=4):
    """Parenthood nominates hosts, never creates a semantic support relation."""
    declared={};excluded=set()
    for edge in graph.get('relations',[]):
        a,b=edge.get('subject'),edge.get('target');rel=edge.get('relation')
        if rel in ('on','on_top_of','supported_by'):declared.setdefault(a,{})[b]='declared_support'
        elif rel in ('mounted_on','hang','hangs_on','hangs_from','attached_to'):
            excluded.add(a)
    parents={n['instance_id']:n.get('parent_id') for n in graph.get('inventory',[])}
    excluded.update(n['instance_id'] for n in graph.get('inventory',[])
                    if n.get('support_mode') in ('suspended','wall_mounted'))
    rows=[]
    for a,aa in assets.items():
        if aa.get('structural_role') or aa.get('measurement_scope')=='assembly':continue
        if a in excluded and a not in declared:continue
        lo=np.asarray(aa['bbox_min']);hi=np.asarray(aa['bbox_max']);options=[]
        for b,bb in assets.items():
            if a==b or bb.get('measurement_scope')=='assembly':continue
            blo=np.asarray(bb['bbox_min']);bhi=np.asarray(bb['bbox_max'])
            overlap=np.minimum(hi[:2],bhi[:2])-np.maximum(lo[:2],blo[:2])
            source=declared.get(a,{}).get(b) or ('inventory_parent_candidate' if parents.get(a)==b else 'geometric_candidate')
            if source=='geometric_candidate' and (min(overlap)<-1e-4 or blo[2]>lo[2]+.02 or bhi[2]<lo[2]-.08):continue
            options.append((0 if source=='declared_support' else 1 if source=='inventory_parent_candidate' else 2,
                            abs(float(bhi[2]-lo[2])),b,source))
        if options:
            selected=sorted(options)[:maximum]
            rows.append({'subject':a,'targets':[o[2] for o in selected],
                         'identity_targets':[o[2] for o in selected if o[0]<2],
                         'required_support_targets':[o[2] for o in selected if o[0]==0],
                         'support_relation_conflict':a in excluded,
                         'host_sources':{o[2]:o[3] for o in selected}})
    return rows


def measure_support(asset, targets, ray, vertices, until=float('inf'), grid=9):
    """ray(id, origin, direction, distance) -> (hit_xyz, normal_xyz) or None."""
    lo=np.asarray(asset['bbox_min'],float);hi=np.asarray(asset['bbox_max'],float)
    band=min(.03,max(.006,.015*float(hi[2]-lo[2])))
    base=[];basis='lower_mesh_filtered_xy_grid'
    for x in np.linspace(lo[0],hi[0],grid+2)[1:-1]:
        for y in np.linspace(lo[1],hi[1],grid+2)[1:-1]:
            if time.monotonic()>until:return {'status':'unavailable_budget','protocol':VERSION}
            hit=ray(asset['instance_id'],[x,y,lo[2]-.002],[0,0,1],band+.004)
            if hit is not None and hit[0][2]<=lo[2]+band and hit[1][2]<-.3:base.append(list(hit[0]))
    # Thin feet may fall between grid rays. This fallback is not an area ratio.
    if len(base)<4:
        basis='lower_mesh_vertices_not_area_uniform'
        arr=np.asarray(vertices,float).reshape((-1,3));bottom=arr[arr[:,2]<=lo[2]+band]
        if len(bottom)>100:bottom=bottom[np.linspace(0,len(bottom)-1,100,dtype=int)]
        base=bottom.tolist()
    # Remove duplicate surface vertices before coverage calculation.
    base=list({tuple(round(float(v),6) for v in p):p for p in base}.values())
    if len(base)<3:return {'status':'unavailable_base_samples','protocol':VERSION,'base_samples':len(base)}
    covered=0;contacts=[];gaps=[];hosts=set();witnesses=[]
    all_gaps=[];far_or_missing=0;invalid_support=0;completed=0;missing=0
    extended_distance=max(2.,float(hi[2]-lo[2])+.1)
    for point in base:
        if time.monotonic()>until:return {'status':'unavailable_budget','protocol':VERSION,'base_samples':len(base)}
        found=[];extended=[];invalid=False
        for target in targets:
            if time.monotonic()>until:return {'status':'unavailable_budget','protocol':VERSION,'base_samples':len(base)}
            hit=ray(target,[point[0],point[1],point[2]+.006],[0,0,-1],extended_distance)
            if hit is not None:
                gap=float(point[2]-hit[0][2])
                # Even a back-facing first hit far below proves the sampled
                # segment has no nearby triangle. Winding matters for accepting
                # CONTACT, not for discarding a measured empty segment.
                if gap<-.005 or (gap<=.006 and hit[1][2]<.5):invalid=True;continue
                extended.append((gap,target,hit[0]))
                if gap<=.08 and hit[1][2]>=.5:found.append((gap,target,hit[0]))
        completed+=1
        if extended:
            minimum=min(x[0] for x in extended);all_gaps.append(minimum)
            if minimum>.006:far_or_missing+=1
        elif not invalid:missing+=1;far_or_missing+=1
        if invalid:invalid_support+=1
        if not found:
            if len(witnesses)<4:witnesses.append(point)
            continue
        gap,target,hit=min(found,key=lambda x:x[0]);covered+=1;gaps.append(gap);hosts.add(target)
        if abs(gap)<=.006:contacts.append(list(hit))
    polygon=hull(contacts);margin=signed_margin((lo+hi)/2,polygon)
    coverage=covered/len(base);contact_fraction=len(contacts)/len(base)
    risks=[]
    if coverage<.9:risks.append('base_overhang_or_missing_support')
    if contact_fraction<.5:risks.append('limited_near_contact')
    if margin is not None and margin<-.003:risks.append('centre_proxy_outside_support_polygon')
    elif margin is not None and margin<.01:risks.append('small_proxy_support_margin')
    if len(polygon)<3:risks.append('insufficient_contact_polygon')
    return {'protocol':VERSION,'status':'sampled','sampling_basis':basis,'base_samples':len(base),
        'covered_samples':covered,'base_coverage_ratio':coverage,'unsupported_fraction':1-coverage,
        'near_contact_fraction':contact_fraction,'near_contact_tolerance_m':.006,
        'max_search_gap_m':.08,'gap_p95_m':float(np.percentile(gaps,95)) if gaps else None,
        'support_polygon_xy':polygon,'support_polygon_vertices':len(polygon),
        'centre_proxy_xy':((lo+hi)/2)[:2].tolist(),'centre_proxy_basis':'world_bounds_centre_not_mass_centre',
        'centre_proxy_margin_m':margin,'observed_hosts':sorted(hosts),
        'unsupported_witnesses_xyz':witnesses,'risk_flags':risks,
        'assessment':'geometric_risk' if risks else 'no_sampled_risk',
        'completed_base_samples':completed,'far_or_missing_support_samples':far_or_missing,
        'missing_host_hits':missing,'invalid_support_samples':invalid_support,
        'min_sampled_support_gap_m':min(all_gaps) if all_gaps else None,
        'max_sampled_support_gap_m':max(all_gaps) if all_gaps else None,
        'support_search_distance_m':extended_distance,'mesh_clearance_threshold_m':.006,
        'stability_certified':False,'limitation':LIMITATION}


def mesh_support_evidence(row, existing_contact=None):
    """High-confidence sampled noncontact candidate, never a dynamics certificate.

    Requires actual lower-mesh samples, complete ray execution and an explicit
    support relation. Global bounding-box separation is deliberately irrelevant.
    """
    total=row.get('base_samples',0)
    contact=existing_contact or {}
    positive_contact=(contact.get('support_contact_valid') is True and contact.get('gap_m') is not None and
        -.005<=contact['gap_m']<=.006)
    confirmed=(row.get('status')=='sampled' and total>=4 and
        row.get('sampling_basis') in ('lower_mesh_filtered_xy_grid','lower_mesh_vertices_not_area_uniform') and
        bool(row.get('required_support_targets')) and not row.get('support_relation_conflict') and
        row.get('completed_base_samples')==total and row.get('far_or_missing_support_samples')==total and
        row.get('invalid_support_samples',0)==0 and row.get('near_contact_fraction')==0 and not positive_contact)
    fields=('protocol','sampling_basis','base_samples','completed_base_samples','far_or_missing_support_samples',
        'missing_host_hits','invalid_support_samples','min_sampled_support_gap_m','max_sampled_support_gap_m',
        'support_search_distance_m','mesh_clearance_threshold_m','base_coverage_ratio','near_contact_fraction')
    return {**{k:row[k] for k in fields if k in row},'support_absence_confirmed':confirmed,
        'positive_contact_in_other_mesh_samples':positive_contact,
        'support_evidence_scope':'finite_actual_base_mesh_rays_to_required_and_candidate_hosts',
        'limitation':'Complete finite samples support a static noncontact candidate; not exhaustive continuous-mesh proof or proof of falling.'}


def assess_supports(assets, graph, ray, vertices, budget_seconds=4):
    start=time.monotonic();until=start+budget_seconds;rows=[]
    candidates=support_candidates(assets,graph)
    # Explicit supports/parents first; geometric candidates must not exhaust them.
    candidates.sort(key=lambda r:(all(s=='geometric_candidate' for s in r['host_sources'].values()),r['subject']))
    for row in candidates:
        if budget_seconds<=0 or time.monotonic()>=until:result={'status':'unavailable_budget','protocol':VERSION}
        else:
            a=row['subject']
            result=measure_support({**assets[a],'instance_id':a},row['targets'],ray,vertices[a],until)
        rows.append({**row,**result})
    return {'protocol':VERSION,'measurements':rows,'elapsed_seconds':time.monotonic()-start,
            'coverage':{'candidates':len(rows),'sampled':sum(r['status']=='sampled' for r in rows),
                        'unavailable':sum(r['status']!='sampled' for r in rows)},'limitation':LIMITATION}


def issue_objects(row):
    hosts=row.get('identity_targets') or row.get('observed_hosts') or row['targets'][:1]
    return [row['subject']]+sorted(hosts)


def positive_rechecks(probe, history):
    """Only recheck the same sampled-risk predicate; never certify stability."""
    out=[]
    for old in history:
        if old.get('kind')!='physics_support_stability':continue
        for row in probe.get('support_stability',{}).get('measurements',[]):
            if (issue_objects(row)!=old.get('objects') or row.get('status')!='sampled'
                    or row.get('risk_flags') or row.get('sampling_basis')!='lower_mesh_filtered_xy_grid'):continue
            if (row['base_coverage_ratio']>=.99 and row['near_contact_fraction']>=.9
                    and row.get('centre_proxy_margin_m') is not None and row['centre_proxy_margin_m']>=.01):
                out.append({'issue_id':old['issue_id'],'satisfied':True,'evidence_ids':['physics'],
                            'explanation':'Current base grid has no prior sampled support-risk predicate; this is not a dynamic stability certificate.',
                            'measurement':row})
    return out
