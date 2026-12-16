"""Measured constraints, reference plane fits and translation-only proposals."""
from __future__ import annotations
import math,re
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from native3d.modeling.scene_contract import finding,stable_issue
from native3d.verifier.semantic.relations import FACING_TOLERANCE_DEG


def camera_arrays(camera,width=1024,height=1024):
    if 'matrix_world' in camera:
        m=np.asarray(camera['matrix_world'],float)
    else:
        p=np.asarray(camera['position']);f=np.asarray(camera['look_at'])-p;f=f/np.linalg.norm(f)
        right=np.cross(f,camera.get('up',[0,0,1]));right/=np.linalg.norm(right);up=np.cross(right,f)
        m=np.eye(4);m[:3,:3]=np.stack([right,up,-f],axis=1);m[:3,3]=p
    focal=camera.get('lens_mm',50)/camera.get('sensor_width',36)*width
    K=np.array([[focal,0,width*(.5-camera.get('shift_x',0))],[0,focal,height*.5+width*camera.get('shift_y',0)],[0,0,1.]])
    return m,K


def project(points,camera,width=1024,height=1024):
    m,K=camera_arrays(camera,width,height);cv=(np.asarray(points)-m[:3,3])@m[:3,:3]@np.diag([1,-1,-1])
    pix=cv@K.T;valid=cv[:,2]>1e-4
    return pix[:,:2]/np.maximum(pix[:,2,None],1e-8),cv[:,2],valid


def iou(a,b):
    lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);inter=np.prod(np.maximum(hi-lo,0))
    union=np.prod(np.maximum(np.asarray(a[2:])-a[:2],0))+np.prod(np.maximum(np.asarray(b[2:])-b[:2],0))-inter
    return float(inter/max(union,1e-8))


def family(text):
    text=text.lower().replace('_',' ')
    if any(x in text for x in ('chandelier','ceiling light')):return 'chandelier'
    if any(x in text for x in ('frame','wall art','picture')):return 'frame'
    if any(x in text for x in ('crucifix','cross')):return 'cross'
    if any(x in text for x in ('statue','sculpture')):return 'statue'
    if 'rack' in text:return 'wine rack'
    for x in ['ceiling','floor','wall','stool','chair','slot','cabinet','table','rug','carpet','plant','ship','wine rack','frame','statue','chandelier']:
        if x in text:return 'rug' if x=='carpet' else x
    return text


def match_instances(graph,detections,image_size):
    W,H=image_size;edges=[]
    known={x['instance_id'] for x in graph.get('inventory',[])}
    matched={d['target_instance_id']:{**d,'match_score':float(d.get('mask_score',.7)),'localization_source':d.get('localization_source','reference_bbox')} for d in detections if d.get('target_instance_id') in known}
    for node in graph.get('inventory',[]):
        f=family(node.get('category','')+' '+node.get('label',''))
        bbox=node.get('reference_bbox_xyxy')
        for j,d in enumerate(detections):
            if family(d['label'])!=f:continue
            overlap=iou(np.asarray(bbox)*[W,H,W,H],d['bbox_xyxy']) if bbox else 0
            edges.append((overlap+.1*d['score'],node['instance_id'],j,bool(bbox)))
    used={j for j,d in enumerate(detections) if d.get('target_instance_id') in known}
    for score,i,j,localized in sorted(edges,reverse=True):
        if i in matched or j in used:continue
        # Multiple same-class instances require reference localization.
        count=sum(1 for n in graph.get('inventory',[]) if family(n.get('category','')+' '+n.get('label',''))==family(detections[j]['label']))
        if not localized and count>1:continue
        if localized and score<.12:continue
        matched[i]={**detections[j],'match_score':score,'localization_source':'perception_bbox' if localized else 'unique_category'};used.add(j)
    return matched


def robust_plane(points,seed=7):
    points=np.asarray(points,float);points=points[np.isfinite(points).all(1)]
    if len(points)<80:return None
    rng=np.random.default_rng(seed)
    if len(points)>5000:points=points[rng.choice(len(points),5000,replace=False)]
    span=float(np.linalg.norm(np.ptp(points,axis=0)));threshold=max(.003,.008*span);best=None
    for _ in range(160):
        q=points[rng.choice(len(points),3,replace=False)];n=np.cross(q[1]-q[0],q[2]-q[0]);norm=np.linalg.norm(n)
        if norm<1e-9:continue
        n/=norm;mask=np.abs((points-q[0])@n)<threshold
        if best is None or mask.sum()>best.sum():best=mask
    if best is None or best.sum()<80:return None
    p=points[best];center=p.mean(0);_,v=np.linalg.eigh((p-center).T@(p-center));n=v[:,0]
    if np.dot(n,center)>0:n=-n
    residual=np.abs((p-center)@n)
    # Sampling stability is diagnostic, not a calibrated probability.
    normals=[]
    for _ in range(12):
        s=p[rng.choice(len(p),min(len(p),300),replace=True)];c=s.mean(0);_,v=np.linalg.eigh((s-c).T@(s-c));normals.append(v[:,0])
    spread=max(math.degrees(math.acos(np.clip(abs(np.dot(n,x)),-1,1))) for x in normals)
    return {'point':center.tolist(),'normal':n.tolist(),'inlier_fraction':float(best.mean()),'p95_residual':float(np.percentile(residual,95)),
            'angular_stability_deg':spread,'samples':len(p)}


def contact_evidence(row,assets):
    row=dict(row)
    a=assets.get(row['subject'],{});b=assets.get(row['target'],{})
    if 'gap_lower_bound_m' not in row and all(k in a and k in b for k in ('bbox_min','bbox_max')):
        separated=np.maximum(np.maximum(np.array(a['bbox_min'])-b['bbox_max'],np.array(b['bbox_min'])-a['bbox_max']),0)
        row['gap_lower_bound_m']=float(np.linalg.norm(separated))
    return row


def semantic_checks(graph,probe,camera,image_size=(1024,1024),bindings=None,assembly_spatial=False):
    assets=probe['assets'];issues=[];evaluated=[];unsupported=[]
    embedded={x['instance_id'] for x in (bindings or []) if x.get('representation')=='embedded' and x.get('represented_by') in assets}
    for node in graph.get('inventory',[]):
        iid=node['instance_id']
        if iid not in assets and iid not in embedded and node.get('visibility')!='inferred':
            issues.append(finding('semantic_missing',[iid],'No registered scene geometry for a reference instance.',['semantic'],.8,identity='presence'))
    supports={(x['subject'],x['target']):contact_evidence(x,assets) for x in probe.get('supports',[])}
    for edge in graph.get('relations',[]):
        a,b=edge['subject'],edge['target'];rel=edge['relation'].lower().replace(' ','_')
        rel={'hangs_on':'mounted_on','hangs_from':'hang','facing':'faces'}.get(rel,rel)
        if camera is None and (rel in ('left_of','right_of','above','below') or (rel in ('in_front_of','behind') and edge.get('frame') in ('camera_depth','horizontal_camera'))):
            unsupported.append({**edge,'reason':'official_camera_unavailable'});continue
        if a not in assets or b not in assets:unsupported.append({**edge,'reason':'unmapped_geometry'});continue
        if edge.get('confidence',1)<.5:unsupported.append({**edge,'reason':'uncertain_reference_relation'});continue
        aa,bb=assets[a],assets[b];bad=None;measurement={}
        if any(x.get('measurement_scope')=='assembly' for x in (aa,bb)) and not (assembly_spatial and
                rel in ('left_of','right_of','above','below','in_front_of','behind')):
            unsupported.append({**edge,'reason':'assembly envelope is not an individual-member measurement; inspect paired images'});continue
        if rel in ('on','on_top_of','supported_by','hang','mounted_on','against'):
            s=supports.get((a,b));gap=s.get('gap_m') if s else None
            mesh_support=(s or {}).get('mesh_support_evidence',{})
            if rel in ('on','on_top_of','supported_by'):
                intrusion=next((p for p in probe.get('pairs',[]) if {p['a'],p['b']}=={a,b}
                    and p.get('status')=='confirmed' and p.get('penetration_lower_bound_m',0)>.005),None)
                if intrusion:
                    unsupported.append({**edge,'reason':'positive_mesh_intrusion_conflicts_with_support',
                        'measurement':{'penetration_lower_bound_m':intrusion['penetration_lower_bound_m'],'gap_m':gap}});continue
                if s and s.get('support_contact_valid') is not True and not mesh_support.get('support_absence_confirmed'):
                    unsupported.append({**edge,'reason':'no_valid_upward_support_surface','measurement':s});continue
            if mesh_support.get('support_absence_confirmed'):
                bad=True;measurement={'gap_m':gap,'relation':rel,'measurement_basis':'complete_base_mesh_support_rays',
                    **mesh_support}
            elif gap is not None:
                threshold=max(.03,.02*np.linalg.norm(aa['dimensions']))
                lower=s.get('gap_lower_bound_m',0)
                measurement={'gap_m':gap,'relation':rel,'threshold_m':threshold,'gap_lower_bound_m':lower,
                             'measurement_basis':s.get('measurement_basis','finite_contact_samples')}
                if gap<=threshold:bad=False
                elif lower>threshold:bad=True
                else:
                    unsupported.append({**edge,'reason':'sampled separation does not establish absence of contact','measurement':measurement});continue
        elif rel in ('faces','facing','faces_towards','towards'):
            f=aa.get('front_world')
            if f is not None:
                d=np.asarray(bb['center'])-aa['center'];d[2]=0;f=np.array(f,float);f[2]=0
                if np.linalg.norm(d)>1e-5 and np.linalg.norm(f)>1e-5:
                    angle=math.degrees(math.acos(np.clip(np.dot(d,f)/(np.linalg.norm(d)*np.linalg.norm(f)),-1,1)))
                    bad=angle>FACING_TOLERANCE_DEG;measurement={'facing_angle_deg':angle,'threshold_deg':FACING_TOLERANCE_DEG}
        elif rel in ('left_of','right_of','above','below'):
            xy,_,valid=project([aa['center'],bb['center']],camera,*image_size)
            if valid.all():
                delta=xy[0]-xy[1];axis=0 if rel in ('left_of','right_of') else 1
                bad=delta[axis]>(5) if rel in ('left_of','above') else delta[axis]<-5
                measurement={'projected_delta_px':delta.tolist()}
        elif rel=='inside':
            containment=edge.get('containment','unspecified')
            if containment=='full':
                bad=any(aa['bbox_min'][k]<bb['bbox_min'][k]-.03 or aa['bbox_max'][k]>bb['bbox_max'][k]+.03 for k in range(3))
            elif containment=='center':
                bad=any(aa['center'][k]<bb['bbox_min'][k]-.03 or aa['center'][k]>bb['bbox_max'][k]+.03 for k in range(3))
            else:
                unsupported.append({**edge,'reason':'inside needs explicit full/center containment; open racks cannot be checked by full AABB containment'});continue
            measurement={'containment':containment,'proxy':'axis_aligned_bounds'}
        elif rel in ('in_front_of','behind'):
            frame=edge.get('frame','unspecified');centers=np.asarray([aa['center'],bb['center']],float)
            if frame=='camera_depth':
                _,depth,valid=project(centers,camera,*image_size)
                delta=float(depth[0]-depth[1]) if valid.all() else None
                measurement={'camera_depth_delta_m':delta,'frame':frame}
            elif frame=='horizontal_camera':
                # Remove height before projection onto the camera's ground-plane depth.
                m,_=camera_arrays(camera,*image_size);axis=-m[:3,2].copy();axis[2]=0
                delta=float(np.dot(centers[0]-centers[1],axis/np.linalg.norm(axis))) if np.linalg.norm(axis)>1e-5 else None
                measurement={'horizontal_depth_delta_m':delta,'frame':frame}
            elif frame=='object_front' and bb.get('front_world') is not None:
                axis=np.array(bb['front_world'],float);axis[2]=0
                # Subject in front of the target means along the target's semantic front.
                delta=-float(np.dot(centers[0]-centers[1],axis/np.linalg.norm(axis))) if np.linalg.norm(axis)>1e-5 else None
                measurement={'object_front_depth_delta_m':delta,'frame':frame}
            else:
                unsupported.append({**edge,'reason':'ambiguous front/back frame; specify camera_depth, horizontal_camera or evidence-backed object_front'});continue
            if delta is not None:bad=delta>.05 if rel=='in_front_of' else delta<-.05
        elif rel=='meets' and aa.get('structural_role') and bb.get('structural_role'):
            # An angular relation alone does not constrain a finite contact location.
            unsupported.append({**edge,'reason':'finite plane-contact measurement not implemented'});continue
        if bad is None:unsupported.append({**edge,'reason':'no_measurement_or_unsupported_relation'});continue
        measurement.update(relation=rel,subject=a,target=b)
        if aa.get('target_status')=='uncertain' or bb.get('target_status')=='uncertain':
            measurement['identity_uncertain']=True
        if any(x.get('measurement_scope')=='assembly' for x in (aa,bb)):
            measurement.update(measurement_scope='whole_host_centres',
                limitation='Centre order is not independent member pose or image occlusion coverage.')
        evaluated.append({**edge,'satisfied':not bool(bad),'measurement':measurement})
        if bad:issues.append(finding('semantic_relation',[a,b],f'Reference relation {a} {rel} {b} is not satisfied.',['semantic'],min(edge.get('confidence',.7),.9),identity=rel,recommendation='Inspect the reference relation and the registered semantic frame.',measurement=measurement))
    counts=[]
    for constraint in graph.get('count_constraints',[]):
        # Explicitly scoped IDs prevent guessing exact counts from a partial image.
        ids=constraint['instance_ids'];observed=sum(i in assets or i in embedded for i in ids)
        if any(i in assets and assets[i].get('target_status')=='uncertain' for i in ids):
            counts.append({**constraint,'status':'unverified','reason':'uncertain instance identity'});continue
        expected=constraint['expected_count'];mode=constraint.get('mode','exact')
        if mode=='visible':
            counts.append({**constraint,'status':'unverified','reason':'Registered mesh count does not measure occlusion-aware visible count; use paired visual evidence.'});continue
        row={**constraint,'current_count':observed,'satisfied':observed==expected,'status':'evaluated'};counts.append(row)
        if observed!=expected:
            issues.append(finding('semantic_count',ids,f'Explicit {mode} count constraint expects {expected}, registered count is {observed}.',['semantic'],.8,
                identity=constraint['constraint_id'],measurement={'constraint_id':constraint['constraint_id'],'expected_count':expected,'current_count':observed,'mode':mode},
                recommendation='Check reference visibility and instance mapping before adding or deleting geometry.'))
    return {'status':'completed' if evaluated or counts else 'partial','issues':issues,'evaluated_relations':evaluated,'unverified_relations':unsupported,'count_measurements':counts,'embedded_concepts':sorted(embedded),
            'positive_rechecks':[{'issue_id':stable_issue('semantic_missing',[n['instance_id']],'presence'),'satisfied':True,
                'explanation':'Current registered geometry/embedded representation exists for this target instance.'}
                for n in graph.get('inventory',[]) if n['instance_id'] in assets or n['instance_id'] in embedded],
            'coverage':{'graph_relations':len(graph.get('relations',[])),'evaluated':len(evaluated)},'limitations':['Graph omissions are upstream coverage gaps; names alone do not validate identity.']}


def physics_checks(probe):
    issues=[];supports=[contact_evidence(x,probe.get('assets',{})) for x in probe.get('supports',[])]
    for p in probe.get('pairs',[]):
        if p['status']=='confirmed' and p['penetration_lower_bound_m']>.005:
            ids=[p['a'],p['b']]
            issues.append(finding('physics_penetration',ids,'Sampled points lie inside closed parts of another asset.',['physics'],.9,
                identity='penetration',measurement=p,recommendation='Inspect and correct mesh intrusion using contact crops, depth and surface ratio. No support/attachment/containment/assembly relation alone permits penetration; retain uncertain joint contact as an explicit warning.'))
        elif p.get('triangle_hits',0)>0:
            issues.append(finding('physics_surface_intersection',[p['a'],p['b']],
                'Mesh triangles intersect or contact; solid penetration is not established.', ['physics'],.55,
                identity='surface_intersection',measurement=p,status='needs_review',actionability='review',
                recommendation='Inspect local mesh/image evidence. Surface intersections may be intended touching or open-mesh crossing; no relation label settles it.'))
    for s in supports:
        # Wall mounting/hanging does not establish a direct gravity support surface.
        if s.get('relation') not in ('on','on_top_of','supported_by'): continue
        gap=s.get('gap_m')
        mesh_support=s.get('mesh_support_evidence',{})
        intrusion=any({p['a'],p['b']}=={s['subject'],s['target']} and p.get('status')=='confirmed' and p.get('penetration_lower_bound_m',0)>.005 for p in probe.get('pairs',[]))
        mesh_absence=mesh_support.get('support_absence_confirmed') is True and not intrusion
        if mesh_absence or (gap is not None and gap>.03):
            reliable=mesh_absence or s.get('gap_lower_bound_m',0)>.03
            measurement={**s,**mesh_support} if mesh_absence else s
            issues.append(finding('physics_support_gap',[s['subject'],s['target']],
                (f'All {mesh_support.get("base_samples")} valid lower-mesh samples lack required support contact; restore actual mesh support, not the host bounding-box top.' if mesh_absence else
                 f'Confirmed separated bounds; sampled contact gap is {gap:.3f} m.' if reliable else f'Sampled gap {gap:.3f} m needs contact review; unsampled contact may exist.'),['physics'],.95 if mesh_absence else .85 if reliable else .45,
                identity=s['relation'],measurement=measurement,status='open' if reliable else 'needs_review',actionability='repair' if reliable else 'review',
                severity='minor' if mesh_absence and mesh_support.get('min_sampled_support_gap_m') is not None and mesh_support['min_sampled_support_gap_m']<=.03 else 'major',
                **({'evidence_class':'complete_base_mesh_noncontact'} if mesh_absence else {}),
                recommendation='Restore the declared supporting contact using actual local mesh surfaces; preserve dependent assembly transforms. Finite rays are static evidence, not a dynamics or exhaustive continuous-mesh certificate.' if mesh_absence else
                    'Inspect contact region and declared support; sampled nearest distance is an upper bound, separated bounds give a lower bound.'))
    pair_counts={k:sum(p['status']==k for p in probe.get('pairs',[])) for k in ('confirmed','uncertain','broadphase_only')}
    stability=probe.get('support_stability',{})
    for row in stability.get('measurements',[]):
        if row.get('status')!='sampled' or not row.get('risk_flags'):continue
        # One candidate per subject/host set; a centre proxy is not known mass.
        from native3d.verifier.geometry.contact_metrics import issue_objects
        ids=issue_objects(row)
        coverage=row['base_coverage_ratio'];margin=row.get('centre_proxy_margin_m')
        issues.append(finding('physics_support_stability',ids,
            f'Sampled base support {coverage:.0%}; near contact {row["near_contact_fraction"]:.0%}. '
            +(f'Centre-proxy support margin {margin:.3f} m. ' if margin is not None else 'Contact polygon insufficient. ')
            +'Static support risk requires local review; not a proven fall.',
            ['physics'],.7 if coverage<.5 else .55,identity='support_stability',measurement=row,
            status='needs_review',actionability='review',evidence_class='sampled_static_support',
            recommendation='Inspect base overhang and actual supporting surfaces; shift inward or restore support only with image/mesh evidence. '
                'Hierarchy nominates hosts but does not prove support. Mass, fasteners and friction are unknown.'))
    return {'status':'completed','issues':issues,'pairs':probe.get('pairs',[]),'supports':supports,
            'support_stability':stability,
            'coverage':{'pair_states':pair_counts,'interpretation':{'confirmed':'Positive containment witness, not necessarily unintended contact.',
                'uncertain':'Surface overlap without containment proof.','broadphase_only':'Bounds overlap only; no collision established.'},
                'support_stability':stability.get('coverage',{})},
            'scope':'static_mesh_contacts_and_support_risk','limitations':probe.get('limitations',[])+([stability['limitation']] if stability.get('limitation') else [])}
