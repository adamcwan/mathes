"""Reference-evidence shell comparisons and fixed-shape translation diagnostics."""
from pathlib import Path
import math
import numpy as np
from PIL import Image,ImageDraw
from native3d.verifier.geometry.measurements import match_instances,robust_plane,camera_arrays,project
from native3d.modeling.scene_contract import finding
from native3d.runtime.execution import check_deadline


def wall_angle_findings(planes,assets):
    issues=[];measurements=[]
    walls=[i for i,a in assets.items() if a.get('structural_role')=='wall' and i in planes]
    for j,a in enumerate(walls):
        for b in walls[j+1:]:
            ref=math.degrees(math.acos(np.clip(abs(np.dot(planes[a]['normal'],planes[b]['normal'])),-1,1)))
            actual=math.degrees(math.acos(np.clip(abs(np.dot(assets[a]['plane']['normal'],assets[b]['plane']['normal'])),-1,1)))
            row={'objects':[a,b],'reference_unsigned_angle_deg':ref,'actual_unsigned_angle_deg':actual,'difference_deg':abs(ref-actual),
                 'basis':'relative_unsigned_plane_angle','independent_of_global_rotation_scale_translation':True,
                 'stable':all(planes[i]['angular_stability_deg']<5 and planes[i]['inlier_fraction']>.5 for i in (a,b))}
            measurements.append(row)
            if abs(ref-actual)>8 and row['stable']:
                issues.append(finding('3d_shell_angle',[a,b],'Measured wall-plane angle differs from the reference estimate.',['geometry3d'],.8,
                    identity='wall_angle',measurement=row,evidence_class='relative_plane_fit'))
    return issues,measurements


def angle_rechecks(measurements,history):
    return [{'issue_id':old['issue_id'],'satisfied':True,'explanation':'Current stable relative wall angle is within the same 8-degree threshold.',
             'measurement':row} for old in history if old.get('kind')=='3d_shell_angle'
            for row in measurements if set(row.get('objects',[]))==set(old.get('objects',[])) and row.get('stable') and row['difference_deg']<=8]


def check_geometry(task,probe,reference,folder):
    folder=Path(folder);issues=[];measurements=[];limits=[]
    if reference.get('vggt',{}).get('status')!='completed' or reference.get('detect',{}).get('status')!='completed':
        return {'status':'partial','issues':[],'limitations':['Reference geometry or segmentation unavailable'],'reference_status':{k:v.get('status') for k,v in reference.items() if isinstance(v,dict)}}
    data=np.load(reference['vggt']['geometry_path']);points=data['points_camera'];conf=data['confidence']
    image=Image.open(task['reference_image']).convert('RGB');W,H=image.size
    camera=task['manifest']['cameras'][task['manifest']['active_camera']];m,K=camera_arrays(camera,W,H)
    rotation=m[:3,:3]@np.diag([1,-1,-1]);rpoints=points@rotation.T
    matches=match_instances(task['target_graph'],reference['detect']['detections'],image.size)
    nodes={n['instance_id']:n for n in task['target_graph'].get('inventory',[])}
    clouds={};mask_arrays={}
    for iid,det in matches.items():
        check_deadline()
        mask=np.array(Image.open(det['mask_path']).convert('L'))>0
        bbox=nodes.get(iid,{}).get('reference_bbox_xyxy')
        if bbox:
            yy,xx=np.mgrid[:H,:W];mask&=(xx>=bbox[0]*W)&(xx<bbox[2]*W)&(yy>=bbox[1]*H)&(yy<bbox[3]*H)
        if mask.shape!=conf.shape:continue
        mask&=np.isfinite(conf)&(conf>0)&np.isfinite(points).all(2)
        if mask.sum()<80:continue
        threshold=np.percentile(conf[mask],20);mask&=conf>=threshold
        cloud=rpoints[mask];rng=np.random.default_rng(7)
        if len(cloud)>1800:cloud=cloud[rng.choice(len(cloud),1800,replace=False)]
        clouds[iid]=cloud;mask_arrays[iid]=mask
    raw_planes={i:robust_plane(c) for i,c in clouds.items() if probe['assets'].get(i,{}).get('structural_role')=='wall'}
    raw_planes={i:p for i,p in raw_planes.items() if p is not None}
    angle_issues,angle_measurements=wall_angle_findings(raw_planes,probe['assets'])
    floor_ids=[i for i,a in probe['assets'].items() if a.get('structural_role')=='floor' and i in clouds]
    if not floor_ids:
        return {'status':'partial','issues':angle_issues,'shell_measurements':angle_measurements,'positive_rechecks':angle_rechecks(angle_measurements,task.get('verifier_history',[])),'matched_instances':list(matches),
                'limitations':['No independently localized floor points: metric registration unavailable; relative wall angles are evaluated without a floor gauge.']}
    floor=floor_ids[0];floor_plane=probe['assets'][floor]['plane'];n=np.asarray(floor_plane['normal']);p=np.asarray(floor_plane['point'])
    denom=float(np.median(clouds[floor]@n));numer=float(np.dot(p-m[:3,3],n))
    scale=numer/denom if abs(denom)>1e-8 else -1
    if not .001<scale<10000:return {'status':'partial','issues':angle_issues,'shell_measurements':angle_measurements,'limitations':['Invalid single-scale registration; relative angles remain available.']}
    clouds={i:c*scale+m[:3,3] for i,c in clouds.items()}
    reference_floor=robust_plane(clouds[floor])
    floor_tilt=math.degrees(math.acos(np.clip(abs(np.dot(reference_floor['normal'],n)),-1,1))) if reference_floor else 90.
    focal_ratio=float(K[0,0]/data['K'][0,0])
    registered=floor_tilt<5 and .75<focal_ratio<1.33
    registration={'status':'conditional' if registered else 'unreliable','reference_floor_tilt_deg':floor_tilt,
                  'accepted_to_vggt_focal_ratio':focal_ratio,'absolute_metric_truth':False}
    limits.append('Scale is conditional on the accepted camera and scene floor gauge; it is not independent absolute metric truth.')
    if not registered:limits.append('Camera/VGGT disagreement is too large for reliable metric translations or absolute shell-plane positions. Recalibrate first; wall-to-wall angles remain rotation-invariant evidence.')
    planes={};issues.extend(angle_issues);measurements.extend(angle_measurements)
    for iid,a in probe['assets'].items():
        if not a.get('structural_role') or iid not in clouds:continue
        plane=robust_plane(clouds[iid]);
        if plane is None:continue
        planes[iid]=plane;actual=a['plane'];nr=np.array(plane['normal']);na=np.array(actual['normal'])
        angle=math.degrees(math.acos(np.clip(abs(np.dot(nr,na)),-1,1)))
        distance=abs(float(np.dot(np.array(actual['point'])-plane['point'],nr)))
        row={'instance_id':iid,'structural_role':a['structural_role'],'reference_plane':plane,'actual_plane':actual,
             'normal_error_deg':angle,'plane_distance_m':distance,'position_constrained_by_gauge':iid==floor}
        measurements.append(row)
        stable=plane['inlier_fraction']>.5 and plane['angular_stability_deg']<5
        if iid!=floor and stable and (angle>max(5,2*plane['angular_stability_deg']) or distance>max(.05,3*plane['p95_residual'])):
            candidate=finding('3d_shell',[iid],'Visible reference-plane evidence differs from the current shell.',['geometry3d'],.8 if registered else .35,
                identity='plane',measurement=row,recommendation='Inspect the reference mask/plane measurements; adjust only after checking camera and scale assumptions.')
            if not registered:candidate.update(status='needs_review',severity='info',actionability='diagnostic')
            candidate['evidence_class']='conditional_metric_plane'
            issues.append(candidate)
    proposals=[];draw=ImageDraw.Draw(image)
    for iid,cloud in clouds.items():
        if probe['assets'].get(iid,{}).get('measurement_scope')=='assembly':
            limits.append(iid+': assembly envelope cannot measure an individual member translation');continue
        check_deadline()
        a=probe['assets'].get(iid)
        if not a or a.get('structural_role'):continue
        moving=np.asarray(a['samples']);target=cloud[::max(1,len(cloud)//350)]
        before=None;delta=np.zeros(3)
        edge=next((e for e in task['target_graph'].get('relations',[]) if e['subject']==iid and e['relation'] in ('on','on_top_of','supported_by','mounted_on','hang','against')),None)
        if edge is None:
            parent=nodes.get(iid,{}).get('parent_id');parent_asset=probe['assets'].get(parent,{})
            if parent_asset.get('structural_role')=='floor' or 'rug' in nodes.get(parent,{}).get('category','').lower():
                edge={'subject':iid,'target':parent,'relation':'derived_parent_support','source':'Perception parent hierarchy; horizontal support assumption'}
        support=probe['assets'].get(edge['target']) if edge else None
        for _ in range(6):
            d=target[:,None,:]-(moving[None,:,:]+delta);dist=np.sum(d*d,axis=2);nearest=dist.argmin(1)
            errors=target-moving[nearest]-delta;norm=np.sqrt(dist.min(1));keep=norm<=np.percentile(norm,70)
            if before is None:before=float(np.median(norm))
            step=np.median(errors[keep],axis=0)
            if support is not None:
                normal=np.array(support['plane']['normal']);step-=np.dot(step,normal)*normal
            delta+=step
        d=target[:,None,:]-(moving[None,:,:]+delta);after=float(np.median(np.sqrt(np.sum(d*d,axis=2).min(1))))
        magnitude=float(np.linalg.norm(delta));diag=float(np.linalg.norm(a['dimensions']))
        row={'instance_id':iid,'delta_xyz_m':delta.tolist(),'before_surface_residual_m':before,'after_surface_residual_m':after,
             'support':edge,'orientation_fixed':True,'shape_and_size_fixed':True,'metric_scale_conditional':True,
             'match_score':matches[iid]['match_score'],'reference_samples':len(cloud),'registration_status':registration['status'],
             'recommended_translation_xyz_m':None,
             'actionability':'review' if registered and support is not None else 'diagnostic'}
        proposals.append(row)
        # This is a proposal, not automatic proof. Require substantial residual improvement.
        if magnitude>max(.05,.03*diag) and magnitude<2*max(diag,.1) and after<.7*before and matches[iid]['match_score']>.25:
            if registered and support is not None:row['recommended_translation_xyz_m']=delta.tolist()
            errors=target-moving[np.sum((target[:,None,:]-(moving[None,:,:]+delta))**2,axis=2).argmin(1)]-delta
            rng=np.random.default_rng(7);boot=np.array([np.median(errors[rng.choice(len(errors),len(errors),replace=True)],axis=0) for _ in range(24)])+delta
            row['sampling_interval_xyz_m']=[np.percentile(boot,5,axis=0).tolist(),np.percentile(boot,95,axis=0).tolist()]
            row['interval_limitation']='Conditional sampling sensitivity only; excludes depth, camera, mask and scale biases.'
            candidate=finding('3d_position',[iid],'A translation-only candidate substantially reduces visible reference-surface residual.',['geometry3d'],.65 if registered else .3,
                identity='translation',measurement=row,recommendation='Inspect the crop and candidate; do not change orientation or shape. Confirm camera, support and occlusions before applying.' if registered else 'Do not apply this metric delta: camera/VGGT registration is unreliable. Recalibrate and recheck.')
            candidate.update(status='needs_review',actionability=row['actionability'],evidence_class='conditional_partial_surface_fit')
            if row['actionability']=='diagnostic':candidate['severity']='info'
            issues.append(candidate)
            uv,_,valid=project([a['center'],(np.array(a['center'])+delta).tolist()],camera,W,H)
            if registered and support is not None and valid.all():
                draw.line([tuple(uv[0]),tuple(uv[1])],fill='yellow',width=4);draw.text(tuple(uv[0]),iid,fill='yellow')
            else:
                box=matches[iid]['bbox_xyxy'];draw.rectangle(box,outline='orange',width=2);draw.text(tuple(box[:2]),iid+' diagnostic',fill='orange')
    path=folder/'geometry_regions.png';image.save(path)
    outdoor=task['target_graph'].get('scene',{}).get('scene_type')=='outdoor'
    required={i for i,a in probe['assets'].items() if a.get('structural_role')}
    outdoor_ground_only=outdoor and bool(planes) and required.issubset(planes)
    if outdoor and not any(a.get('structural_role') in ('wall','ceiling') for a in probe['assets'].values()):
        limits.append('Outdoor ground/asset scope: no room walls or ceiling are registered; indoor shell checks are not applicable and facade geometry is not evaluated as a room shell.')
    return {'status':'completed' if len(planes)>1 or outdoor_ground_only else 'partial','issues':issues,'shell_measurements':measurements,'translation_proposals':proposals,
            'coverage':{'scene_type':'outdoor' if outdoor else 'indoor_or_unspecified','registered_structural_planes':len(required),
                        'fitted_structural_planes':len(planes),'room_shell_applicable':not outdoor or any(a.get('structural_role')=='wall' for a in probe['assets'].values())},
            'positive_rechecks':angle_rechecks(angle_measurements,task.get('verifier_history',[])),
            'matched_instances':list(matches),'scale':scale,'scale_basis':floor,'registration':registration,'image_paths':[str(path)],
            'limitations':limits+['Single-view depth is estimated. Unobserved room extents and hidden asset centers are not measured.','Translation fit is restricted and uses visible partial surfaces; uncertainty remains under occlusion.']}
