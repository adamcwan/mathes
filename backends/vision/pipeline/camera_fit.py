"""Shared predicted-room camera evidence. No LLM verdicts or scene edits.

Planes are independently fitted; no rectangular-room or metric-scale assumption.
Extrinsics are conditional on disclosed wall correspondences, not camera GT.
"""
import hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.optimize import linear_sum_assignment
from .evidence_paths import evidence_directory

def unit(v):
    v=np.asarray(v,float);return v/max(np.linalg.norm(v),1e-12)

def fit_plane(points):
    p=np.asarray(points,float).reshape(-1,3);p=p[np.isfinite(p).all(1)]
    p=p[::max(1,len(p)//5000)]
    if len(p)<30:raise ValueError('Too few visible plane points')
    original=p.copy();heldout=p[1::2];p=p[::2]
    for _ in range(4):
        c=np.median(p,axis=0);_,_,v=np.linalg.svd(p-c,full_matrices=False);n=v[-1]
        errors=np.abs((p-c)@n);p=p[errors<=np.percentile(errors,85)]
    if n@c>0:n=-n
    return {'normal_camera':n.tolist(),'point_camera':c.tolist(),
        'offset':float(-n@c),'sample_count':len(original),
        'residual_p50':float(np.median(np.abs((original-c)@n))),
        'heldout_residual_p50':float(np.median(np.abs((heldout-c)@n)))}

def cached_masks(folder):
    """Request-local masks retain their source file; never alias IDs across calls."""
    folder=Path(folder);rows=[]
    for path in [folder/'results.json',*sorted(folder.parent.glob('evidence_*.json'))]:
        if not path.is_file():continue
        for result in json.loads(path.read_text('utf-8')).get('results',[]):
            for r in result.get('masks',[])+result.get('shell_masks',[]):
                if r.get('mask_path') and Path(r['mask_path']).is_file():rows.append({**r,'source_report':str(path)})
    return list({r['mask_path']:r for r in rows}.values())

def surface_role(row):
    # Explicit roles win, including object roles for floor lamps/wall art.
    role=row.get('surface_role')
    if role is not None:return 'floor' if role in ('floor','ground') else role
    label=row.get('label','').strip().lower()
    return label if label in ('floor','wall') else None


def reference_camera(image,geometry_path,masks,out,*,reuse=None):
    start=time.perf_counter();out=Path(out)
    masks=[r for r in masks if surface_role(r) in ('floor','wall')]
    signature={'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'reference_sha256':hashlib.sha256(Path(image).read_bytes()).hexdigest(),
        'geometry_sha256':hashlib.sha256(Path(geometry_path).read_bytes()).hexdigest(),
        'masks':[(r.get('label',''),surface_role(r),str(Path(r['mask_path']).resolve()),
                  hashlib.sha256(Path(r['mask_path']).read_bytes()).hexdigest()) for r in masks]}
    # JSON normalization also makes in-memory tuples comparable to saved rows.
    signature=json.loads(json.dumps(signature))
    key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    if reuse:
        candidate_path=Path(reuse)
        if candidate_path.is_file():
            candidate=json.loads(candidate_path.read_text('utf-8'))
            if (candidate.get('input_signature')==signature and candidate.get('evidence_path')
                    and Path(candidate['evidence_path']).is_file()):
                candidate['cache_path']=str(candidate_path)
                candidate['delivery']={'cache_hit':True,'reused_context':True,'seconds':time.perf_counter()-start}
                return candidate
    # Isolate implicit caches across path owners; explicit reuse is validated above.
    key=hashlib.sha256((key+str(Path(image).resolve())+str(Path(geometry_path).resolve())).encode()).hexdigest()
    dest=evidence_directory(out/key[:24],'reference_camera',key[:24]);dest.mkdir(parents=True,exist_ok=True);path=dest/'camera_reference.json'
    if path.exists():
        result=json.loads(path.read_text('utf-8'))
        if result.get('input_signature')==signature and Path(result['evidence_path']).is_file():
            result['delivery']={'cache_hit':True,'seconds':time.perf_counter()-start};return result
    with np.load(geometry_path) as g:points=g['points_camera'];valid=g['valid_mask'];K=g['K'].astype(float)
    h,w=valid.shape;planes=[];preview=Image.open(image).convert('RGB');draw=ImageDraw.Draw(preview)
    for r in masks:
        mask=np.asarray(Image.open(r['mask_path']).convert('L').resize((w,h),Image.Resampling.NEAREST))>0
        mask &= valid
        try:p=fit_plane(points[mask])
        except ValueError:continue
        yy,xx=np.where(mask);kind=surface_role(r)
        row={**p,'plane_id':f'{kind}_{len(planes)}','kind':kind,'mask_path':r['mask_path'],
             'centroid_uv':[float(xx.mean()/w),float(yy.mean()/h)],'visible_pixels':len(xx)}
        # Alias labels can produce duplicate masks; retain the measured support once.
        if any(q['kind']==kind and np.linalg.norm(np.array(q['centroid_uv'])-row['centroid_uv'])<.01 for q in planes):continue
        planes.append(row);draw.text((int(xx.mean()),int(yy.mean())),row['plane_id'],fill='red')
    floors=[p for p in planes if p['kind']=='floor'];frame=None
    if floors:
        floor=max(floors,key=lambda p:p['visible_pixels']);z=unit(floor['normal_camera']);x=unit(np.array([-1.,0,0])-z*z[0]*-1);y=unit(np.cross(z,x))
        T=np.eye(4);T[:3,:3]=np.stack([x,y,z]);T[2,3]=-z@floor['point_camera']
        frame={'id':'predicted_floor_camera_relative','units':'relative','camera_to_relative':T.tolist()}
    card=dest/'camera_reference.png';preview.thumbnail((768,768));preview.save(card)
    result={'protocol':'room_camera_fit_v1','status':'measured' if frame else 'unavailable',
        'reference_sha256':signature['reference_sha256'],'input_signature':signature,
        'geometry_path':str(geometry_path),'K_pixels':K.tolist(),'image_size_wh':[w,h],
        'horizontal_fov_deg':float(np.degrees(2*np.arctan(w/(2*K[0,0])))),
        'planes':planes,'frame':frame,'evidence_path':str(card),'cache_path':str(path),
        'limitations':['Single-image depth and intrinsics are predictions, not metric ground truth.',
            'Floor-derived frame fixes gravity, not absolute world yaw or camera position.',
            'Wall planes are independently fitted; no 90-degree constraint is imposed.'],
        'delivery':{'cache_hit':False,'seconds':time.perf_counter()-start}}
    path.write_text(json.dumps(result,indent=2),encoding='utf-8');return result

def fit_room_camera(reference,current_planes,current_K,camera_cv_to_world):
    """Normal alignment plus plane-distance least squares; disclose observability."""
    pairs=[]
    for kind in ('floor','wall'):
        a=[p for p in reference['planes'] if p['kind']==kind];b=[p for p in current_planes if p['kind']==kind]
        if not a or not b:continue
        cost=np.array([[np.linalg.norm(np.array(x['centroid_uv'])-y['centroid_uv']) for y in b] for x in a])
        ii,jj=linear_sum_assignment(cost)
        pairs += [(a[i],b[j],float(cost[i,j])) for i,j in zip(ii,jj)]
    if len(pairs)<2:return {'status':'unavailable','reason':'Fewer than two independently visible corresponding planes'}
    A=np.array([a['normal_camera'] for a,b,c in pairs]);B=np.array([b['normal_camera'] for a,b,c in pairs])
    u,_,vt=np.linalg.svd(B.T@A);D=np.eye(3);D[-1,-1]=np.linalg.det(u@vt);Q=u@D@vt
    residual=np.degrees(np.arccos(np.clip(np.sum((A@Q.T)*B,axis=1),-1,1)))
    M=np.array([[a['offset'],*-np.array(b['normal_camera'])] for a,b,c in pairs]);v=np.array([b['offset'] for a,b,c in pairs])
    st,_,rank,singular=np.linalg.lstsq(M,v,rcond=None);transform=None
    if rank==4 and st[0]>0:
        transform=np.eye(4);transform[:3,:3]=Q*st[0];transform[:3,3]=st[1:]
    C=np.array(camera_cv_to_world,float);R=C[:3,:3]@Q
    down=unit(R@np.array([0.,0,1.]));actual=unit(C[:3,:3]@np.array([0.,0,1.]))
    rollpitch=lambda v:float(np.degrees(np.arcsin(np.clip(-v[2],-1,1))))
    return {'status':'measured','comparison_frame':'conditional_predicted_room_fit',
        'rotation_reference_to_current_camera':Q.tolist(),
        'reference_to_current_camera':None if transform is None else transform.tolist(),
        'rotation_difference_deg':float(np.degrees(np.arccos(np.clip((np.trace(Q)-1)/2,-1,1)))),
        'predicted_elevation_deg':rollpitch(down),'current_elevation_deg':rollpitch(actual),
        'elevation_difference_deg':rollpitch(down)-rollpitch(actual),
        'predicted_position_world':None if transform is None else (C[:3,3]+C[:3,:3]@st[1:]).tolist(),
        'current_position_world':C[:3,3].tolist(),
        'position_observable':bool(transform is not None),'plane_distance_system_rank':int(rank),
        'plane_distance_condition_number':float(singular[0]/max(singular[-1],1e-12)),
        'reference_fov_deg':reference['horizontal_fov_deg'],
        'current_fov_deg':float(np.degrees(2*np.arctan(reference['image_size_wh'][0]/(2*current_K[0,0])))),
        'normal_fit_residual_deg':residual.tolist(),
        'correspondences':[{'reference':a['plane_id'],'current':b.get('instance_id'),'centroid_distance':c,
            'reference_residual':a['residual_p50'],'current_residual':b['residual_p50'],
            'reference_heldout_residual':a.get('heldout_residual_p50'),
            'current_heldout_residual':b.get('heldout_residual_p50')} for a,b,c in pairs],
        'limitations':['Wall identity matched by screen centroids within floor/wall classes; reviewer must inspect correspondence image.',
            'Camera/room errors remain coupled; this fit is not an independently established world registration.',
            'Plane fitting residuals are training residuals, not held-out validation. No pose correction is certified.']}

def compare_camera(reference,current_dir,out):
    current_dir=Path(current_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with np.load(current_dir/'current.npz') as g:depth=g['depth'];ids=g['instance_ids']
    meta=json.loads((current_dir/'current.json').read_text('utf-8'));K=np.array(meta['K'],float)
    names=json.loads((current_dir/'instance_names.json').read_text('utf-8'))
    h,w=depth.shape;yy,xx=np.indices((h,w));rays=np.stack([xx+.5,yy+.5,np.ones_like(xx)],-1)@np.linalg.inv(K).T;points=rays*depth[...,None]
    planes=[]
    for key,name in names.items():
        kind='floor' if 'floor' in name else 'wall' if 'wall' in name else None
        if not kind:continue
        mask=(ids==int(key))&np.isfinite(depth)&(depth>0)
        try:p=fit_plane(points[mask])
        except ValueError:continue
        ys,xs=np.where(mask);planes.append({**p,'kind':kind,'instance_id':name,'centroid_uv':[float(xs.mean()/w),float(ys.mean()/h)]})
    # Export metadata is a Blender camera matrix; convert camera axes to OpenCV.
    C=np.array(meta['camera_matrix_world'],float)@np.diag([1,-1,-1,1])
    scaled_K=K.copy();scaled_K[0]*=reference['image_size_wh'][0]/w;scaled_K[1]*=reference['image_size_wh'][1]/h
    result=fit_room_camera(reference,planes,scaled_K,C)
    card=Image.new('RGB',(900,500),'white');draw=ImageDraw.Draw(card)
    draw.text((15,12),'CONDITIONAL room/camera evidence; predictions are not GT',fill='black')
    thumb=Image.open(reference['evidence_path']).convert('RGB');thumb.thumbnail((420,420));card.paste(thumb,(10,45))
    for i,(k,v) in enumerate([(k,result.get(k)) for k in ['rotation_difference_deg','predicted_elevation_deg','current_elevation_deg','reference_fov_deg','current_fov_deg','position_observable']]):
        draw.text((450,60+i*35),k+': '+str(round(v,3) if isinstance(v,float) else v),fill='black')
    for i,r in enumerate(result.get('correspondences',[])):draw.text((450,290+i*25),r['reference']+' -> '+str(r['current']),fill='black')
    path=out/'camera_comparison.png';card.save(path);result['evidence_path']=str(path)
    (out/'camera_comparison.json').write_text(json.dumps(result,indent=2),encoding='utf-8');return result
