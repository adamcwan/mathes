"""Fixed-anchor real diner comparison, with held-out rear geometry.

The visible floor, left window-wall and manually corresponding foreground
tabletop edges establish the gauge. No rear points, whole-room ICP or per-asset fit are used.
Manual image annotations are disclosed; results are diagnostics, not pose GT.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree


def rect(shape,box):
    h,w=shape;m=np.zeros(shape,bool);x0,y0,x1,y1=box
    m[int(y0*h):int(y1*h),int(x0*w):int(x1*w)]=True;return m


def plane(p):
    p=p[np.isfinite(p).all(1)][::max(1,len(p)//6000)]
    if len(p)<50:raise ValueError('Insufficient floor points')
    for _ in range(4):
        c=np.median(p,axis=0);_,_,v=np.linalg.svd(p-c,full_matrices=False);n=v[-1]
        e=np.abs((p-c)@n);p=p[e<=np.percentile(e,85)]
    if n@[0,-1,0]<0:n=-n
    return n,c,float(np.median(np.abs((p-c)@n)))


def sample(points,xy):
    h,w=points.shape[:2];x,y=int(xy[0]*w),int(xy[1]*h)
    p=points[max(0,y-1):y+2,max(0,x-1):x+2].reshape(-1,3)
    return np.nanmedian(p,axis=0)


def compare_registered(ref_path,current_dir,reference_image,out,profile):
    total_started=time.perf_counter()
    times={};tick=time.perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ref=np.load(ref_path);rp=ref['points_camera'];rd=ref['depth'];valid=ref['valid_mask']
    current_dir=Path(current_dir);current=np.load(current_dir/'current.npz');cd=current['depth'];ids=current['instance_ids']
    metadata=json.loads((current_dir/'current.json').read_text());Kc=np.array(metadata['K'])
    names=json.loads((current_dir/'instance_names.json').read_text())
    yy,xx=np.indices(cd.shape);rays=np.stack([xx+.5,yy+.5,np.ones_like(xx)],-1)@np.linalg.inv(Kc).T
    cp=rays*cd[...,None];times['load_and_backprojection_seconds']=time.perf_counter()-tick
    tick=time.perf_counter()
    floorid=next(int(i) for i,n in names.items() if n==profile['floor_asset_id'])
    nr,pr,er=plane(rp[valid&rect(rd.shape,profile['floor_box'])])
    nc,pc,ec=plane(cp[(ids==floorid)&np.isfinite(cd)])
    wall_ids=[int(i) for i,n in names.items() if n in profile['wall_asset_ids']]
    nwallc,pwallc,ewallc=plane(cp[np.isin(ids,wall_ids)&np.isfinite(cd)])
    if nwallc@pwallc>0:nwallc=-nwallc
    # These inset left/right tabletop samples were selected from the two RGBs,
    # before examining depth residuals. Two nearby selections test sensitivity.
    # Current instance IDs were checked: all four pixels are tabletop rather
    # than the occluding chair/car booth/condiments at the upper table edge.
    tests=[(a['id'],a['reference_points'],a['current_points']) for a in profile['anchors']]
    prepared=[]
    for label,re,ce in tests:
        wall_box=next(a['wall_box'] for a in profile['anchors'] if a['id']==label)
        nwallr,pwallr,ewallr=plane(rp[valid&rect(rd.shape,wall_box)])
        if nwallr@pwallr>0:nwallr=-nwallr
        ra,rb=[sample(rp,p) for p in re];ca,cb=[sample(cp,p) for p in ce]
        # Circular tabletop edges determine scale, not world yaw. Use the
        # independently visible left window-wall normal to constrain yaw.
        dr=rb-ra;dr-=dr@nr*nr;lr=np.linalg.norm(dr)
        dc=cb-ca;dc-=dc@nc*nc;lc=np.linalg.norm(dc)
        xr=nwallr-nwallr@nr*nr;xr/=np.linalg.norm(xr)
        xc=nwallc-nwallc@nc*nc;xc/=np.linalg.norm(xc)
        R=np.stack([xc,np.cross(nc,xc),nc],1)@np.stack([xr,np.cross(nr,xr),nr],1).T
        s=lc/lr;t=(ca+cb)/2-s*R@((ra+rb)/2)
        t+=nc*(nc@pc-nc@(s*R@pr+t))
        t+=xc*(xc@pwallc-xc@(s*R@pwallr+t))
        T=np.eye(4);T[:3,:3]=s*R;T[:3,3]=t
        prepared.append((label,s,R,t,T,lr,{'reference_wall_patch':wall_box,
            'reference_wall_floor_abs_dot':float(abs(nwallr@nr)),
            'reference_wall_residual_over_distance':float(ewallr/np.linalg.norm(pwallr))}))
    times['anchor_registration_seconds']=time.perf_counter()-tick
    results=[]
    for label,s,R,t,T,lr,wall_quality in prepared:
        tick=time.perf_counter()
        # Reproject the current visible cloud into the reference camera.
        # This retains original errors: there is no alignment on rear geometry.
        points=(cp.reshape(-1,3)-t)@R/s
        Kr=ref['K'].copy();h,w=rd.shape
        # Diagnostic raster at 256 long edge; downsample reference consistently.
        width=256;height=round(h*width/w)
        small_depth=np.asarray(Image.fromarray(rd.astype('float32')).resize((width,height),Image.Resampling.NEAREST))
        small_valid=np.asarray(Image.fromarray(valid.astype('uint8')).resize((width,height),Image.Resampling.NEAREST))>0
        Kr[0]*=width/w;Kr[1]*=height/h
        pix=points@Kr.T;good=np.isfinite(points).all(1)&(points[:,2]>0)
        uv=np.zeros((len(points),2),int);uv[good]=np.floor(pix[good,:2]/pix[good,2:]).astype(int)
        good&=(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
        flat=uv[good,1]*width+uv[good,0];depth=np.full(width*height,np.inf)
        np.minimum.at(depth,flat,points[good,2]);depth=depth.reshape(height,width)
        order=np.argsort(points[good,2],kind='stable')
        unique,first=np.unique(flat[order],return_index=True)
        projected_ids=np.zeros(width*height,dtype='int32')
        projected_ids[unique]=ids.reshape(-1)[good][order[first]]
        projected_ids=projected_ids.reshape(height,width)
        nearest_distance,nearest=distance_transform_edt(~np.isfinite(depth),return_indices=True)
        filled=depth[tuple(nearest)];usable=small_valid&(nearest_distance<=1.5)&np.isfinite(filled)&(small_depth>0)
        filled_ids=projected_ids[tuple(nearest)]
        residual=np.full((height,width),np.nan);residual[usable]=np.abs(filled[usable]-small_depth[usable])/small_depth[usable]
        times_key='reprojection_and_depth_seconds';reproj_seconds=time.perf_counter()-tick
        tick=time.perf_counter();regions=[]
        # Fixed image regions deliberately include both near and rear controls.
        boxes=profile['regions']
        q=points[good];q_uv=uv[good]
        # Regions of transformed current points and reference points are held
        # out from registration except the explicitly named floor/table controls.
        for name,box in boxes.items():
            mask=rect((height,width),box);u=mask&usable
            rr=rp[valid&rect(rd.shape,box)];rr=rr[np.isfinite(rr).all(1)]
            qmask=(q_uv[:,0]>=box[0]*width)&(q_uv[:,0]<box[2]*width)&(q_uv[:,1]>=box[1]*height)&(q_uv[:,1]<box[3]*height)
            cc=q[qmask]
            row={'region':name,'box':box,'depth_coverage':float(u.sum()/max(mask.sum(),1)),
                 'relative_depth_p50':float(np.median(residual[u])) if u.any() else None,
                 'relative_depth_p90':float(np.percentile(residual[u],90)) if u.any() else None}
            values,counts=np.unique(filled_ids[u],return_counts=True)
            row['current_surface_contributors']=[{'instance_id':names.get(str(values[j]),'unmapped'),
                'pixels':int(counts[j])} for j in np.argsort(-counts)[:4]]
            if min(len(rr),len(cc))>=20:
                rr=rr[::max(1,len(rr)//4000)];cc=cc[::max(1,len(cc)//4000)]
                a=cKDTree(cc).query(rr)[0];b=cKDTree(rr).query(cc)[0]
                row['symmetric_cloud_p90_over_table_diameter']=float(max(np.percentile(a,90),np.percentile(b,90))/lr)
            regions.append(row)
        cloud_seconds=time.perf_counter()-tick
        preview=Image.open(reference_image).convert('RGB').resize((width,height))
        heat=np.zeros((height,width,3),dtype='uint8');v=np.nan_to_num(np.clip(residual/.5,0,1))
        heat[...,0]=(v*255).astype('uint8');heat[...,1]=((1-v)*170).astype('uint8');heat[~usable]=[65,65,65]
        canvas=Image.new('RGB',(width*2,height));canvas.paste(preview,(0,0));canvas.paste(Image.fromarray(heat),(width,0))
        canvas.save(out/(label+'_residual.png'))
        np.savez_compressed(out/(label+'_aligned.npz'),depth_reference=small_depth,depth_current=filled,valid=usable,residual=residual)
        results.append({'anchor_selection':label,'reference_to_current_camera':T.tolist(),'scale':s,
            'reference_floor_residual':er,'current_floor_residual':ec,
            'wall_anchor_quality':wall_quality,
            'regions':regions,'reprojection_and_depth_seconds':reproj_seconds,'cloud_comparison_seconds':cloud_seconds})
    report={'reference_geometry':str(ref_path),'current_geometry':str(current_dir),'agent_calls':0,
        'manual_correspondence':'Visible floor + left window-wall establish orientation/offset; foreground tabletop edges give scale and along-wall offset. Rear excluded.',
        'limits':['Model-predicted reference geometry, not measured GT.',
                  'One image cannot certify the full room footprint.',
                  'Single-view visible-cloud reprojection may lose newly exposed surfaces.'],
        'timings':times,'results':results}
    (out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    report['total_seconds']=time.perf_counter()-total_started
    return report
