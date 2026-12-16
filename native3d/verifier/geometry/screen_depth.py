"""Unregistered screen-space depth hints, never world-space pose evidence."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def compare(reference_path, current_dir, reference_image, out, camera_fit=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with np.load(reference_path) as r:
        depth=r['depth'].copy();valid=r['valid_mask'].copy();Kr=r['K'].copy() if 'K' in r else None
    with np.load(Path(current_dir)/'current.npz') as c:
        current=c['depth'].copy();ids=c['instance_ids'].copy()
    names=json.loads((Path(current_dir)/'instance_names.json').read_text('utf-8'))
    h,w=current.shape
    registered=bool(Kr is not None and camera_fit and camera_fit.get('reference_to_current_camera'))
    if registered:
        meta=json.loads((Path(current_dir)/'current.json').read_text('utf-8'));K=np.array(meta['K'])
        yy,xx=np.indices(current.shape);rays=np.stack([xx+.5,yy+.5,np.ones_like(xx)],-1)@np.linalg.inv(K).T
        p=(rays*current[...,None]).reshape(-1,3);T=np.array(camera_fit['reference_to_current_camera'])
        s=np.linalg.norm(T[:3,0]);Q=T[:3,:3]/s;p=(p-T[:3,3])@Q/s
        Kr[0]*=w/depth.shape[1];Kr[1]*=h/depth.shape[0]
        uvz=p@Kr.T;ok=np.isfinite(p).all(1)&(p[:,2]>0)
        uv=np.zeros((len(p),2),int);uv[ok]=np.floor(uvz[ok,:2]/uvz[ok,2:]).astype(int)
        ok&=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        flat=uv[ok,1]*w+uv[ok,0];order=np.argsort(p[ok,2],kind='stable');pixels,first=np.unique(flat[order],return_index=True)
        z=np.full(h*w,np.nan);newids=np.zeros(h*w,int);z[pixels]=p[ok,2][order[first]];newids[pixels]=ids.reshape(-1)[ok][order[first]]
        current=z.reshape(h,w);ids=newids.reshape(h,w)
    ref=np.asarray(Image.fromarray(depth.astype('float32')).resize((w,h),Image.Resampling.NEAREST))
    valid=np.asarray(Image.fromarray(valid.astype('uint8')).resize((w,h),Image.Resampling.NEAREST))>0
    paired=valid&np.isfinite(ref)&(ref>0)&np.isfinite(current)&(current>0)
    if paired.sum()<100:
        return [],None,['Insufficient paired visible depth; no screen comparison.']
    # One global scale only; no per-asset fit and no claimed geometric registration.
    scale=1. if registered else float(np.median(current[paired]/ref[paired]))
    aligned=ref*scale
    residual=np.full(current.shape,np.nan)
    residual[paired]=np.abs(aligned[paired]-current[paired])/np.maximum(aligned[paired],1e-6)
    rows=[]
    for y in range(3):
        for x in range(3):
            tile=np.zeros(current.shape,bool);tile[y*h//3:(y+1)*h//3,x*w//3:(x+1)*w//3]=True
            samples=tile&paired
            if samples.sum()<30:continue
            values,counts=np.unique(ids[samples],return_counts=True)
            contributors=[{'instance_id':names.get(str(int(i)),'unmapped'),'pixel_fraction':round(float(n/samples.sum()),3)}
                          for i,n in sorted(zip(values,counts),key=lambda p:-p[1])[:3] if i]
            rows.append({'observation_id':f'geometry3d:screen:r{y}c{x}', 'kind':'geometry3d_region',
                'objects':[], 'region_id':f'screen_r{y}c{x}', 'status':'measured','actionability':'diagnostic',
                'registration_status':'conditional_predicted_room' if registered else 'unregistered_screen_depth',
                'comparison_frame':'conditional_room_fit' if registered else 'screen_space_global_scale_only',
                'relative_depth_p50_range':[round(float(np.median(residual[samples])),3)]*2,
                'relative_depth_p90':round(float(np.percentile(residual[samples],90)),3),
                'depth_coverage_min':round(float(samples.sum()/tile.sum()),3),
                'current_surface_contributors':contributors,
                'reason':'Conditional image-region discrepancy; camera, shape, layout and occlusion remain confounded.'})
    rows=sorted(rows,key=lambda r:r['relative_depth_p90'],reverse=True)[:3]
    lo,hi=np.percentile(np.r_[aligned[paired],current[paired]],[2,98])
    def color(a,heat=False):
        q=np.nan_to_num(np.clip(a/.5 if heat else (a-lo)/max(hi-lo,1e-6),0,1))
        rgb=np.stack([q*255,(1-q)*200,np.full_like(q,45)],-1).astype('uint8');rgb[~paired]=80
        return Image.fromarray(rgb).resize((384,round(h*384/w)))
    panels=[Image.open(reference_image).convert('RGB').resize((384,round(h*384/w))),color(aligned),color(current),color(residual,True)]
    ph=panels[0].height;canvas=Image.new('RGB',(768,ph*2+100),'white');draw=ImageDraw.Draw(canvas)
    for i,(panel,title) in enumerate(zip(panels,['REFERENCE RGB','REFERENCE predicted Z','CURRENT Z (room reprojected)' if registered else 'CURRENT true Z','DEPTH residual: red >= 50%'])):
        x=i%2*384;y=i//2*(ph+24)+24;canvas.paste(panel,(x,y));draw.text((x+4,y-18),title,fill='black')
    draw.text((5,ph*2+55),'CONDITIONAL room fit. Not GT or asset responsibility.' if registered else 'UNREGISTERED screen evidence. Not world pose or asset responsibility.',fill='black')
    path=out/'screen_depth.png';canvas.save(path)
    for r in rows:r['evidence_path']=str(path)
    return rows,str(path),['Depth is reprojected with a conditional predicted-plane fit; no per-asset alignment.' if registered else 'Screen depth uses one global median scale, not point-cloud registration. Camera differences can dominate.',
        'Regions are image tiles; current contributors are not verified reference identities or responsible assets.',
        'Global scaling can absorb a scene-wide depth error. Predicted reference depth is not ground truth.']
