"""Offline Scene Render Eval v2 diagnostic. Ground truth is never a planner input."""
import argparse
from itertools import product
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native3d.perception_solver import obb_corners
from native3d.vp_camera_fit import project_world_points,camera_rotation_c2w
from native3d.perception_inventory_flow import iou
from native3d.storage import read,write,digest

GROUPS = [
    'seat armchair chair stool sofa couch ottoman bench recliner',
    'lamp chandelier light pendant lighting',
    'carpet rug mat',
    'plant tree palm foliage planter',
    'table desk',
    'cabinet storage stand console shelf bookcase commode wardrobe sideboard dresser rack cupboard chest shelves',
    'frame picture painting artwork poster portrait print',
    'slot machine jackpot',
    'statue sculpture bust figurine',
    'curtain drape curtains drapes',
    'vacuum cleaner',
    'tv screen television lcd',
]
def group(s):
    words=set(re.findall('[a-z]+',s.lower()))
    return {i for i,g in enumerate(GROUPS) if words.intersection(g.split())}


def horizontal(fwd):
    f=np.array([*fwd[:2],0.])
    f/=np.linalg.norm(f)
    up=np.array([0.,0.,1.])
    return np.stack([np.cross(f,up),f,up],axis=1)


def area(p):
    if len(p)<3:return 0.
    x,y=np.array(p).T
    return float(abs(x@np.roll(y,1)-y@np.roll(x,1))/2.)


def intersection(p,q):
    def side(a,b,z):
        return (b[0]-a[0])*(z[1]-a[1])-(b[1]-a[1])*(z[0]-a[0])
    for a,b in zip(q,np.roll(q,-1,axis=0)):
        if not len(p):break
        out=[]
        for u,v in zip(p,np.roll(p,-1,axis=0)):
            i,j=side(a,b,u),side(a,b,v)
            if (i>=0)!=(j>=0):out.append(u+(v-u)*(i/(i-j)))
            if j>=0:out.append(v)
        p=out
    return area(p)


def box(pts,uv,depth,size):
    plane=pts[ConvexHull(pts[:,:2]).vertices,:2]
    bottom=pts.mean(0)
    bottom[2]=pts[:,2].min()
    upper=pts[:,2].max()
    bounds=np.clip([*uv.min(0),*uv.max(0)],0,[*size,*size])
    edges=np.roll(plane,-1,axis=0)-plane
    main=edges[np.linalg.norm(edges,axis=1).argmax()]
    axis=np.rad2deg(np.arctan2(main[1],main[0]))
    return dict(poly=plane,center=bottom,top=upper,bounds=bounds,axis=axis,depth=float(depth.mean()),
                x=float((bounds[0]+bounds[2])/2),extent=np.ptp(pts,axis=0))


def relations(preds,matched,edges,params):
    rows=[]
    for e in edges:
        a,b,rel=e['subject'],e['target'],e['relation']
        row=dict(e,correct=False,covered=False,explicit=False)
        rows.append(row)
        if a not in matched or b not in matched:continue
        aid,x=matched[a]
        bid,y=matched[b]
        gap=x['center'][2]-y['top']
        tol=max(params['contact_tol_m'],params['contact_tol_rel']*min(x['extent'][2],y['extent'][2]))
        overlap=intersection(x['poly'],y['poly'])/max(1e-8,area(x['poly']))
        height=max(0.,min(x['top'],y['top'])-max(x['center'][2],y['center'][2]))
        volume_fraction=overlap*height/max(1e-8,x['extent'][2])
        checks={
            'inside':volume_fraction>=params.get('inside_volume_frac',.9),
            'on':abs(gap)<=tol and overlap>=params['on_overlap_frac'],
            'above':0<gap<=params['above_max_gap_m'] and overlap>0,
            'left_of':x['x']<y['x'],
            'in_front_of':x['depth']<y['depth']
        }
        row.update(covered=True,explicit=[aid,rel,bid] in preds,correct=bool(checks.get(rel,False)),
                   supported=rel in checks)
    return rows


def evaluate(case,folder,out):
    out.mkdir(parents=True,exist_ok=True)
    ref=case/'reference_official.png'
    if digest(ref)!=digest(folder/'reference.png'):
        raise ValueError('Reference mismatch')
    gt=read(case/'instances.json')['instances']
    cam=read(case/'camera.json')
    rel=read(case/'relations.json')
    p=read(folder/'perception.json')
    pc=p['camera']
    pred=read(folder/'reference_mask_bindings.json')
    nodes=[n for n in read(folder/'inventory.json')['nodes'] if n['role']=='object']
    seg=np.asarray(Image.open(case/'masks/instance.png'))
    h,w=seg.shape
    areas=np.bincount(seg.ravel())
    assert all(areas[r['index']]==r['visible_pixels'] for r in gt)
    matrix=np.zeros((len(nodes),len(gt)))
    seen=set()
    for i,n in enumerate(nodes):
        path=pred.get(n['id'])
        if not path or path in seen:continue
        seen.add(path)
        with Image.open(path) as mask:
            m=np.asarray(mask.convert('L').resize((w,h),Image.Resampling.NEAREST))>0
        counts=np.bincount(seg[m],minlength=len(areas))
        pixels=int(m.sum())
        category=group(n['label']+' '+n['id'])
        for j,r in enumerate(gt):
            k=r['index']
            target=group(r['category']+' '+r.get('caption_en',''))
            if target and category and not target.intersection(category):continue
            v=counts[k]/max(1,pixels+int(areas[k])-int(counts[k]))
            if v>=.30:matrix[i,j]=v
    pairs={j:i for i,j in zip(*linear_sum_assignment(-matrix)) if matrix[i,j]>0}
    overlay=Image.open(ref).convert('RGB')
    draw=ImageDraw.Draw(overlay)
    numbered=Image.new('RGB',(w,h),'#131922')
    md=ImageDraw.Draw(numbered)
    bev=Image.new('RGB',(1280,640),'#152335')
    bd=ImageDraw.Draw(bev)
    bd.text((20,16),'REFERENCE  /  metres',fill='#ffffff')
    bd.text((660,16),'PREDICTION  /  metres',fill='#ffffff')
    rows=[]
    matched={}
    plot=[]
    gbasis=horizontal(cam['forward'])
    pbasis=horizontal(camera_rotation_c2w(pc['yaw_deg'],0,0)[:,2])
    for j,r in enumerate(gt):
        row=dict(index=r['index'],id=r['id'],category=r['category'],salient=r['salient'],
                 mask_iou=0.,projection_iou=0.,bev_iou=0.)
        rows.append(row)
        bounds=r['bbox_local']
        corners=np.array(list(product(*zip(bounds['min'],bounds['max']))))
        world=np.c_[corners,np.ones(8)]@np.array(r['matrix_world']).T
        q=(world@np.array(cam['world_to_camera_opencv']).T)[:,:3]
        uv=q@np.array(cam['K']).T
        g=box((world[:,:3]-cam['location'])@gbasis,uv[:,:2]/uv[:,2:],q[:,2],(w,h))
        pred_box=None
        if j in pairs:
            i=pairs[j]
            n=nodes[i]
            iid=n['id']
            row.update(predicted_id=iid,query=n['label'],mask_iou=float(matrix[i,j]))
            if iid in p['layout']:
                layout=p['layout'][iid]
                pts=obb_corners(layout['position_xyz'],layout['size_wdh'],layout['yaw_deg'])
                uv,z=project_world_points(pts,pc)
                b=box((pts-pc['position_m'])@pbasis,uv,z,(w,h))
                pred_box=b
                matched[r['id']]=(iid,b)
                inter=intersection(g['poly'],b['poly'])
                d=np.abs(b['center']-g['center'])
                rect=g['bounds']-b['bounds']
                row.update(projection_iou=float(iou(b['bounds'],g['bounds'])),
                           projected_center_px=float(np.linalg.norm((rect[:2]+rect[2:])/2)),
                           center_m=float(np.linalg.norm(d)),depth_m=float(d[1]),
                           extent_relative_error=(np.abs(g['extent']-b['extent'])/np.maximum(g['extent'],.001)).tolist(),
                           bev_iou=inter/max(1e-9,area(g['poly'])+area(b['poly'])-inter))
                if r['category'] not in ('coffee_table','large_potted_plant','floor_lamp','chandelier','sculpture'):
                    row['axis_error_deg']=float(abs((g['axis']-b['axis']+90)%180-90))
        if not r['salient']:continue
        plot.append((r['index'],g,pred_box))
        color=('#70e7c9' if pred_box else '#fe826f')
        draw.rectangle(g['bounds'].tolist(),outline=color,width=2)
        draw.text(tuple(g['bounds'][:2]),str(r['index']),fill=color,stroke_width=1,stroke_fill='black')
        if pred_box:
            draw.rectangle(pred_box['bounds'].tolist(),outline='#ffcc62',width=2)
            mask=Image.open(pred[row['predicted_id']]).convert('L').resize((w,h),Image.Resampling.NEAREST)
            fill=tuple(int(80+175*((r['index']*k)%17)/16) for k in (3,5,7))
            numbered.paste(fill,(0,0,w,h),mask.point(lambda a:255 if a else 0))
    scale=265/max(1.,max(np.abs(b['poly']).max() for _,g,b2 in plot for b in [g,b2] if b))
    for index,g,b in plot:
        for j,v in enumerate((g,b)):
            if v is None:continue
            points=v['poly']*[scale,-scale]+[320+j*640,445]
            bd.polygon([tuple(a) for a in points],outline='#70e7c9' if not j else '#ffcc62',width=2)
            bd.text(tuple(points.mean(0)),str(index),fill='white')
            if j:md.text(tuple((v['bounds'][:2]+v['bounds'][2:])/2),str(index),fill='white',stroke_width=2,stroke_fill='black')
    for j in (0,1):
        x=320+640*j
        bd.line((x,445,x+scale,445),fill='white',width=2)
        bd.text((x,453),'camera / 1 m',fill='white')
    overlay.save(out/'projection.jpg',quality=90)
    numbered.save(out/'masks.png')
    bev.save(out/'bev.png')
    relations_out=relations(p['scene_graph'],matched,rel['relations'],rel['params'])
    def summary(rs):
        vals=dict(count=len(rs),matched=sum('predicted_id' in r for r in rs),
                  recall50=sum(r['mask_iou']>=.5 for r in rs)/len(rs) if rs else None)
        for k in ('mask_iou','projection_iou','bev_iou','center_m','depth_m','axis_error_deg','projected_center_px'):
            a=[r[k] for r in rs if k in r and ('predicted_id' in r or k in ('mask_iou','projection_iou'))]
            if a:vals[k]=float(np.mean(a) if k in ('mask_iou','projection_iou') else np.median(a))
        return vals
    receipt=read(folder/'receipt.json')
    result=dict(salient=summary([r for r in rows if r['salient']]),all=summary(rows),
                unmatched_predictions=[n['id'] for i,n in enumerate(nodes) if i not in pairs.values()],
                fov_error=abs(pc['fov_x_deg']-cam['fov_deg']['horizontal']),
                pitch_error=float(abs(pc['pitch_deg']-np.degrees(np.arcsin(cam['forward'][2])))),
                roll_estimate=pc['roll_deg'],height_error=abs(pc['position_m'][2]-cam['location'][2]),
                relation_correct=sum(r['correct'] for r in relations_out),relation_count=len(relations_out),
                relation_covered=sum(r['covered'] for r in relations_out),explicit=sum(r['explicit'] for r in relations_out),
                inventory_seconds=read(folder/'inventory_ready.json')['inventory_seconds'],
                **{k:receipt.get(k) for k in ('core_seconds','wall_seconds','usage','providers','api_calls')})
    write(out/'score.json',dict(summary=result,instances=rows,relations=relations_out))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ('case','folder','out'):parser.add_argument('--'+arg,required=True,type=Path)
    print(evaluate(**vars(parser.parse_args())))
