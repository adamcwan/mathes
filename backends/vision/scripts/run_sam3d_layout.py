"""One owned process loads Stage 1 once for a batch of explicit instance masks.

Input JSON: jobs=[{image,geometry_path,frame:{id,units,camera_to_relative},
nodes:[{instance_id,mask_path,front_local?,front_evidence?}]}].
Images and masks are mapped to the pointmap's full-image raster. Raw model
rotations remain separate from semantic front; unknown front yields null yaw.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT.parents[1]))


def run(request,out):
    start=time.perf_counter();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    import numpy as np
    import torch
    from PIL import Image,ImageDraw
    from pipeline import paths
    from pipeline.sam3d_stage1_runtime import load_stage1
    from native3d.verifier.geometry.evidence import normalize_pose
    report={'agent_calls':0,'jobs':[]}
    import_start=time.perf_counter()
    pipe,timing=load_stage1(paths.WEIGHTS/'sam3d_stage1',paths.THIRD_PARTY/'sam3d-stage1')
    report.update(timing)
    report['runtime_import_and_load_seconds']=time.perf_counter()-import_start
    from sam3d_objects.pipeline.inference_pipeline_pointmap import camera_to_pytorch3d_camera
    from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform
    from pytorch3d.transforms import quaternion_to_matrix
    cv_to_p3d_row=camera_to_pytorch3d_camera(device='cpu').rotation[0].numpy()
    for index,job in enumerate(request['jobs']):
        job_start=time.perf_counter();dest=out/f'job_{index:02d}';dest.mkdir(exist_ok=True)
        geo=np.load(job['geometry_path']);points=geo['points_camera'].astype('float32')
        h,w=points.shape[:2]
        image=np.asarray(Image.open(job['image']).convert('RGB').resize((w,h),Image.Resampling.LANCZOS))
        pointmap=torch.from_numpy(points@cv_to_p3d_row)
        nodes=[]
        for i,node in enumerate(job['nodes']):
            mask=np.asarray(Image.open(node['mask_path']).convert('L').resize((w,h),Image.Resampling.NEAREST))>0
            if mask.sum()<16:raise ValueError('Instance mask is empty or too small')
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();tick=time.perf_counter()
            with torch.inference_mode():
                raw=pipe.run(image,mask.astype('uint8')*255,seed=request.get('seed',42),pointmap=pointmap,
                    stage1_only=True,with_mesh_postprocess=False,with_texture_baking=False,
                    with_layout_postprocess=False,stage1_inference_steps=request.get('steps',12))
            torch.cuda.synchronize();elapsed=time.perf_counter()-tick
            arrays={k:v.detach().cpu().numpy() for k,v in raw.items() if isinstance(v,torch.Tensor)}
            evidence=dest/f'node_{i:02d}.npz';np.savez_compressed(evidence,**arrays)
            row_pose=compose_transform(raw['scale'].float(),quaternion_to_matrix(raw['rotation'].float()),
                raw['translation'].float()).get_matrix()[0].detach().cpu().numpy()
            p3d_to_cv=np.eye(4);p3d_to_cv[:3,:3]=cv_to_p3d_row
            object_to_cv=p3d_to_cv@row_pose.T
            frame=job['frame']
            pose=normalize_pose(object_to_cv,frame['camera_to_relative'],arrays['voxel'],
                front_local=node.get('front_local'),front_evidence=node.get('front_evidence',''),
                frame_id=frame['id'],units=frame['units'])
            # Reproject coarse geometry to the shared input raster for visual QA.
            cloud=arrays['voxel']@object_to_cv[:3,:3].T+object_to_cv[:3,3]
            projected=cloud@geo['K'].T
            keep=(cloud[:,2]>0)&np.isfinite(projected).all(1)
            uv=projected[keep,:2]/projected[keep,2:3]
            preview=Image.fromarray(image).convert('RGB');draw=ImageDraw.Draw(preview)
            for x,y in uv[::max(1,len(uv)//4000)]:
                if 0<=x<w and 0<=y<h:draw.point((float(x),float(y)),fill=(255,60,30))
            preview_path=dest/f'node_{i:02d}_overlay.png';preview.save(preview_path)
            total=np.asarray(pose['object_to_relative'])
            from native3d.verifier.geometry.evidence import yaw_from_front
            axis_yaws={axis:(None if (angle:=yaw_from_front(total[:3,j])) is None else round(angle,3))
                       for j,axis in enumerate(('x','y','z'))}
            result={'instance_id':node['instance_id'],**pose,'axis_yaws_deg':axis_yaws,'raw_pose_ref':str(evidence),
                'overlay_path':str(preview_path),'inference_seconds':elapsed,
                'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9}
            nodes.append(result);print(json.dumps(result),flush=True)
        report['jobs'].append({'image':job['image'],'nodes':nodes,'wall_seconds':time.perf_counter()-job_start})
        report['total_seconds']=time.perf_counter()-start
        (out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--requests',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args()
    try:run(json.loads(Path(args.requests).read_text('utf-8')),args.out)
    except Exception:
        Path(args.out).mkdir(parents=True,exist_ok=True)
        (Path(args.out)/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
