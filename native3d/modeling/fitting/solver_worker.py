"""CPU camera fitting in the existing scientific Python environment."""
import json,sys,math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from native3d.verifier.geometry.measurements import project


def solve(req):
    camera=req['camera'];base=np.array(camera['matrix_world']);pairs=req['pairs'];radius=req['radius']
    def decode(x):
        m=base.copy();m[:3,3]+=x[:3];m[:3,:3]=base[:3,:3]@Rotation.from_rotvec(x[3:6]).as_matrix()
        return {**camera,'matrix_world':m.tolist(),'lens_mm':float(camera['lens_mm']*math.exp(x[6]))}
    def residual(x):
        c=decode(x);errors=[]
        for row in pairs:
            uv,z,valid=project(row['points'],c,*req['image_size'])
            if valid.sum()<4:errors.extend([3.]*4);continue
            uv=uv[valid];bbox=np.r_[np.percentile(uv,1,axis=0),np.percentile(uv,99,axis=0)]
            target=np.array(row['bbox']);e=(bbox-target)/np.array(req['image_size']*2)
            errors.extend((e*np.sqrt(row.get('weight',1))).tolist())
        return np.array(errors)
    def objective(x):
        r=residual(x);value=float(np.mean(np.sqrt(r*r+.01**2)-.01)+.0001*np.sum((x[:3]/radius)**2))
        hint=req.get('geometry_hint')
        if hint:
            c=decode(x);R=np.array(c['matrix_world'])[:3,:3]
            normal=R@np.diag([1,-1,-1])@np.array(hint['floor_normal_camera_cv']);up=np.array(hint['floor_normal_world'])
            angle=math.acos(np.clip(abs(np.dot(normal,up)),-1,1))
            value+=req.get('hint_weight',.04)*(math.log(c['lens_mm']/hint['lens_mm'])**2+angle**2)
        return value
    bounds=[(-radius,radius)]*3+[(-.6,.6)]*3+[(-1.,.7)]
    initial=np.zeros(7);starts=[initial];hint=req.get('geometry_hint')
    if hint:
        normal=base[:3,:3]@np.diag([1,-1,-1])@np.array(hint['floor_normal_camera_cv']);up=np.array(hint['floor_normal_world'])
        if np.dot(normal,up)<0:normal=-normal
        axis=np.cross(normal,up);angle=math.acos(np.clip(np.dot(normal,up),-1,1))
        A=Rotation.from_rotvec(axis/max(np.linalg.norm(axis),1e-8)*angle).as_matrix();R=A@base[:3,:3]
        x=np.zeros(7);ratio=hint['lens_mm']/camera['lens_mm'];center=np.mean([np.mean(p['points'],axis=0) for p in pairs],axis=0)
        ray=base[:3,:3].T@(center-base[:3,3]);ray[2]*=ratio
        x[:3]=center-R@ray-base[:3,3];x[3:6]=Rotation.from_matrix(base[:3,:3].T@R).as_rotvec();x[6]=math.log(ratio)
        starts.append(np.clip(x,np.array(bounds)[:,0],np.array(bounds)[:,1]))
    fits=[minimize(objective,start,method='Powell',bounds=bounds,
        options={'maxfev':max(10,req['max_evaluations']//len(starts)),'xtol':.002,'ftol':.0001}) for start in starts]
    candidates=[initial]+starts+[b.x for b in fits];x=min(candidates,key=objective);best=min(fits,key=lambda b:objective(b.x))
    return {'camera':decode(x),'initial_loss':objective(initial),'final_loss':objective(x),
            'initial_bbox_rmse':float(np.sqrt(np.mean(residual(initial)**2))),
            'final_bbox_rmse':float(np.sqrt(np.mean(residual(x)**2))),'evaluations':sum(int(b.nfev) for b in fits),
            'optimizer_converged':bool(best.success),'parameters_delta':x.tolist(),'initialization_count':len(starts),
            'geometry_hint_used':bool(hint),'objective_note':'Projected-box loss plus optional explicit VGGT focal/floor-normal regularizer; no GT camera.'}


if __name__=='__main__':
    req=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'));result=solve(req)
    Path(req['output']).write_text(json.dumps(result,indent=2),encoding='utf-8')
