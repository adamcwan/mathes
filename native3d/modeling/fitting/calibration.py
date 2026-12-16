"""Explicit host camera calibration; never invoked inside scene verification."""
from __future__ import annotations
import json,os,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from native3d.perception.reference import prepare_reference,defaults
from native3d.verifier.geometry.measurements import match_instances,robust_plane,camera_arrays
from native3d.verifier.geometry.scene_probe import probe
from native3d.runtime.storage import read,write


def camera_code(camera):
    return '''import bpy
from mathutils import Matrix
c='''+repr(camera)+'''
cam=bpy.context.scene.camera
if cam is None:raise ValueError('Scene camera missing')
cam.matrix_world=Matrix(c['matrix_world'])
cam.data.type='ORTHO' if c['projection']=='orthographic' else 'PERSP'
for key in ('lens_mm','ortho_scale','sensor_width','sensor_height','sensor_fit','shift_x','shift_y','clip_start','clip_end'):
    if key in c:setattr(cam.data,'lens' if key=='lens_mm' else key,c[key])
'''


def calibrate(engine,source,state,folder,anchors,max_evaluations,config):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if not 20<=max_evaluations<=400:raise ValueError('max_evaluations must be 20..400')
    camera=state['manifest']['cameras'].get(state['manifest'].get('active_camera'))
    if not camera or camera['projection']!='perspective':raise ValueError('A perspective scene camera is required for v1 calibration')
    reference=prepare_reference(folder.parents[1],state['reference_image'],state['target_graph'],config)
    write(folder/'reference_bundle.json',reference)
    if reference['detect']['status']!='completed':return {'status':'failed','summary':'Reference segmentation unavailable','reference_bundle':reference}
    measured=probe(engine,source,folder/'probe',state['asset_bindings'],state['target_graph'],include_physics=False);write(folder/'probe.json',measured)
    size=list(Image.open(state['reference_image']).size)
    matches=match_instances(state['target_graph'],reference['detect']['detections'],size)
    requested={x['instance_id'] for x in anchors};pairs=[]
    for iid,match in matches.items():
        if iid not in measured['assets'] or (requested and iid not in requested):continue
        a=measured['assets'][iid]
        if a.get('structural_role'):continue
        if len(a['samples'])<10:continue
        pairs.append({'instance_id':iid,'points':a['samples'][::3],'bbox':match['bbox_xyxy'],'weight':float(match['score'])})
    if len(pairs)<3:return {'status':'partial','summary':'At least three independently localized asset anchors are required','matched_instances':list(matches),'reference_bundle':reference}
    centers=np.array([a['center'] for a in measured['assets'].values() if not a.get('structural_role')]);radius=max(1.,float(np.linalg.norm(np.ptp(centers,axis=0))))
    request={'camera':camera,'pairs':pairs,'radius':radius,'max_evaluations':max_evaluations,'image_size':size,'output':str(folder/'fit.json')}
    hints=None
    if reference.get('vggt',{}).get('status')=='completed':
        data=np.load(reference['vggt']['geometry_path'])
        for iid,asset in measured['assets'].items():
            if asset.get('structural_role')!='floor' or iid not in matches:continue
            mask=np.array(Image.open(matches[iid]['mask_path']).convert('L'))>0
            mask&=np.isfinite(data['confidence'])&(data['confidence']>0)
            plane=robust_plane(data['points_camera'][mask])
            if plane and plane['inlier_fraction']>.8 and plane['angular_stability_deg']<2:
                hints={'lens_mm':float(data['K'][0,0]/size[0]*camera.get('sensor_width',36)),
                       'floor_normal_camera_cv':plane['normal'],'floor_normal_world':asset['plane']['normal'],
                       'source':'Independent raw VGGT plus reference floor SAM mask; existing scene floor is a declared gravity anchor',
                       'floor_fit':plane}
                request['geometry_hint']=hints
            break
    write(folder/'fit_request.json',request)
    cfg={**defaults(),**config.get('local_models',{})}
    p=subprocess.run([cfg['vision_python'],'-m','native3d.modeling.fitting.solver_worker',str(folder/'fit_request.json')],cwd=Path(__file__).resolve().parents[3],
        stdin=subprocess.DEVNULL,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=240,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    (folder/'solver.log').write_text(p.stdout+'\n'+p.stderr,encoding='utf-8')
    if p.returncode:raise RuntimeError('Camera solver failed: '+p.stderr[-2000:])
    fit=read(folder/'fit.json')
    images=[]
    for name,c in [('before',camera),('candidate',fit['camera'])]:
        path=folder/(name+'.png');engine.render(source,path,c,resolution=512);images.append(str(path))
    ready=fit['final_bbox_rmse']<.14
    consistency={}
    if hints:
        R=np.asarray(fit['camera']['matrix_world'])[:3,:3];normal=R@np.diag([1,-1,-1])@np.asarray(hints['floor_normal_camera_cv'])
        angle=float(np.degrees(np.arccos(np.clip(abs(np.dot(normal,hints['floor_normal_world'])),-1,1))))
        ratio=fit['camera']['lens_mm']/hints['lens_mm'];consistency={'floor_normal_disagreement_deg':angle,'focal_ratio_to_vggt':ratio}
        ready=ready and angle<5 and .75<ratio<1.33
    return {**fit,'status':'ready' if ready else 'partial','image_paths':images,'anchors':anchors,
            'geometry_hint':hints,'geometry_consistency':consistency,
            'fitted_instances':[p['instance_id'] for p in pairs],'reference_bundle':reference,
            'summary':'Fixed-geometry camera candidate; acceptance is explicit. Residual includes uncertain shape/layout and does not prove true camera recovery.',
            'limitations':['Only camera parameters were optimized.','Monocular scale and hidden geometry remain uncertain.','Recalibrate after changing the formal camera or geometric anchors.']}
