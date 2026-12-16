"""Isolated camera calibration. One evaluated BVH, occlusion-aware actual rays.
No scene writes outside this experiment and no model calls.
"""
import bpy,sys,json,time,math
from pathlib import Path
import numpy as np
from mathutils import Vector,Matrix,Euler
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view

out=Path(spec['out']);cfg=json.loads((out/'manifest.json').read_text('utf-8'));start=time.perf_counter()
case='generic'

def write(name,data):(out/name).write_text(json.dumps(data,indent=2),encoding='utf-8')
def log(msg,**kw):
 print('CALIBRATION',msg,json.dumps(kw),flush=True)
 with (out/'events.jsonl').open('a') as f:f.write(json.dumps({'time':time.time(),'stage':msg,**kw})+'\n')
s=bpy.context.scene;cam=s.camera
if not cam or cam.data.type!='PERSP':raise ValueError('A saved perspective camera is required')
if cam.constraints:raise ValueError('Camera has active constraints; fit a free camera copy through the existing scene editor')
render0={'resolution_x':s.render.resolution_x,'resolution_y':s.render.resolution_y,'resolution_percentage':s.render.resolution_percentage,'filepath':s.render.filepath,'engine':s.render.engine}
cycles0={'samples':s.cycles.samples,'use_denoising':s.cycles.use_denoising,'device':s.cycles.device}
image0={k:getattr(s.render.image_settings,k) for k in ['file_format','color_mode','color_depth']}
s.render.resolution_x=cfg['reference_size'][0];s.render.resolution_y=cfg['reference_size'][1];s.render.resolution_percentage=100

deps=bpy.context.evaluated_depsgraph_get();deps.update();groups=cfg['groups']
camera0={'matrix':np.array(cam.matrix_world).tolist(),'lens':cam.data.lens,'sensor_width':cam.data.sensor_width,'sensor_fit':cam.data.sensor_fit,'clip_start':cam.data.clip_start,'shift':[cam.data.shift_x,cam.data.shift_y],'resolution':[s.render.resolution_x,s.render.resolution_y,s.render.resolution_percentage]}
R0=np.array(cam.matrix_world.to_3x3());pos0=np.array(cam.matrix_world.translation);lens0=cam.data.lens
objects=[];verts=[];faces=[];face_ids=[];n=0;tick=time.perf_counter()
def group(obj):
 name=obj.name.lower()
 if obj.name in cfg.get('object_groups',{}):return cfg['object_groups'][obj.name]
 while obj:
  iid=cfg.get('instance_aliases',{}).get(obj.get('native3d_instance_id'),obj.get('native3d_instance_id'))
  if iid in groups:return iid
  obj=obj.parent
 return None
for inst in deps.object_instances:
 obj=inst.object
 if obj.type!='MESH' or obj.hide_render or not getattr(obj,'visible_camera',True):continue
 m=obj.to_mesh()
 try:
  m.calc_loop_triangles();v=np.empty((len(m.vertices),3),np.float32);m.vertices.foreach_get('co',v.ravel())
  f=np.empty((len(m.loop_triangles),3),np.int32);m.loop_triangles.foreach_get('vertices',f.ravel())
  mat=np.array(inst.matrix_world);v=v@mat[:3,:3].T+mat[:3,3];g=group(obj.original);gid=groups.index(g)+1 if g else 0
  verts.append(v);faces.append(f+n);face_ids.append(np.full(len(f),gid,np.int16));n+=len(v)
  objects.append({'name':obj.name,'group':g,'triangles':len(f)})
 finally:obj.to_mesh_clear()
v=np.concatenate(verts);f=np.concatenate(faces);idsface=np.concatenate(face_ids)
bvh=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True);bvh_seconds=time.perf_counter()-tick
del verts,faces,v,f
log('bvh_ready',seconds=bvh_seconds,triangles=len(idsface),groups=sorted(set(x['group'] for x in objects if x['group'])))
write('scene_inspection.json',{'camera':camera0,'objects':objects,'lights':[{'name':o.name,'type':o.data.type,'energy':o.data.energy,'color':list(o.data.color),'position':list(o.location)} for o in s.objects if o.type=='LIGHT'],'view':{'transform':s.view_settings.view_transform,'look':s.view_settings.look,'exposure':s.view_settings.exposure},'bvh_seconds':bvh_seconds})
refs={w:dict(np.load(out/f'ref_{w}.npz')) for w in [64,128,256]}
anchors=cfg.get('anchors',[])

def apply(p):
 M=Matrix(R0)@Euler(tuple(p[3:6]),'XYZ').to_matrix();M=M.to_4x4();M.translation=Vector(pos0+np.array(p[:3]));cam.matrix_world=M;cam.data.lens=lens0*math.exp(p[6]);bpy.context.view_layer.update()

def raster(p,w):
 apply(p);ref=refs[w];h=ref['ids'].shape[0];frame=cam.data.view_frame(scene=s)
 left,right=min(v.x for v in frame),max(v.x for v in frame);bottom,top=min(v.y for v in frame),max(v.y for v in frame);z=frame[0].z
 R=cam.matrix_world.to_3x3();Ri=R.inverted();origin=cam.matrix_world.translation
 dep=np.full((h,w),np.nan,np.float32);iid=np.zeros((h,w),np.int16);norm=np.zeros((h,w,3),np.float32)
 for y in range(h):
  for x in range(w):
   local=Vector((left+(x+.5)*(right-left)/w,top-(y+.5)*(top-bottom)/h,z)).normalized();direction=R@local
   # First hit from actual optical centre; do not hide a near wall using near clip.
   loc,no,face,dist=bvh.ray_cast(origin,direction,cam.data.clip_end)
   if loc is not None:
    q=Ri@(loc-origin);dep[y,x]=-q.z;iid[y,x]=idsface[face];nn=Ri@no;norm[y,x]=(nn.x,-nn.y,-nn.z)
 return dep,iid,norm
calls=0;trace=[]
def score(p,w=64,details=False):
 global calls
 dep,ids,norm=raster(p,w);r=refs[w];rid=r['ids'];valid=np.isfinite(dep)&(dep>.03)&r['valid'];same=(ids==rid)&(rid>0)&valid
 yy,xx=np.indices(rid.shape);train=(xx+yy)%2==0 if w==64 else np.ones(rid.shape,bool)
 ious=[];chamfer=[];each={};weights=[]
 for k,g in enumerate(groups,1):
  a=(rid==k)&train;b=(ids==k)&train;union=(a|b).sum()
  if a.sum()<5:continue
  iou=(a&b).sum()/max(union,1);ious.append(iou);each[g]=float(iou);weights.append((2. if g in ['back_wall','left_wall','right_wall','ceiling'] else 1.)*max(.006,min(.12,float(a.mean()))))
  chamfer.append(float(np.minimum(r['distance'][k-1][b],.2).mean()) if b.any() else .2)
 use=same&train
 logs=np.log(np.maximum(dep[use],1e-5))-np.log(np.maximum(r['depth'][use],1e-5))
 depth_err=float(np.minimum(np.abs(logs-np.median(logs)),.5).mean()) if len(logs)>30 else .5
 struct=np.isin(rid,[groups.index(g)+1 for g in ['floor','back_wall','left_wall','right_wall','ceiling'] if g in groups])&use
 cos=np.clip(np.sum(norm[struct]*r['normals'][struct],axis=1),-1,1)
 normal_err=float(np.minimum(1-np.abs(cos),.5).mean()) if len(cos)>20 else .5
 coverage=float(valid.mean());cost=.65*(1-np.average(ious,weights=weights))+.7*np.average(chamfer,weights=weights)+.25*depth_err+.15*normal_err+.15*(1-coverage)
 anchor_errors=[]
 for a in anchors:
  q=world_to_camera_view(s,cam,Vector(a['world']));anchor_errors.append(float(np.linalg.norm(np.array([q.x,1-q.y])-a['reference_uv'])) if q.z>0 else 1.)
 if anchor_errors:cost+=1.5*np.mean(anchor_errors)
 cost+=.005*float(np.sum((np.array(p)/np.array([1,1,1,.4,.4,.3,.5]))**2))
 calls+=1
 d={'loss':float(cost),'mean_iou':float(np.mean(ious)),'weighted_iou':float(np.average(ious,weights=weights)),'anchor_error_fraction':float(np.mean(anchor_errors)) if anchor_errors else None,'depth_log_error':depth_err,'normal_error':normal_err,'coverage':coverage,'iou_by_group':each,'parameters':list(map(float,p))}
 if details:return d,(dep,ids,norm)
 trace.append(d);return float(cost)

zero=np.zeros(7);baseline,_=score(zero,128,True)
# Cached plane normals provide a rotation hypothesis, not an accepted pose.
dep,iids,norm=raster(zero,128);r=refs[128];A=[];B=[]
for k,g in enumerate(groups,1):
 if g not in ['floor','back_wall','left_wall','right_wall','ceiling']:continue
 mr=r['ids']==k;mc=iids==k
 if mr.sum()<30 or mc.sum()<30:continue
 a=np.median(r['normals'][mr],axis=0);b=np.median(norm[mc],axis=0)
 if np.linalg.norm(a)<.2 or np.linalg.norm(b)<.2:continue
 A.append(a/np.linalg.norm(a));B.append(b/np.linalg.norm(b))
cached=zero.copy()
if len(A)>=2:
 u,sv,vt=np.linalg.svd(np.array(B).T@np.array(A));DD=np.eye(3);DD[-1,-1]=np.linalg.det(u@vt);Q=u@DD@vt;D=np.diag([1,-1,-1]);e=Matrix(D@Q@D).to_euler('XYZ');cached[3:6]=np.clip(np.array(e),-.35,.35)
frame=cam.data.view_frame(scene=s);half_width=(max(v.x for v in frame)-min(v.x for v in frame))/2;current_tan=half_width/abs(frame[0].z)
cached[6]=math.log(current_tan/math.tan(math.radians(cfg['cached_fov_deg'])/2)) if cfg.get('cached_fov_deg') else 0.
cached[6]=np.clip(cached[6],-.4,.4)
cached_score,_=score(cached,128,True)
log('starts',baseline=baseline['loss'],cached=cached_score['loss'],cached_parameters=cached.tolist())
# Solve geometry-based initial hypotheses before bounded render-space refinement.
D=np.diag([1,-1,-1]);r=refs[128];h,w=dep.shape
apply(zero);frame=cam.data.view_frame(scene=s);left,right=min(v.x for v in frame),max(v.x for v in frame);bottom,top=min(v.y for v in frame),max(v.y for v in frame);z=frame[0].z
yy,xx=np.indices((h,w));local=np.stack([(left+(xx+.5)*(right-left)/w)*dep/(-z),(top-(yy+.5)*(top-bottom)/h)*dep/(-z),-dep],-1)
world=local@R0.T+pos0
structure=['floor','back_wall','left_wall','right_wall','ceiling'];pairs=[];refcent=[];curcent=[]
for k,g in enumerate(groups,1):
 mr=(r['ids']==k)&r['valid'];mc=(iids==k)&np.isfinite(dep)
 if mr.sum()<30 or mc.sum()<30:continue
 rp=np.median(r['points'][mr],axis=0);wp=np.median(world[mc],axis=0)
 refcent.append(rp);curcent.append(wp)
 if g in structure:
  nr=np.median(r['normals'][mr],axis=0);nw=R0@D@np.median(norm[mc],axis=0)
  if min(np.linalg.norm(nr),np.linalg.norm(nw))>.2:pairs.append((g,nr/np.linalg.norm(nr),nw/np.linalg.norm(nw),rp,wp))
def hypothesis(A,t,label,scale):
 rot=A@D;delta=Matrix(R0.T@rot).to_euler('XYZ');q=np.r_[t-pos0,list(delta),cached[6]]
 return label,q,{'scale':float(scale),'position':t.tolist()}
seeds=[('current',zero),('depth_direction',cached)];initializers=[]
if len(pairs)>=2:
 aa=np.array([p[1] for p in pairs]);bb=np.array([p[2] for p in pairs]);u,sv,vt=np.linalg.svd(bb.T@aa);fix=np.eye(3);fix[-1,-1]=np.linalg.det(u@vt);A=u@fix@vt
 # Solve current plane offsets for translation and unknown monocular scale.
 M=np.array([np.r_[nw,-np.dot(nr,rp)] for _,nr,nw,rp,wp in pairs]);v=np.array([np.dot(nw,wp) for _,nr,nw,rp,wp in pairs]);sol,_,rank,_=np.linalg.lstsq(M,v,rcond=None)
 if rank==4 and .01<sol[3]<100 and np.linalg.norm(M@sol-v)<.25:
  name,q,info=hypothesis(A,sol[:3],'room_planes',sol[3]);seeds.append((name,q));initializers.append({'method':name,'rank':int(rank),**info})
 else:initializers.append({'method':'room_planes','status':'partial','reason':'plane translation/scale underconstrained or inconsistent','rank':int(rank)})
if len(refcent)>=3:
 X=np.array(refcent);Y=np.array(curcent);xc=X.mean(0);yc=Y.mean(0);U,sv,V=np.linalg.svd((Y-yc).T@(X-xc));fix=np.eye(3);fix[-1,-1]=np.linalg.det(U@V);A=U@fix@V
 scale=float(np.sum(sv*np.diag(fix))/max(np.sum((X-xc)**2),1e-9));t=yc-scale*A@xc
 if .01<scale<100:
  name,q,info=hypothesis(A,t,'object_constellation',scale);seeds.append((name,q));initializers.append({'method':name,**info})
route='structure' if len(pairs)>=2 else 'objects'
if cfg.get('route') in ['structure','objects']:route=cfg['route']
seeds=[(n,q) for n,q in seeds if not(route=='objects' and n=='room_planes')]
if cfg.get('probe_only'):seeds=[('current',zero)]
bounds=np.array([2.5,3.,1.,.4,.65,.15,.5]);best_candidates=[];tick=time.perf_counter()
for label,seed in seeds:
 p=np.clip(seed,-bounds,bounds);best=score(p);step=np.array([.35,.45,.15,.045,.065,.014,.065])
 # Orientation + focal, then position, then small joint refinement.
 phases=[([3,4,5,6],1.),([0,1,2],1.),(list(range(7)),.5),(list(range(7)),.25)] if not cfg.get('probe_only') else []
 for indices,factor in phases:
  for sweep in range(2):
   changed=False
   for j in indices:
    opts=[]
    for sign in [-1,1]:
     q=p.copy();q[j]=np.clip(q[j]+sign*step[j]*factor,-bounds[j],bounds[j]);opts.append((score(q),q))
    value,q=min(opts,key=lambda x:x[0])
    if value<best-1e-5:p=q;best=value;changed=True
   if not changed:break
 check,_=score(p,128,True);best_candidates.append({'seed':label,**check});log('search',seed=label,loss=check['loss'],calls=calls)
best=min(best_candidates,key=lambda x:x['loss']);chosen=best['parameters'] if best['loss']<baseline['loss'] else zero.tolist()
final,arrays=score(chosen,256,True);base256,_=score(zero,256,True)
alternative=max(best_candidates+[{'parameters':zero.tolist(),**baseline}],key=lambda x:x['mean_iou'])['parameters']
alt256,_=score(alternative,256,True)
np.savez(out/'camera_selected_geometry.npz',depth=arrays[0],ids=arrays[1],normals=arrays[2])
fit_seconds=time.perf_counter()-tick
report={'protocol':'fit_camera_v1','route':route,'initializers':initializers,'anchors':anchors,'baseline128':baseline,'cache_seed128':cached_score,'candidates128':best_candidates,'baseline256':base256,'selected256':final,'alternative256':alt256,'selected_parameters':chosen,'fit_seconds':fit_seconds,'bvh_seconds':bvh_seconds,'evaluations':calls,'model_calls':0,'model_input_tokens':0,'model_output_tokens':0,'limitations':['cached depth/intrinsics are predictions','semantic masks may include host/attachment mismatch','128 and 256 checks reuse reference observations, not independent ground truth','fixed geometry; residual object/layout error remains','supplied anchors are fitted constraints, not independent validation'],'trace':trace}
write('camera_fit.json',report)
# Same geometry/materials/lights for all candidate pictures. Reference file is unchanged.
s.render.resolution_x=cfg['reference_size'][0];s.render.resolution_y=cfg['reference_size'][1];s.render.resolution_percentage=100
s.render.engine='CYCLES';s.render.image_settings.file_format='PNG';s.cycles.samples=cfg.get('preview_samples',12);s.cycles.use_denoising=True
try:
 pref=bpy.context.preferences.addons['cycles'].preferences;pref.compute_device_type='OPTIX';pref.get_devices()
 for dev in pref.devices:dev.use=dev.type!='CPU'
 s.cycles.device='GPU'
except Exception:pass
for label,p in ([('camera_fit',zero)] if cfg.get('probe_only') else [('baseline',zero),('alternative',alternative),('camera_fit',chosen)]):
 apply(p);s.render.filepath=str(out/(label+'.png'));t=time.perf_counter();bpy.ops.render.render(write_still=True);log('render_'+label,seconds=time.perf_counter()-t)
 if label=='alternative':write('alternative_patch.json',{'kind':'camera','source_sha256':cfg['source_sha256'],'camera_name':cam.name,'original_camera':camera0,'matrix_world':np.array(cam.matrix_world).tolist(),'lens':cam.data.lens})
apply(chosen);s.render.filepath=str(out/'camera_fit.png');s.render.resolution_percentage=100
write('camera_patch.json',{'kind':'camera','source_sha256':cfg['source_sha256'],'camera_name':cam.name,'original_camera':camera0,'matrix_world':np.array(cam.matrix_world).tolist(),'lens':cam.data.lens})
for k,v in render0.items():setattr(s.render,k,v)
for k,v in cycles0.items():setattr(s.cycles,k,v)
for k,v in image0.items():setattr(s.render.image_settings,k,v)
if not cfg.get('probe_only'):
 bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(out/'camera_candidate.blend'))
report['wall_seconds']=time.perf_counter()-start;report['final_camera']={'position':list(cam.matrix_world.translation),'rotation_euler':list(cam.matrix_world.to_euler()),'lens':cam.data.lens};write('camera_fit.json',report)
log('camera_done',wall_seconds=report['wall_seconds'])

manifest=report
