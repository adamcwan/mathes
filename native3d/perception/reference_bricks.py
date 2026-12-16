"""Precompute reusable reference camera and major-node SAM3D evidence.

Bindings from Perception take precedence. Automatic matches are explicitly
provisional and retain crops/masks, costs and coverage for the evidence reviewer.
"""
import json,sys,time,os,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.optimize import linear_sum_assignment
from native3d.runtime.storage import read,write,digest


def _context_from_private(private):
    geometry=private.get('geometry')
    if not geometry:return None
    masks=list(private.get('candidates',{}).values())
    return {'protocol':'reference_geometry_context_v1',
        'reference_sha256':digest(Path(private['image'])),
        'geometry_path':geometry,'geometry_sha256':digest(Path(geometry)),
        'geometry_provider':private.get('geometry_provider') or Path(geometry).stem.removesuffix('_geometry'),
        'masks':[{**m,'mask_sha256':digest(Path(m['mask_path']))} for m in masks],
        'camera_path':private.get('camera',{}).get('cache_path')}


def publish_geometry_context(folder,private):
    """Persist selected typed evidence independently of optional SAM3D success."""
    context=_context_from_private(private)
    if context:write(Path(folder)/'reference_geometry.json',context)


def _load_geometry_context(folder,reference,geometry,selected):
    source=folder/'reference_geometry.json';context=read(source,{})
    if not context:
        # Compatibility with retained runs: follow the selected evidence pointer,
        # never scan attempts and accidentally choose a superseded plan.
        evidence=read(folder/'perception_evidence.json',{})
        overlay=evidence.get('candidate_overlay_path')
        if overlay and evidence.get('reference_sha256')==digest(reference):
            source=Path(overlay).parent/'bundle_private.json';private=read(source,{})
            if private and private.get('reference_sha256')==digest(reference):
                try:context=_context_from_private(private)
                except (OSError,KeyError):context=None
    if not context:return None,{'status':'absent'}
    status={'status':'rejected','source':str(source)}
    try:
        if context.get('protocol')!='reference_geometry_context_v1':raise ValueError('unknown_protocol')
        if context['reference_sha256']!=digest(reference):raise ValueError('reference_changed')
        if selected and context.get('geometry_provider')!=selected:raise ValueError('provider_changed')
        retained=Path(context['geometry_path'])
        if digest(retained)!=context['geometry_sha256']:raise ValueError('geometry_changed')
        if geometry is not None and digest(geometry)!=context['geometry_sha256']:raise ValueError('geometry_mismatch')
        for row in context['masks']:
            if digest(Path(row['mask_path']))!=row['mask_sha256']:raise ValueError('mask_changed')
    except (OSError,KeyError,ValueError) as exc:
        return None,{**status,'reason':str(exc)}
    return context,{'status':'validated','source':str(source)}


def ensure_reference_geometry(image,folder,geometry,masks,config):
    """One local brick batch when the chosen Perception chain lacks 3D inputs."""
    modules()
    from pipeline.camera_fit import surface_role
    has_floor=any(surface_role(r)=='floor' for r in masks)
    has_wall=any(surface_role(r)=='wall' for r in masks)
    if geometry is not None and has_floor and has_wall:return geometry,masks
    root=stack_root();dest=Path(folder)/'inference/reference3d/auto_geometry';dest.mkdir(parents=True,exist_ok=True)
    _,cached_masks,_=modules();cached=dest/'results.json'
    if not cached.exists():
        requests=[{'recipe':'segment','mask_provider':'sam3',
            'prompt':'floor . wall . chair . armchair . sofa . table . coffee table . cabinet . shelving unit . bed'},
            {'recipe':'geometry','provider':'moge2'}]
        write(dest/'requests.json',requests)
        python=config.get('vision_python') or sys.executable
        env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONUTF8':'1'}
        command=[python,'-m','pipeline.bricks','--image',str(image),'--requests',str(dest/'requests.json'),'--out',str(dest)]
        with (dest/'runtime.log').open('w',encoding='utf-8') as log:
            subprocess.run(command,cwd=root,env=env,stdout=log,stderr=log,check=True,
                timeout=config.get('reference_timeout_seconds',600),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    masks=masks+cached_masks(dest)
    generated=dest/'moge2_geometry.npz'
    return geometry or (generated if generated.exists() else None),masks

def stack_root():
    from native3d.dependencies import BACKEND
    return BACKEND

def modules():
    root=stack_root()
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    from pipeline.camera_fit import reference_camera,cached_masks,compare_camera
    return reference_camera,cached_masks,compare_camera

def kind(text):
    text=text.lower()
    if text.startswith(('wall','floor','plant','bin','rug','lamp')):return None
    for name,words in [('armchair',('armchair','arm_front','arm_rear','扶手椅')),('chair',('chair','办公椅','椅子')),
        ('sofa',('sofa','couch','沙发')),('coffee table',('coffee','茶几')),('conference table',('conference','table','会议桌','餐桌')),
        ('shelving unit',('shelf','shelving','bookcase','层架','书架')),('cabinet',('cabinet','console','credenza','pedestal','file_','dresser','sideboard','chest of drawers','drawer_chest','柜')),
        ('bed',('bed','床'))]:
        if any(w in text for w in words):return name
    return None

def automatic_targets(perception,masks,geometry,frame):
    explicit=read(Path(perception).parent/'reference_mask_bindings.json',{})
    data=read(perception);assets=data['assets'];layout=data.get('layout') or {};rows=[]
    with np.load(geometry) as g:points=g['points_camera'];valid=g['valid_mask']
    T=np.array(frame['camera_to_relative']);h,w=valid.shape
    candidates=[]
    for m in masks:
        k=kind(m.get('label',''))
        if not k:continue
        mask=np.asarray(Image.open(m['mask_path']).convert('L').resize((w,h),Image.Resampling.NEAREST))>0
        samples=points[mask&valid];samples=samples[np.isfinite(samples).all(1)]
        if len(samples)<30:continue
        centre=np.median(samples,axis=0)@T[:3,:3].T+T[:3,3]
        # Suppress alternate detector labels for the same physical silhouette.
        if any(k==c['kind'] and np.linalg.norm(centre-c['centre'])<.08 for c in candidates):continue
        candidates.append({'kind':k,'centre':centre,'mask_path':m['mask_path'],'label':m.get('label')})
    for iid,a in assets.items():
        if iid in explicit and explicit[iid] and kind(iid+' '+str(a)):
            rows.append({'instance_id':iid,'mask_path':explicit[iid],'association_basis':'explicit_reference_mask_binding','association_cost':0.})
    def normalized(x):
        x=np.asarray(x,float);return (x-x.mean(0))/np.maximum(x.std(0),.1)
    for k in sorted({c['kind'] for c in candidates}):
        nodes=[i for i,a in assets.items() if i not in explicit and kind(i+' '+str(a))==k and (layout.get(i) or {}).get('position_xyz')]
        cs=[c for c in candidates if c['kind']==k and c['mask_path'] not in explicit.values()]
        if not nodes or not cs:continue
        n=normalized([layout[i]['position_xyz'][:2] for i in nodes]);c=normalized([x['centre'][:2] for x in cs])
        cost=np.linalg.norm(n[:,None]-c[None,:],axis=2);ii,jj=linear_sum_assignment(cost)
        for i,j in zip(ii,jj):rows.append({'instance_id':nodes[i],'mask_path':cs[j]['mask_path'],
            'association_basis':'provisional_category_and_relative_layout','association_cost':float(cost[i,j])})
    return rows

def prepare(perception,config=None,run_sam=True):
    start=time.perf_counter();perception=Path(perception);folder=perception.parent
    reference=folder/'reference.png';evidence=folder/'inference/evidence';config=config or {}
    reference_camera,cached_masks,_=modules();masks=cached_masks(evidence)
    # New submissions retain explicit shell masks; older runs can disclose them
    # through the same sidecar rather than guessing an unlabelled PNG's identity.
    masks += read(folder/'reference_shell_masks.json',[])
    selected=config.get('geometry_provider')
    geometry=(evidence/(selected+'_geometry.npz')) if selected else next((evidence/n for n in ('moge2_geometry.npz','da3_small_geometry.npz','vggt_geometry.npz') if (evidence/n).is_file()),None)
    if geometry is not None and not geometry.is_file():geometry=None
    context,context_status=_load_geometry_context(folder,reference,geometry,selected)
    if context:
        geometry=geometry or Path(context['geometry_path'])
        # Complete selected masks retain both structural and object roles.
        masks=context['masks']
    try:
        if config.get('allow_auto_geometry',True):geometry,masks=ensure_reference_geometry(reference,folder,geometry,masks,config)
    except Exception as exc:
        write(folder/'inference/reference3d/auto_geometry_failure.json',{'error':str(exc),'status':'failed'})
    if geometry is None:return {'status':'unavailable','limitations':['Reference geometry cache missing']}
    out=folder/'inference/reference3d'
    camera=reference_camera(reference,geometry,masks,out/'camera',
                            **({'reuse':context.get('camera_path')} if context else {}))
    if config.get('explicit_only') and camera.get('frame'):
        known=read(perception)['assets'];bindings=read(folder/'reference_mask_bindings.json',{})
        targets=[{'instance_id':i,'mask_path':p,'association_basis':'explicit_reference_mask_binding','association_cost':0.}
                 for i,p in bindings.items() if i in known and p]
    else:targets=automatic_targets(perception,masks,geometry,camera['frame']) if camera.get('frame') else []
    sidecar={'request':{'reference':{'geometry_path':str(geometry),'camera_path':camera['cache_path']},
        'orientation_asset_ids':[],'current':{'width':config.get('raster_width',192)},'screen_depth':True},
        'reference_sha256':digest(reference),'geometry_provider':selected or geometry.name.removesuffix('_geometry.npz'),
        'camera_evidence':camera,'reference_context':context_status,'pose_coverage':{},'timings':{}}
    if run_sam and targets:
        from pipeline.sam3d_brick import run_layout
        from native3d.verifier.geometry.evidence import seating_front
        t=time.perf_counter()
        try:
            result=run_layout(reference,targets,geometry,camera['frame'],out,timeout=config.get('reference_timeout_seconds',600),
                              gpu_lock_path=config.get('gpu_lock_path'))
            sam=read(Path(result['evidence_path']));known={r['instance_id']:r for r in targets};front_cards=[]
            for job in sam['jobs']:
                for node in job['nodes']:
                    node.update({k:v for k,v in known[node['instance_id']].items() if k not in ('mask_path','instance_id')})
                    node['mask_path']=known[node['instance_id']]['mask_path']
                    cue=seating_front(np.load(node['raw_pose_ref'])['voxel']) if kind(node['instance_id']+' '+str(read(perception)['assets'].get(node['instance_id']))) in ('chair','armchair','sofa') else {}
                    if cue.get('status')=='estimated':
                        node['front_local']=cue['front_local'];node['front_evidence']='Coarse seating back-height/opening estimate; reviewer must compare the source crop and axis projection.'
                        node['front_status']='estimated';node['front_cue']=cue
                        from native3d.verifier.geometry.evidence import yaw_from_front
                        front=np.array(node['object_to_relative'])[:3,:3]@cue['front_local'];front/=np.linalg.norm(front)
                        node['front_relative']=front.tolist();node['yaw_deg']=round(yaw_from_front(front),3)
                    else:node['front_status']='ambiguous';node['front_local']=None
                    front_cards.append(node['overlay_path'])
            # Interpretation is a separate sidecar: preserve raw inference cache.
            path=out/'sam3d_semantic.json';write(path,sam)
            ids=[n['instance_id'] for j in sam['jobs'] for n in j['nodes']]
            sidecar['request']['reference']['sam3d_path']=str(path);sidecar['request']['orientation_asset_ids']=ids
            sidecar['request']['current']['seating_ids']=[i for i in ids if kind(i+' '+str(read(perception)['assets'].get(i))) in ('chair','armchair','sofa')]
            sidecar['pose_coverage']={'requested_ids':[r['instance_id'] for r in targets],'measured_ids':ids,
                'semantic_front_estimated_ids':[n['instance_id'] for j in sam['jobs'] for n in j['nodes'] if n.get('front_local') is not None],
                'unmapped_major_ids':[i for i,a in read(perception)['assets'].items() if kind(i+' '+str(a)) and i not in ids],
                'associations':targets,'limitations':['Provisional mask associations and coarse canonical fronts require visual review; unknown front is not a measured yaw.']}
            sidecar['timings']['sam3d_seconds']=time.perf_counter()-t
            sidecar['timings']['sam3d_original_batch_seconds']=sam.get('total_seconds')
        except Exception as exc:
            sidecar['pose_coverage']={'status':'failed','error':str(exc),'requested_ids':[r['instance_id'] for r in targets]}
    sidecar['timings']['total_seconds']=time.perf_counter()-start
    write(folder/'geometry3d_request.json',sidecar);return sidecar
