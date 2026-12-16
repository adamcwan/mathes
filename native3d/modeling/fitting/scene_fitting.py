"""Prepare reference observations and run isolated camera and lighting fits."""

from pathlib import Path
import json
import sys
import time
import uuid
from contextlib import contextmanager

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from native3d.runtime.storage import read, digest, write, locked
from native3d.modeling.shared_snapshots import SnapshotSession, fingerprint


ALIASES = {'wall_back':'back_wall', 'wall_left':'left_wall', 'wall_right':'right_wall'}

def resolve_inputs(perception_ref, reference_image=None, overrides=None):
    p=Path(perception_ref).resolve(); folder=p if p.is_dir() else p.parent
    override=dict(overrides or {})
    context=read(folder/'reference_geometry.json',{})
    request=read(folder/'geometry3d_request.json',{}).get('reference',{})
    reference=Path(reference_image or folder/'reference.png').resolve()
    checksum=digest(reference)
    expected=override.get('reference_sha256') or context.get('reference_sha256')
    if expected and expected!=checksum: raise ValueError('Reference and perception cache differ')
    geometry=override.get('depth') or context.get('geometry_path') or request.get('geometry_path')
    camera=override.get('camera') or context.get('camera_path') or request.get('camera_path')
    masks=override.get('masks') or read(folder/'reference_mask_bindings.json',{})
    # These are retained explicit instance bindings, never guessed from mask order.
    if not geometry or not masks: raise ValueError('Cached depth/instance masks unavailable; supply retained evidence bindings, no inference was started')
    geometry=Path(geometry).resolve(); geometry_sha=digest(geometry)
    if context.get('geometry_sha256') and not override.get('depth') and context['geometry_sha256']!=geometry_sha:
        raise ValueError('Cached reference geometry changed')
    aliases={**ALIASES,**override.get('instance_aliases',{})}
    masks={aliases.get(k,k):str(Path(v).resolve()) for k,v in masks.items() if v}
    groups=list(masks)
    cam=read(Path(camera),{}) if camera else {}
    with Image.open(reference) as im: size=list(im.size)
    mask_hashes={k:digest(Path(v)) for k,v in masks.items()}
    for v in masks.values():
        with Image.open(v) as im:
            if list(im.size)!=size: raise ValueError('Mask and reference pixel frames differ; provide aligned retained masks')
    return dict(reference=str(reference),reference_sha256=checksum,reference_size=size,
        depth=str(geometry),depth_sha256=geometry_sha,camera=str(camera) if camera else None,
        camera_sha256=digest(Path(camera)) if camera else None,
        cached_fov_deg=cam.get('horizontal_fov_deg'),groups=groups,masks=masks,mask_hashes=mask_hashes,
        instance_aliases=aliases,object_groups=override.get('object_groups',{}),
        anchors=override.get('anchors',[]),light_ids=override.get('light_ids',groups),
        correspondence_note='Retained instance bindings; inspect ambiguity rather than guessing a wall ID')

def prepare_arrays(cfg, out):
    """Keep original RGB untouched; small arrays are numerical probes only."""
    with np.load(cfg['depth']) as g:
        pts=g['points_camera']; valid=g['valid_mask'].astype(bool)
        K=g['K'].copy() if 'K' in g else None
    depth=pts[:,:,2];valid &= np.isfinite(pts).all(2)&(depth>0)
    du=np.roll(pts,-1,axis=1)-np.roll(pts,1,axis=1)
    dv=np.roll(pts,-1,axis=0)-np.roll(pts,1,axis=0)
    normals=np.cross(du,dv);normals/=np.maximum(np.linalg.norm(normals,axis=2,keepdims=True),1e-9)
    normals[np.sum(normals*pts,axis=2)>0]*=-1
    valid[[0,-1],:]=False;valid[:,[0,-1]]=False
    if not cfg.get('cached_fov_deg') and K is not None:
        cfg['cached_fov_deg']=float(np.degrees(2*np.arctan(depth.shape[1]/(2*K[0,0]))))
    for w in (64,128,256):
        h=round(w*cfg['reference_size'][1]/cfg['reference_size'][0]);sz=(w,h)
        ids=np.zeros((h,w),np.int16)
        rows=[(k,np.asarray(Image.open(v).convert('L').resize(sz,Image.Resampling.NEAREST))>127) for k,v in cfg['masks'].items()]
        for k,m in sorted(rows,key=lambda x:-x[1].sum()):ids[m]=cfg['groups'].index(k)+1
        ys=np.minimum(((np.arange(h)+.5)*depth.shape[0]/h).astype(int),depth.shape[0]-1)
        xs=np.minimum(((np.arange(w)+.5)*depth.shape[1]/w).astype(int),depth.shape[1]-1)
        index=(ys[:,None],xs)
        np.savez(out/f'ref_{w}.npz',ids=ids,depth=depth[index],valid=valid[index],
            points=pts[index],normals=normals[index],
            distance=np.array([distance_transform_edt(ids!=i)/w for i in range(1,len(cfg['groups'])+1)]),
            rgb=np.asarray(Image.open(cfg['reference']).convert('RGB').resize(sz,Image.Resampling.LANCZOS))/255.)


ROOT=Path(__file__).resolve().parent

def _worker(engine, source, out, name, cfg, deadline):
    body = """import runpy
manifest = None
if spec['lighting_probe']:
    import bpy
    preflight = runpy.run_path(spec['world_worker'])['lighting_preflight']
    manifest = preflight(bpy.context.scene)
if manifest is None:
    manifest = runpy.run_path(spec['worker'], init_globals={'spec':spec})['manifest']
"""
    spec = dict(out=str(out), worker=str(ROOT/name), world_worker=str(ROOT/'fitting_world.py'),
                lighting_probe=cfg.get('probe_only') and name=='fitting_camera_blender.py')
    return engine._run(source, out/'worker', body, spec, timeout=deadline.remaining('execution'))

@contextmanager
def _gpu(config, deadline):
    from native3d.creator.generation.local_mesh import LocalGPUQueue
    from native3d.creator.local import _lease
    path=config.get('gpu_lock_path')
    if not path: raise ValueError('scene_fitting.gpu_lock_path must use the shared local GPU queue')
    with LocalGPUQueue(path).slot(deadline,'scene_fitting') as gpu:
        class Adapter:
            def spawn(self,args,kwargs):return gpu.spawn(*args,**kwargs)
            def completed(self,process):pass
        token=_lease.set(Adapter())
        try:yield
        finally:_lease.reset(token)

def _capture(engine,source,folder,session):
    ref=session.validate(source);sha=ref['sha256'];root=folder/'captures'/sha
    # Our published candidates are already packed immutable outputs. Verify their
    # bytes against the service receipt, then share them instead of recapturing.
    if source.is_relative_to(folder/'jobs'):
        receipt=read(source.parent/'result.json',{})
        if receipt.get('output_hashes',{}).get(str(source))==sha and receipt.get('candidate_path')==str(source):
            return {'path':str(source),'sha256':sha,'source_sha256':sha,'dependencies':[],
                    'cache_hit':True,'transport':'verified_published_fit_candidate'}
    root.mkdir(parents=True,exist_ok=True)
    with locked(root/'capture.lock',timeout=120):
        entry=read(root/'capture.json',{})
        valid=entry and Path(entry['path']).is_file() and digest(Path(entry['path']))==entry['sha256']
        if valid:
            valid=all(Path(x['path']).is_file() and digest(Path(x['path']))==x['sha256'] for x in entry.get('dependencies',[]))
        if not valid:
            target=root/(uuid.uuid4().hex+'.blend')
            manifest=engine.snapshot_external(source,target,fast=True)
            entry={'path':str(target),'sha256':digest(target),'source_sha256':sha,'dependencies':manifest.get('external_dependencies',[])}
            write(root/'capture.json',entry)
        entry={**entry,'cache_hit':bool(valid)}
        session.validate(entry['path'],entry['sha256'])
        return entry

def _lighting_validation(out):
    tiles=read(out/'light_tiles.json');ref=np.load(out/'ref_256.npz')['rgb'];sz=(ref.shape[1],ref.shape[0])
    def measure(name):
        im=np.asarray(Image.open(out/name).convert('RGB').resize(sz,Image.Resampling.LANCZOS))/255.
        rows={True:[],False:[]}
        for t in tiles:rows[t['split']].append(np.median(im[t['yy'],t['xx']],axis=0)-t['target'])
        return {'train_rgb_mae':float(np.abs(rows[False]).mean()),'holdout_rgb_mae':float(np.abs(rows[True]).mean())}
    return {'before':measure('camera_fit.png'),'after':measure('camera_light_fit.png')}

def fit(service,run_id,scene_path,perception_ref=None,reference_image=None,mode=None,anchors=None,evidence_overrides=None,operation='camera'):
    started=time.perf_counter();config=getattr(service.specialists,'config',{}).get('scene_fitting',{})
    runtime=getattr(service,'runtime',None)
    if runtime is not None:runtime.assert_current(service.specialists.config)
    paths=service.paths(run_id);state=read(paths.state,{})
    if not state:raise ValueError('Initialize the run before fitting')
    mode=mode or config.get('mode','legacy')
    if mode not in ('occlusion_v1','legacy'):raise ValueError('Unknown fitting mode')
    perception_ref=perception_ref or state.get('perception_source',{}).get('path')
    if not perception_ref:raise ValueError('perception_ref is needed for the first fit; reuse the retained Perception report')
    cfg=resolve_inputs(perception_ref,reference_image,evidence_overrides)
    if mode=='legacy':
        return {'ok':True,'run_id':run_id,'mode':'legacy','status':'legacy_evidence_only','camera_evidence_path':cfg.get('camera'),
                'limitations':['Legacy Perception camera evidence is retained; no scene-space optimization or lighting fit was performed.'],'model_calls':0}
    cfg.update(route=config.get('camera_route','auto'),preview_samples=config.get('preview_samples',12),python=sys.executable)
    if anchors is not None:cfg['anchors']=anchors
    from native3d.creator.generation.local_mesh import MeshDeadline
    deadline=MeshDeadline(config.get('timeout_seconds',300));folder=paths.root/'fitting';folder.mkdir(parents=True,exist_ok=True)
    session=SnapshotSession()
    try:
        session.validate(cfg['reference'],cfg['reference_sha256'])
        session.validate(cfg['depth'],cfg['depth_sha256'])
        if cfg.get('camera'):session.validate(cfg['camera'],cfg['camera_sha256'])
        for group,path in cfg['masks'].items():session.validate(path,cfg['mask_hashes'][group])
        tick=time.perf_counter();capture=_capture(service.engine,Path(scene_path).resolve(),folder,session);capture_seconds=time.perf_counter()-tick
        cfg.update(source=str(Path(scene_path).resolve()),source_sha256=capture['source_sha256'],frozen=capture['path'])
        code={p.name:digest(p) for p in ROOT.glob('fitting*.py')};code['scene_fitting.py']=digest(Path(__file__))
        key=fingerprint({'operation':operation,'config':cfg,'capture':capture['sha256'],'code':code,'blender':service.engine.executable})
        out=folder/'jobs'/key;out.mkdir(parents=True,exist_ok=True)
        with locked(out/'fit.lock',timeout=deadline.remaining('queue')):
            cached=read(out/'result.json',{})
            outputs=cached.get('output_hashes',{})
            if cached and outputs and all(Path(p).is_file() and digest(Path(p))==v for p,v in outputs.items()):
                session.check_all()
                return {**cached,'cache_hit':True,'timings':{'request_seconds':time.perf_counter()-started,'capture_seconds':capture_seconds,'gpu_queue_seconds':0,'worker_seconds':0},'original_timings':cached['timings']}
            tick=time.perf_counter();prepare_arrays(cfg,out);prepare_seconds=time.perf_counter()-tick
            cfg['probe_only']=operation=='lighting';cfg['preview_samples']=24 if operation=='lighting' else cfg['preview_samples']
            write(out/'manifest.json',cfg)
            queued=time.perf_counter()
            with _gpu(config,deadline):
                queue_seconds=time.perf_counter()-queued;tick=time.perf_counter()
                camera=_worker(service.engine,capture['path'],out,'fitting_camera_blender.py',cfg,deadline)
                if operation=='lighting':
                    if camera.get('status') == 'skipped':
                        session.check_all()
                        return {'ok': True, 'run_id': run_id, 'run_root': str(paths.root),
                                'operation': 'fit_lighting', 'mode': mode, 'status': 'skipped',
                                'cache_hit': False, 'scene_unchanged': True, 'snapshot': capture,
                                'source_sha256': capture['source_sha256'], 'model_calls': 0,
                                'world_mode': camera['world_mode'], 'limitations': [camera['reason']],
                                'next_action': 'Keep the existing lighting or provide an adjustable lamp or World strength.',
                                'artifacts': [], 'timings': dict(capture_seconds=capture_seconds,
                                    prepare_seconds=prepare_seconds, gpu_queue_seconds=queue_seconds,
                                    worker_seconds=time.perf_counter()-tick, request_seconds=time.perf_counter()-started)}
                    details=_worker(service.engine,capture['path'],out,'fitting_light_blender.py',cfg,deadline)
                else:details=camera
                worker_seconds=time.perf_counter()-tick
            if operation=='camera':
                before=details['baseline256'];after=details['selected256']
                regressions=[{'instance_id':g,'before':v,'after':after['iou_by_group'].get(g,0)} for g,v in before['iou_by_group'].items() if after['iou_by_group'].get(g,0)<v-.05]
                status='unchanged' if after['loss']>=before['loss'] else ('tradeoff' if regressions else 'candidate')
                metrics={'before':{k:before[k] for k in ['mean_iou','depth_log_error']},'after':{k:after[k] for k in ['mean_iou','depth_log_error']},'regressions':regressions}
                preview='camera_fit.png';candidate='camera_candidate.blend';patch='camera_patch.json';baseline='baseline.png'
            else:
                metrics=_lighting_validation(out);eligible=metrics['after']['holdout_rgb_mae']<metrics['before']['holdout_rgb_mae']
                status='candidate' if eligible else 'rejected_holdout';details['actual_validation']=metrics;details['eligible']=eligible;write(out/'light_fit.json',details)
                preview='camera_light_fit.png';candidate='camera_light_candidate.blend';patch='light_patch.json';baseline='camera_fit.png'
            images=[cfg['reference'],str(out/baseline),str(out/preview)]
            alternatives=[]
            if operation=='camera' and (out/'alternative.png').is_file():
                images.append(str(out/'alternative.png'))
                alternatives=[{'preview':str(out/'alternative.png'),'patch_path':str(out/'alternative_patch.json'),
                               'metrics':camera.get('alternative256'),
                               'selection':'highest visible semantic IoU among searched candidates; still requires visual comparison'}]
            result={'ok':True,'run_id':run_id,'run_root':str(paths.root),'operation':'fit_'+operation,'mode':mode,'status':status,
                'cache_hit':False,'source_sha256':capture['source_sha256'],'snapshot':capture,'scene_unchanged':True,
                'route':camera.get('route'),'metrics':metrics,'candidate_path':str(out/candidate),'patch_path':str(out/patch),
                'baseline_preview':str(out/baseline),'preview':str(out/preview),'result_path':str(out/'result.json'),
                'alternatives':alternatives,
                'details_path':str(out/('camera_fit.json' if operation=='camera' else 'light_fit.json')),
                'timings':dict(capture_seconds=capture_seconds,prepare_seconds=prepare_seconds,gpu_queue_seconds=queue_seconds,worker_seconds=worker_seconds,request_seconds=time.perf_counter()-started),
                'model_calls':0,'usage':{'input_tokens':0,'output_tokens':0,'cached_input_tokens':0},
                'limitations':details.get('limitations',[]),'next_action':'Compare actual previews; apply a chosen patch through the existing scene editor. Candidate status is not a Verifier verdict.',
                'artifacts':[{'path':p,'kind':'image','mime_type':'image/png','artifact_id':'fit_'+str(i)+'_'+key[:10]} for i,p in enumerate(images)]}
            result['output_hashes']={str(out/n):digest(out/n) for n in [preview,baseline,candidate,patch]}
            for item in alternatives:
                for field in ['preview','patch_path']:result['output_hashes'][item[field]]=digest(Path(item[field]))
            session.check_all()
            result['timings']['request_seconds']=time.perf_counter()-started
            write(out/'result.json',result)
            return result
    finally:session.stack.close()
