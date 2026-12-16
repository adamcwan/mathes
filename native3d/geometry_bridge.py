"""Optional compact_bbox_v2 3D evidence. No model requests, retries or verdicts."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from PIL import Image,ImageDraw
from .storage import digest,read,write,locked
from .geometry_evidence import orientation_difference,similarity,yaw_from_front
from .geometry_fronts import seating_front

PROTOCOL='compact_geometry3d_v1'


def _signature(task,request,config=None):
    # Compatibility seam for offline identity tests. Live calls use the bounded
    # subprocess preflight, including directory/receipt preparation.
    from .geometry_cache import signature
    return signature(task,request,config)[0]


def _direction_card(reference,current,path,label):
    image=Image.new('RGB',(760,300),'#f6f6f6');draw=ImageDraw.Draw(image)
    for cx,front,title,color in [(190,reference,'REFERENCE','#17803d'),(570,current,'CURRENT','#b63737')]:
        draw.text((cx-90,15),title+' '+label,fill='black')
        draw.line([(cx-100,160),(cx+100,160)],fill='#cccccc')
        draw.line([(cx,60),(cx,260)],fill='#cccccc')
        f=np.asarray(front,float);f=f/max(np.linalg.norm(f[:2]),1e-8)
        end=(cx-f[0]*90,160+f[1]*90);draw.line([(cx,160),end],fill=color,width=6)
        draw.ellipse((end[0]-6,end[1]-6,end[0]+6,end[1]+6),fill=color)
        draw.text((cx-90,270),'Camera-relative top view; +Y toward camera',fill='black')
    image.save(path)

def _pose_rgb_card(node,pose,reference_image,current_image,reference_camera,metadata,path):
    """Project estimated semantic fronts onto the actual RGB crops for review."""
    if not current_image.is_file() or not node.get('mask_path'):return
    from itertools import product
    F=np.array(reference_camera['frame']['camera_to_relative']);M=np.array(node['object_to_relative'])
    cloud=np.load(node['raw_pose_ref'])['voxel'];centre=np.median(cloud,axis=0)
    p=np.linalg.inv(F)@np.r_[M[:3,:3]@centre+M[:3,3],1.]
    f=np.linalg.inv(F)[:3,:3]@M[:3,:3]@node['front_local'];f/=np.linalg.norm(f)
    ref=Image.open(reference_image).convert('RGB');cur=Image.open(current_image).convert('RGB')
    Kr=np.array(reference_camera['K_pixels']);Kc=np.array(metadata['K'])
    Kc[0]*=cur.width/metadata['raster_wh'][0];Kc[1]*=cur.height/metadata['raster_wh'][1]
    cv=np.linalg.inv(np.array(metadata['camera_matrix_world'])@np.diag([1,-1,-1,1]))
    anchor=np.array(pose['anchor_world']);size=np.array(pose['size_world_aabb']);world=anchor+np.array([0,0,size[2]/2])
    q=cv@np.r_[world,1.];g=cv[:3,:3]@pose['front_world']
    def project(K,p):
        r=K@p;return r[:2]/r[2]
    def arrow(image,K,p,f,length,color):
        a=project(K,p);b=project(K,p+f*length);draw=ImageDraw.Draw(image)
        draw.line([tuple(a),tuple(b)],fill=color,width=5);v=b-a;v/=max(np.linalg.norm(v),1e-8);n=np.array([-v[1],v[0]])
        draw.polygon([tuple(b),tuple(b-v*15+n*8),tuple(b-v*15-n*8)],fill=color)
    arrow(ref,Kr,p[:3],f,max(.1,float(np.ptp(cloud@M[:3,:3].T,axis=0)[:2].max())*.5),'#ff3030')
    arrow(cur,Kc,q[:3],g,max(size[:2])*.5,'#00c8ff')
    mask=np.array(Image.open(node['mask_path']).convert('L'))>0;ys,xs=np.where(mask);box=[xs.min(),ys.min(),xs.max()+1,ys.max()+1]
    corners=np.array([world+np.array(s)*size/2 for s in product([-1,1],repeat=3)])
    points=np.c_[corners,np.ones(8)]@cv.T;uv=points[:,:3]@Kc.T;uv=uv[:,:2]/uv[:,2:]
    cb=[uv[:,0].min(),uv[:,1].min(),uv[:,0].max(),uv[:,1].max()]
    canvas=Image.new('RGB',(760,450),'white');draw=ImageDraw.Draw(canvas)
    for i,(im,b,title) in enumerate([(ref,box,'REFERENCE: red predicted front'),(cur,cb,'CURRENT: cyan mesh front estimate')]):
        b=np.array(b,float);pad=max(b[2]-b[0],b[3]-b[1])*.25;b+=np.array([-pad,-pad,pad,pad]);b=np.maximum(b,0);b[2]=min(b[2],im.width);b[3]=min(b[3],im.height)
        crop=im.crop(tuple(b));crop.thumbnail((370,350));canvas.paste(crop,(i*380+(370-crop.width)//2,45+(350-crop.height)//2))
        draw.text((i*380+8,25),title,fill='black')
    draw.text((8,5),node['instance_id']+' / reject arrows inconsistent with visible front-back cues',fill='black')
    draw.text((8,410),'Front estimates + conditional room fit: reviewer judges validity and significance.',fill='black')
    canvas.save(path)


def _region_card(report,profile,reference_image,path):
    """One legible image: RGB, paired reference/current Z and depth residual."""
    first=report['results'][0]
    arrays=np.load(Path(path).parent/(first['anchor_selection']+'_aligned.npz'))
    ref,cur,valid=arrays['depth_reference'],arrays['depth_current'],arrays['valid']
    valid=valid.astype(bool);combined=np.r_[ref[valid],cur[valid]]
    lo,hi=np.percentile(combined,[2,98]);h,w=ref.shape;pw=448;ph=round(h*pw/w)
    def color(values,maximum=None):
        q=np.nan_to_num(np.clip(values/maximum if maximum else (values-lo)/max(hi-lo,1e-8),0,1))
        rgb=np.stack([q*240,(1-q)*190,np.full_like(q,40)],-1).astype('uint8');rgb[~valid]=[90,90,90]
        return Image.fromarray(rgb).resize((pw,ph),Image.Resampling.NEAREST)
    canvas=Image.new('RGB',(pw*2,ph*2+110),'white');draw=ImageDraw.Draw(canvas)
    panels=[Image.open(reference_image).convert('RGB').resize((pw,ph)),color(ref),color(cur),color(arrays['residual'],.5)]
    titles=['REFERENCE RGB / numbered regions','REFERENCE predicted Z','CURRENT visible Z, reprojected','RELATIVE DEPTH RESIDUAL: red >= 50%']
    for i,panel in enumerate(panels):
        x=(i%2)*pw;y=(i//2)*(ph+24)+24
        canvas.paste(panel,(x,y));draw.text((x+6,y-18),titles[i],fill='black')
    names=[r['region'] for r in sorted(first['regions'],key=lambda r:r.get('symmetric_cloud_p90_over_table_diameter',-1),reverse=True)
           if r['region'] not in set(profile.get('control_regions',[]))][:3]
    for i,name in enumerate(names,1):
        x0,y0,x1,y1=profile['regions'][name]
        draw.rectangle((x0*pw,y0*ph+24,x1*pw,y1*ph+24),outline='yellow',width=2)
        draw.text((x0*pw,y0*ph+24),str(i),fill='yellow')
    y=ph*2+54
    draw.text((6,y),' | '.join(str(i+1)+': '+name for i,name in enumerate(names)),fill='black')
    draw.text((6,y+18),'Conditional MANUAL anchors; grey = no paired observation; residual is not repair responsibility.',fill='black')
    canvas.save(path)


def prepare_geometry3d(task,engine,folder,config=None):
    from .geometry_cache import CachePreparationError
    started=time.perf_counter()
    try:
        return _prepare_geometry3d(task,engine,folder,config)
    except CachePreparationError as exc:
        result={'protocol':PROTOCOL,'status':'partial','issues':[],'observations':[],
                'image_paths':[],'limitations':[str(exc)],
                'cache_preparation':{'status':'unavailable','code':exc.code,**exc.diagnostics},
                'timings':{'cache_preflight_seconds':time.perf_counter()-started},
                'model_calls':0,'agent_calls':0}
        write(Path(folder)/'geometry3d_bridge.json',result)
        return result


def _prepare_geometry3d(task,engine,folder,config=None):
    """Shared live/offline entry. Explicit request binds independent reference data.

    Cached current geometry is keyed by the actual saved scene and code hashes.
    A missing reference is unavailable, never a pass. Frozen evidence is not
    interpreted as a model's adjudication or an exact repair command.
    """
    start=time.perf_counter();folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    request=task.get('geometry3d_request')
    if not request:return {'status':'partial','issues':[],'observations':[],
                          'limitations':['No geometry3d request/reference cache configured.']}
    if not any(request.get('reference',{}).get(k) for k in ('geometry_path','sam3d_path')):
        return {'protocol':PROTOCOL,'status':'partial','issues':[],'observations':[], 'image_paths':[],
                'limitations':['Saved reference 3D bricks are unavailable; no legacy VGGT rerun or inferred pass.']}
    from .geometry_cache import preflight, CachePreparationError
    try:
        cache=preflight(task,request,config)
    except (OSError, ValueError) as exc:
        raise CachePreparationError('cache_preparation_failed',str(exc)) from exc
    root=Path(cache['root']);receipt_path=root/'receipt.json'
    write(folder/'cache_preparation.json',cache['diagnostics'])
    if cache['cached_result'] is not None:
        result=cache['cached_result']
        result['delivery']={'cache_hit':True,**cache['timings'],'wall_seconds':time.perf_counter()-start}
        write(folder/'geometry3d_bridge.json',result);return result
    from contextlib import ExitStack
    with ExitStack() as stack:
        try:stack.enter_context(locked(root/'cache.lock',timeout=float((config or {}).get('cache_lock_timeout_seconds',2))))
        except TimeoutError as exc:
            raise CachePreparationError('cache_lock_timeout','Geometry cache is busy; 3D evidence unavailable for this round.') from exc
        timings=dict(cache['timings']);tick=time.perf_counter()
        current_request={**request.get('current',{}),'orientation_asset_ids':request.get('orientation_asset_ids',[])}
        current_request['vectorized_mesh']=bool((config or {}).get('parallel_mesh',False))
        # If the caller supplied normal harness bindings, use them directly.
        if 'bindings' not in current_request:
            current_request['bindings']=task.get('asset_bindings',[])
            current_request['membership_mode']='exact'
        body="""
import sys
sys.path.insert(0,spec['project_root'])
from native3d.geometry_current_blender import export_current
manifest=export_current(spec['request'],spec['out'])
"""
        manifest=task.get('manifest',{});camera=manifest.get('cameras',{}).get(manifest.get('active_camera'),{})
        bound={r['instance_id']:r for r in current_request.get('bindings',[])}
        from .scene_contract import current_front
        fronts={iid:current_front(bound[iid],manifest) for iid in current_request['orientation_asset_ids']
                if iid in bound and bound[iid].get('front_evidence')}
        direct=(not request.get('region_profile') and not request.get('screen_depth') and bool(current_request['orientation_asset_ids']) and camera.get('matrix_world')
                and all(fronts.get(iid) is not None for iid in current_request['orientation_asset_ids']))
        if direct:
            exported={'metadata':{'camera_matrix_world':camera['matrix_world']},'manifest':manifest,
                'poses':{iid:{'status':'completed','front_world':fronts[iid],'binding':bound[iid],
                              'source':'existing_front_binding'} for iid in current_request['orientation_asset_ids']},
                'timings':{'raster_seconds':0.,'semantic_front_seconds':0.},'total_seconds':0.}
            write(root/'current/pose_assets.json',exported)
        else:
            exported=engine._run(Path(task['target']),root/'blender',body,
                {'project_root':str(Path(__file__).resolve().parents[1]),'request':current_request,'out':str(root/'current')},
                timeout=float((config or {}).get('timeout_seconds',90)))
        timings['blender_total_seconds']=time.perf_counter()-tick
        timings.update(exported['timings'])
        timings['blender_startup_and_other_seconds']=max(0,timings['blender_total_seconds']-exported['total_seconds']) if not direct else 0.
        timings['used_existing_front_bindings']=bool(direct)
        observations=[];images=[];issues=[];limits=[];tick=time.perf_counter()
        ref=request.get('reference',{});sam=read(Path(ref['sam3d_path'])) if ref.get('sam3d_path') else {}
        expected_image=digest(Path(task['reference_image']))
        ref_nodes={n['instance_id']:n for j in sam.get('jobs',[]) if Path(j.get('image','')).is_file()
                   and digest(Path(j['image']))==expected_image for n in j.get('nodes',[])}
        # Camera-relative comparison is conditional. Only an explicit established
        # registration permits a world-space correction recommendation.
        camera=np.asarray(exported['metadata']['camera_matrix_world'])
        up=np.array([0.,0.,1.]);x=-camera[:3,0];x-=x@up*up;x/=np.linalg.norm(x)
        camera_basis=np.stack([x,np.cross(up,x),up],1)
        registration=request.get('registration',{})
        established=registration.get('status')=='established' and registration.get('reference_to_world') is not None
        rotation=similarity(registration['reference_to_world'])[1] if established else camera_basis
        camera_fit=None
        if ref.get('camera_path'):
            from .reference_bricks import modules
            try:
                tick=time.perf_counter();_,_,compare_camera=modules()
                camera_fit=compare_camera(read(Path(ref['camera_path'])),root/'current',root/'camera')
                observation={'observation_id':'geometry3d:camera:room_fit','kind':'geometry3d_camera','objects':[],**camera_fit}
                observations.append(observation);images.append(camera_fit['evidence_path'])
                if camera_fit.get('status')=='measured':
                    frame=read(Path(ref['camera_path']))['frame']
                    rotation=camera[:3,:3]@np.diag([1,-1,-1])@np.array(camera_fit['rotation_reference_to_current_camera'])@np.array(frame['camera_to_relative'])[:3,:3].T
                limits.extend(camera_fit.get('limitations',[]));timings['camera_fit_seconds']=time.perf_counter()-tick
            except Exception as exc:limits.append('Camera fit unavailable: '+str(exc)[:200])
        for iid in request.get('orientation_asset_ids',[]):
            node=ref_nodes.get(iid);pose=exported['poses'].get(iid,{})
            if node:
                position={'observation_id':'geometry3d:pose:'+iid,'kind':'geometry3d_pose','objects':[iid],
                    'status':'measured','actionability':'diagnostic','reference_anchor_relative':node.get('anchor_xyz'),
                    'reference_axis_yaws_deg':node.get('axis_yaws_deg'),'semantic_front_status':node.get('front_status'),
                    'current_anchor_world':pose.get('anchor_world'),'reference_units':node.get('units'),
                    'association_basis':node.get('association_basis'),'association_cost':node.get('association_cost'),
                    'comparison_frame':'reference_floor_relative','reason':'Predicted coarse anchor/axes; canonical axes do not establish semantic front.'}
                if camera_fit and camera_fit.get('reference_to_current_camera'):
                    refcamera=read(Path(ref['camera_path']));F=np.array(refcamera['frame']['camera_to_relative'])
                    anchor=np.linalg.inv(F)@np.r_[node['anchor_xyz'],1.]
                    cv=np.array(camera_fit['reference_to_current_camera'])@anchor
                    estimate=camera@np.diag([1,-1,-1,1])@cv
                    position['reference_anchor_world_estimate']=estimate[:3].tolist()
                    position['comparison_frame']='conditional_predicted_room_fit'
                observations.append(position)
            observation={'observation_id':'geometry3d:orientation:'+iid,'kind':'geometry3d_orientation',
                'objects':[iid],'actionability':'diagnostic','status':'unavailable'}
            if not node or pose.get('status')!='completed':
                observation['reason']='reference_pose_missing' if not node else pose.get('reason','current_front_unavailable')
                observations.append(observation);continue
            local=node.get('front_local')
            if local is None:
                cue=seating_front(np.load(node['raw_pose_ref'])['voxel'])
                local=cue.get('front_local')
            if local is None:
                observation['reason']='reference_semantic_front_ambiguous';observations.append(observation);continue
            f=np.asarray(node['object_to_relative'])[:3,:3]@local;f/=np.linalg.norm(f)
            world=rotation@f;current=np.asarray(pose['front_world'])
            delta=orientation_difference(world,current,np.eye(4))
            card=root/(iid+'_directions.png');_direction_card(camera_basis.T@world,camera_basis.T@current,card,iid)
            if ref.get('camera_path') and pose.get('anchor_world'):
                try:_pose_rgb_card(node,pose,task['reference_image'],Path(task.get('folder',folder.parent))/'current.png',
                    read(Path(ref['camera_path'])),exported['metadata'],card)
                except Exception as exc:limits.append('Pose RGB card unavailable for '+iid+': '+str(exc)[:100])
            images.append(str(card))
            observation.update(status='measured',reference_yaw_deg=round(yaw_from_front(f),3),
                current_camera_relative_yaw_deg=round(yaw_from_front(camera_basis.T@current),3),
                angular_error_deg=delta.get('angular_error_deg'),
                comparison_frame='registered_world' if established else 'camera_relative_conditional',
                signed_correction_deg=delta.get('signed_correction_deg') if established else None,
                reason='Semantic fronts compared; camera mismatch may explain a camera-relative difference.' if not established else 'Explicit registration supplied.',
                current_front_source=pose['source'],evidence_path=str(card))
            observations.append(observation)
            if established and delta.get('angular_error_deg',0)>float((config or {}).get('orientation_threshold_deg',15)):
                from .scene_contract import finding
                issues.append(finding('geometry3d_orientation',[iid],'Reference/current semantic front differs.',
                    [observation['observation_id']],.7,identity=iid,actionability='repair',measurement=observation))
        timings['orientation_compare_and_card_seconds']=time.perf_counter()-tick
        try:
            if request.get('region_profile') and ref.get('geometry_path'):
                tick=time.perf_counter()
                from .geometry_registration import compare_registered
                report=compare_registered(ref['geometry_path'],root/'current',task['reference_image'],root/'regions',request['region_profile'])
                timings['registered_comparison_total_seconds']=time.perf_counter()-tick
                timings.update(report['timings'])
                comparisons=report['results'];rankings=[]
                controls=set(request['region_profile'].get('control_regions',[]))
                for a in comparisons:
                    rankings.append(sorted([r for r in a['regions'] if r['region'] not in controls],
                        key=lambda r:r.get('symmetric_cloud_p90_over_table_diameter',-1),reverse=True))
                for region in rankings[0][:3] if rankings else []:
                    rid=region['region'];matching=[next(r for r in a['regions'] if r['region']==rid) for a in comparisons]
                    ranks=[next((i+1 for i,r in enumerate(ranking) if r['region']==rid),None) for ranking in rankings]
                    depths=[r['relative_depth_p50'] for r in matching if r['relative_depth_p50'] is not None]
                    observation={'observation_id':'geometry3d:region:'+rid,'kind':'geometry3d_region','objects':[],
                        'region_id':rid,'status':'measured','actionability':'diagnostic',
                        'cloud_rank_stable':len(set(ranks))==1,'cloud_ranks':ranks,
                        'relative_depth_p50_range':[round(min(depths),3),round(max(depths),3)] if depths else None,
                        'depth_coverage_min':round(min(r['depth_coverage'] for r in matching),3),
                        'cloud_p90_over_table_diameter_range':[round(min(r.get('symmetric_cloud_p90_over_table_diameter',0) for r in matching),3),round(max(r.get('symmetric_cloud_p90_over_table_diameter',0) for r in matching),3)],
                        'current_surface_contributors':matching[0].get('current_surface_contributors',[])[:3],
                        'registration_status':'conditional_manual_anchors',
                        'reason':'Held-out visible surface mismatch; contributors are not automatically the assets responsible.'}
                    observations.append(observation)
                tick=time.perf_counter();card=root/'regions/geometry_overview.png'
                _region_card(report,request['region_profile'],task['reference_image'],card)
                for observation in observations:
                    if observation['kind']=='geometry3d_region':observation['evidence_path']=str(card)
                images.append(str(card));timings['evidence_card_seconds']=time.perf_counter()-tick
                limits.append('Explicit manual anchor/region profile; automatic anchor selection is not implemented.')
                limits.extend(report['limits'])
                timings['depth_reprojection_seconds']=sum(a['reprojection_and_depth_seconds'] for a in comparisons)
                timings['cloud_comparison_seconds']=sum(a['cloud_comparison_seconds'] for a in comparisons)
        except Exception as exc:
            observations.append({'observation_id':'geometry3d:regions:unavailable','kind':'geometry3d_region',
                'objects':[],'status':'unavailable','actionability':'diagnostic','reason':str(exc)[:240]})
            limits.append('Region comparison unavailable; retained independent orientation evidence: '+str(exc)[:160])
        if request.get('screen_depth') and not request.get('region_profile'):
            tick=time.perf_counter()
            try:
                from .geometry_screen_depth import compare
                rows,card,notes=compare(ref['geometry_path'],root/'current',task['reference_image'],root/'screen',camera_fit=camera_fit)
                observations.extend(rows);limits.extend(notes)
                if card:images.append(card)
            except Exception as exc:
                limits.append('Screen depth unavailable: '+str(exc)[:200])
            timings['screen_depth_seconds']=time.perf_counter()-tick
        if not established:limits.insert(0,'Registration is conditional: no world-space rotation/movement command is certified.')
        if len(images)>1:
            tick=time.perf_counter()
            # Evidence for all queried major directions remains visible, rather
            # than silently discarding all but the first direction card.
            selected=[p for p in images if Path(p).name.endswith('_directions.png')]
            cards=[]
            for path in selected:
                with Image.open(path) as original:
                    card=original.convert('RGB');card=card.resize((600,round(card.height*600/card.width)))
                    cards.append(card)
            if cards:
                rows=[]
                for i in range(0,len(cards),2):rows.append(max(c.height for c in cards[i:i+2]))
                combined=Image.new('RGB',(1200,sum(rows)),'white');offset=0
                for i in range(0,len(cards),2):
                    for j,card in enumerate(cards[i:i+2]):combined.paste(card,(j*600,offset))
                    offset+=rows[i//2]
                path=root/'geometry_summary.png';combined.save(path)
                for observation in observations:
                    if observation.get('evidence_path') in selected:
                        observation['detail_image_path']=observation['evidence_path'];observation['evidence_path']=str(path)
                images=[str(path)]+[p for p in images if p not in selected]
            timings['combined_card_seconds']=time.perf_counter()-tick
        result={'protocol':PROTOCOL,'status':'partial' if limits or any(o['status']=='unavailable' for o in observations) else 'completed',
            'issues':issues,'observations':observations,'image_paths':images,'limitations':limits,
            'registration':{'status':'established' if established else 'conditional'},'timings':timings,
            'reference_reused':True,'agent_calls':0,'model_calls':0,'source_scene_sha256':cache['input_scene_sha256']}
        result['delivery']={'cache_hit':False,'wall_seconds':time.perf_counter()-start}
        write(root/'branch.json',result)
        artifacts=[p for p in [root/'branch.json',root/'current/current.npz',root/'current/current.json',root/'current/pose_assets.json',*map(Path,images)] if p.is_file()]
        write(receipt_path,{'artifacts':[(str(p),digest(p)) for p in artifacts]})
        write(folder/'geometry3d_bridge.json',result);return result


def compact_geometry_packet(branches,targets=None,limit=40):
    """Same bounded evidence packet for observers, focus and script-only tests."""
    branch=branches.get('geometry3d',{});extension=branch.get('extension',branch)
    rows=extension.get('observations',[])
    if targets:rows=[r for r in rows if set(r.get('objects',[])).intersection(targets) or not r.get('objects')]
    # Keep one regional and one directional observation visible when both
    # exist. This is input coverage, not a repair score/category bonus.
    regions=[r for r in rows if r.get('kind')=='geometry3d_region']
    directions=[r for r in rows if r.get('kind')=='geometry3d_orientation']
    seeds=(regions[:1]+directions[:1]) if regions and directions else []
    rows=(seeds+[r for r in rows if r not in seeds])[:limit]
    images=[]
    for row in rows:
        if row.get('evidence_path') and row['evidence_path'] not in images:images.append(row['evidence_path'])
    images += [p for p in extension.get('image_paths',[]) if p not in images]
    fields=('observation_id','kind','objects','region_id','status','reason','reference_yaw_deg',
            'current_camera_relative_yaw_deg','angular_error_deg','signed_correction_deg','comparison_frame',
            'current_front_source','relative_depth_p50_range','depth_coverage_min','cloud_rank_stable','cloud_ranks',
            'reference_anchor_relative','reference_anchor_world_estimate','current_anchor_world','reference_axis_yaws_deg',
            'semantic_front_status','reference_units','association_basis','association_cost',
            'rotation_difference_deg','predicted_elevation_deg','current_elevation_deg','elevation_difference_deg',
            'predicted_position_world','current_position_world','position_observable','reference_fov_deg','current_fov_deg',
            'normal_fit_residual_deg','correspondences','plane_distance_system_rank','plane_distance_condition_number',
            'cloud_p90_over_table_diameter_range','current_surface_contributors','registration_status','relative_depth_p90')
    return {'geometry_observations':[{k:r[k] for k in fields if k in r} for r in rows],
            'geometry_limits':extension.get('limitations',[])[:4],
            'geometry_image_paths':images[:3],'geometry_status':extension.get('status','unavailable')}


def attach_geometry_input(payload,images,branches,targets=None):
    packet=compact_geometry_packet(branches,targets)
    payload.update({k:v for k,v in packet.items() if k!='geometry_image_paths'})
    roles=payload.setdefault('image_roles',[])
    for index,path in enumerate(packet['geometry_image_paths']):
        if Path(path).is_file() and path not in images:
            images.append(path);roles.append('GEOMETRY_EVIDENCE_'+str(index+1))
    return payload,images


def prepare_script_geometry(task,engine,folder,config=None):
    """Script seam for exactly the live branch and model input formatter; no API."""
    branch=prepare_geometry3d(task,engine,Path(folder)/'geometry3d',config)
    payload,images=attach_geometry_input({'image_roles':[]},[],{'geometry3d':branch})
    result={'branch':branch,'observer_payload':payload,'observer_images':images,'model_calls':0}
    write(Path(folder)/'script_packet.json',result)
    return result
