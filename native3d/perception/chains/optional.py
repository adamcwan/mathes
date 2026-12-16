"""Opt-in depth and SAM3D evidence. Never request extra inference by default."""
from pathlib import Path
import math
import numpy as np
from PIL import Image

from native3d.runtime.chain_plan import InvalidRoute
from native3d.runtime.storage import digest, read, write
from native3d.perception.geometry.camera_fit import camera_rotation_c2w, project_world_points
from native3d.perception.geometry.solver import obb_corners, bbox_iou_2d


def visible_aabb(depth, intrinsics, mask, *, units, depth_kind='z_depth'):
    """Depth and K must share a pixel grid. Relative scores cannot be backprojected."""
    z = np.asarray(depth,dtype=float)
    k = np.asarray(intrinsics,dtype=float)
    if (depth_kind!='z_depth' or units not in ('m','relative') or z.ndim!=2 or
            k.shape!=(3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0 or
            not np.allclose(k[2],[0,0,1])):
        raise InvalidRoute('Expected camera Z and pixel K on one grid with declared units')
    if np.shape(mask)!=z.shape:
        raise InvalidRoute('Align mask to the depth grid before backprojection')
    y,x = np.where(np.asarray(mask,dtype=bool) & np.isfinite(z) & (z>0))
    if len(x)<8:
        return dict(status='unavailable',valid_pixels=len(x))
    ray = np.stack([x+.5,y+.5,np.ones(len(x))],axis=1) @ np.linalg.inv(k).T
    pts = ray*z[y,x,None]
    return dict(status='measured', frame='camera_opencv',units=units,valid_pixels=len(x),
                min=pts.min(0).tolist(),max=pts.max(0).tolist(),
                robust_p05_p95=np.percentile(pts,[5,95],axis=0).tolist(),visible_only=True)


def measure_depth(options, private, bindings, folder):
    source = options.get('depth_packet')
    if not source:return None
    packet = read(Path(source))
    if (packet.get('reference_sha256')!=private['reference_sha256'] or
            packet.get('depth_kind')!='z_depth' or not packet.get('provider')):
        raise InvalidRoute('Independent Z depth needs source identity, kind and matching reference')
    file = Path(source).parent/packet['path']
    if packet.get('sha256')!=digest(file):
        raise InvalidRoute('Independent depth content changed')
    z = np.load(file,allow_pickle=False)
    result = dict(provider=packet['provider'],sha256=packet['sha256'],instances={})
    for iid,path in bindings.items():
        with Image.open(path) as im:
            mask = np.asarray(im.convert('L').resize(z.shape[::-1],Image.Resampling.NEAREST))>0
        result['instances'][iid] = visible_aabb(z,packet['K'],mask,units=packet['units'])
    write(folder/'visible_bounds.json',result)
    return dict(brick='visible_aabb',provider=packet['provider'],path=str(folder/'visible_bounds.json'))


def pose_proposal(row,private,obj,node,camera):
    """Require matching pose identity, front evidence, positive scale and reprojection."""
    from native3d.verifier.geometry.evidence import yaw_from_front
    if (row.get('instance_id')!=node['id'] or row.get('front_status') not in ('estimated','confirmed') or
            not row.get('front_evidence') or not row.get('anchor_frame','').startswith('predicted_floor_camera_relative')
            or row.get('yaw_deg') is None or not node.get('bbox_xyxy') or not node.get('orientation_check')):
        return None
    prior = float(row['yaw_deg'])
    scale = float(camera.get('scale_factor',0))
    if not (math.isfinite(prior) and .001<scale<1000) or 'unanchored' in camera.get('scale_source',''):
        return None
    source = private['camera']
    frame = source['frame']
    if frame.get('id')!='predicted_floor_camera_relative' or frame.get('units')!='relative':return None
    transform = np.asarray(frame['camera_to_relative'],dtype=float)
    if transform.shape!=(4,4) or not np.allclose(transform[:3,:3].T@transform[:3,:3],np.eye(3),atol=.005):
        return None
    anchor = np.asarray(row.get('anchor_xyz'),dtype=float)
    if anchor.shape!=(3,) or not np.isfinite(anchor).all():return None
    q = (np.linalg.inv(transform)@np.r_[anchor,1])[:3]
    if q[2]<=0:return None
    wh = np.asarray(camera['image_size_wh'])
    uv = (np.asarray(source['K_pixels'])@q)[:2]/q[2]/source['image_size_wh']
    rect = np.asarray(node['bbox_xyxy'])
    if (uv<rect[:2]-.08).any() or (uv>rect[2:]+.08).any():return None
    rotation = camera_rotation_c2w(camera['yaw_deg'],camera['pitch_deg'],camera['roll_deg'])
    expected = np.asarray(obj['bottom_center_m'])
    current_depth = (rotation.T@(expected-camera['position_m']))[2]
    if not .55*current_depth<=q[2]*scale<=1.7*current_depth:return None
    rad = math.radians(prior)
    front = rotation@np.linalg.solve(transform[:3,:3],[-math.sin(rad),math.cos(rad),0])
    yaw = yaw_from_front(front)
    if yaw is None or abs(front[2])>.4:return None

    def score(angle):
        pts = obb_corners(expected,obj['size_wdh'],angle)
        corners,z = project_world_points(pts,camera)
        if min(z)<=0:return 0
        return bbox_iou_2d(np.r_[corners.min(0),corners.max(0)],rect*np.tile(wh,2),tuple(wh))
    old, new = score(obj['yaw_deg']),score(yaw)
    if new<.5 or new<old+.02:return None
    return dict(yaw_deg=round(yaw,3),before_iou=old,after_iou=new)


def use_pose(options,folder,private,bound,fg_nodes,pass1,audit,config,left,gpu_path,*,changed_masks=()):
    """Consume an explicit cache, or one fresh batch under a separate opt-in budget."""
    from native3d.perception import inventory as flow
    from native3d.perception import inference as base
    cfg = options.get('pose',{})
    mode = cfg.get('mode','off')
    if mode=='off':return None
    ids = set(cfg.get('targets',[]))
    if not ids or not ids.issubset({n['id'] for n in fg_nodes}):
        raise InvalidRoute('SAM3D requires a non-empty explicit foreground target list')
    if mode not in ('cached','fresh'):
        raise InvalidRoute('Unknown pose mode')
    ids.difference_update(changed_masks, audit.get('bindings',{}))
    selected = {'nodes':[n for n in bound['nodes'] if n['id'] in ids and n.get('candidates')
                         and audit.get('overrides',{}).get(n['id'],{}).get('yaw_deg') is None]}
    if not selected['nodes']:
        return dict(status='no_eligible_binding',used={})
    if mode=='fresh':
        budget = float(cfg.get('max_seconds',0))
        if not 0<budget<=left()-15:
            return {'status':'skipped_budget','used':{}}
        params = {**config.get('verification',{}).get('geometry_tools',{}),
                  'allow_auto_geometry':False,'explicit_only':True,'geometry_provider':private['geometry_provider'],
                  'reference_timeout_seconds':budget,'gpu_lock_path':gpu_path}
        sidecar = base.prepare_bound_sidecar(selected,folder/'evidence',folder/'reference3d',params)
        _,card = flow.pose_delivery(sidecar,selected,private,folder)
        write(folder/'reference_pose_cache.json',card)
        path = folder/'reference_pose_cache.json'
    else:
        path=Path(cfg['path'])
    cache=read(path,{})
    provenance=cache.get('provenance',{})
    expected=dict(reference_sha256=private['reference_sha256'],geometry_provider=private['geometry_provider'],
                  geometry_sha256=digest(Path(private['geometry'])),frame_sha256=flow.frame_hash(private))
    if not cache.get('nodes') or any(provenance.get(k)!=v for k,v in expected.items()):
        return dict(status='unavailable_or_mismatched',used={})
    nodes={n['id']:n for n in fg_nodes}
    masks={n['id']:digest(Path(private['candidates'][n['candidates'][0]]['mask_path'])) for n in selected['nodes']}
    objects={r['id']:r for r in pass1['audit']['objects']}
    used={}
    for row in cache['nodes']:
        iid=row.get('instance_id')
        if iid not in masks or iid not in objects or masks[iid]!=row.get('mask_sha256'):continue
        if iid in audit.get('bindings',{}) or audit.get('overrides',{}).get(iid,{}).get('yaw_deg') is not None:continue
        candidate=pose_proposal(row,private,objects[iid],nodes[iid],pass1['camera'])
        if candidate:
            audit.setdefault('overrides',{}).setdefault(iid,{})['yaw_deg']=candidate['yaw_deg']
            used[iid]=candidate
    return dict(status='used' if used else 'rejected',used=used,mode=mode)
