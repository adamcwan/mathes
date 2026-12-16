"""Geometry and orientation measurements shared with Blender."""
from __future__ import annotations

import math

import numpy as np


def similarity(matrix):
    m = np.asarray(matrix, dtype=float)
    if m.shape != (4, 4) or not np.isfinite(m).all() or not np.allclose(m[3], [0, 0, 0, 1]):
        raise ValueError('Expected finite homogeneous 4x4 transform')
    scale = np.linalg.norm(m[:3, :3], axis=0).mean()
    if scale <= 0: raise ValueError('Positive uniform scale required')
    rotation = m[:3, :3] / scale
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5):
        raise ValueError('Registration must be a proper rotation and uniform scale')
    return scale, rotation


def transform_points(points, matrix):
    points = np.asarray(points, dtype=float)
    return points @ np.asarray(matrix)[:3, :3].T + np.asarray(matrix)[:3, 3]


def yaw_from_front(front):
    front = np.asarray(front, dtype=float)
    if not np.isfinite(front).all() or np.linalg.norm(front[:2]) < 1e-8: return None
    return float((math.degrees(math.atan2(-front[0], front[1])) + 180) % 360 - 180)


def normalize_pose(object_to_camera, camera_to_relative, coarse_points, *, front_local=None,
                   front_evidence='', frame_id, units):
    """Object affine may have axis scale; shared camera transform must be Sim(3).

    Bottom centre is an estimate from the coarse prediction, not a measured
    hidden support point. No assumption that canonical +Y is semantic front.
    """
    similarity(camera_to_relative)
    pose = np.asarray(object_to_camera, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
        raise ValueError('Invalid object-to-camera pose')
    if units not in ('relative', 'metres'): raise ValueError('Declare units')
    points = np.asarray(coarse_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError('Finite coarse geometry is required for an anchor')
    total = np.asarray(camera_to_relative) @ pose
    cloud = transform_points(points, total)
    low, high = cloud.min(0), cloud.max(0)
    anchor = (low+high)/2; anchor[2] = low[2]
    front = None; yaw = None
    if front_local is not None:
        if not front_evidence: raise ValueError('Semantic front needs evidence')
        front = total[:3, :3] @ np.asarray(front_local, dtype=float)
        if not np.isfinite(front).all() or np.linalg.norm(front) < 1e-8: raise ValueError('Invalid front')
        front /= np.linalg.norm(front)
        yaw = yaw_from_front(front)
    return {'frame_id': frame_id, 'units': units,
            'anchor_xyz': np.round(anchor, 3).tolist(), 'anchor_source': 'coarse_prediction_bottom_centre',
            'yaw_deg': None if yaw is None else round(yaw, 3),
            'front_relative': None if front is None else front.tolist(),
            'front_status': 'unknown' if yaw is None else 'estimated',
            'front_evidence': front_evidence, 'object_to_relative': total.tolist()}


def orientation_difference(reference_front, current_front, reference_to_world):
    _, rotation = similarity(reference_to_world)
    target = rotation @ np.asarray(reference_front, dtype=float)
    target_yaw, current_yaw = yaw_from_front(target), yaw_from_front(current_front)
    if target_yaw is None or current_yaw is None:
        return {'status': 'unavailable', 'reason': 'front_not_horizontally_observable'}
    delta = (target_yaw-current_yaw+180) % 360-180
    return {'status': 'completed', 'signed_correction_deg': round(delta, 3),
            'angular_error_deg': round(abs(delta), 3),
            'operation': 'rotate_asset_group_about_bottom_anchor'}


def fit_anchor_similarity(source, target):
    """Least-squares Sim(3) for explicitly corresponding anchors, never free ICP."""
    x, y = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or len(x) < 3 or not np.isfinite([x,y]).all():
        raise ValueError('At least three finite matching anchor points required')
    xc, yc = x-x.mean(0), y-y.mean(0)
    if np.linalg.matrix_rank(xc) < 2 or np.linalg.matrix_rank(yc) < 2:
        raise ValueError('Collinear anchors cannot establish rotation')
    u, singular, vt = np.linalg.svd(yc.T @ xc)
    sign = np.eye(3); sign[-1,-1] = np.linalg.det(u @ vt)
    rotation = u @ sign @ vt
    scale = np.sum(singular*np.diag(sign))/np.sum(xc*xc)
    if scale <= 0: raise ValueError('Degenerate anchors')
    matrix = np.eye(4); matrix[:3,:3] = scale*rotation
    matrix[:3,3] = y.mean(0)-matrix[:3,:3]@x.mean(0)
    residual = np.linalg.norm(transform_points(x,matrix)-y, axis=1)
    return {'matrix': matrix.tolist(), 'anchor_rmse': float(np.sqrt(np.mean(residual**2))),
            'scale': float(scale), 'anchor_count': len(x),
            'limitation': 'Anchor residual does not evaluate held-out geometry.'}


def depth_difference(reference, current, reference_ids, current_ids, *, frame_id,
                     current_frame_id, units, current_units, minimum_pixels=8):
    """Aligned camera-Z rasters only. ID zero denotes excluded/background pixels.

    Missing coverage is reported separately from observed depth differences.
    IDs in both rasters must name the same assets; uncertain matching stays out.
    """
    if frame_id != current_frame_id or units != current_units:
        raise ValueError('Depth frames and units must match before comparison')
    if units not in ('relative','metres'): raise ValueError('Declare shared depth units')
    ref, cur = np.asarray(reference,float), np.asarray(current,float)
    ri, ci = np.asarray(reference_ids), np.asarray(current_ids)
    if ref.ndim != 2 or any(a.shape != ref.shape for a in (cur,ri,ci)):
        raise ValueError('Depth/ID rasters must share shape and intrinsics')
    rv, cv = np.isfinite(ref)&(ref>0), np.isfinite(cur)&(cur>0)
    heat = np.full(ref.shape, np.nan)
    valid = rv & cv; heat[valid] = np.abs(ref[valid]-cur[valid])/np.maximum(ref[valid],1e-8)
    rows = []
    for iid in sorted((set(np.unique(ri))|set(np.unique(ci)))-{0}):
        rm, cm = ri==iid, ci==iid
        union, intersection = rm|cm, rm&cm
        overlap = intersection & valid
        row = {'instance_id': int(iid), 'mask_iou': float(intersection.sum()/union.sum()),
               'matched_depth_pixels': int(overlap.sum()), 'union_pixels': int(union.sum()),
               'reference_valid_fraction': float(rv[rm].mean()) if rm.any() else None,
               'current_valid_fraction': float(cv[cm].mean()) if cm.any() else None}
        if overlap.sum() >= minimum_pixels:
            row.update(status='completed', relative_depth_p50=float(np.median(heat[overlap])),
                       relative_depth_p90=float(np.percentile(heat[overlap],90)))
        else: row.update(status='partial', relative_depth_p50=None, relative_depth_p90=None)
        # Diagnostic ordering only. Severity is decided with visible context.
        row['diagnostic_score'] = max(1-row['mask_iou'], row['relative_depth_p90'] or 0)
        rows.append(row)
    return {'objects': sorted(rows,key=lambda r:r['diagnostic_score'],reverse=True),
            'frame_id':frame_id,'units':units,'heatmap':heat,
            'limitations':['Predicted reference geometry is not ground truth.',
                           'Camera and registration uncertainty can affect all objects.']}


def unsigned_plane_difference(reference_normal, current_normal, reference_to_world):
    _, rotation = similarity(reference_to_world)
    a, b = rotation@np.asarray(reference_normal,float), np.asarray(current_normal,float)
    if min(np.linalg.norm(a),np.linalg.norm(b)) < 1e-8: raise ValueError('Zero normal')
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))),0,1))))


def raster_compatibility(reference, current):
    """For already registered Blender rasters, reject a camera-only perturbation.

    Reference model camera metadata first needs an explicit registration/reprojection
    step. Equal image sizes alone are insufficient to permit depth subtraction.
    """
    changed=[]
    for key in ('projection','units','depth_kind','raster_wh'):
        if key not in reference or key not in current or reference[key]!=current[key]:changed.append(key)
    for key in ('K','camera_matrix_world'):
        a,b=reference.get(key),current.get(key)
        if a is None or b is None:
            if key=='K' and reference.get('projection')==current.get('projection')=='ORTHO':continue
            changed.append(key);continue
        a,b=np.asarray(a,float),np.asarray(b,float)
        if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a,b,rtol=1e-5,atol=1e-6):changed.append(key)
    return {'status':'requires_registration' if changed else 'compatible','changed_fields':changed}


def visible_cloud_difference(reference_points, current_points, reference_to_world):
    """Held-out visible surfaces only; registration is fixed and never refitted.

    Caller must restrict both clouds to mutually observable surfaces. This is
    not a comparison against the complete backside of the Blender mesh.
    """
    similarity(reference_to_world)
    from scipy.spatial import cKDTree
    ref=transform_points(reference_points,reference_to_world)
    cur=np.asarray(current_points,float)
    if ref.ndim!=2 or cur.ndim!=2 or ref.shape[1]!=3 or cur.shape[1]!=3:
        raise ValueError('Expected Nx3 visible point arrays')
    ref=ref[np.isfinite(ref).all(1)];cur=cur[np.isfinite(cur).all(1)]
    if min(len(ref),len(cur))<8:return {'status':'unavailable','reason':'too_few_observed_points'}
    forward=cKDTree(cur).query(ref)[0];backward=cKDTree(ref).query(cur)[0]
    return {'status':'completed','reference_to_current_p90':float(np.percentile(forward,90)),
            'current_to_reference_p90':float(np.percentile(backward,90)),
            'reference_samples':len(ref),'current_samples':len(cur),
            'registration_refitted':False,'units':'current_cloud_units'}


def seating_front(points):
    """Category-specific coarse-shape cue, not a universal semantic-front model.

    Compare upper height at opposite sides. A tall back and low seating opening
    provide direction; symmetric/ambiguous profiles remain unknown.
    """
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3:return {'status':'unknown','reason':'invalid_point_shape'}
    p=p[np.isfinite(p).all(1)]
    if len(p)<32:return {'status':'unknown','reason':'insufficient_shape_samples'}
    low,high=np.percentile(p,[1,99],axis=0)
    height=high[2]-low[2]
    if height<1e-8 or np.min(high[:2]-low[:2])<1e-8:return {'status':'unknown','reason':'degenerate_shape'}
    candidates=[]
    for axis in [0,1]:
        profiles=[]
        for band in [.15,.2,.25]:
            width=high[axis]-low[axis]
            a=p[p[:,axis]<low[axis]+band*width]
            b=p[p[:,axis]>high[axis]-band*width]
            profiles.append((np.percentile(b[:,2],90)-np.percentile(a[:,2],90))/height)
        candidates.append({'axis':axis,'height_gap_fraction':float(np.median(profiles)),
                           'band_gaps':list(map(float,profiles))})
    best=max(candidates,key=lambda r:abs(r['height_gap_fraction']))
    if abs(best['height_gap_fraction'])<.12 or min(best['band_gaps'])*max(best['band_gaps'])<=0:
        return {'status':'unknown','profiles':candidates}
    front=np.zeros(3);front[best['axis']]=-np.sign(best['height_gap_fraction'])
    return {'status':'estimated','front_local':front.tolist(),'profiles':candidates,
            'method':'upright_seating_back_height_vs_opening','not_calibrated_confidence':True}
