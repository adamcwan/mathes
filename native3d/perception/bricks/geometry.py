"""Geometry ports for named Perception bricks. Pixel coordinates refer to centres."""
from pathlib import Path

import numpy as np
from PIL import Image

from native3d.perception.geometry.camera_fit import camera_rotation_c2w


def pixel_transform(source_wh, target_wh, crop=None, pad_xy=(0, 0)):
    """Map source image edges to a crop, resize and symmetric letterbox."""
    w, h = source_wh
    x0, y0, x1, y1 = crop or (0, 0, w, h)
    px, py = pad_xy
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
            and 0 <= 2*px < target_wh[0] and 0 <= 2*py < target_wh[1]):
        raise ValueError('Invalid crop, padding or image dimensions')
    sx, sy = (target_wh[0]-2*px)/(x1-x0), (target_wh[1]-2*py)/(y1-y0)
    return np.array([[sx,0,px-sx*x0], [0,sy,py-sy*y0], [0,0,1]], float)


def camera_grid(path, source_wh, provider):
    """Read one retained provider packet, keeping its own K and its scale status."""
    with np.load(path, allow_pickle=False) as data:
        z = np.asarray(data['depth'], dtype=np.float32)
        valid = np.asarray(data['valid_mask'], dtype=bool)
        points = data['points_camera'] if 'points_camera' in data else None
        k = np.asarray(data['K'], dtype=float)
        ext = data['extrinsic'] if 'extrinsic' in data else None
        confidence = data['confidence'] if 'confidence' in data else None
    if z.ndim != 2 or valid.shape != z.shape or (points is not None and points.shape != (*z.shape,3)):
        raise ValueError('Provider grid mismatch')
    if (k.shape != (3,3) or not np.isfinite(k).all() or not np.allclose(k[2],[0,0,1])
            or min(k[0,0],k[1,1]) <= 0 or abs(np.linalg.det(k)) < 1e-9):
        raise ValueError('Depth needs calibrated pixel intrinsics')
    valid &= np.isfinite(z) & (z > 0)
    if confidence is not None:
        if confidence.shape!=z.shape:
            raise ValueError('Confidence grid mismatch')
        # Score scales differ by provider. Keep valid low confidence pixels in the
        # raw samples, without applying a model-specific threshold to other models.
        valid &= np.isfinite(confidence) & (confidence > 0)
    if not valid.any():
        raise ValueError('Provider returned no valid depth')
    return dict(provider=provider, path=str(path), depth=z, valid=valid, K=k, points=points,
                extrinsic=ext, confidence=confidence, source_wh=source_wh, grid_wh=z.shape[::-1],
                reference_to_grid=pixel_transform(source_wh,z.shape[::-1]),
                scale_status='predicted_metric' if provider=='moge2' else 'up_to_scale')


def resample_mask(mask, size, transform):
    """Nearest-neighbour inverse sampling. Transform maps mask edges to grid edges."""
    a = np.linalg.inv(np.asarray(transform, float))
    if not np.allclose(a[2], [0,0,1]):
        raise ValueError('Expected an affine pixel transform')
    return np.asarray(mask.convert('L').transform(tuple(size), Image.Transform.AFFINE,
                      tuple(a[:2].ravel()), Image.Resampling.NEAREST, fillcolor=0)) > 127


def samples(grid, path, mode):
    with Image.open(path) as mask:
        mask_to_rgb = pixel_transform(mask.size, grid['source_wh'])
        inside = resample_mask(mask, grid['grid_wh'], grid['reference_to_grid'] @ mask_to_rgb)
    y, x = np.where(inside & grid['valid'])
    uv = np.column_stack((x+.5, y+.5)).astype(np.float32)
    extra = {} if grid.get('confidence') is None else {'confidence':grid['confidence'][y,x]}
    if mode == 'depth':
        return dict(uv=uv, z=grid['depth'][y,x], **extra)
    if mode != 'points':
        raise ValueError('Unknown sampling mode')
    if grid['points'] is None:
        raise ValueError('Point map not supplied')
    pts = grid['points'][y,x]
    valid = np.isfinite(pts).all(axis=1) & (pts[:,2] > 0)
    return dict(uv=uv[valid], points_camera=pts[valid], **{k:v[valid] for k,v in extra.items()})


def backproject(uv, z, k):
    uv, z = np.asarray(uv), np.asarray(z)
    if uv.shape != (len(z),2) or not np.isfinite(z).all() or np.any(z <= 0):
        raise ValueError('Expected positive axial Z per pixel')
    rays = np.column_stack([uv, np.ones(len(z))]) @ np.linalg.inv(k).T
    return rays*z[:,None]


def register(grid, camera, calibrated_depth_path, *, post_scale=1.0):
    """Fit one positive scale for raw points to the same-view calibrated scene.
    Never substitute a different provider's depth, fit GT, or apply scale twice.
    A global similarity does not reproduce the full solver's local depth corrections.
    """
    if not np.isfinite(post_scale) or post_scale <= 0:
        raise ValueError('Invalid final camera scale')
    ref = np.load(Path(calibrated_depth_path), allow_pickle=False)
    if ref.ndim != 2:
        raise ValueError('Expected a calibrated depth grid')
    resized = Image.fromarray(ref.astype('float32')).resize(grid['grid_wh'],Image.Resampling.NEAREST)
    z = np.asarray(resized)*post_scale
    ok = np.isfinite(z) & (z>0) & grid['valid']
    if ok.sum() < 32:
        raise ValueError('Insufficient common valid depth')
    ratios = z[ok].astype(float)/grid['depth'][ok]
    scale = float(np.median(ratios))
    error = float(np.median(np.abs(ratios/scale-1)))
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(error):
        raise ValueError('Invalid scene alignment')
    rotation = camera_rotation_c2w(camera['yaw_deg'],camera['pitch_deg'],camera['roll_deg'])
    transform = np.eye(4)
    transform[:3,:3] = scale*rotation
    transform[:3,3] = camera['position_m']
    if not np.isfinite(transform).all():
        raise ValueError('Invalid scene transform')
    anchored = bool(camera.get('scale_source')) and 'unanchored' not in camera['scale_source']
    source_fov = float(2*np.degrees(np.arctan(grid['grid_wh'][0]/(2*grid['K'][0,0]))))
    scene_fov = camera.get('fov_x_deg')
    # A similarity cannot reconcile different ray fields. Measure discrepancy
    # at the image edge in units of the scene camera half-width.
    mismatch = (abs(np.tan(np.radians(source_fov/2))/np.tan(np.radians(scene_fov/2))-1)
                if scene_fov and 0<scene_fov<180 else None)
    warnings = []
    if not anchored:
        warnings.append('unanchored_scale')
    if error>.2:
        warnings.append('depth_disagreement')
    if mismatch is None or mismatch>.2:
        warnings.append('camera_rays_disagree')
    return dict(frame='camera0_zup',units='estimated_m' if anchored else 'relative',
                method='same_view_median_depth_ratio', scale=scale, camera_to_scene=transform.tolist(),
                registration='global_similarity_only', scene_fov_x_deg=scene_fov,
                source_fov_x_deg=source_fov, ray_scale_disagreement=mismatch, warnings=warnings,
                common_pixels=int(ok.sum()), median_relative_residual=error,
                scale_source=camera.get('scale_source'), uncertain=bool(warnings))


def scene_points(record, grid, frame):
    """Depth and point-map ports meet only after sampling in their respective grids."""
    pts = (record['points_camera'] if 'points_camera' in record
           else backproject(record['uv'],record['z'],grid['K']))
    t = np.asarray(frame['camera_to_scene'])
    return pts @ t[:3,:3].T + t[:3,3]


def visible_bounds(pts):
    if len(pts) == 0 or pts.ndim!=2 or pts.shape[1]!=3 or not np.isfinite(pts).all():
        raise ValueError('Visible bounds need finite XYZ samples')
    return dict(visible_only=True, count=len(pts), min=pts.min(0).tolist(), max=pts.max(0).tolist(),
                robust_p05_p95=np.percentile(pts,[5,95],axis=0).tolist())


def homogeneous(value):
    a = np.asarray(value,dtype=float)
    if a.shape == (3,4):
        a = np.vstack((a,[0,0,0,1]))
    if (a.shape != (4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1])
            or np.linalg.det(a[:3,:3]) <= 1e-12):
        raise ValueError('Missing, reflected or singular pose transform')
    return a


def oriented_pose(matrix):
    """Keep the raw transform and disclose scale, never infer a semantic front."""
    t = homogeneous(matrix)
    axes = t[:3,:3]
    scale = np.linalg.norm(axes,axis=0)
    rotation = axes/scale
    if not np.allclose(rotation.T @ rotation,np.eye(3),atol=.005):
        raise ValueError('Sheared pose cannot be reported as a rotation')
    return dict(matrix=t.tolist(), rotation=rotation.tolist(),
                translation=t[:3,3].tolist(),scale_xyz=scale.tolist(),
                anchor='provider_object_origin',semantic_front='unverified')
