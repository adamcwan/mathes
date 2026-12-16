"""Read-only interpretation of raw reference geometry; never uses the reconstruction."""
from pathlib import Path
import math
import numpy as np
from PIL import Image
from native3d.verifier.geometry.measurements import robust_plane


def interpret_reference(graph, vggt, segments):
    if vggt.get('status') != 'completed' or not vggt.get('geometry_path'):
        return {'status': 'partial', 'objects': [], 'limitations': ['VGGT unavailable; continue visual estimates.']}
    with np.load(vggt['geometry_path']) as raw:
        points = raw['points_camera'].copy(); conf = raw['confidence'].copy()
    h, w = conf.shape
    masks = {d.get('target_instance_id', d.get('instance_id')): d for d in segments.get('detections', [])}
    clouds = {}; planes = {}; rows = []
    for item in graph['inventory']:
        iid = item['instance_id']; det = masks.get(iid)
        if not det or not det.get('mask_path'): continue
        mask = np.asarray(Image.open(det['mask_path']).convert('L')) > 0
        if mask.shape != conf.shape: continue
        mask &= np.isfinite(conf) & (conf > 0) & np.isfinite(points).all(2)
        if mask.sum() < 80: continue
        mask &= conf >= np.percentile(conf[mask], 20)
        cloud = points[mask]
        if len(cloud) > 2000: cloud = cloud[np.linspace(0, len(cloud)-1, 2000, dtype=int)]
        clouds[iid] = cloud
        if item.get('role') == 'shell':
            plane = robust_plane(cloud)
            if plane is not None: planes[iid] = plane
    floor = next((planes[i['instance_id']] for i in graph['inventory']
                  if i.get('category') == 'floor' and i['instance_id'] in planes), None)
    up = np.asarray(floor['normal']) if floor else np.array([0., -1., 0.])
    if np.dot(up, [0, -1, 0]) < 0: up = -up
    x = np.array([-1., 0., 0.]); x -= np.dot(x, up)*up
    if np.linalg.norm(x) < .1:
        return {'status': 'partial', 'objects': [], 'limitations': ['Degenerate gravity/image-left frame; do not infer coordinates.']}
    x /= np.linalg.norm(x); y = np.cross(up, x); transform = np.stack([x, y, up])
    floor_offset = float(np.dot(up, floor['point'])) if floor else 0.
    for item in graph['inventory']:
        iid = item['instance_id']
        if iid not in clouds: continue
        cloud = clouds[iid] @ transform.T; cloud[:, 2] -= floor_offset
        rows.append({'instance_id': iid, 'visible_center_relative': np.median(cloud, axis=0).tolist(),
                     'visible_extent_p10_p90': np.percentile(cloud, [10, 90], axis=0).tolist(),
                     'sample_count': len(cloud), 'plane_camera': planes.get(iid),
                     'localization_source': masks[iid].get('localization_source', 'reference_bbox'),
                     'limitations': ['Visible surface only, not full asset dimensions or reliable contact/front.']})
    wall_ids = [i['instance_id'] for i in graph['inventory'] if i.get('category') == 'wall' and i['instance_id'] in planes]
    angles = []
    for j, a in enumerate(wall_ids):
        for b in wall_ids[j+1:]:
            pa, pb = planes[a], planes[b]
            angle = math.degrees(math.acos(float(np.clip(abs(np.dot(pa['normal'], pb['normal'])), 0, 1))))
            angles.append({'objects': [a, b], 'unsigned_angle_deg': angle,
                           'stable': all(p['angular_stability_deg'] < 5 and p['inlier_fraction'] > .5 for p in (pa, pb))})
    return {'status': 'completed' if floor and rows else 'partial', 'objects': rows, 'wall_angles': angles,
            'coordinate_frame': 'reference_camera_canonical_relative', 'camera_to_relative_axes': transform.tolist(),
            'floor_offset_raw_units': floor_offset, 'scale_status': 'unknown_single_view',
            'gravity_source': 'reference_floor_fit' if floor else 'camera_up_assumption',
            'limitations': ['Coordinates are raw relative depth units, NOT metres. Choose and disclose an independent scale assumption.',
                            'No Manhattan prior, reconstructed geometry, semantic front or hidden dimensions used.']}
