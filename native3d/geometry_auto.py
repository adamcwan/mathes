"""Resolve saved reference bricks inside the harness, without a model call."""
from pathlib import Path
from copy import deepcopy
from .storage import read, digest, write


def resolve_request(task, config):
    if task.get('geometry3d_request') is not None:
        return task['geometry3d_request']
    if config.get('activation') != 'auto_cached_reference':
        return None
    reference_hash = digest(Path(task['reference_image']))
    source = task.get('perception_source', {})
    source = source.get('path') if isinstance(source, dict) else source
    if not source:
        source = task.get('external_scene', {}).get('reference_hypothesis', {}).get('path')
    request = {'reference': {}, 'orientation_asset_ids': [], 'current': {'width': int(config.get('raster_width',192))},
               'activation_source': 'auto_cached_reference'}
    if source:
        folder = Path(source).parent
        image = folder/'reference.png'
        # Evidence is reused only for the identical reference image.
        if image.is_file() and digest(image) == reference_hash:
            sidecar = read(folder/'geometry3d_request.json', {})
            if config.get('precompute_reference') and not sidecar.get('request',{}).get('reference',{}).get('camera_path'):
                from .reference_bricks import prepare
                # Verification consumes retained evidence. A missing binding
                # must not launch new segmentation/depth/SAM3D behind a 600s
                # private timeout, outside the verifier's own deadline.
                sidecar=prepare(source,{**config,'allow_auto_geometry':False},run_sam=False)
            if sidecar.get('reference_sha256') == reference_hash:
                request = deepcopy(sidecar['request'])
                request['activation_source'] = 'perception_sidecar'
            else:
                report = read(folder/'inference/evidence/results.json', {})
                for row in report.get('results', []):
                    if row.get('status') != 'completed':
                        continue
                    result = row.get('result') or row
                    if result.get('geometry_path'):
                        request['reference'].setdefault('geometry_path', result['geometry_path'])
                    if row.get('recipe') == 'get_layout' and result.get('evidence_path'):
                        request['reference']['sam3d_path'] = result['evidence_path']
                # Geometry is already an independently computed local brick.
                if not request['reference'].get('geometry_path'):
                    for name in ('moge2_geometry.npz','da3_small_geometry.npz','vggt_geometry.npz'):
                        path = folder/'inference/evidence'/name
                        if path.is_file():
                            request['reference']['geometry_path'] = str(path)
                            break
            sam_path = request['reference'].get('sam3d_path')
            if sam_path and not request.get('orientation_asset_ids'):
                known = {n['instance_id'] for n in task.get('target_graph',{}).get('inventory',[])
                         if n.get('reference_status') != 'not_established'}
                sam = read(Path(sam_path), {})
                request['orientation_asset_ids'] = [n['instance_id'] for j in sam.get('jobs',[])
                    if Path(j.get('image','')).is_file() and digest(Path(j['image'])) == reference_hash
                    for n in j.get('nodes',[]) if n.get('instance_id') in known][:int(config.get('max_orientation_assets',3))]
            request.setdefault('current', {}).setdefault('seating_ids', [n['instance_id'] for n in
                task.get('target_graph',{}).get('inventory',[]) if n['instance_id'] in request.get('orientation_asset_ids',[])
                and any(w in str(n.get('label','')).lower() for w in ('sofa','chair','seat','couch'))])
    if request['reference'].get('geometry_path') and not request.get('region_profile'):
        request['screen_depth'] = True
    request['reference_sha256'] = reference_hash
    write(Path(task['folder'])/'geometry3d_request.json', request)
    return request
