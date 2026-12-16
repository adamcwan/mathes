"""Script-only perception recipes. No agents, network fallback, or scene edits.

Arrays stay in a per-image session; recipes share computed nodes. Recreating a
session measures another inference, not a cache hit. Coordinates are explicitly
camera-space observations, never Blender placements or full object dimensions.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline import runners

RECIPES = ('locate', 'segment', 'depth', 'geometry', 'objects_spatial', 'room_structure', 'get_layout')


def mapped_mask(mask, shape):
    """Both rasters cover the same original image (no implicit crop)."""
    return np.asarray(Image.fromarray(np.asarray(mask, dtype=np.uint8)).resize(
        (shape[1], shape[0]), Image.Resampling.NEAREST)) > 0


def normalize_geometry(raw):
    points = np.asarray(raw['points'], dtype=np.float32)
    depth = np.asarray(raw['depth'], dtype=np.float32)
    valid = np.isfinite(points).all(-1) & np.isfinite(depth) & (depth > 0)
    if raw.get('mask') is not None:
        valid &= np.asarray(raw['mask'], dtype=bool)
    h, w = depth.shape
    K = np.array(raw['intrinsics'], dtype=np.float32, copy=True)
    K[0] *= w
    K[1] *= h
    return {'points_camera': points, 'depth': depth, 'valid_mask': valid, 'K': K,
            **({'normals_camera': raw['normal']} if 'normal' in raw else {})}


def object_measurements(rows, depth, *, points=None, valid=None, larger_is_nearer=False):
    out = []
    for row in rows:
        mask = mapped_mask(row['mask'], depth.shape)
        usable = mask & np.isfinite(depth)
        if valid is not None:
            usable &= valid
        if points is not None:
            usable &= np.isfinite(points).all(-1)
        item = {'instance_id': row['instance_id'], 'sample_count': int(usable.sum()),
                'mask_pixels': int(mask.sum())}
        if usable.sum() < 8:
            item.update(status='unavailable', reason='too_few_valid_samples')
        else:
            item.update(status='completed', depth_median=float(np.median(depth[usable])))
            if points is not None:
                cloud = points[usable]
                item.update(visible_center_camera=np.median(cloud, axis=0).tolist(),
                            visible_bounds_p10_p90=np.percentile(cloud, [10, 90], axis=0).tolist())
        out.append(item)
    order = sorted((r for r in out if r['status'] == 'completed'),
                   key=lambda r: r['depth_median'], reverse=larger_is_nearer)
    return {'objects': out, 'near_to_far': [r['instance_id'] for r in order],
            'limitations': ['Depth order uses visible medians; overlapping distributions can be ambiguous.',
                            'Visible bounds are not full asset dimensions.']}


def plane_measurements(rows, geometry):
    from pipeline.planes import fit_plane_ransac
    points = geometry['points_camera']
    planes = []
    for row in rows:
        selected = mapped_mask(row['mask'], points.shape[:2]) & geometry['valid_mask']
        cloud = points[selected]
        pending = cloud
        # A wall mask may span a corner. Extract at most three dominant surfaces.
        for index in range(3):
            if len(pending) < 80:
                break
            tolerance = max(float(np.median(np.linalg.norm(pending, axis=1))) * .005, .005)
            plane = fit_plane_ransac(pending, n_iters=100, dist_thresh=tolerance)
            if plane is None:
                break
            normal, origin = plane['normal'], plane['point']
            inliers = np.abs((pending - origin) @ normal) < tolerance
            fraction = float(inliers.mean())
            if fraction < .25:
                break
            planes.append({'instance_id': row['instance_id'], 'plane_index': index,
                           'normal_camera': normal.tolist(), 'point_camera': origin.tolist(),
                           'inlier_fraction': fraction, 'sample_count': int(inliers.sum()),
                           'residual': float(np.median(np.abs((pending[inliers]-origin) @ normal))),
                           'distance_threshold': tolerance})
            pending = pending[~inliers]
    angles = []
    for i, a in enumerate(planes):
        for b in planes[i+1:]:
            angle = np.degrees(np.arccos(np.clip(abs(np.dot(a['normal_camera'], b['normal_camera'])), 0, 1)))
            angles.append({'planes': [[a['instance_id'], a['plane_index']], [b['instance_id'], b['plane_index']]],
                           'unsigned_angle_deg': float(angle)})
    return {'planes': planes, 'angles': angles, 'coordinate_frame': 'opencv_camera',
            'limitations': ['Visible planes only; no hidden room completion or right-angle constraint.',
                            'Unsigned normal angle does not determine room interior angle.']}


class PerceptionBricks:
    def __init__(self, image, out):
        self.image = Path(image).resolve()
        self.out = Path(out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.width, self.height = Image.open(self.image).size
        self.nodes = {}
        self.errors = {}
        self.timings = []
        self.provider_contexts = {}

    def close(self):
        """Release session-resident provider weights/features; CPU evidence remains."""
        self.provider_contexts.clear()
        import sys
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def _node(self, key, compute):
        signature = json.dumps(key, sort_keys=True)
        if signature in self.nodes:
            return self.nodes[signature]
        if signature in self.errors:
            raise RuntimeError('Previously failed node; no automatic retry: '+self.errors[signature])
        started = time.perf_counter()
        started_epoch = time.time()
        try:
            value, stats = compute()
        except Exception as exc:
            self.errors[signature] = str(exc)
            self.timings.append({'node':key, 'wall_seconds':time.perf_counter()-started,
                                 'started_epoch':started_epoch,'completed_epoch':time.time(),
                                 'status':'failed','error':str(exc)})
            raise
        # Existing runners materialize tensors on CPU before returning.
        self.timings.append({'node': key, 'wall_seconds': time.perf_counter()-started,
                             'started_epoch':started_epoch,'completed_epoch':time.time(), **stats})
        self.nodes[signature] = value
        return value

    def locate(self, prompt, provider='dino'):
        if provider == 'yolo_world':
            from pipeline.extended_runners import run_yolo_world
            return self._node(['yolo_world',prompt],lambda:run_yolo_world(self.image,prompt))
        if provider != 'dino':
            raise ValueError('detector must be dino or yolo_world')
        return self._node(['dino', prompt], lambda: runners.run_grounding_dino(
            self.image, prompt, prefer_hf=True))

    def segment(self, targets=None, prompt=None, mask_provider='sam2', detector='dino'):
        if mask_provider == 'sam3':
            if targets is not None or not prompt:
                raise ValueError('SAM3 text recipe requires prompt and no targets; use SAM2 for explicit instance boxes')
            from pipeline.extended_runners import run_sam3
            return self._node(['sam3',prompt],lambda:run_sam3(self.image,prompt,
                context=self.provider_contexts.setdefault('sam3',{})))
        if mask_provider != 'sam2':
            raise ValueError('mask_provider must be sam2 or sam3')
        if targets is None:
            if not prompt:
                raise ValueError('segment requires normalized boxes or a text prompt')
            boxes = self.locate(prompt,detector)
        else:
            boxes = []
            ids = [r['instance_id'] for r in targets]
            if len(ids) != len(set(ids)):
                raise ValueError('duplicate target IDs')
            for r in targets:
                box = r['bbox_xyxy']
                if len(box) != 4 or not all(np.isfinite(v) and 0 <= v <= 1 for v in box) or not (box[0]<box[2] and box[1]<box[3]):
                    raise ValueError('target boxes must be normalized xyxy')
                boxes.append({**r, 'label': r.get('label', r['instance_id']),
                              'bbox_xyxy': [v*s for v, s in zip(box, [self.width,self.height]*2)]})
        if not boxes:
            return []
        return self._node(['sam2', boxes], lambda: runners.run_sam2_boxes(self.image, boxes))

    def depth(self, provider='dav2'):
        if provider == 'da3_small':
            return self.geometry('da3_small')['depth']
        if provider != 'dav2':
            raise ValueError('depth provider must be dav2 or da3_small')
        return self._node(['dav2', 518], lambda: runners.run_depth_anything_v2(self.image))

    def geometry(self, provider='moge2'):
        if provider == 'da3_small':
            from pipeline.extended_runners import run_da3
            return self._node(['da3_small',504],lambda:run_da3(self.image))
        if provider == 'vggt':
            return self._node(['vggt'], self._vggt)
        if provider != 'moge2':
            raise ValueError('geometry provider must be moge2, vggt or da3_small')
        raw = self._node(['moge2', 1800], lambda: runners.run_moge2(self.image))
        return self._node(['moge2_adapter'], lambda: (normalize_geometry(raw), {}))

    def _vggt(self):
        import subprocess
        import os
        from pipeline import paths
        project = paths.ROOT.parents[1]
        folder = self.out/'vggt_worker';folder.mkdir(exist_ok=True)
        request = {'image':str(self.image), 'out':str(folder),
                   'harmony_root':os.environ['MATHES_HARMONY']}
        path=folder/'request.json';path.write_text(json.dumps(request),encoding='utf-8')
        python=Path(os.environ.get('NATIVE3D_VGGT_PYTHON', __import__('sys').executable))
        worker=project/'native3d/model_worker.py'
        start=time.perf_counter()
        process=subprocess.run([str(python),str(worker),'vggt',str(path)],capture_output=True,
                               text=True,encoding='utf-8',errors='replace',timeout=180,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        (folder/'stderr.txt').write_text(process.stderr,encoding='utf-8')
        if process.returncode:
            raise RuntimeError(f'VGGT failed: {process.stdout[-2000:]} {process.stderr[-1000:]}')
        result=json.loads((folder/'result.json').read_text('utf-8'))
        with np.load(result['geometry_path']) as data:
            geo={k:data[k].copy() for k in data.files}
        geo['valid_mask']=np.isfinite(geo['points_camera']).all(-1)&(geo['depth']>0)&(geo['confidence']>0)
        return geo, {'worker_seconds':time.perf_counter()-start, 'stage_timings':result.get('stage_timings',{})}

    def run(self, requests):
        results = []
        # Batch-local typed data references. Values remain CPU provider results;
        # the persistent provider cache, not file names or model prose, owns them.
        outputs = {}
        self.batch_outputs = outputs
        started = time.perf_counter()
        for index, request in enumerate(requests):
            recipe = request['recipe']
            if recipe not in RECIPES:
                raise ValueError(f'unknown recipe {recipe}')
            try:
                refs = request.get('inputs', {})
                for port, ref in refs.items():
                    if ref not in outputs or port not in outputs[ref]:
                        raise ValueError('Unavailable typed input: '+str(ref)+'.'+port)
                def selected_rows(port):
                    rows = outputs[refs[port]][port]
                    queries = {' '.join(q.lower().split()) for q in request.get('target_queries', [])}
                    if not queries:return rows
                    return [r for r in rows if ' '.join(str(r.get('label','')).lower().split()) in queries]
                def masks():
                    return selected_rows('masks') if 'masks' in refs else self.segment(**target_args)
                def geometry(provider):
                    return outputs[refs['geometry']]['geometry'] if 'geometry' in refs else self.geometry(provider)
                materialized = {}
                target_args = {k: request[k] for k in ('targets', 'prompt') if k in request}
                target_args.update({k:request[k] for k in ('mask_provider','detector') if k in request})
                if recipe == 'get_layout':
                    if request.get('provider','sam3d_stage1') != 'sam3d_stage1':
                        raise ValueError('get_layout currently supports sam3d_stage1')
                    from pipeline.sam3d_brick import run_layout
                    targets=request.get('targets',[])
                    if not targets or any('mask_path' not in r for r in targets):
                        rows=self.segment(**target_args)
                        targets=self._mask_rows(rows)
                    geometry_path=request.get('geometry_path')
                    if geometry_path is None:
                        geometry_path=self._save_geometry(request.get('geometry_provider','moge2'))['geometry_path']
                    result=run_layout(self.image,targets,geometry_path,request['frame'],self.out)
                elif recipe == 'locate':
                    rows = self.locate(request['prompt'],request.get('provider','dino'))
                    materialized['boxes'] = rows
                    result = {'boxes': self._box_rows(rows)}
                elif recipe == 'segment':
                    if 'provider' in request:
                        target_args['mask_provider']=request['provider']
                    if 'boxes' in refs:
                        boxes = selected_rows('boxes')
                        if request.get('provider','sam2')!='sam2':raise ValueError('Box input requires SAM2')
                        rows = self._node(['sam2', boxes], lambda: runners.run_sam2_boxes(self.image, boxes)) if boxes else []
                    else:
                        rows = self.segment(**target_args)
                    materialized['masks'] = rows
                    result = {'masks': self._mask_rows(rows)}
                elif recipe == 'depth':
                    provider=request.get('provider','dav2');depth = self.depth(provider)
                    np.save(self.out/f'{provider}_depth.npy', depth)
                    result = {'depth_path': str(self.out/f'{provider}_depth.npy'),
                              'scale_status': 'relative_only' if provider=='dav2' else 'up_to_scale',
                              'depth_kind': 'relative_score' if provider=='dav2' else 'z_depth',
                              'larger_is_nearer': provider=='dav2'}
                    self._heatmap(depth, f'{provider}_depth.png')
                elif recipe == 'geometry':
                    materialized['geometry'] = self.geometry(request.get('provider','moge2'))
                    result = self._save_geometry(request.get('provider','moge2'))
                elif recipe == 'objects_spatial':
                    rows = masks()
                    materialized['masks'] = rows
                    if request.get('mode', 'depth_order') == 'depth_order':
                        provider=request.get('depth_provider','dav2')
                        valid=self.geometry(provider)['valid_mask'] if provider=='da3_small' else None
                        result = object_measurements(rows, self.depth(provider),valid=valid,larger_is_nearer=provider=='dav2')
                        result['scale_status'] = 'relative_only' if provider=='dav2' else 'up_to_scale'
                    elif request['mode'] == 'visible_geometry':
                        provider=request.get('provider','moge2')
                        geo = geometry(provider)
                        result = object_measurements(rows, geo['depth'], points=geo['points_camera'], valid=geo['valid_mask'])
                        result.update(self._save_geometry(provider))
                    else:
                        raise ValueError('mode must be depth_order or visible_geometry')
                else:
                    rows = masks()
                    materialized['masks'] = rows
                    provider=request.get('provider','moge2')
                    result = plane_measurements(rows, geometry(provider))
                    result.update(self._save_geometry(provider))
                outputs[request.get('request_id',str(index))] = materialized
                if refs:result['input_refs'] = dict(refs)
                results.append({'request_id': request.get('request_id', str(index)), 'recipe': recipe,
                                'status': 'completed', **result})
            except Exception as exc:
                import traceback
                results.append({'request_id': request.get('request_id', str(index)), 'recipe': recipe,
                                'status': 'failed', 'error': str(exc), 'traceback': traceback.format_exc()})
        report = {'protocol': 'perception_bricks_script_v1', 'image': str(self.image),
                  'original_size_wh': [self.width,self.height], 'results': results, 'timings': self.timings,
                  'batch_wall_seconds': time.perf_counter()-started, 'agent_calls': 0}
        (self.out/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        return report

    def _box_rows(self, rows):
        return [{k: v for k, v in r.items() if k != 'mask'} | {
            'bbox_xyxy': [float(np.clip(v/s,0,1)) for v,s in zip(r['bbox_xyxy'], [self.width,self.height]*2)]} for r in rows]

    def _mask_rows(self, rows):
        import hashlib
        from PIL import ImageDraw
        preview = Image.open(self.image).convert('RGB')
        draw = ImageDraw.Draw(preview)
        result = self._box_rows(rows)
        # Different masks can have identical IDs/boxes. Keep earlier review
        # evidence immutable across bounded query/provider revisions.
        content_hash=hashlib.sha256(json.dumps(result,sort_keys=True).encode())
        for row in rows:
            content_hash.update(row['mask'].astype('uint8').tobytes())
        group=content_hash.hexdigest()[:12]
        for i, (row, item) in enumerate(zip(rows, result)):
            path = self.out/f'mask_{group}_{i:03d}.png'
            Image.fromarray(row['mask'].astype('uint8')*255).save(path)
            item['mask_path'] = str(path)
            draw.rectangle(row['bbox_xyxy'], outline='yellow', width=2)
            draw.text(tuple(row['bbox_xyxy'][:2]), row['instance_id'], fill='yellow')
        preview.save(self.out/f'detections_{group}.png')
        return result

    def _save_geometry(self, provider='moge2'):
        geo = self.geometry(provider)
        path = self.out/f'{provider}_geometry.npz'
        if not path.exists():
            np.savez_compressed(path, **geo)
            self._heatmap(geo['depth'], f'{provider}_depth.png')
        return {'geometry_path': str(path), 'coordinate_frame': 'opencv_camera',
                'scale_status': 'predicted_metric' if provider=='moge2' else 'up_to_scale', 'K_units': 'pixels',
                'valid_fraction': float(geo['valid_mask'].mean())}

    def _heatmap(self, depth, name):
        import cv2
        valid = np.isfinite(depth)
        if not valid.any():
            return
        lo, hi = np.percentile(depth[valid], [2,98])
        normalized = np.nan_to_num(np.clip((depth-lo)/max(float(hi-lo),1e-8),0,1))
        rgb = cv2.applyColorMap((normalized*255).astype('uint8'), cv2.COLORMAP_TURBO)
        rgb[~valid] = 0
        cv2.imwrite(str(self.out/name), rgb)


def main():
    import argparse
    import os
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', required=True)
    ap.add_argument('--requests', required=True, help='JSON file containing recipe request list')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    session=PerceptionBricks(args.image,args.out)
    try:
        report=session.run(json.loads(Path(args.requests).read_text('utf-8')))
    finally:
        session.close()
    print(json.dumps({'results_path': str(Path(args.out)/'results.json'), 'seconds': report['batch_wall_seconds']}))
    return int(any(r['status']=='failed' for r in report['results']))


if __name__ == '__main__':
    raise SystemExit(main())
