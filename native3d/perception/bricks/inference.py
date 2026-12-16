"""Lazy local provider calls for the optional Perception brick executor."""
from pathlib import Path
import os
import sys
import time

import numpy as np
from PIL import Image

from native3d.perception.bricks import geometry as geom
from native3d.perception import inventory as flow
from native3d.perception import routing as routes
from native3d.perception.chains.single_chain import _run_gpu_batch, _mask_map_from_results
from native3d.runtime.storage import digest, read, write


class Providers:
    def __init__(self, image, folder, config, deadline, source=None, cache=None, *, offline=False):
        self.image, self.folder, self.source = image, folder, source
        self.sha = digest(image)
        with Image.open(image) as im:
            self.wh = im.size
        self.cfg = config['perception']
        self.gpu = self.cfg.get('gpu_lock_path') or config.get('generation',{}).get('trellis',{}).get('gpu_lock_path')
        self.worker = None
        self.until = time.monotonic()+deadline
        self.cache_only = offline
        self.calls, self.grids, self.records = [], {}, {}
        self.available = {}
        self.source_geometry = None
        if source:
            if digest(source/'reference.png') != self.sha:
                raise ValueError('The retained task belongs to another reference')
            context = read(source/'reference_geometry.json',{})
            if context:
                if context['reference_sha256'] != self.sha:
                    raise ValueError('Wrong geometry context')
                self.source_geometry = context['geometry_provider']
                self.available[self.source_geometry] = dict(path=context['geometry_path'],
                                                                   sha256=context['geometry_sha256'])
        if cache:
            saved = read(cache/'grids.json')
            if saved['reference_sha256'] != self.sha:
                raise ValueError('Grid cache reference changed')
            for provider, row in saved['grids'].items():
                self.available.setdefault(provider,row)

    def left(self):
        return max(0.,self.until-time.monotonic())

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def batch(self, tag, requests):
        if self.cache_only:
            raise ValueError('Cache-only request needs new inference: '+tag)
        if not self.left():
            raise TimeoutError('Perception brick deadline exhausted')
        if self.worker is None:
            python = self.cfg.get('vision_python') or sys.executable
            self.worker = flow.make_worker(self.image,self.folder/'inference',python)
            self.worker.start()
        value,timing = _run_gpu_batch(self.worker,requests,self.gpu,self.left,self.folder,tag,
                                      float(self.cfg.get('gpu_timeout_seconds',900)))
        rows = value['packet']['results']
        self.calls.append(dict(tag=tag,request_ids=[r['request_id'] for r in requests],**timing))
        if ([r.get('request_id') for r in rows]!=[r['request_id'] for r in requests] or
                any(r.get('status')!='completed' for r in rows)):
            raise RuntimeError(tag+' provider did not complete')
        return rows

    def grid(self, provider):
        if provider not in self.grids:
            if provider in self.available:
                record = self.available[provider]
                path = Path(record['path'])
                if digest(path) != record['sha256']:
                    raise ValueError('Retained geometry changed')
                origin = 'retained'
            else:
                tag = 'geometry_'+provider
                row = self.batch(tag,[dict(request_id=tag,recipe='geometry',provider=provider)])[0]
                path = Path(row['geometry_path'])
                record = dict(path=str(path),sha256=digest(path))
                origin = 'executed'
            grid = geom.camera_grid(path, self.wh, provider)
            self.grids[provider] = grid
            self.records[provider] = dict(record,origin=origin,grid_wh=grid['grid_wh'],
                K=grid['K'].tolist(),reference_to_grid=grid['reference_to_grid'].tolist(),
                scale_status=grid['scale_status'], frame='opencv_camera', depth_kind='z_depth')
            write(self.folder/'grids.json',dict(reference_sha256=self.sha,grids=self.records))
        return self.grids[provider]

    def boxes(self, provider, nodes, *, allow_prior=False):
        if provider == 'vlm_detect':
            return {n['id']:dict(bbox_xyxy=n['bbox_xyxy'],source='inventory') for n in nodes
                    if n.get('bbox_xyxy')}
        labels = list(dict.fromkeys(n['query'] for n in nodes))
        prompts = routes._dino_queries(labels) if provider=='dino' else [' . '.join(labels)]
        requests = [dict(request_id=f'locate_{i}',recipe='locate',provider=provider,prompt=p)
                    for i,p in enumerate(prompts)]
        rows = self.batch('get_bbox',requests)
        candidates = [c for row in rows for c in row.get('boxes',[])]
        write(self.folder/'detections.json',candidates)
        matched = routes.match_instances(nodes,candidates)
        result = {}
        for n in nodes:
            iid, prior = n['id'], n.get('bbox_xyxy')
            candidate = matched.get(iid)
            if allow_prior and prior and (not candidate or not compatible_box(prior,candidate['bbox_xyxy'])):
                result[iid] = dict(bbox_xyxy=prior,source='inventory',
                                   reason='disagreement' if candidate else 'unmatched')
            elif candidate:
                result[iid] = dict(bbox_xyxy=candidate['bbox_xyxy'],source=provider,
                                   score=candidate.get('score'))
        return result

    def masks(self, provider, nodes, boxes=None):
        ids = [n['id'] for n in nodes]
        if provider == 'retained':
            raw = read(self.source/'reference_mask_bindings.json')
            context = read(self.source/'reference_geometry.json',{})
            known = {(r['instance_id'],r['mask_path']):r['mask_sha256'] for r in context.get('masks',[])}
            masks = {i:raw[i] for i in ids if raw.get(i) and Path(raw[i]).is_file()}
            for iid,path in masks.items():
                if (iid,path) not in known or digest(Path(path)) != known[iid,path]:
                    raise ValueError('Retained instance mask changed')
        elif provider == 'sam2':
            targets = [dict(instance_id=n['id'],label=n['query'],bbox_xyxy=boxes[n['id']]['bbox_xyxy'])
                       for n in nodes if n['id'] in boxes]
            if not targets:
                return {}
            rows = self.batch('get_mask_sam2',[dict(request_id='mask_boxes',recipe='segment',
                                                     provider='sam2',targets=targets)])
            masks = _mask_map_from_results(rows,[t['instance_id'] for t in targets])
        else:
            query = ' . '.join(dict.fromkeys(n['query'] for n in nodes))
            rows = self.batch('get_mask_sam3',[dict(request_id='mask_text',recipe='segment',
                                                     provider='sam3',prompt=query)])
            candidates = [c for c in rows[0].get('masks',[]) if c.get('mask_path') and Path(c['mask_path']).is_file()]
            masks = {iid:c['mask_path'] for iid,c in routes.match_instances(nodes,candidates).items()}
        if len(set(masks.values())) != len(masks):
            raise ValueError('Ambiguous mask assignment')
        accepted = {}
        for iid,path in masks.items():
            with Image.open(path) as mask:
                if mask.size!=self.wh:
                    raise ValueError('Expected a mask mapped back to reference pixels')
                if mask.convert('L').getextrema()[1]>127:
                    accepted[iid] = path
        return accepted

    def poses(self, masks, grid, *, cached=None, fresh=False):
        if not masks:
            return {}
        if not self.source:
            raise ValueError('SAM3D requires a retained reference frame')
        private = read(self.source/'evidence/bundle_private.json')
        frame = private['camera']['frame']
        if (private['reference_sha256'] != self.sha or
                private['geometry_provider'] != grid['provider'] or
                digest(Path(private['geometry'])) != self.records[grid['provider']]['sha256']):
            raise ValueError('SAM3D source geometry mismatch')
        if frame['id']!='predicted_floor_camera_relative' or frame['units']!='relative':
            raise ValueError('Unknown SAM3D relative frame')
        identity = dict(reference_sha256=self.sha,geometry_sha256=self.records[grid['provider']]['sha256'],
                        frame_sha256=flow.frame_hash(private))
        hashes = {i:digest(Path(m)) for i,m in masks.items()}
        if cached:
            data = read(cached)
            if any(data.get(k)!=v for k,v in identity.items()):
                raise ValueError('Pose reference, geometry or frame changed')
            if any(data['masks'].get(i)!=h for i,h in hashes.items()):
                raise ValueError('Pose mask changed')
        elif fresh and not self.cache_only:
            from native3d.perception import reference_bricks
            reference_bricks.modules()
            from pipeline.sam3d_brick import run_layout
            # The pose provider owns its own GPU lease.
            self.close()
            if self.left() < 1:
                raise TimeoutError('No time left for SAM3D')
            targets = [dict(instance_id=i,mask_path=m,association_basis='explicit_reference_mask_binding',
                            association_cost=0.) for i,m in masks.items()]
            start = time.monotonic()
            value = run_layout(self.image,targets,Path(grid['path']),frame,self.folder/'pose',
                               timeout=int(self.left()),gpu_lock_path=self.gpu)
            self.calls.append(dict(tag='get_layout_sam3d',wall_seconds=time.monotonic()-start))
            data = dict(identity,masks=hashes,jobs=read(Path(value['evidence_path']))['jobs'])
            write(self.folder/'pose_cache.json',data)
        else:
            raise ValueError('Pass a bound pose cache or explicitly request fresh poses')
        to_camera = np.linalg.inv(geom.homogeneous(frame['camera_to_relative']))
        out = {}
        for job in data['jobs']:
            for row in job['nodes']:
                iid = row['instance_id']
                if iid not in masks:
                    continue
                if iid in out or (row.get('frame_id'),row.get('units')) != (frame['id'],frame['units']):
                    raise ValueError('Ambiguous SAM3D pose frame or identity')
                t = to_camera @ geom.homogeneous(row['object_to_relative'])
                if t[2,3] <= 0:
                    continue
                out[iid] = dict(geom.oriented_pose(t),frame='opencv_camera',units=grid['scale_status'],
                                mask_sha256=hashes[iid],overlay_path=row.get('overlay_path'))
        return out


def compatible_box(prior, box):
    """Conservative blending policy only for requests explicitly allowing priors."""
    a, b = np.asarray(prior,float), np.asarray(box,float)
    span = a[2:]-a[:2]
    ratios = (b[2:]-b[:2])/span
    offset = np.abs((b[:2]+b[2:]-a[:2]-a[2:])*.5)/span
    return bool(flow.iou(prior,box)>=.5 and np.all(offset<=.25)
                and np.all((ratios>=.6) & (ratios<=1.6)))
