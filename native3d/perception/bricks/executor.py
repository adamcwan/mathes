"""Execute a perception chain and describe its retained measurements."""

from pathlib import Path
import time

import numpy as np

from native3d.perception.bricks import geometry as geom
from native3d.perception.bricks.chain import complete_paper, signature
from native3d.perception.bricks.inference import Providers
from native3d.runtime.storage import digest, read, write
from native3d.perception.bricks.contracts import PAPER_BRICKS, PAPER_PROTOCOL


def targets(source, targets_file, ids):
    raw = read(targets_file) if targets_file else read(source/'inventory.json') if source else None
    rows = raw.get('nodes') if isinstance(raw,dict) else raw
    if not isinstance(rows,list):
        raise ValueError('Provide a target list or a retained inventory')
    selected = []
    for row in rows:
        if ids and row['id'] not in ids:
            continue
        if not ids and not targets_file and (row.get('role')!='object' or row.get('is_bg_surface')):
            continue
        iid = row['id']
        query = row.get('query') or row.get('label')
        if not isinstance(iid,str) or not iid.strip() or not isinstance(query,str) or not query.strip():
            raise ValueError('Each target needs an ID and a query')
        box = row.get('bbox_xyxy')
        if box is not None and (not isinstance(box,list) or len(box)!=4 or
                not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
            raise ValueError('Expected normalized xyxy boxes')
        selected.append(dict(id=iid,query=query.strip(),bbox_xyxy=box))
    found = {n['id'] for n in selected}
    if not found or len(found)!=len(selected) or (ids and set(ids)!=found):
        raise ValueError('Empty, unknown or ambiguous target IDs')
    return selected


def calibration(source, sha):
    if not source:
        raise ValueError('Scene outputs require a retained Camera-0 frame')
    meta = read(source/'perception_evidence.json',{})
    report = read(source/'perception.json',{})
    if meta.get('reference_sha256')!=sha or report.get('frame_convention')!='camera0_zup':
        raise ValueError('Expected same-reference Camera-0 calibration')
    depth = Path(meta['depth_calibration']['calibrated_depth_path'])
    early = read(depth.parent/'bg_camera.json')['camera']
    camera = report['camera']
    # The final layout may rescale the camera and scene after background fitting.
    z0, z1 = early['position_m'][2], camera['position_m'][2]
    if abs(z0)<1e-8:
        raise ValueError('Camera altitude cannot determine final scale')
    return camera,depth,z1/z0


def read_masks(path, sha, selected):
    """Bind previously published outputs by reference, target identity and mask bytes."""
    data = read(path,{})
    if data.get('output')!='masks' or data.get('reference_sha256')!=sha:
        raise ValueError('Expected same-image mask artifact')
    result = {}
    for row in selected:
        iid = row['id']
        if data.get('target_keys',{}).get(iid)!=signature(row):
            raise ValueError('Retained query or box changed: '+iid)
        artifact = data['items'].get(iid)
        if not artifact:
            continue
        if digest(Path(artifact))!=data['mask_sha256'].get(iid):
            raise ValueError('Retained mask content changed: '+iid)
        result[iid] = artifact
    return result


class Executor:
    """Values travel on graph edges. Persist per-node artifacts, including partial results."""

    def __init__(self, providers, selected, allow_priors, pose_cache, fresh_pose, reuse_masks):
        self.api = providers
        self.selected = selected
        self.allow_priors = allow_priors
        self.reused = read_masks(reuse_masks,providers.sha,selected) if reuse_masks else None
        self.mask_source = str(reuse_masks) if reuse_masks else None
        self.pose_cache, self.fresh_pose = pose_cache,fresh_pose
        self.values, self.artifacts, self.frames = {}, {}, {}
        self.missing, self.degraded = {}, {}

    def frame(self, grid):
        provider = grid['provider']
        if provider not in self.frames:
            c,d,s = self.calibration
            self.frames[provider] = geom.register(grid,c,d,post_scale=s)
            self.frames[provider].update(calibration_id=self.calibration_id,
                                         geometry_sha256=self.api.records[provider]['sha256'])
        return self.frames[provider]

    def arrays(self, nid, records):
        out = self.api.folder/'samples'
        out.mkdir(exist_ok=True)
        items = {}
        for i,(iid,record) in enumerate(records.items()):
            path = out/f'{nid}_{i:04}.npz'
            np.savez(path,**record)
            items[iid] = dict(path=str(path),count=len(next(iter(record.values()))))
        return items

    def step(self, node):
        nid,brick,p = node['id'],node['brick'],node['provider']
        ins = {port:self.values[parent] for port,parent in node['inputs'].items()}
        api = self.api
        meta,items = {},None
        if brick in ('get_point_map','get_depth','get_camera'):
            value = api.grid(p)
            meta = dict(api.records[p])
            if brick=='get_point_map' and value['points'] is None:
                raise ValueError('Provider has no point map')
            if brick=='get_camera':
                ext = geom.homogeneous(value['extrinsic'])
                meta.update(extrinsic=ext.tolist(),direction='world_to_camera',
                            world='single_view_gauge',axes='right_down_forward',K_units='grid_pixels')
        elif brick=='get_bbox':
            value = items = api.boxes(p,self.selected,allow_prior=self.allow_priors)
            meta.update(coordinates='normalized_xyxy',reference_wh=api.wh,reference_sha256=api.sha)
            fallback = [k for k,v in value.items() if p!='vlm_detect' and v['source']!=p]
            if fallback:
                self.degraded[nid] = fallback
        elif brick=='get_mask':
            if p=='retained' and self.reused is not None:
                value = items = self.reused
            else:
                value = items = api.masks(p,self.selected,ins.get('boxes'))
            meta.update(reference_wh=api.wh,reference_sha256=api.sha,
                        mask_sha256={i:digest(Path(path)) for i,path in items.items()},
                        target_keys={n['id']:signature(n) for n in self.selected})
            if p=='retained':
                meta.update(source=self.mask_source or str(api.source/'reference_mask_bindings.json'))
        elif brick in ('sample_points','sample_depth'):
            grid = ins['grid']
            mode = brick.split('_')[1]
            records = {i:geom.samples(grid,path,mode) for i,path in ins['masks'].items()}
            records = {i:r for i,r in records.items() if len(r['uv'])}
            value = grid,records
            items = self.arrays(nid,records)
            meta.update(geometry=grid['provider'],frame='opencv_camera',uv='grid_pixel_centres',
                        K=grid['K'].tolist(),units=grid['scale_status'])
        elif brick=='get_layout' and p=='sam3d':
            grid = ins['geometry']
            poses = api.poses(ins['masks'],grid,cached=self.pose_cache,fresh=self.fresh_pose)
            items = poses
            meta.update(adopted_by_solver=False,origin='retained' if self.pose_cache else 'executed')
            value = grid,poses
        elif brick=='camera_to_scene' and p=='pose':
            grid,poses = ins['pose']
            frame = self.frame(grid)
            transform = np.asarray(frame['camera_to_scene'])
            value = items = {i:geom.oriented_pose(transform @ geom.homogeneous(pose['matrix']))
                             for i,pose in poses.items()}
            meta.update(frame,adopted_by_solver=False,semantic_front='unverified')
        elif brick=='camera_to_scene':
            grid,records = ins['samples']
            frame = self.frame(grid)
            points = {i:geom.scene_points(r,grid,frame) for i,r in records.items()}
            value = frame,points
            items = self.arrays(nid,{i:dict(points_scene=pts) for i,pts in points.items()})
            meta.update(frame)
        elif brick=='get_layout' and p=='geometry':
            frame,points = ins['points_scene']
            value = items = {i:geom.visible_bounds(pts) for i,pts in points.items()}
            meta.update(frame)
        else:
            raise ValueError('Unimplemented brick: '+brick)
        if items is not None:
            meta['items'] = items
            missing = [n['id'] for n in self.selected if n['id'] not in items]
            if missing:
                self.missing[nid] = missing
        self.values[nid] = value
        path = api.folder/(nid+'.json')
        write(path,dict(node,**meta,missing=self.missing.get(nid,[])))
        self.artifacts[nid] = str(path)

    def execute(self, plan):
        api = self.api
        if any(n['brick']=='camera_to_scene' for n in plan['nodes']):
            self.calibration = calibration(api.source,api.sha)
            c,d,s = self.calibration
            self.calibration_id = signature([api.sha,c,digest(d),s])
        write(api.folder/'brick_trace.json',plan)
        for node in plan['nodes']:
            self.step(node)
        return dict(status='partial' if self.missing or self.degraded else 'completed',
                    missing=self.missing,prior_substitutions=self.degraded,
                    outputs={task:self.artifacts[nid] for task,nid in plan['outputs'].items()})


def run(image, folder, config, tasks, *, source=None, targets_file=None, target_ids=None,
        geometry=None, detector=None, mask=None, inventory_boxes=False, allow_priors=False,
        grid_cache=None, cache_only=False, pose_cache=None, fresh_pose=False, deadline=900,
        reuse_masks=None):
    start = time.monotonic()
    if deadline<=0 or (pose_cache and fresh_pose) or (fresh_pose and cache_only):
        raise ValueError('Incompatible pose, cache or deadline options')
    if 'oriented_layout' in tasks and not (pose_cache or (fresh_pose and target_ids)):
        raise ValueError('Use a bound pose cache or explicitly limit fresh poses with --target-ids')
    if 'oriented_layout' not in tasks and (pose_cache or fresh_pose):
        raise ValueError('Pose options require oriented_layout')
    api = Providers(image,folder,config,deadline,source,grid_cache,offline=cache_only)
    needs_targets = set(tasks)-{'camera','trace','point_map','depth'}
    if not needs_targets and (target_ids or targets_file):
        raise ValueError('Scene-wide outputs take no target IDs')
    selected = targets(source,targets_file,target_ids) if needs_targets else []
    retained = bool(source and not targets_file and (source/'reference_mask_bindings.json').is_file())
    default_geo = api.source_geometry or 'moge2'
    plan = complete_paper(tasks,geometry=geometry or default_geo,detector=detector,mask=mask,
                          retained=retained or bool(reuse_masks),
                          has_boxes=bool(selected) and all(n['bbox_xyxy'] for n in selected),
                          inventory_boxes=inventory_boxes)
    used = {(n['brick'],n['provider']) for n in plan['nodes']}
    if reuse_masks and ('get_mask','retained') not in used:
        raise ValueError('Mask reuse conflicts with fresh segmentation or does not apply')
    if detector and ('get_bbox',detector) not in used:
        raise ValueError('Requested detector has no consumer')
    if inventory_boxes and ('get_bbox','vlm_detect') not in used:
        raise ValueError('Requested inventory boxes have no consumer')
    if mask and ('get_mask',mask) not in used:
        raise ValueError('Requested mask provider has no consumer')
    if geometry and ('get_point_map',geometry) not in used:
        raise ValueError('Geometry override applies to point maps only')
    if allow_priors and not any(b=='get_bbox' and p!='vlm_detect' for b,p in used):
        raise ValueError('Prior substitutions require a detector')
    executor = Executor(api,selected,allow_priors,pose_cache,fresh_pose,reuse_masks)
    folder.mkdir(parents=True,exist_ok=False)
    result = dict(protocol=plan['protocol'],plan_id=plan['plan_id'],reference_sha256=api.sha,
                  tasks=plan['tasks'],targets=selected,artifacts=executor.artifacts,calls=api.calls)
    try:
        if 'trace' in tasks:
            trace = describe(source,api.sha)
            write(folder/'brick_trace.json',trace)
            result.update(status='completed',plan_id=trace['plan_id'],outputs={'trace':str(folder/'brick_trace.json')})
        else:
            result.update(executor.execute(plan))
    except Exception as exc:
        result.update(status='failed',error=str(exc))
        raise
    finally:
        api.close()
        result['wall_seconds'] = round(time.monotonic()-start,3)
        write(folder/'brick_report.json',result)
    return result


def macro_plan(providers, *, backgrounds=('sam2','sam3'), repairs=False):
    nodes = []
    def add(nid, brick, provider, scope, inputs=None, *, extension=None, **info):
        out = extension or PAPER_BRICKS[brick][provider]
        nodes.append(dict(id=nid,kind='extension' if extension else 'brick',brick=brick,
                          provider=provider,scope=scope,inputs=inputs or {},output=out,**info))
        return nid

    geometry = add('geometry','get_point_map',providers['geometry'],'scene')
    bg = {}
    if 'sam2' in backgrounds:
        boxes = add('bg_boxes','get_bbox','vlm_detect','background',condition='boxed_surfaces')
        bg['boxed'] = add('bg_boxes_mask','get_mask','sam2','background',dict(boxes=boxes),
                          condition='boxed_surfaces')
    if 'sam3' in backgrounds:
        bg['text'] = add('bg_text_mask','get_mask','sam3','background',condition='unboxed_surfaces')
    camera = add('camera','get_camera','calibrated','scene',dict(geometry=geometry,**bg),
                 calibration='vp_planes_scale_anchors')
    inventory = add('inventory','get_bbox','vlm_detect','foreground',dict(camera=camera),
                    publishes='inventory_ready')
    det,mask = providers['detector'],providers['mask']
    boxes = inventory
    if det!='vlm_detect':
        boxes = add('detections','get_bbox',det,'foreground',dict(priors=inventory))
    masks = add('fg_masks','get_mask',mask,'foreground',dict(boxes=boxes) if mask=='sam2' else {})
    inputs = dict(geometry=geometry,masks=masks,camera=camera)
    if repairs:
        inputs['repaired_masks'] = add('repair','get_mask','sam3','repair',condition='targeted_repair')
    points = add('scene','camera_to_scene','points','scene',inputs,
                 adapter='calibrated_depth_and_mask_sampling')
    relations = add('relations','get_scene_graph','vlm_relations_fronts','foreground',
                    dict(boxes=inventory,camera=camera),extension='relations_fronts')
    layout = add('layout','get_layout','geometry_constrained','foreground',
                 dict(points_scene=points,relations=relations),extension='audited_obb')
    return dict(protocol=PAPER_PROTOCOL,implementation='camera0_constrained_3stage',
                nodes=nodes,outputs=dict(inventory=inventory,camera=camera,layout=layout),
                plan_id=signature(nodes))


def describe(source, sha):
    if not source:
        raise ValueError('Trace requires a retained run')
    context = read(source/'reference_geometry.json',{})
    evidence = read(source/'perception_evidence.json',{})
    if (context.get('reference_sha256')!=sha or evidence.get('reference_sha256')!=sha
            or evidence.get('frame_convention')!='camera0_zup'):
        raise ValueError('Missing or incompatible Camera-0 run')
    rows = read(source/'measurements.json')['results']
    completed = {r['request_id']:r for r in rows if r.get('status')=='completed'}
    def observed(prefix):
        return [r for r in completed if r.startswith(prefix)]
    masks = [m for m in ('sam2','sam3') if observed('fg_masks_'+m)]
    if len(masks)!=1 or not observed('geo_'):
        raise ValueError('Cannot verify foreground mask or geometry provider')
    det = next((p for p in ('dino','yolo_world') if observed('fg_bbox_'+p)), 'vlm_detect')
    bg = [m for m in ('sam2','sam3') if observed('bg_masks_'+m)]
    repair = evidence.get('mask_repair') or {}
    plan = macro_plan(dict(geometry=context['geometry_provider'],detector=det,mask=masks[0]),
                      backgrounds=bg,repairs=bool(repair.get('triggered')))
    expert = read(source/'expert_chain.json',{})
    refs = dict(geometry='reference_geometry.json',camera='perception.json',inventory='inventory.json',
                fg_masks='reference_mask_bindings.json',layout='perception.json',
                relations='perception.json',scene='perception_evidence.json')
    prefixes = dict(geometry='geo_',bg_boxes_mask='bg_masks_sam2',bg_text_mask='bg_masks_sam3',
                    detections='fg_bbox_',fg_masks='fg_masks_')
    for n in plan['nodes']:
        nid = n['id']
        if nid in refs:
            n['evidence'] = str(source/refs[nid])
        if nid in prefixes:
            n['request_ids'] = observed(prefixes[nid])
        if nid=='repair':
            n['requested'] = repair.get('requested_nodes',[])
            n['matched'] = repair.get('repaired_nodes',[])
    plan.update(origin='retained_measurements',reference_sha256=sha,
                final_mask_ids=list(read(source/'reference_mask_bindings.json',{})),
                box_sources={i:r.get('box_source') for i,r in expert.get('target_evidence',{}).items()},
                measurement_status={r['request_id']:r.get('status') for r in rows})
    return plan
