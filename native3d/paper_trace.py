"""Paper-level view of the fused, recommended executor and its actual measurements.

A plan describes dependencies, never success. A trace is constructed on demand
from retained measurements; it uses actual request IDs instead of old defaults.
"""
from .brick_contracts import PAPER_BRICKS, PAPER_PROTOCOL
from .brick_chain import signature
from .storage import read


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
