"""Bounded Plan/Execute/Review Perception using the existing worker and adapters.

The fixed flow remains available. Successful provider nodes stay in the worker's
CPU cache; model contexts are released under the GPU lease before LLM review.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import sys
from pathlib import Path
import time
import shutil

from native3d.perception.bricks.contracts import CARDS, PLAN_PROMPT, REVIEW_PROMPT, PROTOCOL
from native3d.perception.bricks.chain import complete, review, PlanError
from native3d.runtime.storage import read, write, digest


def publish_selected_inputs(folder, final, nodes):
    """Retain selected typed evidence independently of semantic/layout validation."""
    from native3d.perception.reference_bricks import publish_geometry_context
    folder = Path(folder)
    private = final['private']
    publish_geometry_context(folder, private)
    bindings = {n['id']: private['candidates'][n['candidates'][0]]['mask_path']
                for n in nodes['nodes'] if n['candidates']}
    write(folder/'reference_mask_bindings.json', bindings)
    write(folder/'bindings_audit.json', nodes)
    # This explicit pointer selects one attempt. Never recover by scanning for
    # whichever older attempt happens to have a usable geometry file.
    retained = {'protocol': 'selected_perception_evidence_v1',
        'reference_sha256': private['reference_sha256'],
        'attempt_dir': str(final['attempt_dir']),
        'geometry_context_ref': str(folder/'reference_geometry.json') if private.get('geometry') else None,
        'mask_bindings_ref': str(folder/'reference_mask_bindings.json'),
        'raw_measurements_ref': str(final['raw']),
        'retained_geometry3d_ref': str(final['attempt_dir']/'reference3d/geometry3d_request.json'),
        'candidate_overlay_path': str(final['attempt_dir']/'evidence/candidates.jpg')}
    write(folder/'perception_evidence.json', {**retained, 'status': 'semantic_merge_pending',
        'bindings': nodes, 'review': final['decision']})
    write(folder/'selected_evidence.json', retained)


def partial_layout(space):
    """Invalid advisory rows become unknown; retain raw responses, never invent sizes."""
    from native3d.perception.inference import canonical_layout
    space = deepcopy(space)
    errors = []
    for iid, row in space['layout'].items():
        try:
            canonical_layout({iid: row})
        except (TypeError, ValueError) as exc:
            errors.append({'instance_id': iid, 'error': str(exc), 'raw_layout': row})
            space['layout'][iid] = None
    return space, errors


def run(image, folder, config, *, selected, model, effort, with_sam,
        worker_factory, call, constraints=None):
    from native3d.perception import inventory as flow
    from native3d.perception import inference as base
    from native3d.creator.generation.local_mesh import LocalGPUQueue, MeshDeadline
    from native3d.creator.local import process_identity

    cfg = config['perception']
    policy = cfg.get('bounded_subagent', {})
    dataflow = bool(policy.get('dataflow', False))
    limit = policy.get('max_attempts', 2)
    deadline = policy.get('deadline_seconds', 900)
    if type(limit) is not int or not 1 <= limit <= 2:
        raise ValueError('bounded max_attempts must be 1 or 2')
    if type(deadline) not in (int, float) or not 0 < deadline <= 900:
        raise ValueError('bounded deadline_seconds must be in (0,900]')
    folder, image = Path(folder).resolve(), Path(image).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copy2(image, folder/'reference.png'); image = folder/'reference.png'
    started, clock = time.time(), time.monotonic()
    kwargs = {'model': model, 'effort': effort}
    trace = {'protocol': PROTOCOL, 'max_attempts': limit, 'attempts': [], 'status': 'planning',
             'provider_constraints': constraints or {}, 'reference_sha256': digest(image)}
    write(folder/'invocation.json', {**trace, 'planning_mode': 'bounded', 'model': model, 'effort': effort,
                                    'entry_epoch': started, 'provider_defaults': selected})

    def left():
        return max(0., deadline-(time.monotonic()-clock))

    def event(stage):
        write(folder/'progress.json', {'stage': stage, 'elapsed_seconds': time.monotonic()-clock})
        write(folder/'chain/trace.json', trace)

    def api(role, prompt, packet, images, destination):
        if left()<=0:
            raise TimeoutError('Perception bounded deadline exhausted')
        # Never retries an API request, including an unknown response outcome.
        options = {**kwargs, **cfg.get('role_options',{}).get(role,{})}
        if cfg.get('io_profile') == 'compact_v1' and role != 'pose_review':
            from native3d.perception.wire import prepare
            wire = prepare(role,packet,pose_allowed=with_sam)
            write(destination/'canonical_input.json',packet)
            result = call(cfg,role,wire['system'],wire['payload'],images,destination,
                          timeout=min(float(cfg.get('api_timeout_seconds',360)),left()),**options)
            decoded=wire['decode'](result)
            write(destination/'decoded.json',decoded)
            return decoded
        return call(cfg, role, prompt, packet, images, destination,
                    timeout=min(float(cfg.get('api_timeout_seconds', 360)), left()), **options)

    vision_python = cfg.get('vision_python') or sys.executable
    worker = worker_factory(image, folder/'inference', vision_python)
    gpu_path = cfg.get('gpu_lock_path') or config.get('generation', {}).get('trellis', {}).get('gpu_lock_path')
    pose_futures = []
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            warm = pool.submit(worker.start)
            try:
                event('inventory')
                # Remove the fixed flow's prohibition of planning, but keep its
                # inventory and advisory geometry contracts unchanged.
                prompt = flow.INVENTORY_PROMPT.replace('do not request tools', 'do not invoke individual tools').replace(', or tool plans', '') + PLAN_PROMPT
                proposed = api('inventory', prompt, {'image_only': True, 'query_vocabulary': 'derive_from_this_image',
                    'brick_cards': CARDS, 'provider_defaults': selected,
                    'provider_constraints': constraints or {}, 'pose_allowed': bool(with_sam)}, [image], folder/'inventory')
                proposed = deepcopy(proposed)
                plan = proposed.pop('chain_plan', None)
                inventory = flow.validate_inventory(proposed)
                write(folder/'inventory.json', inventory)
                crops = flow.context_crops(image, inventory, folder/'host_crops')
                flow.publish_inventory(image, inventory, folder, selected, started)
                early = read(folder/'inventory_ready.json')
                early.update(planning_mode='bounded', providers_are_defaults=True,
                             provider_selection_status='awaiting_plan_validation')
                write(folder/'inventory_ready.json', early)
            finally:
                warm.result()  # A late startup must not escape owned cleanup.

            front_ids, fronts = flow.orientation_crops(image, inventory, folder/'orientation_crops')
            assets_future = fronts_future = None
            final = None
            pose_future = None
            executions = repairs = 0
            repair_limit = min(1,int(policy.get('plan_repairs',1))) if dataflow else 0
            for attempt in range(limit+repair_limit):
                if dataflow and executions>=limit:break
                attempt_dir = folder/'chain'/f'attempt_{attempt+1}'
                attempt_dir.mkdir(parents=True, exist_ok=True)
                row = {'attempt': attempt+1, 'proposed_plan': deepcopy(plan)}
                trace['attempts'].append(row)
                try:
                    chain = complete(plan, inventory, selected, constraints, pose_allowed=bool(with_sam),dataflow=dataflow)
                except (PlanError, TypeError, KeyError) as exc:
                    row.update(status='invalid_plan', error=str(exc))
                    event('plan_rejected')
                    if (repairs>=repair_limit if dataflow else attempt+1>=limit) or left()<=0:
                        break
                    repairs += 1
                    plan = api('plan_revise', 'Return JSON {chain_plan:...}. '+PLAN_PROMPT,
                        {'inventory': inventory, 'previous_plan': plan, 'completion_error': str(exc),
                         'brick_cards': CARDS, 'provider_defaults': selected, 'provider_constraints': constraints or {},
                         'pose_allowed': bool(with_sam)}, [image], attempt_dir/'plan_revise').get('chain_plan')
                    continue
                write(attempt_dir/'completed_plan.json', chain)
                executions += 1
                remaining_revisions = limit-executions if dataflow else limit-attempt-1
                write(folder/'requests.json', chain['requests'])
                selected = chain['providers']
                event('bricks')
                t = time.monotonic()
                terminal_unknown = False
                try:
                    if left()<=0:
                        raise TimeoutError('Perception deadline exhausted before execution')
                    admission = LocalGPUQueue(gpu_path).slot(MeshDeadline(min(left(), cfg.get('gpu_timeout_seconds',900))),
                        'perception_bounded:'+str(folder)) if gpu_path else nullcontext()
                    with admission as lease:
                        gpu_wait = time.monotonic()-t
                        proc = getattr(worker, 'proc', None)
                        if lease and proc:
                            child_identity={'pid':proc.pid,'birth':process_identity(proc.pid)}
                            lease.update(child=child_identity, stage='perception_bricks')
                        try:
                            if hasattr(worker, 'timeout'):
                                worker.timeout = min(worker.timeout, max(.001,left()))
                            value = worker.run(chain['requests'])
                        finally:
                            if lease and proc:
                                proof=worker.release_models(lease_id=lease.key)
                                if proof:lease.release_persistent_worker(proof,child_identity)
                            else:worker.release_models()
                except Exception as exc:
                    # Worker IPC errors/timeouts are not classified as a failed
                    # model node and never authorize automatic re-execution.
                    terminal_unknown = True
                    value = {'packet': {'results': [{'request_id': n['id'], 'status': 'unknown',
                             'recipe': r['recipe'], 'error_type': type(exc).__name__}
                             for n,r in zip(chain['nodes'],chain['requests'])]}, 'transport': {'status':'unknown'}}
                    gpu_wait = None
                returned = value.get('packet', {}).get('results', [])
                expected = [n['id'] for n in chain['nodes']]
                actual = [r.get('request_id') for r in returned]
                if actual != expected:
                    # A truncated/mismatched transport response is not a quality
                    # failure and cannot authorize automatic re-execution.
                    terminal_unknown = True
                    value['packet'] = {'results':[{'request_id':i,'status':'unknown',
                        'error_type':'IncompleteWorkerResponse'} for i in expected]}
                raw = attempt_dir/'measurements.json'
                write(raw, value['packet'])
                row['execution'] = {'wall_seconds': time.monotonic()-t, 'gpu_queue_seconds': gpu_wait,
                    'transport': value.get('transport', {}), 'new_model_nodes': [] if value.get('transport',{}).get('cache_hit') else value.get('new_model_nodes', [])}
                write(attempt_dir/'execution.json', row['execution'])
                write(folder/'bricks_timing.json', row['execution'])
                # Do not feed partial/failed rows containing stale file paths to
                # the adapter. Preserve those rows in the original raw receipt.
                good = [r for r in value['packet'].get('results', []) if r.get('status')=='completed']
                adapted_raw = attempt_dir/'completed_measurements.json'
                write(adapted_raw, {'results': good})
                bundle_dir = attempt_dir/'evidence'
                bundle, private = flow.adapt_measurements(image, adapted_raw, chain['inventory'], selected, bundle_dir)
                nodes = flow.bind_inventory(chain['inventory'], bundle, private)
                geometry = flow.geometry_evidence(bundle, private, nodes)
                layout_geometry = {k:v for k,v in geometry.items() if k!='nodes'}
                layout_geometry['candidate_measurements'] = flow.candidate_geometry(bundle, geometry)
                poses = flow.cached_pose(cfg.get('reference_pose_cache'), digest(image), private, nodes, geometry)
                if poses:
                    layout_geometry['cached_sam3d'] = poses
                write(attempt_dir/'layout_input_evidence.json', layout_geometry)
                geometry_images = []
                if private['geometry']:
                    depth = Path(private['geometry']).with_name(selected['geometry']+'_depth.png')
                    if depth.exists(): geometry_images.append(depth)
                if private['camera'].get('evidence_path'):
                    geometry_images.append(Path(private['camera']['evidence_path']))
                pose_future = None
                if chain['pose']!='off' and private['geometry'] and not terminal_unknown:
                    geom_cfg = {**config.get('verification',{}).get('geometry_tools',{}),
                        'allow_auto_geometry':False, 'explicit_only':True, 'geometry_provider':selected['geometry']}
                    if gpu_path: geom_cfg['gpu_lock_path'] = gpu_path
                    pose_future = pool.submit(base.prepare_bound_sidecar, nodes, bundle_dir, attempt_dir/'reference3d', geom_cfg)
                    pose_futures.append(pose_future)
                event('parallel_semantics')
                # These two roles depend only on the stable reference inventory,
                # not changed geometry. Reuse them across chain revisions.
                if assets_future is None:
                    assets_future = pool.submit(api, 'assets', base.ASSET_PROMPT, {**nodes,
                        'host_crop_order':[r['node_id'] for r in read(folder/'host_crops/manifest.json')]},
                        [image,*crops], folder/'assets')
                    if front_ids:
                        fronts_future = pool.submit(api, 'fronts', flow.FRONT_PROMPT,
                            {'card_node_order':front_ids, 'crop_node_order':[r['node_id'] for r in fronts],
                             'possible_target_nodes':[{'id':n['id'],'label':n['label']} for n in inventory['nodes']]},
                            [image,*[Path(r['path']) for r in fronts]], folder/'fronts')
                states = [{'request_id':r.get('request_id'), 'status':r.get('status'),
                           **{k:r[k] for k in ('error','error_type','valid_fraction') if k in r}}
                          for r in value['packet'].get('results', [])]
                # Detection-only chains must expose actual boxes to Review too;
                # status plus an unrelated reference image is not output review.
                for state, result_row in zip(states, value['packet'].get('results', [])):
                    for key in ('boxes','objects','planes','masks','shell_masks'):
                        if isinstance(result_row.get(key),list):
                            state[key]=[{k:v for k,v in r.items() if k not in ('mask_path','mask','geometry_path')}
                                        for r in result_row[key][:32]]
                            if len(result_row[key])>32:state[key+'_omitted']=len(result_row[key])-32
                    for key in ('scale_status','coordinate_frame','K_units'):
                        if key in result_row:state[key]=result_row[key]
                packet = {'identities':nodes, 'geometry':layout_geometry, 'chain_result':states,
                    'completed_plan':chain, 'remaining_revisions':0 if terminal_unknown else remaining_revisions,
                    'provided_evidence':['reference_geometry','camera','room_planes']+(['cached_sam3d'] if poses else [])}
                try:
                    spatial = api('spatial', flow.LAYOUT_PROMPT.replace(', or tool plans', '') + REVIEW_PROMPT,
                        packet, [image,bundle_dir/'candidates.jpg',*geometry_images], attempt_dir/'spatial')
                    spatial = deepcopy(spatial)
                    decision = review(spatial.pop('chain_review', None), chain, remaining=remaining_revisions)
                    if set(spatial)-{'scene_graph','layout','bindings','layout_sources'} or not {'scene_graph','layout'}<=set(spatial):
                        raise PlanError('Invalid spatial result fields')
                except Exception as exc:
                    write(attempt_dir/'spatial_failure.json',{'error_type':type(exc).__name__,'error':str(exc)})
                    decision = {'decision':'partial', 'reason':'Review unavailable: '+type(exc).__name__, 'evidence_ids':[]}
                    spatial = {'scene_graph':[], 'layout':{n['id']:None for n in inventory['nodes']}}
                unsuccessful = [r for r in states if r['status']!='completed']
                if any(r['status'] in ('pending','running','unknown') for r in states):
                    terminal_unknown = True
                if terminal_unknown or (unsuccessful and decision['decision']=='accept'):
                    decision.update(decision='partial', execution_incomplete=True)
                row.update(status='reviewed', review=decision)
                write(attempt_dir/'review.json', decision)
                final = dict(chain=chain, raw=raw, bundle=bundle, private=private, nodes=nodes, geometry=geometry,
                    geometry_images=geometry_images, spatial=spatial, poses=poses, attempt_dir=attempt_dir,
                    decision=decision, pose_future=pose_future, unsuccessful=unsuccessful)
                event('reviewed')
                if decision['decision']!='revise' or terminal_unknown or left()<=0:
                    if decision['decision']=='revise':
                        decision.update(decision='partial', deadline_exhausted=True)
                        write(attempt_dir/'review.json', decision)
                    break
                if pose_future:
                    row['superseded_pose_cancelled'] = pose_future.cancel()
                plan = decision['plan']

            if final is None:
                trace['status']='partial';event('partial')
                receipt = {'protocol':flow.PROTOCOL, 'planning_mode':'bounded','status':'partial',
                    'submission_accepted':False,'report_path':None,'chain_ref':str(folder/'chain/trace.json'),
                    'chain_attempts':len(trace['attempts']),'chain_max_attempts':limit,
                    'reason':'No executable plan within budget', 'wall_seconds':time.monotonic()-clock}
                write(folder/'receipt.json',receipt);return receipt
            # A revised plan can fail completion. Retain the previous evidence,
            # but never turn its requested revision into an accepted result.
            if trace['attempts'][-1].get('status')=='invalid_plan':
                final['decision']={'decision':'partial','reason':'Revised plan invalid; previous outputs retained'}
            nodes, bundle, private = final['nodes'], final['bundle'], final['private']
            spatial, geometry = final['spatial'], final['geometry']
            publish_selected_inputs(folder, final, nodes)
            final_nodes = flow.apply_binding_updates(nodes, spatial.get('bindings',{}), bundle)
            if final_nodes != nodes:
                publish_selected_inputs(folder, final, final_nodes)
            assets = assets_future.result()
            if set(assets)!={'assets'}: raise PlanError('Invalid assets response')
            space = {k:spatial[k] for k in ('scene_graph','layout')}
            if fronts_future:
                space = base.apply_front_targets(space, fronts_future.result(), front_ids)
            space, layout_errors = partial_layout(space)
            if layout_errors:
                write(folder/'layout_validation.json', {'status': 'partial', 'invalid_rows': layout_errors,
                    'source': str(final['attempt_dir']/'spatial/decoded.json'),
                    'policy': 'Invalid advisory layout rows are unknown; no inferred replacement dimensions.'})
                final['decision'] = {**final['decision'], 'decision': 'partial',
                    'layout_validation_ref': str(folder/'layout_validation.json')}
            result = base.merge_result(assets['assets'], space, final_nodes)
            write(folder/'perception.json',result)
            core_seconds = time.monotonic()-clock
            if final['chain']['pose']!='required':
                write(folder/'core_ready.json',{'submission_accepted':True,'core_seconds':core_seconds,
                    'review_status':final['decision']['decision'], 'reference3d_status':'pending' if final['pose_future'] else 'disabled'})
            sidecar, sidecar_error = None, None
            if final['pose_future']:
                try: sidecar=final['pose_future'].result()
                except Exception as exc:
                    import traceback
                    sidecar_error=type(exc).__name__
                    write(folder/'reference3d_failure.json',{'error_type':sidecar_error,
                        'error':str(exc),'traceback':traceback.format_exc(),
                        'attempt_dir':str(final['attempt_dir'])})
            delivered, pose_card = flow.pose_delivery(sidecar,final_nodes,private,folder,geometry)
            if sidecar_error: pose_card['error_type']=sidecar_error
            pose_review = {'decision':'not_reviewed','reason':'Optional independent sidecar; not consumed by core layout'}
            if final['chain']['pose']=='required':
                if pose_card.get('status')=='ready':
                    try:
                        pose_review = api('pose_review', 'Return JSON {decision:"accept"|"partial",reason:string}. '
                            'Review the supplied fresh pose evidence and reference. Canonical axes are not confirmed semantic fronts. Do not invent metric certainty.',
                            {'poses':pose_card,'layout':result['layout'],'semantic_fronts':read(folder/'fronts/result.json',{})},
                            [image,*final['geometry_images']],folder/'pose_review')
                        if pose_review.get('decision') not in ('accept','partial') or not isinstance(pose_review.get('reason'),str):
                            raise PlanError('Invalid pose review')
                    except Exception as exc: pose_review={'decision':'partial','reason':type(exc).__name__}
                else: pose_review={'decision':'partial','reason':'Required fresh poses unavailable'}
                write(folder/'core_ready.json',{'submission_accepted':True,'core_seconds':time.monotonic()-clock,
                    'review_status':pose_review['decision'],'reference3d_status':pose_card.get('status')})
            write(folder/'reference_pose_cache.json',pose_card)
            if delivered and delivered.get('request'): write(folder/'geometry3d_request.json',delivered)
            bindings={n['id']:private['candidates'][n['candidates'][0]]['mask_path'] for n in final_nodes['nodes'] if n['candidates']}
            write(folder/'reference_mask_bindings.json',bindings);write(folder/'bindings_audit.json',final_nodes)
            write(folder/'layout_input_evidence.json',read(final['attempt_dir']/'layout_input_evidence.json'))
            write(folder/'measurements.json',read(final['raw']))
            geometry=deepcopy(geometry)
            rows={r['id']:r for r in flow.candidate_geometry(bundle,geometry)}
            geometry['nodes']=[{'id':n['id'],**{k:v for k,v in rows.get(n['candidates'][0],{}).items() if k.startswith('visible_')}}
                               if n['candidates'] else {'id':n['id']} for n in final_nodes['nodes']]
            for plane in geometry['room']['primary_planes']:
                plane['bound_node_ids']=[n['id'] for n in final_nodes['nodes'] if any(c in plane['candidate_ids'] for c in n['candidates'])]
            evidence={'protocol':flow.PROTOCOL,'planning_mode':'bounded','providers':final['chain']['providers'],
                'reference_sha256':digest(image),'layout_is_advisory':True,'geometry':geometry,
                'node_measurements':flow.candidate_geometry(bundle,geometry),'bindings':final_nodes,'sam3d':pose_card,
                'images':[str(p) for p in final['geometry_images']], 'candidate_overlay_path':str(final['attempt_dir']/'evidence/candidates.jpg'),
                'detail_crop_manifest':str(folder/'host_crops/manifest.json'),
                'orientation_semantics_ref':str(folder/'fronts/result.json') if fronts_future else None,
                'layout_input_evidence':str(folder/'layout_input_evidence.json'), 'raw_measurements_ref':str(final['raw']),
                'layout_received_fresh_sam3d':False,'layout_received_cached_sam3d':bool(final['poses']),
                'model_reported_layout_sources':spatial.get('layout_sources',{}), 'chain_ref':str(folder/'chain/trace.json'),
                'review':final['decision'],'pose_review':pose_review,
                'coverage':{'node_ids':[n['id'] for n in inventory['nodes']], 'mask_bound_node_ids':list(bindings),
                    'sam3d_measured_node_ids':[r['instance_id'] for r in pose_card.get('nodes',[])], 'incomplete_bricks':final['unsuccessful']},
                'limitations':['Predicted geometry and scale are not GT; layout remains advisory',
                    'Fresh SAM3D is independently delivered, not consumed by spatial layout',
                    'The v1 chain shares one geometry provider and supports only the supplied brick cards']}
            write(folder/'perception_evidence.json',evidence)
            # Superseded sidecars are never used as current evidence. Reap any
            # already-running owned future before publishing the final receipt.
            for old in pose_futures:
                if old is final['pose_future'] or old.cancelled(): continue
                try: old.result()
                except Exception: pass
            ok=final['decision']['decision']=='accept'
            if final['chain']['pose']=='required': ok=ok and pose_review['decision']=='accept'
            elif final['chain']['pose']=='optional': ok=ok and pose_card.get('status')=='ready'
            trace.update(status='completed' if ok else 'partial', selected_plan_id=final['chain']['plan_id'],
                         pose_review=pose_review)
            event(trace['status'])
            calls=[read(p) for p in sorted(folder.rglob('telemetry.json'))]
            usage={'input_tokens':0,'output_tokens':0,'cached_input_tokens':0,'reasoning_tokens':0}
            for c in calls:
                u=c.get('usage') or {}
                usage['input_tokens']+=u.get('input_tokens',0);usage['output_tokens']+=u.get('output_tokens',0)
                usage['cached_input_tokens']+=(u.get('input_tokens_details') or {}).get('cached_tokens',0)
                usage['reasoning_tokens']+=(u.get('output_tokens_details') or {}).get('reasoning_tokens',0)
            early=read(folder/'inventory_ready.json')
            receipt={'submission_accepted':True,'protocol':flow.PROTOCOL,'planning_mode':'bounded','status':trace['status'],
                'io_profile':cfg.get('io_profile','legacy'),'chain_executions':executions,'plan_repairs':repairs,
                'inventory_ready_epoch':early['epoch'],'inventory_seconds':early['inventory_seconds'],
                'report_path':str(folder/'perception.json'),'evidence_ref':str(folder/'perception_evidence.json'),
                'chain_ref':str(folder/'chain/trace.json'), 'chain_attempts':len(trace['attempts']), 'chain_max_attempts':limit,
                'reference3d_status':pose_card.get('status') if final['chain']['pose']!='off' else 'disabled',
                'geometry3d_ref':str(folder/'geometry3d_request.json') if delivered and delivered.get('request') else None,
                'providers':final['chain']['providers'],'model':model,'effort':effort,'api_calls':len(calls),
                'usage':usage,'usage_status':('available' if all(c.get('usage') for c in calls) else 'partial') if calls else 'unavailable',
                'node_count':len(result['assets']),
                'core_seconds':core_seconds,'wall_seconds':time.monotonic()-clock,'layout_policy':'advisory'}
            write(folder/'receipt.json',receipt)
            write(folder/'run_summary.json',{**receipt,'entry_epoch':started,'exit_epoch':time.time(),'calls':calls})
            return receipt
    except Exception as exc:
        if (folder/'selected_evidence.json').is_file():
            write(folder/'receipt.json', {'protocol': flow.PROTOCOL, 'planning_mode': 'bounded',
                'status': 'failed', 'submission_accepted': False, 'report_path': None,
                'evidence_ref': str(folder/'perception_evidence.json'),
                'selected_evidence_ref': str(folder/'selected_evidence.json'),
                'error_type': type(exc).__name__, 'reason': str(exc),
                'wall_seconds': time.monotonic()-clock})
        raise
    finally:
        worker.close()
