"""Existing numerical preparation, without an extra model or verdict layer."""
from pathlib import Path
import time
from PIL import Image
from native3d.perception.evidence_cache import mesh_probe
from native3d.verifier.fixed import normalized_probe
from native3d.verifier.geometry.measurements import physics_checks,semantic_checks
from native3d.verifier.geometry.checks import check_geometry
from native3d.runtime.storage import write

def prepare_numeric(task,engine,folder,cfg,full_config):
    started=time.monotonic();timings={};stamp=time.monotonic()
    requested=task.get('checks') or ['physics','semantic','geometry3d','visual']
    geometry_future=None;geometry_pool=None
    if cfg.get('pipeline')=='parallel_v1' and 'geometry3d' in requested:
        from native3d.verifier.geometry.reporting import resolve_request
        resolved=resolve_request(task,cfg.get('geometry_tools',{}))
        timings['reference_resolution_seconds']=time.monotonic()-stamp
        if resolved is not None:task['geometry3d_request']=resolved
        if task.get('geometry3d_request'):
            from concurrent.futures import ThreadPoolExecutor
            from native3d.verifier.geometry.bridge import prepare_geometry3d
            def detached_geometry():
                began=time.monotonic()
                try:return prepare_geometry3d(task,engine,folder/'geometry3d',cfg.get('geometry_tools',{}))
                finally:timings['geometry3d_compute_seconds']=time.monotonic()-began
            geometry_pool=ThreadPoolExecutor(max_workers=1)
            geometry_future=geometry_pool.submit(detached_geometry)
    diagnostic=task.get('verification_route')
    if (diagnostic and set(requested)-{'visual'}=={'geometry3d'} and geometry_future is None
            and not (task.get('calibration') or {}).get('reference_bundle')):
        return {'geometry3d':{'status':'partial','issues':[],
                'limitations':['No retained reference geometry. No inference was started.']}}
    args=(engine,task['target'],folder/'mesh_probe',task['asset_bindings'],task['target_graph'],task['manifest'],Path(task['run_root'])/'state/probe_cache')
    options={}
    scope=task.get('verification_route')
    if scope:
        options['facts']=scope['resolved']['facts']
        if set(requested)-{'visual'}=={'geometry3d'} and geometry_future is not None:
            try:
                return {'geometry3d':geometry_future.result()}
            finally:
                geometry_pool.shutdown(wait=True)
    if task.get('snapshot_refs'):options['snapshot_task']=task
    if cfg.get('contact_metrics'):options['contact_metrics']=cfg['contact_metrics']
    if full_config.get('mesh_cache',{}).get('enabled'):options['mesh_cache']=full_config['mesh_cache']
    if cfg.get('pipeline')=='parallel_v1' and options.get('mesh_cache'):
        options['mesh_cache']={**options['mesh_cache'],'parallel':True,**cfg.get('parallel',{}).get('mesh',{})}
    stamp=time.monotonic()
    try:raw=mesh_probe(*args,**options)
    except BaseException:
        if geometry_pool:geometry_pool.shutdown(wait=True,cancel_futures=True)
        raise
    timings['shared_mesh_probe_seconds']=time.monotonic()-stamp
    timings['shared_mesh_internal']=raw.get('timings',{})
    stamp=time.monotonic()
    probe=normalized_probe(raw,task['target_graph']);write(folder/'mesh_probe.json',probe)
    timings['normalize_and_write_probe_seconds']=time.monotonic()-stamp
    camera=task['manifest'].get('cameras',{}).get(task['manifest'].get('active_camera'))
    def semantic():
        from native3d.perception.contracts import semantic_graph
        if task.get('native_assisted') and not task['external_scene'].get('reference_target_available'):
            return {'status':'partial','issues':[],'limitations':['No reference target graph; actual tags are not reference truth.']}
        with Image.open(task['reference_image']) as reference_image:
            reference_size=reference_image.size
        result=semantic_checks(semantic_graph(task['target_graph']),probe,camera,reference_size,task['asset_bindings'],
            assembly_spatial=True)
        from native3d.verifier.semantic.candidates import add_wall_cues
        add_wall_cues(result,task,probe)
        if task.get('native_assisted'):
            from native3d.verifier.scope import mark_mapping_gaps
            result=mark_mapping_gaps(result,task['target_graph'],probe)
            if task['external_scene'].get('reference_target_status','completed')!='completed' and cfg.get('completion_protocol')!='verification_completion_v2':
                result['status']='partial';result.setdefault('limitations',[]).append('Reference Perception is partial; supplied graph coverage is incomplete.')
            gaps=task['external_scene'].get('mapping_limitations',[])
            if gaps:
                if cfg.get('completion_protocol')!='verification_completion_v2':result['status']='partial'
                result.setdefault('limitations',[]).append('Unmapped/conflicting tags remain unverified; do not infer identity from object names.')
                result['mapping_limitations']=gaps
                ambiguous={r['instance_id'] for r in gaps}
                for issue in result['issues']:
                    if ambiguous.intersection(issue['objects']):issue.update(actionability='review',status='needs_review',confidence=.3)
            if cfg.get('completion_protocol')=='verification_completion_v2':
                result['status']='completed'
                result['coverage'].update(unverified_relations=len(result.get('unverified_relations',[])),
                    unmapped_instances=len(gaps),scope='registered_measurable_relations',
                    reference_target_status=task['external_scene'].get('reference_target_status'))
        return result
    def geometry():
        if geometry_future is not None:
            try:return geometry_future.result()
            finally:geometry_pool.shutdown(wait=True)
        from native3d.verifier.geometry.reporting import resolve_request
        resolved=resolve_request(task,cfg.get('geometry_tools',{}))
        if resolved is not None:
            task['geometry3d_request']=resolved
        if task.get('geometry3d_request'):
            from native3d.verifier.geometry.bridge import prepare_geometry3d
            return prepare_geometry3d(task,engine,folder/'geometry3d',cfg.get('geometry_tools',{}))
        if not camera:return {'status':'partial','issues':[],'limitations':['No valid official camera for 3D comparison.']}
        reference=(task.get('calibration') or {}).get('reference_bundle',{})
        if scope and not reference:
            return {'status':'partial','issues':[],'limitations':['No retained reference geometry.']}
        if task.get('native_assisted') and not reference and task['external_scene'].get('reference_target_available'):
            from native3d.perception.reference import prepare_reference
            graph={**task['target_graph'],'inventory':[n for n in task['target_graph']['inventory'] if n.get('reference_status')!='not_established']}
            # Cached independent reference evidence, never camera optimization.
            reference=prepare_reference(task['run_root'],task['reference_image'],graph,full_config)
            write(folder/'reference_bundle.json',reference)
        result=check_geometry(task,probe,reference,folder)
        if task.get('native_assisted') and task['external_scene'].get('geometry_registration')!='established':
            result['status']='partial'
            result.setdefault('limitations',[]).append('External scene has no independently established metric registration; translations/absolute planes are review-only.')
            for issue in result['issues']:
                if issue.get('evidence_class')!='relative_plane_fit':issue.update(actionability='diagnostic',status='needs_review')
        return result
    def physics():
        if not scope:return physics_checks(probe)
        narrow=dict(probe)
        checks=scope['requested']['checks']
        if 'physics' not in checks:
            if 'floating' not in checks:narrow.update(supports=[],support_stability={})
            if 'collision' not in checks:narrow.update(pairs=[])
        result=physics_checks(narrow)
        result['scope']=[c for c in checks if c in ('physics','collision','floating')]
        return result
    handlers={'physics':physics,'semantic':semantic,'geometry3d':geometry};out={}
    for name,fn in handlers.items():
        if name not in requested:continue
        t=time.monotonic()
        try:out[name]=fn()
        except Exception as exc:out[name]={'status':'failed','issues':[],'error':str(exc)}
        out[name]['elapsed_seconds']=time.monotonic()-t
        timings[name+'_seconds']=out[name]['elapsed_seconds']
        write(folder/'numeric_timing.json',{**timings,'elapsed_so_far_seconds':time.monotonic()-started})
    if not scope and cfg.get('completion_protocol')=='verification_completion_v2' and 'physics' in out:
        from native3d.verifier.geometry.contact_metrics import separated_contact_rechecks
        from native3d.verifier.geometry.contact_metrics import positive_rechecks as support_rechecks
        out['physics']['positive_rechecks']=separated_contact_rechecks(probe,task.get('verifier_history',[]))+support_rechecks(probe,task.get('verifier_history',[]))
    write(folder/'numeric_timing.json',{**timings,'total_seconds':time.monotonic()-started})
    return out
