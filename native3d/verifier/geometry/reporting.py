"""Resolve retained geometry evidence and prepare report sections."""

from copy import deepcopy
from pathlib import Path

from native3d.runtime.storage import read, digest, write


MODULES=('sam3d','camera_fit','depth_difference')

def module_for(observation):
    kind=observation.get('kind')
    return ('sam3d' if kind in ('geometry3d_orientation','geometry3d_pose') else
        'camera_fit' if kind=='geometry3d_camera' else
        'depth_difference' if kind=='geometry3d_region' else None)

def called_modules(observations):
    return [m for m in MODULES if any(module_for(o)==m for o in observations)]

def schema(modules,evidence_ids,instance_ids):
    text=lambda n:{'type':'string','maxLength':n}
    refs=lambda n:{'type':'array','maxItems':n,'items':{'type':'string','enum':evidence_ids or ['none']}}
    fields={'module':{'enum':modules or list(MODULES)},
        'status':{'enum':['issue','uncertain','no_issue','unavailable']},
        'objects':{'type':'array','maxItems':1,'items':{'type':'string','enum':instance_ids or ['none']}},
        'context_objects':{'type':'array','maxItems':3,'items':{'type':'string','enum':instance_ids or ['none']}},
        'category':{'enum':['asset_pose','background_geometry','global']},
        'aspect':{'enum':['orientation','position','structure','camera_projection']},
        'reference_observation':text(220),'current_observation':text(220),
        'severity':{'enum':['critical','major','minor','info']},
        'impact_score':{'type':'number','minimum':0,'maximum':100},
        'support_score':{'type':'integer','minimum':0,'maximum':5},
        'actionability':{'enum':['repair','review']},'evidence_ids':refs(3),'rejected_evidence_ids':refs(2),
        'reference_front_valid':{'type':['boolean','null']},'current_front_valid':{'type':['boolean','null']},
        'reason':text(240)}
    return {'type':'array','maxItems':len(modules),'items':{'type':'object','properties':fields,
        'required':list(fields),'additionalProperties':False}}

def findings(reports):
    out=[]
    # Duplicate/unknown module rows are disclosed in the section but never silently
    # vote repeatedly. There is no numerical angle/depth significance threshold.
    for module in MODULES:
        rows=[r for r in reports if r.get('module')==module]
        if len(rows)!=1:continue
        r=rows[0]
        if r.get('status') not in ('issue','uncertain'):continue
        action=r.get('actionability','review') if r['status']=='issue' else 'review'
        score=r.get('support_score',0)
        out.append({k:deepcopy(r[k]) for k in ('objects','context_objects','category','aspect',
            'reference_observation','current_observation','impact_score','severity') if k in r} |
            {'predicate':'module_'+module,'finding_key':'module_'+module,'same_as':r.get('same_as_candidate'),
             'actionability':action,'evidence_refs':deepcopy(r.get('evidence_ids',[])),
             'evidence_support':'supported' if score==5 else 'partial' if score else 'inconclusive',
             'evidence_support_score':score,'evidence_reason':r.get('reason',''),'source_module':module})
    return out

def section(reports,observations,grouped,recommended,graph):
    from native3d.verifier.ranking.issue_groups import normalize
    ranked={r['display_group_id']:r for r in recommended if r.get('display_group_id')}
    normalized=normalize({'visual_global':{'geometry_module_reports':reports}},graph)[0]
    result=[]
    for module in called_modules(observations):
        rows=[r for r in reports if r.get('module')==module]
        if len(rows)!=1:
            result.append({'module':module,'status':'unavailable','reason':'Module summary missing/duplicated in model output.','recommended':False});continue
        r=deepcopy(rows[0]);candidate=next((x for x in normalized if module in x.get('source_modules',[])),None)
        selected=[o for o in observations if o.get('observation_id') in r.get('evidence_ids',[])]
        fields=('observation_id','kind','objects','angular_error_deg','reference_yaw_deg',
            'current_camera_relative_yaw_deg','comparison_frame','rotation_difference_deg',
            'predicted_elevation_deg','current_elevation_deg','reference_fov_deg','current_fov_deg',
            'relative_depth_p50_range','relative_depth_p90','depth_coverage_min','current_surface_contributors')
        r['measurements']=[{k:o[k] for k in fields if k in o} for o in selected]
        r['evidence_paths']=list(dict.fromkeys(o['evidence_path'] for o in selected if o.get('evidence_path')))[:2]
        match=next((x for x in grouped if candidate and x.get('group_key')==candidate['group_key']),None)
        r.update(merged_issue_id=match.get('issue_id') if match else None,
            merged_group_key=match.get('group_key') if match else None,
            recommended=bool(match and match.get('display_group_id') in ranked))
        if r['recommended']:r['recommendation_rank']=ranked[match['display_group_id']]['recommendation_rank']
        result.append(r)
    return result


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
                from native3d.perception.reference_bricks import prepare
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
