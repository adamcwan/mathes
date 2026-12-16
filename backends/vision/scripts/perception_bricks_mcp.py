from __future__ import annotations
import json
from pathlib import Path


def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def compute_batch(session,requests,out,counter):
    """Runs only inside the synchronous inference worker."""
    before=len(session.timings);report=session.run(requests)
    write(out/f'evidence_{counter}.json',report)
    previews=[];results=[]
    from audit_reference_bricks import overlays
    def mask_rows(request):
        if 'inputs' in request:
            # Preview labels and masks must be those actually consumed by the
            # typed chain, not a second segmentation with a subset prompt.
            return session.batch_outputs[request['request_id']]['masks']
        kwargs={k:request[k] for k in ('targets','prompt','mask_provider','detector') if k in request}
        return session.segment(**kwargs)
    for request,result in zip(requests,report['results']):
        result=dict(result)
        if result.get('masks'):
            previews.append(overlays(session.image,result['masks'],session.out,f'call_{counter}_{len(previews)}'))
        if result.get('planes') is not None:
            rows=mask_rows(request);lookup={r['instance_id']:r.get('label',r['instance_id']) for r in rows}
            result['shell_masks']=session._mask_rows(rows)
            result['planes']=[{**p,'label':lookup.get(p['instance_id'])} for p in result['planes']]
            previews.append(overlays(session.image,session._mask_rows(rows),session.out,f'call_{counter}_shell'))
        if result.get('objects') is not None:
            rows=mask_rows(request);lookup={r['instance_id']:r for r in rows}
            result['objects']=[{**r,'label':lookup.get(r['instance_id'],{}).get('label')} for r in result['objects']]
        if request['recipe'] in ('geometry','objects_spatial','room_structure'):
            previews.append(session.out/f'{request.get("provider","moge2")}_depth.png')
        elif request['recipe']=='depth':previews.append(session.out/f'{request.get("provider","dav2")}_depth.png')
        results.append(result)
    nodes=session.timings[before:]
    report['results']=results;write(out/f'evidence_{counter}.json',report)
    camera_evidence=None
    for result in results:
        if result.get('shell_masks') and result.get('geometry_path'):
            from pipeline.camera_fit import reference_camera
            camera_evidence=reference_camera(session.image,result['geometry_path'],result['shell_masks'],session.out/'camera')
    packet={'results':results,'new_node_count':len(nodes),'evidence_ref':str(out/f'evidence_{counter}.json'),
            'limits':['Candidate IDs are request-local; reconcile identities before final inventory.',
                      'Masks may overlap across labels; counts are not inventory counts.',
                      'Geometry is camera-space visible evidence; no automatic world placement or semantic front.']}
    if camera_evidence:
        packet['camera_evidence']=camera_evidence;previews.append(camera_evidence['evidence_path'])
    return {'packet':packet,'previews':[str(p) for p in previews if Path(p).is_file()],'new_model_nodes':nodes}
