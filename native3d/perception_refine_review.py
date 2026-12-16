"""One cached deterministic candidate and two BEVs for native expert choice."""
from __future__ import annotations
import copy,hashlib,json,math,time
from pathlib import Path
from .storage import read,write,locked,digest
from .layout_preview import layout_preview


def prepare(folder,data,revision,deadline_epoch,timeout_seconds=10):
    root=Path(folder)/'refinement_review'/f'r{revision:04d}'
    signature=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    began=time.time()
    def phase(name):
        write(Path(folder)/'review_progress.json',{'stage':name,'revision':revision,
            'at':time.time(),'elapsed_seconds':time.time()-began})
    phase('waiting_for_comparison_lock')
    with locked(Path(folder)/'refinement_review.lock',timeout=max(.01,min(10,deadline_epoch-time.time()-15))):
        phase('comparison_lock_acquired')
        cached=read(root/'summary.json')
        if cached:
            if cached['source_sha256']!=signature:raise ValueError('E_REFINEMENT_REVISION: draft differs from cached comparison')
            return cached,read(root/'result.json')
        root.mkdir(parents=True,exist_ok=True);candidate=copy.deepcopy(data);result=None;changed=[];error=None
        started=time.time()
        try:
            phase('importing_refinement')
            from .refinement import request_from_graph,refine
            from .execution_limits import local_deadline
            cap=min(deadline_epoch-15,time.time()+timeout_seconds)
            if cap<=time.time():raise TimeoutError('Insufficient task time for refinement and expert review')
            phase('building_constraints');request,omitted=request_from_graph(data)
            if not request['estimates']:raise ValueError('No known position/size pairs to refine')
            token=local_deadline.set(cap)
            try:
                phase('solving_refinement');result=refine(**request)
            finally:local_deadline.reset(token)
            result.update(review_revision=revision,omitted_unknown_ids=omitted,elapsed_seconds=time.time()-started)
            original={r['instance_id']:r for r in data['estimated_layout']}
            by_id={r['instance_id']:r for r in result['refined_estimates']}
            for row in candidate['estimated_layout']:
                if row['instance_id'] in by_id:
                    value=by_id[row['instance_id']];row.update(position_xyz=value['position_xyz'],yaw_deg=value['yaw_deg'])
            for delta in result['changes']:
                iid=delta['instance_id'];distance=math.sqrt(sum(v*v for v in delta['delta_xyz']));angle=delta['delta_yaw_deg']
                if distance>.001 or (angle is not None and abs(angle)>.1):
                    changed.append({'instance_id':iid,'before_position_xyz':original[iid]['position_xyz'],
                        'after_position_xyz':by_id[iid]['position_xyz'],'before_yaw_deg':original[iid]['yaw_deg'],
                        'after_yaw_deg':by_id[iid]['yaw_deg'],'delta_xyz':delta['delta_xyz'],'delta_yaw_deg':angle,
                        'translation_m':distance,'parent_id':delta.get('parent_id')})
        except Exception as exc:
            result=None;candidate=copy.deepcopy(data);changed=[]
            error={'code':type(exc).__name__,'reason':str(exc)[:350]}
        highlights=[c['instance_id'] for c in changed]
        annotations={c['instance_id']:('xy '+f"{math.hypot(*c['delta_xyz'][:2])*100:.1f}"+'cm z '+f"{c['delta_xyz'][2]*100:+.1f}"+'cm yaw '+('?' if c['delta_yaw_deg'] is None else f"{c['delta_yaw_deg']:+.1f}")+'deg') for c in changed}
        after_title='AFTER refine | candidate, not adopted' if result is not None else 'REFINE UNAVAILABLE | original repeated'
        phase('drawing_before_bev')
        before=layout_preview(data,root/'before',highlight_ids=highlights,title='BEFORE refine | original perception',change_annotations=annotations)
        phase('drawing_after_bev')
        after=layout_preview(candidate,root/'after',highlight_ids=highlights,title=after_title,change_annotations=annotations)
        # Two separate images with exactly the same axes and object numbering.
        bounds=[read(Path(p['index_path']))['bounds_xy'] for p in [before,after] if p.get('index_path')]
        if len(bounds)==2:
            phase('drawing_shared_axes')
            union=[min(b[0] for b in bounds),min(b[1] for b in bounds),max(b[2] for b in bounds),max(b[3] for b in bounds)]
            before=layout_preview(data,root/'before',highlight_ids=highlights,bounds_xy=union,title='BEFORE refine | original perception',change_annotations=annotations)
            after=layout_preview(candidate,root/'after',highlight_ids=highlights,bounds_xy=union,title=after_title,change_annotations=annotations)
        phase('persisting_comparison')
        write(root/'candidate.json',candidate);write(root/'result.json',result);write(root/'changes.json',changed)
        ranked=sorted(changed,key=lambda c:(abs(c['delta_yaw_deg'] or 0)>.1,abs(c['delta_yaw_deg'] or 0),c['translation_m']),reverse=True)
        summary={'status':'available' if result is not None else 'unavailable','candidate_status':result.get('status') if result else None,
            'revision':revision,'source_sha256':signature,'elapsed_seconds':time.time()-started,
            'image_paths':before['image_paths']+after['image_paths'],'image_roles':['before_refine','after_refine'],
            'changed_count':len(changed),'changed_ids':highlights,'changes':[{k:c[k] for k in ('instance_id','delta_xyz','delta_yaw_deg')} for c in ranked[:12]],
            'changes_shown':min(12,len(changed)),'changes_not_shown':max(0,len(changed)-12),
            'all_changes_path':str(root/'changes.json'),'candidate_path':str(root/'candidate.json'),'details_path':str(root/'result.json'),
            'candidate_sha256':digest(root/'candidate.json'),'result_sha256':digest(root/'result.json'),
            'error':error,'limits':(result.get('limitations',[])[:5] if result else ['Refinement unavailable; second image repeats original and is NOT a refined result.']),
            'unsatisfied_constraint_count':sum(not c['satisfied'] for c in result.get('constraint_diagnostics',[])) if result else None,
            'constraint_warnings':[{k:c[k] for k in ('edge','kind','after','tolerance','unit')} for c in result.get('constraint_diagnostics',[]) if not c['satisfied']][:6] if result else [],
            'legend':'Red means >1mm translation or >0.1deg yaw change; Z-only changes are red too. Exact changes remain in the result. Axes and IDs match. Red is not a defect/severity label.',
            'required_choice':'Submit refinement_review={selection:original|refined,reason,inspected_bev:true}. Choose by original reference and both BEVs; lower energy is not evidence of truth.'}
        if result is None:summary['required_choice']='Refinement unavailable: submit refinement_review={selection:unavailable,reason,inspected_bev:true} after checking the original BEV; never claim the repeated second image is refined.'
        write(root/'summary.json',summary)
        phase('completed')
        return summary,result


def rebase_parent_fields(data,bases):
    """Keep adopted world poses while retaining declared parent dependencies."""
    layout={r['instance_id']:r for r in data['estimated_layout']};bases=copy.deepcopy(bases)
    for iid,basis in bases.items():
        a=layout.get(iid);b=layout.get(basis['parent_id'])
        if not a or not b:continue
        for field,spec in basis['fields'].items():
            if field=='position_xyz' and isinstance(spec,dict) and 'parent_offset_xyz' in spec and a.get(field) is not None and b.get(field) is not None and b.get('yaw_deg') is not None:
                dx,dy,dz=[v-w for v,w in zip(a[field],b[field])];theta=math.radians(b['yaw_deg']);c,s=math.cos(theta),math.sin(theta)
                basis['fields'][field]={'parent_offset_xyz':[c*dx+s*dy,-s*dx+c*dy,dz]}
            if field=='yaw_deg' and isinstance(spec,dict) and 'parent_delta_deg' in spec and a.get(field) is not None and b.get(field) is not None:
                basis['fields'][field]={'parent_delta_deg':(a[field]-b[field]+180)%360-180}
    return bases
