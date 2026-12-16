"""Build layout previews and deterministic review alternatives."""
from __future__ import annotations

import math
import copy
import hashlib
import json
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from native3d.runtime.storage import write, read, locked, digest


def _font(size):
    for path in ('C:/Windows/Fonts/msyh.ttc', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _vector(value, length):
    return (isinstance(value, (list, tuple)) and len(value) == length
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in value))


def layout_preview(graph, folder, *, highlight_ids=None, bounds_xy=None, title=None, change_annotations=None):
    """Return paths + limitations. Unknown rows stay unknown; BEV is not evidence."""
    rows = graph.get('estimated_layout') or []
    if not rows:
        return {'status': 'unavailable', 'reason': 'No estimated_layout supplied.', 'image_paths': []}
    if graph.get('coordinate_frame') != 'reference_camera_canonical':
        return {'status': 'unavailable', 'reason': 'Unsupported or undeclared layout coordinate frame.', 'image_paths': []}
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    image = Image.new('RGB', (1500, 1120), 'white'); draw = ImageDraw.Draw(image)
    large, normal, small = _font(26), _font(17), _font(14)
    highlighted=set(highlight_ids or []);annotations=change_annotations or {}
    draw.text((32, 22), title or 'Target-layout BEV | hypothesis for host review', fill='#20354a', font=large)
    draw.text((32, 61), '+X = image-left; +Y = toward reference camera; Z up; metres. Not the current Blender scene.', fill='#526b80', font=normal)
    draw.text((32, 88), 'Arrows show estimated local +Y from yaw, NOT an independently verified asset front.', fill='#8c4d24', font=normal)
    items = []; unknown = []; extents = []
    inventory = {n['instance_id']: n for n in graph.get('inventory', [])}
    for number, row in enumerate(rows, 1):
        iid = row.get('instance_id', str(number)); p = row.get('position_xyz'); size = row.get('size_wdh'); yaw = row.get('yaw_deg')
        item = {'number': number, 'instance_id': iid, 'label': inventory.get(iid, {}).get('label', iid),
                'position_xyz': p, 'size_wdh': size, 'yaw_deg': yaw,
                'confidence': row.get('confidence'), 'role': inventory.get(iid, {}).get('role'), 'drawn': False,
                'highlighted':iid in highlighted,'change_annotation':annotations.get(iid,'')}
        if not _vector(p, 3):
            item['note'] = 'Unknown position; not drawn.'; unknown.append(iid); items.append(item); continue
        known_size = _vector(size, 3) and all(x > 0 for x in size)
        known_yaw = isinstance(yaw, (int, float)) and math.isfinite(yaw)
        if known_size:
            w, d = size[:2]; angle = math.radians(yaw if known_yaw else 0)
            c, s = math.cos(angle), math.sin(angle)
            corners = [[p[0]+x*c-y*s, p[1]+x*s+y*c] for x,y in [(-w/2,-d/2),(w/2,-d/2),(w/2,d/2),(-w/2,d/2)]]
            item['footprint_xy'] = corners
            if not known_yaw: item['note'] = 'Yaw unknown; axis-aligned extent shown only as a placeholder.'
            item['area'] = w*d
        else:
            item['footprint_xy'] = None; item['area'] = 0
            item['note'] = 'Unknown dimensions; centre marker only.'
        if inventory.get(iid, {}).get('category', '').lower() == 'structural ceiling' or iid == 'ceiling':
            item['note'] = 'Ceiling listed but omitted from BEV overlay.'
            items.append(item); continue
        item['drawn'] = True; extents.extend(item['footprint_xy'] or [p[:2]])
        if known_yaw:
            item['estimated_heading_xy'] = [-math.sin(math.radians(yaw)), math.cos(math.radians(yaw))]
        items.append(item)
    if extents:
        low = [min(p[i] for p in extents) for i in (0,1)]; high = [max(p[i] for p in extents) for i in (0,1)]
    else:
        low, high = [-1,-1], [1,1]
    span = max(high[0]-low[0], high[1]-low[1], 1.0)*1.16
    mid = [(a+b)/2 for a,b in zip(low,high)]
    bounds = [mid[0]-span/2, mid[1]-span/2, mid[0]+span/2, mid[1]+span/2]
    if bounds_xy is not None:
        if not _vector(bounds_xy,4) or bounds_xy[2]<=bounds_xy[0] or bounds_xy[3]<=bounds_xy[1]:raise ValueError('Invalid BEV bounds')
        span=max(bounds_xy[2]-bounds_xy[0],bounds_xy[3]-bounds_xy[1]);mid=[(bounds_xy[i]+bounds_xy[i+2])/2 for i in (0,1)]
        bounds=[mid[0]-span/2,mid[1]-span/2,mid[0]+span/2,mid[1]+span/2]
    left, top, side = 72, 160, 850
    # Positive X is left on the page; positive Y is down toward the camera.
    def pixel(p): return (left+(bounds[2]-p[0])/span*side, top+(p[1]-bounds[1])/span*side)
    draw.rectangle((left,top,left+side,top+side), outline='#9aabba', width=1)
    for k in range(6):
        x = left+side*k/5; y = top+side*k/5
        draw.line((x,top,x,top+side), fill='#e6ebef'); draw.line((left,y,left+side,y), fill='#e6ebef')
        draw.text((x-18,top+side+8), f'{bounds[2]-span*k/5:.1f}', fill='#526b80', font=small)
        draw.text((left-52,y-8), f'{bounds[1]+span*k/5:.1f}', fill='#526b80', font=small)
    draw.text((left+side/2-30,top+side+33), 'X (m)', fill='#20354a', font=normal)
    draw.text((left,top-28), 'Y (m) | numbers identify items in the list', fill='#526b80', font=normal)
    for item in sorted(items, key=lambda x: -x.get('area', 0)):
        if not item['drawn']: continue
        color = '#cc2936' if item['highlighted'] else '#8c9eac' if item['role']=='shell' else '#296b92'
        if item['footprint_xy']:
            corners = [pixel(p) for p in item['footprint_xy']]; draw.line(corners+[corners[0]], fill=color, width=2)
        p = item['position_xyz']; center = pixel(p[:2]); draw.ellipse((center[0]-3,center[1]-3,center[0]+3,center[1]+3), fill=color)
        heading = item.get('estimated_heading_xy')
        if heading and item['role']!='shell':
            dimensions = item['size_wdh'] if item['footprint_xy'] is not None else [.5,.5]
            length = min(.045*span, max(.015*span, min(dimensions[:2])*.5))
            tip = pixel([p[0]+length*heading[0],p[1]+length*heading[1]])
            arrow_color='#cc2936' if item['highlighted'] else '#a15325'
            draw.line((center,tip), fill=arrow_color, width=2)
            dx,dy=tip[0]-center[0],tip[1]-center[1]; norm=max(math.hypot(dx,dy),1e-8)
            u,v=dx/norm,dy/norm
            draw.polygon([tip,(tip[0]-7*u+3*v,tip[1]-7*v-3*u),(tip[0]-7*u-3*v,tip[1]-7*v+3*u)],fill=arrow_color)
        draw.text((center[0]+4,center[1]-17), str(item['number']), fill='#cc2936' if item['highlighted'] else '#152d42', font=normal, stroke_width=2, stroke_fill='white')
    draw.text((960,140), 'Instance IDs (inventory hypotheses)', fill='#20354a', font=normal)
    limit = 45
    for index, item in enumerate(items[:limit]):
        text=f"{item['number']:02d}  {item['instance_id']}"+(' [not drawn]' if not item['drawn'] else '')
        if item['change_annotation']:text+='  '+item['change_annotation']
        while draw.textlength(text,font=small)>510: text=text[:-4]+'...'
        draw.text((960,178+index*18),text,fill='#cc2936' if item['highlighted'] else '#20354a',font=small)
    if len(items)>limit: draw.text((960,1002),f'{len(items)-limit} more IDs in layout_review.json',fill='#8c4d24',font=small)
    note=f'{len(items)} hypotheses; {len(unknown)} unknown positions. Overlapping projections are not collision tests.'
    if highlighted:note+=' Red = changed pose (including Z).'
    draw.text((32,1068),note,fill='#526b80',font=normal)
    path=folder/'layout_bev.png'; image.save(path)
    metadata={'coordinate_frame':'reference_camera_canonical','units':'metres_degrees','bounds_xy':bounds,
              'pixel_mapping':{'left':left,'top':top,'side':side,'positive_x':'left','positive_y':'down'},
              'items':items,'unknown_positions':unknown,'legend_omitted_count':max(0,len(items)-limit),'highlighted_ids':sorted(highlighted),
              'limitations':['A BEV of the hypothesis is not independent image or 3D evidence.',
                             'Yaw arrows use estimated local +Y; semantic fronts require separate evidence.',
                             'Reference-camera coordinates are not automatically Blender world coordinates.',
                             'Visibility and occlusion can make visible counts lower than scene totals.']}
    write(folder/'layout_review.json',metadata)
    return {'status':'ready','image_paths':[str(path.resolve())], 'index_path':str((folder/'layout_review.json').resolve()),
            'item_count':len(items),'unknown_positions':unknown,'limitations':metadata['limitations']}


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
            from native3d.perception.geometry.refinement import request_from_graph,refine
            from native3d.runtime.execution import local_deadline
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
