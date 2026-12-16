"""A native checked draft and, when needed, an evidence-backed review.

No inference here. Reference geometry runs independently, never dictates layout,
and no optimizer or reconstruction geometry is used to create reference facts.
"""
from __future__ import annotations
import copy,hashlib,json,time,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from native3d.runtime.storage import read,write,locked

PROTOCOL='native_perception_fast_v1'
ITEM_COLUMNS=['id','label','category','role','parent','reference_bbox','position_xyz','size_wdh','yaw_deg','confidence','visual_notes']


def text_rows(text,kind,encoding=None,relation_confidence_unit=None):
    """Lossless short-row transport; no geometry/identity inference or truncation."""
    rows=[]
    if relation_confidence_unit not in (None,'unit_interval','percent'):raise ValueError('E_RELATION_CONFIDENCE_UNIT')
    if kind=='relations' and encoding=='cm_bbox1000_conf100' and relation_confidence_unit is None:
        confidences=[float(s.split('|')[-1]) for s in text.splitlines() if s.strip() and len(s.split('|'))==5]
        if confidences and any(0<v<1 for v in confidences):
            raise ValueError('E_AMBIGUOUS_RELATION_CONFIDENCE: explicitly declare unit_interval or percent; no silent 100x change')
    def vector(v):
        if v=='-':return None
        relative=v.startswith('^');values=[float(x) for x in v.lstrip('^').split(',')]
        return {'parent_offset_xyz':values} if relative else values
    for number,line in enumerate(text.splitlines(),1):
        if not line.strip():continue
        row=[x.strip() for x in line.split('|')]
        if kind=='items':
            if len(row)!=11:raise ValueError(f'items_text line {number}: expected 11 pipe-separated fields')
            iid,label,category,role,parent,box,pos,size,yaw,confidence,notes=row
            box,pos,size=vector(box),vector(pos),vector(size)
            if isinstance(box,dict) or isinstance(size,dict):raise ValueError('Parent-relative notation is only for position or yaw, never bbox/size')
            confidence=float(confidence)
            if encoding=='cm_bbox1000_conf100':
                box=None if box is None else [v/1000 for v in box]
                if isinstance(pos,dict):pos={'parent_offset_xyz':[v/100 for v in pos['parent_offset_xyz']]}
                else:pos=None if pos is None else [v/100 for v in pos]
                size=None if size is None else [v/100 for v in size]
                confidence/=100
            rows.append([iid,label,label if category=='=' else category,{'h':'host','c':'child','s':'shell'}.get(role,role),
                None if parent=='-' else parent,box,pos,size,None if yaw=='-' else ({'look_at_id':yaw[1:]} if yaw.startswith('>') else ({'parent_delta_deg':float(yaw[1:])} if yaw.startswith('^') else float(yaw))),confidence,'' if notes=='-' else notes])
        else:
            if len(row)!=5:raise ValueError(f'relations_text line {number}: expected 5 pipe-separated fields')
            a,r,b,frame,confidence=row
            percent=relation_confidence_unit=='percent' or (relation_confidence_unit is None and encoding=='cm_bbox1000_conf100')
            value=float(confidence)/(100 if percent else 1)
            if not 0<=value<=1:raise ValueError('E_RELATION_CONFIDENCE_RANGE')
            rows.append([a,r,b,{'u':'unspecified','c':'camera_depth','h':'horizontal_camera','o':'object_front','w':'world_horizontal'}.get(frame,frame),value])
    return rows


def expand_draft(raw,scope='scene',relative_basis=None):
    """Compact transport expands into the existing strict, full public contract."""
    from native3d.perception.contracts import ScenePerception
    data=copy.deepcopy(raw)
    encoding=data.pop('numeric_encoding',None)
    relation_unit=data.pop('relation_confidence_unit',None)
    if encoding not in (None,'cm_bbox1000_conf100'):raise ValueError('Unknown numeric_encoding')
    if encoding and not any(k in data for k in ('items_text','relations_text')):raise ValueError('numeric_encoding applies only to short text rows')
    if 'items_text' in data:
        if 'items' in data or 'inventory' in data:raise ValueError('Choose items_text OR items/full inventory, never both')
        data['items']=text_rows(data.pop('items_text'),'items',encoding)
    if 'relations_text' in data:
        if 'relations' in data:raise ValueError('Choose relations_text OR relations')
        data['relations']=text_rows(data.pop('relations_text'),'relations',encoding,relation_unit)
    if 'items' in data:
        rows=data.pop('items');primary=set(data.pop('primary_ids',[]));inventory=[];layout=[]
        for row in rows:
            if not isinstance(row,list) or len(row)!=len(ITEM_COLUMNS):
                raise ValueError('Each item row has 11 fields: '+','.join(ITEM_COLUMNS))
            iid,label,category,role,parent,box,position,size,yaw,confidence,notes=row
            inventory.append({'instance_id':iid,'label':label,'category':category,'role':role,'parent_id':parent,
                'reference_bbox_xyxy':box,'importance':'primary' if iid in primary else 'secondary','visual_notes':notes})
            layout.append({'instance_id':iid,'position_xyz':position,'size_wdh':size,'yaw_deg':yaw,
                           'confidence':confidence,'source':'vlm_estimate','support_class':category if role=='shell' and category in ('floor','wall','ceiling') else 'gravity'})
        data['inventory']=inventory;data['estimated_layout']=layout
    relations=[]
    for edge in data.get('relations',[]):
        if isinstance(edge,list):
            if len(edge)!=5:raise ValueError('Relation row: subject,relation,target,frame,confidence')
            a,r,b,frame,confidence=edge;edge={'subject':a,'relation':r,'target':b,'frame':frame,'confidence':confidence}
        relations.append(edge)
    data['relations']=relations
    shell=data.pop('shell_plan',None)
    if shell:
        corners=shell.get('corners',{});seen=set()
        nodes={n['instance_id']:n for n in data.get('inventory',[])}
        layouts={r['instance_id']:r for r in data.get('estimated_layout',[])}
        for row in shell.get('walls',[]):
            if len(row)!=6:raise ValueError('shell_plan wall: [instance_id,start_corner,end_corner,z0,height,thickness], all coordinates/dimensions in metres')
            iid,a,b,z0,height,thickness=row
            if iid in seen or iid not in nodes:raise ValueError('shell_plan requires a unique existing wall ID')
            if nodes[iid]['category']!='wall':
                # The typed walls[] declaration already supplies the category.
                # Canonicalize a shell label used as category; never guess from
                # words or overwrite an explicit conflicting floor/ceiling.
                if nodes[iid].get('role')!='shell' or nodes[iid]['category'] in ('floor','ceiling'):
                    raise ValueError('shell_plan wall declaration conflicts with inventory category/role')
                nodes[iid]['category']='wall';layouts[iid]['support_class']='wall'
            seen.add(iid)
            if a not in corners or b not in corners or len(corners[a])!=2 or len(corners[b])!=2:raise ValueError('shell_plan needs named XY corners')
            x0,y0=corners[a];x1,y1=corners[b]
            if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in [x0,y0,x1,y1,z0,height,thickness]):raise ValueError('shell_plan values must be finite numbers')
            length=math.hypot(x1-x0,y1-y0)
            if length<=1e-6 or height<=0 or thickness<=0:raise ValueError('shell_plan needs positive wall length, height and thickness')
            layouts[iid].update(position_xyz=[(x0+x1)/2,(y0+y1)/2,z0],size_wdh=[length,thickness,height],
                yaw_deg=math.degrees(math.atan2(y1-y0,x1-x0)))
    # Exact expansion of explicitly declared parent-local coordinates. No pose
    # guessing, layout optimization or confidence changes are performed here.
    layouts={r['instance_id']:r for r in data.get('estimated_layout',[])}
    parents={n['instance_id']:n.get('parent_id') for n in data.get('inventory',[])}
    if relative_basis is not None:
        for iid,row in layouts.items():
            fields={k:copy.deepcopy(row[k]) for k in ('position_xyz','yaw_deg') if isinstance(row.get(k),dict)}
            if fields:relative_basis[iid]={'parent_id':parents.get(iid),'fields':fields}
    visited=set();visiting=set()
    def resolve(iid):
        if iid in visited:return
        if iid in visiting:raise ValueError('Cyclic parent-relative layout')
        visiting.add(iid);row=layouts[iid];pos=row.get('position_xyz');yaw=row.get('yaw_deg')
        if isinstance(pos,dict) or (isinstance(yaw,dict) and 'parent_delta_deg' in yaw):
            parent=parents.get(iid)
            if not parent or parent not in layouts:raise ValueError('Parent-relative layout needs an existing parent')
            resolve(parent);base=layouts[parent];angle=base.get('yaw_deg')
            if not isinstance(angle,(float,int)) or not math.isfinite(angle):raise ValueError('Parent-relative layout needs a known finite parent yaw; use explicit/null world coordinates otherwise')
            if isinstance(pos,dict):
                if set(pos)!={'parent_offset_xyz'}:raise ValueError('Unknown relative position encoding')
                delta=pos['parent_offset_xyz'];origin=base.get('position_xyz')
                if not isinstance(origin,(list,tuple)) or len(origin)!=3 or len(delta)!=3:raise ValueError('Parent-relative position needs known XYZ origin and three offset values')
                a=math.radians(angle);x,y,z=delta
                row['position_xyz']=[origin[0]+math.cos(a)*x-math.sin(a)*y,origin[1]+math.sin(a)*x+math.cos(a)*y,origin[2]+z]
            if isinstance(yaw,dict) and 'parent_delta_deg' in yaw:
                if set(yaw)!={'parent_delta_deg'}:raise ValueError('Unknown relative yaw encoding')
                row['yaw_deg']=angle+yaw['parent_delta_deg']
        if isinstance(yaw,dict) and 'look_at_id' in yaw:
            target=yaw['look_at_id']
            if set(yaw)!={'look_at_id'} or target==iid or target not in layouts:raise ValueError('Facing target must name another existing item')
            if isinstance(layouts[target].get('position_xyz'),dict):resolve(target)
            origin=row.get('position_xyz');destination=layouts[target].get('position_xyz')
            if not isinstance(origin,(list,tuple)) or not isinstance(destination,(list,tuple)):raise ValueError('Facing target needs known source/target positions')
            dx,dy=destination[0]-origin[0],destination[1]-origin[1]
            if math.hypot(dx,dy)<1e-8:raise ValueError('Facing target has coincident XY positions')
            row['yaw_deg']=math.degrees(math.atan2(-dx,dy))
        visiting.remove(iid);visited.add(iid)
    for iid in layouts:resolve(iid)
    data.setdefault('status','completed');data.setdefault('scope',scope)
    data.setdefault('coordinate_frame','reference_camera_canonical');data.setdefault('units','metres_degrees')
    model=ScenePerception.model_validate(data);result=model.model_dump(mode='json')
    # Do not silently manufacture high confidence or independent geometry.
    if any(r['source']!='vlm_estimate' for r in result['estimated_layout']):raise ValueError('Fast perception has no refine evidence; use vlm_estimate')
    signatures=set()
    for edge in result['relations']:
        key=(edge['subject'],edge['relation'],edge['target'],edge['frame'])
        if key in signatures:raise ValueError('Duplicate relation: '+str(key))
        signatures.add(key)
    return result


def geometry_summary(raw,graph=None):
    """Read bounded image-space depth statistics, with no guessed metric frame."""
    if raw.get('status')!='completed' or not raw.get('geometry_path'):
        return {'status':'unavailable','limitations':['Optional reference geometry unavailable; complete the estimate from the image.']}
    with np.load(raw['geometry_path']) as f:
        depth=np.asarray(f['depth']);confidence=np.asarray(f['confidence'])
        K=np.asarray(f['K']) if 'K' in f else None
        points=np.asarray(f['points_camera']) if 'points_camera' in f else None
    valid=np.isfinite(depth)&(depth>0)&np.isfinite(confidence)&(confidence>0)
    if valid.sum()<32:return {'status':'unavailable','limitations':['Too few reliable depth samples.']}
    cutoff=float(np.percentile(confidence[valid],30));valid &= confidence>=cutoff
    h,w=depth.shape;regions=[]
    inputs=[(f'tile_{x}_{y}',[x/3,y/3,(x+1)/3,(y+1)/3]) for y in range(3) for x in range(3)]
    inputs += [(n['instance_id'],n['reference_bbox_xyxy']) for n in (graph or {}).get('inventory',[]) if n.get('reference_bbox_xyxy')]
    for iid,box in inputs:
        x0,y0,x1,y1=[round(v*s) for v,s in zip(box,[w,h,w,h])]
        vals=depth[max(0,y0):min(h,y1),max(0,x0):min(w,x1)];mask=valid[max(0,y0):min(h,y1),max(0,x0):min(w,x1)]
        samples=vals[mask]
        if len(samples)<24:continue
        regions.append({'id':iid,'depth_p20_p50_p80':[round(float(v),3) for v in np.percentile(samples,[20,50,80])],
                        'valid_fraction':round(float(mask.mean()),3)})
    # Cheap, read-only structural hints. Bboxes are not segmentation masks:
    # even stable fits can belong to an occluder, so never certify a wall.
    planes=[];angles=[]
    if points is not None and graph:
        from native3d.verifier.geometry.measurements import robust_plane
        for node in [n for n in graph.get('inventory',[]) if n.get('category') in ('floor','wall','ceiling') and n.get('reference_bbox_xyxy')][:4]:
            box=node['reference_bbox_xyxy'];x0,y0,x1,y1=[round(v*s) for v,s in zip(box,[w,h,w,h])]
            cloud=points[y0:y1,x0:x1][valid[y0:y1,x0:x1]]
            cloud=cloud[::max(1,len(cloud)//2000)]
            fit=robust_plane(cloud)
            if fit and fit['inlier_fraction']>.65 and fit['angular_stability_deg']<3:
                planes.append({'id':node['instance_id'],'normal_camera':fit['normal'],'inlier_fraction':round(fit['inlier_fraction'],3),
                    'angular_stability_deg':round(fit['angular_stability_deg'],2),'source':'unsegmented_reference_bbox'})
        for j,a in enumerate(planes):
            for b in planes[j+1:]:
                angle=math.degrees(math.acos(float(np.clip(abs(np.dot(a['normal_camera'],b['normal_camera'])),0,1))))
                angles.append({'objects':[a['id'],b['id']],'unsigned_angle_deg':round(angle,1),'conditional':True})
    return {'status':'completed','scale_status':'unknown_single_view','coordinate_frame':'opencv_camera_depth',
        'relative_depth':regions,'focal_over_width':round(float(K[0,0]/w),3) if K is not None else None,
        'structural_plane_hypotheses':planes,'plane_angle_hypotheses':angles,
        'limitations':['Depth values are relative raw units, not metres. Boxes may contain occluders or background.',
            'BBox plane fits can belong to occluders; stable fitting does not establish semantic identity. No metric gravity, wall normal, semantic front or full dimensions are certified. Use or reject hints based on the reference.']}


class FastPerception:
    def _fast_begin_once(self,run_id,goal,scope,targets,geometry,request_id=None):
        """Reuse an identical active task after delivery errors, never its timer."""
        p=self.service.paths(run_id)
        with locked(p.root/'state/perception_begin.lock'):
            state=read(p.state)
            if state is None:raise ValueError('Run not initialized')
            mode=self.config.get('perception',{}).get('geometry','vggt') if geometry=='default' else geometry
            if mode not in ('none','vggt'):raise ValueError('Geometry must be none or vggt')
            reference_hash=hashlib.sha256(Path(state['reference_image']).read_bytes()).hexdigest()
            fingerprint=hashlib.sha256(json.dumps({'version':state['version'],'reference_sha256':reference_hash,
                'goal':goal or state['goal'],'scope':scope,'targets':sorted(targets or []),'geometry':mode},sort_keys=True).encode()).hexdigest()
            key='explicit:'+request_id if request_id is not None else 'active:'+fingerprint
            index_path=p.root/'state/perception_requests.json';index=read(index_path,{})
            previous=index.get(key)
            if previous:
                if previous['fingerprint']!=fingerprint:raise ValueError('E_REQUEST_ID_REUSED: original perception inputs differ')
                folder,task=self._task(run_id,previous['task_id'],'perception')
                if task['status']=='active' or request_id is not None:
                    return task.get('submission_result') or self.get_specialist_task(run_id,task['task_id'])
            card=self._begin(run_id,'perception',goal,scope,targets)
            card=self._fast_init(card,geometry)
            index[key]={'task_id':card['task_id'],'fingerprint':fingerprint};write(index_path,index)
            return card

    @property
    def fast_perception(self):return self.config.get('perception',{}).get('execution')==PROTOCOL

    def _fast_init(self,card,geometry='default'):
        folder,task=self._task(card['run_id'],card['task_id'],'perception')
        requested=self.config.get('perception',{}).get('geometry','vggt') if geometry=='default' else geometry
        if requested not in ('none','vggt'):raise ValueError('geometry must be default,none,vggt')
        with locked(folder/'session.lock'):
            task=read(folder/'session.json');task['fast_perception']={'protocol':PROTOCOL,'stage':'draft','revision':0,'geometry':requested,
                'review_refinement':bool(self.config.get('perception',{}).get('review_refinement',False))}
            task['workflow']={'protocol':PROTOCOL,'stage':'draft','revision':0}
            seconds=self.config.get('perception',{}).get('deadline_seconds',180) if requested=='vggt' else self.config.get('perception',{}).get('vlm_deadline_seconds',180)
            task['deadline_epoch']=task['created_at']+float(seconds);write(folder/'session.json',task)
        if requested=='vggt':self._queue(task['run_id'],task['task_id'],'fast_geometry',{})
        return self._fast_packet(folder,read(folder/'session.json'))

    def _fast_packet(self,folder,task):
        flow=task['fast_perception'];geo=next((j for j in task['jobs'].values() if j['action']=='fast_geometry'),None)
        geometry={'status':'not_requested'} if not geo else {'status':geo['status']}
        if geo and geo.get('result_path'):
            try:
                raw=read(Path(geo['result_path']));geometry=geometry_summary(raw,read(folder/'draft.json',{}))
            except Exception as exc:geometry={'status':'unavailable','limitations':['Optional geometry could not be interpreted: '+str(exc)[:200]]}
        arts=[a for a in task['artifacts'].values() if a['kind']=='reference_image']
        comparison=read(folder/'refinement_review'/f"r{flow['revision']:04d}"/'summary.json') if flow.get('review_refinement') and flow['stage']=='review' else None
        if flow['stage']=='review':arts=[a for a in task['artifacts'].values() if a['path'] in flow.get('review_image_paths',[])] or arts
        card=self._card(folder,task,result={'protocol':PROTOCOL,'stage':flow['stage'],'revision':flow['revision'],
            'geometry':geometry,'refine_enabled':flow.get('review_refinement',False),'goal':task['goal'],
            'contract':{'items':ITEM_COLUMNS,'bbox':'Unpacked arrays: normalized xyxy [0,1], null if unknown; packed cm_bbox1000_conf100 text uses [0,1000]. Never pixel coordinates.',
                'enums':{'status':['completed','partial'],'role':['host','child','shell'],'projection':['perspective','orthographic','unknown'],
                    'scene_type':['indoor','outdoor','partial','unknown'],'shell_layout':['none','back_only','corner','three_walls','other','unknown'],
                    'relation_frame':['unspecified','camera_depth','horizontal_camera','object_front','world_horizontal']},'relations':['subject','relation','target','frame','confidence'],
                'globals':'summary, camera, scene, coverage, uncertainties; optional primary_ids/count_constraints/layout_groups',
                'additional_fields':'No other top-level keys (including sources). Omit optional fields when unused.',
                'compact_text':'Prefer items_text: one pipe-separated row with the same 11 columns; vectors comma-separated, unknown=-, role h/c/s, category= means label; note=- means empty. relations_text: subject|relation|target|frame|confidence; frames u/c/h/o/w. Arrays remain compatible. Do not use a literal pipe inside text fields.',
                'numeric_encoding':'Optional cm_bbox1000_conf100: ONLY text-row positions/sizes in centimetres, boxes in [0,1000], confidences in [0,100]; yaw remains degrees. Camera/scene globals always SI. Service restores metres, [0,1] boxes/confidences exactly; no rounding. Prefer short stable IDs such as 1,2,3, linked to explicit labels.',
                'patch_units':'Final updates/add_items use metres, [0,1] boxes/confidences. numeric_encoding never changes update/global units; only *_text rows use packed encoding.',
                'parent_local':'Optional text position ^x,y,z and yaw ^delta: offset from the explicitly named parent bottom-centre in its local axes, rotated by parent yaw. Packed offsets are cm; yaw degrees. Service expands to world metres, no optimizer. Parent pose/yaw must be known. Bbox/size never relative. Null remains unknown.',
                'facing_target':'Optional text yaw >instance_id explicitly points canonical local +Y at that item, computed exactly from their XY positions. Use only when visually supported semantic front is intended; unknown front stays null. Not a mesh-front certification or automatic inference from every faces relation.',
                'shell_plan':'Optional shared-corner wall parameterization: {corners:{name:[X,Y]},walls:[[wall_id,start_name,end_name,z0,height,thickness]]}. Metres, including packed drafts. Wall item pose/size/yaw can be unknown; service derives exactly from your endpoints, with no orthogonality prior or optimizer.',
                'count_constraints':'optional [{constraint_id,instance_ids:[existing IDs],expected_count:integer,mode:exact|visible,evidence:short text}]; never category/count pairs',
                'frame':'+X=image-left,+Y=toward reference camera,Z up; bottom-centre metres, yaw degrees. Local +Y is not automatically semantic front.',
                'camera':'projection,position_xyz,look_at,focal_length_mm,confidence,notes',
                'scene':'scene_type,shell_layout,has_ceiling,room_size_wdh,scale_assumption,notes',
                'coverage':'inventory_complete,omitted_regions,notes'},
            'next':('review_perception with complete_if_checked=true and draft self_check for reference-only completion; structural warnings require image review and final submit_perception.' if flow['geometry']=='none' else 'review_perception with one complete draft; view returned evidence, then submit_perception with reviewed_revision,self_check and optional updates.'),
            'draft_path':str(folder/'draft_input.json'),'final_path':str(folder/'final_input.json')},artifacts=arts)
        if flow.get('review_refinement'):
            card['result']['next']='review_perception returns before/after BEVs and pose deltas; inspect them, then submit_perception with refinement_review={selection:original|refined,reason,inspected_bev:true}, reviewed_revision and self_check. No automatic adoption.'
        if comparison:
            card['result'].update(refinement_comparison=comparison,reviewed_revision=flow['revision'])
        return card

    def _fast_compute(self,folder,task,job):
        from .evidence_cache import reference_model
        from native3d.runtime.execution import local_deadline
        cap=min(task['deadline_epoch']-35,task['created_at']+float(self.config.get('perception',{}).get('geometry_timeout_seconds',75)))
        token=local_deadline.set(cap)
        try:
            return reference_model('vggt',{'image':task['reference_image'],'out':str(folder/'tools'/job['job_id']/'model')},
                self.config,self.service.paths(task['run_id']).root/'perception/reference_cache')
        finally:local_deadline.reset(token)

    def review_perception(self,run_id,task_id,result=None,result_path=None,expected_revision=0,complete_if_checked=False):
        from native3d.perception.review.preview import layout_preview
        folder,task=self._task(run_id,task_id,'perception')
        if not task.get('fast_perception'):raise ValueError('This tool requires the fast native perception profile')
        if task['status']!='active':return task['submission_result']
        if result is None and result_path is None and (folder/'draft_input.json').is_file():
            result_path=str(folder/'draft_input.json')
        if result is None and result_path is None and (folder/'review_input.json').is_file():
            result_path=str(folder/'review_input.json')
        raw=self._submission(folder,result,result_path)
        if task['status']=='active' and task['fast_perception']['stage']=='draft' and time.time()>task['deadline_epoch']:
            # Preserve late work immediately; a technical timeout need not
            # consume another model turn to resubmit the identical partial.
            return self.submit_perception(run_id,task_id,result=raw)
        if task['status']=='active' and time.time()>task['deadline_epoch']:
            return self.submit_perception(run_id,task_id,result={'status':'partial'})
        check=raw.pop('self_check',None)
        relative_basis={};data=expand_draft(raw,task['scope'],relative_basis)
        signature=hashlib.sha256(json.dumps({'graph':data,'relative_basis':relative_basis,'shell_plan':raw.get('shell_plan')},sort_keys=True).encode()).hexdigest()
        with locked(folder/'session.lock'):
            task=read(folder/'session.json');self._active(task);flow=task['fast_perception']
            if expected_revision!=flow['revision'] and flow.get('draft_signature')!=signature:raise ValueError('E_DRAFT_REVISION: use the current reviewed revision')
            if flow.get('draft_signature')!=signature:
                if flow['revision']>=2:raise ValueError('A second complete draft requires a new task; final edits use updates')
                write(folder/'draft.json',data);flow.update(stage='review',revision=flow['revision']+1,draft_signature=signature)
                write(folder/'review_input.json',{**raw,**({'self_check':check} if check else {})})
                if raw.get('shell_plan'):write(folder/'shell_plan.json',raw['shell_plan'])
                write(folder/'parent_local_basis.json',relative_basis)
                task['workflow']={'protocol':PROTOCOL,'stage':'review','revision':flow['revision']}
                write(folder/'session.json',task)
        # Wait inside one tool only when optional geometry has not finished.
        pending=[j['job_id'] for j in task['jobs'].values() if j['action']=='fast_geometry' and j['status'] not in ('completed','failed')]
        if pending:self.await_specialist_jobs(run_id,task_id,pending,max(0,int(min(75,task['deadline_epoch']-time.time()-35))))
        comparison=None
        if task['fast_perception'].get('review_refinement'):
            cfg=self.config.get('perception',{})
            if cfg.get('review_worker_mode','subprocess')=='in_process':
                from native3d.perception.review.preview import prepare
                comparison,refined=prepare(folder,data,task['fast_perception']['revision'],task['deadline_epoch'],cfg.get('refine_timeout_seconds',10))
            else:
                from native3d.perception.review.runtime import prepare_bounded
                comparison,refined=prepare_bounded(folder,data,task['fast_perception']['revision'],task['deadline_epoch'],
                    cfg.get('refine_timeout_seconds',10),cfg.get('review_timeout_seconds',30),
                    **({'review_reserve_seconds':cfg['review_reserve_seconds']} if 'review_reserve_seconds' in cfg else {}))
            if comparison.get('error') and not comparison.get('image_paths'):
                return self.submit_perception(run_id,task_id,result={'status':'partial',
                    'uncertainties':['BEV preparation unavailable: '+comparison['error']['reason']]})
            paths=[Path(p) for p in comparison['image_paths']]
            with locked(folder/'session.lock'):
                current=read(folder/'session.json')
                if refined is not None and not any(r.get('review_revision')==refined['review_revision'] for r in current['refinements']):
                    current['refinements'].append(refined)
                write(folder/'session.json',current)
        else:
            preview=layout_preview(data,folder/'draft_review');paths=[Path(p) for p in preview.get('image_paths',[])]
        groups=self._inventory_review_crops(folder,task,data['inventory']);paths += [Path(g['path']) for g in groups[:4]]
        with locked(folder/'session.lock'):
            task=read(folder/'session.json');arts=self._add_artifacts(task,folder,paths)
            task['fast_perception']['review_image_paths']=[str(p) for p in paths];write(folder/'session.json',task)
        packet=self._fast_packet(folder,task);packet['artifacts']=arts
        warnings=[]
        walls=[r for r in data['estimated_layout'] if r['instance_id'] in {n['instance_id'] for n in data['inventory'] if n['category']=='wall'} and r['yaw_deg'] is not None]
        if data['scene']['shell_layout']=='corner' and len(walls)==2:
            angle=abs((walls[0]['yaw_deg']-walls[1]['yaw_deg']+90)%180-90)
            if angle<30:warnings.append('Corner hypothesis has nearly parallel wall long axes ('+str(round(angle,1))+' degrees). Check the reference and BEV; screen-edge slope is not 3D yaw. This is a review warning, not an orthogonality constraint.')
        packet['result'].update(reviewed_revision=task['fast_perception']['revision'],inventory_count=len(data['inventory']),
            relation_count=len(data['relations']),review_groups=groups[:4],layout_checks=warnings,
            review_instruction='Compare reference and BEV: counts/identity, host/member ownership, directional relations, facing cues, support, relative layout. Correct errors with final updates. Geometry is optional; never substitute its depths for metres.')
        write(folder/'review_packet.json',packet)
        if complete_if_checked:
            if comparison is not None:
                packet['result'].update(completion_deferred=True,
                    completion_deferred_reason='Before/after refinement choice requires actual image review.',
                    next=packet['result']['next'])
                write(folder/'review_packet.json',packet)
                return packet
            if task['fast_perception']['geometry']!='none':
                packet['result'].update(completion_deferred=True,
                    completion_deferred_reason='Geometry-assisted tasks require review of the returned evidence before final submission.',
                    next='Inspect these images and optional geometry; then submit_perception with reviewed_revision, self_check and geometry_review.')
                write(folder/'review_packet.json',packet)
                return packet
            if warnings:
                packet['result']['next']='Review the returned images and structural warnings; then submit_perception with final updates.'
                return packet
            self._validate_fast_check(check or {})
            return self.submit_perception(run_id,task_id,result={'reviewed_revision':task['fast_perception']['revision'],
                'self_check':check,'review_basis':'reference_only','geometry_review':{'selection':'not_requested','reason':'Reference-only estimate with native pre-submission self-check; no geometry requested.'}})
        return packet

    @staticmethod
    def _validate_fast_check(check):
        if any(check.get(k) is not True for k in ('counts','relations','layout')) or not str(check.get('reason','')).strip():
            raise ValueError('self_check requires counts=true,relations=true,layout=true and a concrete reason; unresolved evidence stays uncertain/partial')

    def _fast_partial(self,folder,task,raw):
        """Finalize persisted observations without inventing a completed review.

        The original draft wins over unreviewed patches/new copies. Retain those
        separately for diagnosis; partial is not permission to fabricate review.
        """
        data=read(folder/'draft.json')
        if data is None:
            if not any(k in raw for k in ('items','items_text','inventory')):
                raise ValueError('E_PARTIAL_DRAFT_REQUIRED: provide the draft to preserve partial work')
            draft=copy.deepcopy(raw);draft['status']='partial';draft.pop('self_check',None)
            data=expand_draft(draft,task['scope'])
            write(folder/'draft.json',data)
        else:
            data=copy.deepcopy(data)
        reason=('Task deadline expired before accepted visual review.' if time.time()>task['deadline_epoch']
                else 'Perception stopped before accepted visual review; original draft retained.')
        data['status']='partial'
        data['uncertainties']=list(dict.fromkeys(data.get('uncertainties',[])+[reason]+list(raw.get('uncertainties',[]))))
        for row in data.get('estimated_layout',[]):row['source']='vlm_estimate'
        review={'performed':False,'inspected_bev':False,'reason':reason,
            'reference_self_check':raw.get('self_check'),'unapplied_submission_path':str(folder/'partial_submission.json')}
        if task['fast_perception'].get('review_refinement'):
            selection={'selection':'unavailable','reason':reason,'inspected_bev':False}
            data['refinement_review']=selection;review['refinement_review']=selection
        write(folder/'partial_submission.json',raw)
        write(folder/'self_review.json',review)
        return data

    def _fast_final(self,folder,task,raw):
        from native3d.perception.contracts import InventoryItem,LayoutEstimate,RefinementReview
        flow=task['fast_perception']
        if time.time()>task['deadline_epoch'] or raw.get('status')=='partial':
            return self._fast_partial(folder,task,raw)
        if flow['stage']!='review' or raw.get('reviewed_revision')!=flow['revision']:raise ValueError('E_SELF_REVIEW_REQUIRED: review the draft images before final submission')
        allowed={'reviewed_revision','self_check','review_basis','updates','add_items','remove_ids','summary','relations',
                 'camera','scene','coverage','uncertainties','count_constraints','layout_groups','geometry_review',
                 'status','shell_plan','relations_text','numeric_encoding','relation_confidence_unit','refinement_review'}
        unknown=set(raw)-allowed
        if unknown:raise ValueError('E_FINAL_PATCH_FIELDS: unsupported final fields '+','.join(sorted(unknown))+'; use updates/add_items instead of replacing the draft')
        if raw.get('numeric_encoding') not in (None,'cm_bbox1000_conf100'):raise ValueError('Unknown numeric_encoding')
        basis=raw.get('review_basis','reference_and_bev')
        if basis not in ('reference_only','reference_and_bev'):raise ValueError('Unknown review basis')
        if basis=='reference_only' and flow['geometry']!='none':raise ValueError('Geometry-assisted tasks require evidence review')
        if basis=='reference_only' and flow.get('review_refinement'):raise ValueError('E_REFINEMENT_CHOICE: before/after BEV comparison requires image review')
        check=raw.get('self_check',{})
        self._validate_fast_check(check)
        data=read(folder/'draft.json');selection=None;refined_result=None
        if flow.get('review_refinement'):
            root=folder/'refinement_review'/f"r{flow['revision']:04d}"
            comparison=read(root/'summary.json')
            if comparison is None:raise ValueError('E_REFINEMENT_CHOICE: finish comparison preparation first')
            choice=raw.get('refinement_review')
            if choice is None and time.time()>task['deadline_epoch']:
                choice={'selection':'unavailable','reason':'Deadline expired before the required comparison choice; original draft preserved as partial.','inspected_bev':False}
                data['status']='partial'
            elif choice is None:raise ValueError('E_REFINEMENT_CHOICE: choose original/refined after inspecting both BEVs')
            selection=RefinementReview.model_validate(choice).model_dump(mode='json')
            if selection['selection']=='mixed':raise ValueError('E_REFINEMENT_CHOICE: choose original or refined as base; use updates for expert corrections')
            if time.time()<=task['deadline_epoch'] and not selection['inspected_bev']:raise ValueError('E_REFINEMENT_CHOICE: inspect the supplied BEVs before choosing')
            if selection['selection']=='refined':
                if comparison['status']!='available':raise ValueError('E_REFINEMENT_CHOICE: candidate unavailable; retain original with unavailable reason')
                from native3d.runtime.storage import digest
                if digest(root/'candidate.json')!=comparison['candidate_sha256'] or digest(root/'result.json')!=comparison['result_sha256']:
                    raise ValueError('E_REFINEMENT_CHANGED: candidate/evidence changed after preparation; do not adopt it')
                data=read(root/'candidate.json');refined_result=read(root/'result.json')
            if selection['selection']=='unavailable' and comparison['status']=='available' and time.time()<=task['deadline_epoch']:
                raise ValueError('E_REFINEMENT_CHOICE: candidate exists; choose original to reject it')
        elif 'refinement_review' in raw:raise ValueError('E_REFINEMENT_CHOICE: this historical task did not enable refinement comparison')
        nodes={n['instance_id']:n for n in data['inventory']};layouts={r['instance_id']:r for r in data['estimated_layout']}
        relative_basis=read(folder/'parent_local_basis.json',{})
        if refined_result is not None:
            from native3d.perception.review.preview import rebase_parent_fields
            relative_basis=rebase_parent_fields(data,relative_basis)
        for patch in raw.get('updates',[]):
            aliases={'id':'instance_id','parent':'parent_id','reference_bbox':'reference_bbox_xyxy','bbox':'reference_bbox_xyxy',
                     'position':'position_xyz','size':'size_wdh','yaw':'yaw_deg','notes':'visual_notes'}
            canonical={}
            for key,value in patch.items():
                name=aliases.get(key,key)
                if name in canonical and canonical[name]!=value:raise ValueError('Conflicting patch aliases: '+name)
                canonical[name]=value
            patch=canonical
            iid=patch.get('instance_id')
            if iid not in nodes:raise ValueError('Unknown update ID: '+str(iid))
            if iid in relative_basis:
                if 'parent_id' in patch:relative_basis.pop(iid)
                else:
                    for field in ('position_xyz','yaw_deg'):
                        if field in patch:relative_basis[iid]['fields'].pop(field,None)
            for key,value in patch.items():
                if key in InventoryItem.model_fields:nodes[iid][key]=value
                if key in LayoutEstimate.model_fields:layouts[iid][key]=value
                if key not in InventoryItem.model_fields and key not in LayoutEstimate.model_fields:raise ValueError('Unknown item field: '+key)
        if raw.get('add_items'):
            for row in raw['add_items']:
                if len(row)!=11:raise ValueError('Added item requires 11 fields')
                iid,label,category,role,parent,box,position,size,yaw,confidence,notes=row
                if iid in nodes:raise ValueError('Duplicate added ID')
                nodes[iid]={'instance_id':iid,'label':label,'category':category,'role':role,'parent_id':parent,
                            'reference_bbox_xyxy':box,'visual_notes':notes}
                layouts[iid]={'instance_id':iid,'position_xyz':position,'size_wdh':size,'yaw_deg':yaw,'confidence':confidence,'source':'vlm_estimate'}
        removed=set(raw.get('remove_ids',[]))
        if not removed.issubset(nodes):raise ValueError('Unknown removed IDs')
        data['inventory']=[n for k,n in nodes.items() if k not in removed];data['estimated_layout']=[r for k,r in layouts.items() if k not in removed]
        for key in ('summary','relations','camera','scene','coverage','uncertainties','count_constraints','layout_groups','geometry_review','status','shell_plan'):
            if key in raw:data[key]=raw[key]
        if 'relations_text' in raw:
            if 'relations' in raw:raise ValueError('Choose relations_text OR relations')
            data['relations']=text_rows(raw['relations_text'],'relations',raw.get('numeric_encoding'),raw.get('relation_confidence_unit'))
        if removed:data['relations']=[e for e in data['relations'] if e['subject'] not in removed and e['target'] not in removed]
        touched={p.get('instance_id',p.get('id')) for p in raw.get('updates',[]) if any(k in p for k in ('position_xyz','position','yaw_deg','yaw','parent_id','parent'))}
        while True:
            expanded=touched|{i for i,n in nodes.items() if n.get('parent_id') in touched}
            if expanded==touched:break
            touched=expanded
        for iid,basis in relative_basis.items():
            if iid not in removed and iid in layouts and nodes[iid].get('parent_id')==basis['parent_id']:
                fields=copy.deepcopy(basis['fields'])
                if refined_result is not None and isinstance(fields.get('yaw_deg'),dict) and 'look_at_id' in fields['yaw_deg']:
                    if iid not in touched and fields['yaw_deg']['look_at_id'] not in touched:fields.pop('yaw_deg')
                layouts[iid].update(fields)
        data=expand_draft(data,task['scope'])
        if selection is not None:
            data['refinement_review']=selection
            if refined_result is not None:
                executed={r['instance_id']:r for r in refined_result['refined_estimates']}
                original={r['instance_id']:r for r in read(folder/'draft.json')['estimated_layout']}
                for row in data['estimated_layout']:
                    candidate=executed.get(row['instance_id']);old=original.get(row['instance_id'])
                    if not candidate or not old or row['position_xyz'] is None:continue
                    position_matches=max(abs(a-b) for a,b in zip(row['position_xyz'],candidate['position_xyz']))<1e-6
                    yaw_matches=(row['yaw_deg'] is None and candidate['yaw_deg'] is None) or (row['yaw_deg'] is not None and candidate['yaw_deg'] is not None and abs((row['yaw_deg']-candidate['yaw_deg']+180)%360-180)<1e-5)
                    if position_matches and yaw_matches:row['source']='vlm_refined'
        if raw.get('shell_plan'):write(folder/'shell_plan.json',raw['shell_plan'])
        data['geometry_review']=raw.get('geometry_review',{'selection':'not_used','reason':'VLM estimate; optional geometry does not determine the result.'})
        if not data['geometry_review'].get('reason'):raise ValueError('Geometry use/rejection needs a reason')
        write(folder/'self_review.json',{'reviewed_revision':flow['revision'],'basis':raw.get('review_basis','reference_and_bev'),
            'inspected_bev':raw.get('review_basis')!='reference_only' and (selection is None or selection['inspected_bev']),'self_check':check,'updates':raw.get('updates',[]),
            'add_count':len(raw.get('add_items',[])),'remove_ids':list(removed),'geometry_review':data['geometry_review'],
            **({'refinement_review':selection} if selection is not None else {})})
        return data

    def inspect_reference_batch(self,run_id,task_id,regions=None):
        folder,task=self._task(run_id,task_id)
        if not task.get('fast_perception'):return super().inspect_reference_batch(run_id,task_id,regions)
        regions=regions or [[0,0,1,1]]
        if len(regions)>8:raise ValueError('At most eight reference regions')
        paths=[]
        for box in regions:
            box=self._box(box);key=hashlib.sha256(json.dumps(box).encode()).hexdigest()[:12];path=folder/'crops'/('reference_'+key+'.png');path.parent.mkdir(exist_ok=True)
            with Image.open(task['reference_image']) as image:
                w,h=image.size;image.crop(tuple(round(v*s) for v,s in zip(box,[w,h,w,h]))).save(path)
            paths.append(path)
        with locked(folder/'session.lock'):
            task=read(folder/'session.json');arts=self._add_artifacts(task,folder,paths);write(folder/'session.json',task)
        return self._card(folder,task,artifacts=arts,result={'status':'completed','regions':regions})
