"""Fixed specialist stages; computation and durable handoffs contain no LLM calls."""
from __future__ import annotations
import copy
import hashlib
import json
import time
from pathlib import Path
from PIL import Image
from .storage import read, write, locked

PROTOCOL = 'staged_specialists_v1'


def layout_diagnostics(graph, initial):
    """Cheap final-patch check; coarse boxes are warnings, never mesh truth."""
    import math
    old={r['instance_id']:r for r in initial.get('estimated_layout',[])}
    changed=[r['instance_id'] for r in graph['estimated_layout'] if r!=old.get(r['instance_id'])]
    boxes={};nodes={i['instance_id']:i for i in graph['inventory']}
    for row in graph['estimated_layout']:
        if row['position_xyz'] is None or row['size_wdh'] is None or row['yaw_deg'] is None:continue
        x,y,z=row['position_xyz'];w,d,h=row['size_wdh'];a=math.radians(row['yaw_deg'])
        wx=abs(w*math.cos(a))+abs(d*math.sin(a));dy=abs(w*math.sin(a))+abs(d*math.cos(a))
        boxes[row['instance_id']]=([x-wx/2,y-dy/2,z],[x+wx/2,y+dy/2,z+h])
    legal={frozenset((e['subject'],e['target'])) for e in graph['relations'] if e['relation'] in ('on','inside','supported_by','hang','mounted_on','against')}
    overlaps=set()
    for a in changed:
        if a not in boxes:continue
        for b in boxes:
            if a==b or frozenset((a,b)) in legal or nodes[a]['role']=='shell' or nodes[b]['role']=='shell':continue
            if all(min(boxes[a][1][k],boxes[b][1][k])-max(boxes[a][0][k],boxes[b][0][k])>.003 for k in range(3)):
                overlaps.add(tuple(sorted((a,b))))
    return {'checked_changed_instances':changed,'coarse_overlap_candidates':[list(p) for p in sorted(overlaps)],
            'limitations':['AABB overlap is diagnostic only; actual mesh contact is checked by scene Verifier. No automatic coordinate changes.']}


class StagedTasks:
    @property
    def staged(self):
        return self.config.get('specialist_workflow') == PROTOCOL

    def _stage_init(self, card):
        folder, task = self._task(card['run_id'], card['task_id'])
        with locked(folder/'session.lock'):
            task = read(folder/'session.json')
            task['workflow'] = {'protocol': PROTOCOL, 'revision': 0, 'stage': 'inventory' if task['role']=='perception' else 'observe',
                                'submissions': {}, 'pending_job_id': None}
            write(folder/'session.json', task)
        arts = [a for a in task['artifacts'].values() if a['kind']=='reference_image']
        card.update(workflow=task['workflow'], artifacts=arts, output_contract=self._stage_contract(task))
        if task['role']=='verifier':
            spec=read(folder/'frozen_context.json')
            card['asset_index']=[{'instance_id':i['instance_id'],'label':i['label'],'role':i.get('role','host')}
                                 for i in spec['target_graph'].get('inventory',[])]
            job = self._queue(task['run_id'], task['task_id'], 'workflow_observe', {})
            card.update(job_id=job['job_id'], next='await_specialist_result: official pair; then prepare_verification once')
            with locked(folder/'session.lock'):
                task=read(folder/'session.json'); task['workflow']['pending_job_id']=job['job_id']; write(folder/'session.json',task)
        return card

    @staticmethod
    def _stage_contract(task):
        if task['role']=='perception':
            return {'sequence':['inventory','graph','layout','review/submit_perception'],
                    'inventory': 'inventory[]: instance_id,label,category,role,importance,parent_id,visibility,reference_bbox_xyxy,visual_notes',
                    'graph': 'relations[] (subject,relation,target,confidence,frame,notes); inventory_review[] for returned repeated groups; optional inventory_additions[], inventory_corrections[], layout_groups[], count_constraints[]',
                    'layout': 'Full ScenePerception draft with the accepted inventory/graph. Metres, bottom centres, +X image-left, +Y toward camera, Z up. Unknown pose/size/yaw may be null.',
                    'review': 'refinement_review: selection=original|refined|mixed|unavailable,reason,refine_job_id,inspected_bev; geometry_review records use/rejection. Final ScenePerception persisted separately.'}
        return {'sequence':['official pair','prepare_verification','await evidence','submit_verification'],
                'submission': 'Assessment: status,summary,issues[],candidate_decisions[{issue_id,decision:keep|reject|uncertain,reason}]. visual_observation includes findings[],coverage,evidence_ids,positive_rechecks optional.',
                'visual_coverage': 'identity,counts,facing,shape,appearance,image_layout each: status=checked|uncertain|not_checked,reference_observation,current_observation',
                'finding': 'description,objects[],kind,severity,confidence,evidence_ids[],measurement.predicate; no invented issue IDs',
                'views': 'existing camera_id; orbit target_id,azimuth,elevation,distance; or exact position/look_at. Respect task view policy.'}

    def _workflow_task(self, run_id, task_id, role=None):
        folder, task = self._task(run_id,task_id,role)
        if task.get('workflow',{}).get('protocol') != PROTOCOL: raise ValueError('E_STAGED_TASK_REQUIRED')
        return folder, task

    def submit_perception_stage(self, run_id, task_id, stage, expected_revision, result=None, result_path=None):
        from native3d.perception.contracts import InventoryItem, Relation, CountConstraint, ScenePerception
        folder, task = self._workflow_task(run_id,task_id,'perception')
        data=self._submission(folder,result,result_path)
        signature=hashlib.sha256(json.dumps([stage, data],sort_keys=True).encode()).hexdigest()
        with locked(folder/'session.lock'):
            task=read(folder/'session.json'); self._active(task); flow=task['workflow']
            previous=flow['submissions'].get(stage)
            if previous and previous['signature']==signature: return self._stage_packet(folder,task)
            if flow['revision']!=expected_revision: raise ValueError('E_STAGE_REVISION: use latest stage packet')
            if stage!=flow['stage']: raise ValueError('E_STAGE_ORDER: expected '+flow['stage'])
            if stage=='inventory':
                items=[InventoryItem.model_validate(x).model_dump(mode='json') for x in data.get('inventory',[])]
                ids=[x['instance_id'] for x in items]
                if not items or len(ids)!=len(set(ids)): raise ValueError('E_INVENTORY: nonempty unique IDs required')
                parents={x['instance_id']:x.get('parent_id') for x in items}
                for iid in parents:
                    seen=set(); cur=iid
                    while cur is not None:
                        if cur in seen or cur not in parents: raise ValueError('E_INVENTORY_PARENT: unknown/cyclic parent')
                        seen.add(cur);cur=parents[cur]
                data={'inventory':items};next_stage='graph';action=None
            elif stage=='graph':
                inventory=read(folder/'stages/inventory.json')['inventory']; ids={x['instance_id'] for x in inventory}
                required={r['review_id'] for r in flow.get('inventory_review_regions',[])}
                reviews=data.get('inventory_review',[])
                if required-{r.get('review_id') for r in reviews}:raise ValueError('E_INVENTORY_REVIEW: inspect the returned repeated-group crops and report checked/uncertain counts')
                for r in reviews:
                    if r.get('status') not in ('checked','uncertain') or not r.get('reason') or not isinstance(r.get('observed_count'),int) or r['observed_count']<0:
                        raise ValueError('Inventory review requires review_id,status,observed_count,reason')
                indexed={i['instance_id']:i for i in inventory}
                for patch in data.get('inventory_corrections',[]):
                    if patch['instance_id'] not in indexed:raise ValueError('Unknown corrected inventory ID')
                    indexed[patch['instance_id']]=InventoryItem.model_validate({**indexed[patch['instance_id']],**patch}).model_dump(mode='json')
                for addition in data.get('inventory_additions',[]):
                    item=InventoryItem.model_validate(addition).model_dump(mode='json')
                    if item['instance_id'] in indexed:raise ValueError('Duplicate added inventory ID')
                    indexed[item['instance_id']]=item
                inventory=list(indexed.values());ids=set(indexed)
                for item in inventory:
                    seen=set();cur=item['instance_id']
                    while cur is not None:
                        if cur not in indexed or cur in seen:raise ValueError('Unknown/cyclic corrected parent')
                        seen.add(cur);cur=indexed[cur].get('parent_id')
                edges=[Relation.model_validate(x).model_dump(mode='json') for x in data.get('relations',[])]
                signatures=set()
                for e in edges:
                    key=(e['subject'],e['relation'],e['target'])
                    if e['subject'] not in ids or e['target'] not in ids or e['subject']==e['target'] or key in signatures:
                        raise ValueError('E_GRAPH: unknown endpoint/self edge/duplicate relation')
                    signatures.add(key)
                opposites={'left_of':'right_of','above':'below','in_front_of':'behind'}
                for e in edges:
                    if e['confidence']<.5:continue
                    other=opposites.get(e['relation'])
                    if other and any(x['subject']==e['subject'] and x['target']==e['target'] and x['relation']==other and x['frame']==e['frame'] and x['confidence']>=.5 for x in edges):
                        raise ValueError('E_GRAPH_CONTRADICTION: '+e['subject']+' '+e['relation']+'/'+other+' '+e['target'])
                counts=[CountConstraint.model_validate(x).model_dump(mode='json') for x in data.get('count_constraints',[])]
                if any(not set(x['instance_ids']).issubset(ids) for x in counts): raise ValueError('E_COUNT_IDS')
                reviewed_regions={r['review_id']:r for r in flow.get('inventory_review_regions',[])}
                for review in reviews:
                    if review['status']!='checked' or review['review_id'] not in reviewed_regions:continue
                    region=reviewed_regions[review['review_id']]
                    members=[i['instance_id'] for i in inventory if i.get('parent_id')==region['parent_id'] and i['category']==region['category'] and i.get('visibility')!='inferred']
                    if len(members)!=review['observed_count']:raise ValueError('E_COUNT_RECONCILIATION: add/correct inventory IDs to match checked visible count')
                    cid='inventory_'+review['review_id']
                    if members and not any(c['constraint_id']==cid for c in counts):
                        counts.append({'constraint_id':cid,'instance_ids':members,'expected_count':review['observed_count'],'mode':'visible','evidence':review['reason']})
                groups=data.get('layout_groups',[])
                for g in groups:
                    members=g.get('members',g.get('member_ids',[]))
                    if not isinstance(members,list) or not members or not set(members).issubset(ids): raise ValueError('E_GROUP_IDS')
                    g['members']=members
                    if g.get('kind') not in ('row','column','surround','symmetric'):raise ValueError('E_GROUP_KIND: row,column,surround,symmetric')
                    if g.get('kind') in ('surround','symmetric') and g.get('hub' if g['kind']=='surround' else 'about') not in ids:raise ValueError('E_GROUP_ANCHOR')
                data={'inventory':inventory,'relations':edges,'layout_groups':groups,'count_constraints':counts,'inventory_review':reviews}
                next_stage='geometry'; action='workflow_reference'
            elif stage=='layout':
                accepted=read(folder/'stages/graph.json')
                data.pop('inventory_review',None)
                for k in ('inventory','relations','layout_groups','count_constraints'): data[k]=accepted[k]
                data=ScenePerception.model_validate(data).model_dump(mode='json')
                next_stage='refining';action='workflow_refine'
            else: raise ValueError('Unknown perception stage')
            write(folder/'stages'/(stage+'.json'),data)
            flow['submissions'][stage]={'signature':signature,'path':str(folder/'stages'/(stage+'.json'))}
            flow.update(stage=next_stage,revision=flow['revision']+1,pending_job_id=None)
            if stage=='inventory':
                flow['inventory_review_regions']=self._inventory_review_crops(folder,task,data['inventory'])
            write(folder/'session.json',task)
        if action:
            job=self._queue(run_id,task_id,action,{'stage_revision':flow['revision']})
            with locked(folder/'session.lock'):
                task=read(folder/'session.json');task['workflow']['pending_job_id']=job['job_id'];write(folder/'session.json',task)
        return self._stage_packet(folder,read(folder/'session.json'))

    def _stage_packet(self, folder, task):
        flow=task['workflow']; keys=('protocol','revision','stage','pending_job_id')
        card=self._card(folder,task,workflow={k:flow[k] for k in keys},
                        stage_paths={k:v['path'] for k,v in flow['submissions'].items()},output_contract=self._stage_contract(task))
        if flow['stage']=='graph' and flow.get('inventory_review_regions'):
            card['inventory_review_regions']=flow['inventory_review_regions']
            paths={r['path'] for r in flow['inventory_review_regions']}
            card['artifacts']=[a for a in task['artifacts'].values() if a['path'] in paths]
        return card

    def _inventory_review_crops(self,folder,task,inventory):
        """Cheap generic second look at repeated classes, not a count detector."""
        from collections import defaultdict
        groups=defaultdict(list);index={i['instance_id']:i for i in inventory}
        for item in inventory:
            if item.get('reference_bbox_xyxy') and item['role']!='shell':groups[(item.get('parent_id'),item['category'])].append(item)
        rows=[]
        for (parent,category),items in sorted(groups.items(),key=lambda x:-len(x[1])):
            if len(items)<3:continue
            boxes=[i['reference_bbox_xyxy'] for i in items]
            if parent in index and index[parent]['role']!='shell' and index[parent].get('reference_bbox_xyxy'):boxes.append(index[parent]['reference_bbox_xyxy'])
            box=[max(0,min(b[0] for b in boxes)-.01),max(0,min(b[1] for b in boxes)-.01),
                 min(1,max(b[2] for b in boxes)+.01),min(1,max(b[3] for b in boxes)+.01)]
            key=hashlib.sha256(json.dumps([parent,category]).encode()).hexdigest()[:12]
            path=folder/'inventory_review'/('group_'+key+'.png');path.parent.mkdir(exist_ok=True)
            with Image.open(task['reference_image']) as im:
                w,h=im.size;im.crop(tuple(round(b*s) for b,s in zip(box,[w,h,w,h]))).save(path)
            self._add_artifacts(task,folder,[path])
            rows.append({'review_id':key,'parent_id':parent,'category':category,'listed_count':len(items),'member_ids':[i['instance_id'] for i in items],
                         'bbox_xyxy':box,'path':str(path),'note':'Recheck visible count from pixels; listed_count is a hypothesis, not detector truth.'})
        return rows

    def _inline(self, folder, action, args):
        """Run a durable child locally, never wait for another pool slot."""
        key=hashlib.sha256(json.dumps([action,args,[]],sort_keys=True).encode()).hexdigest()[:24]
        with locked(folder/'session.lock'):
            task=read(folder/'session.json')
            if key not in task['jobs']:
                task['jobs'][key]={'job_id':key,'action':action,'args':args,'status':'queued','created_at':time.time(),'attempts':1}
                write(folder/'session.json',task)
        self._work(folder,key)
        task=read(folder/'session.json'); job=task['jobs'][key]
        if job['status']!='completed': return {'status':job['status'],'error':read(Path(job.get('result_path','missing')),{}).get('error','Local computation unavailable')}
        return {**read(Path(job['result_path'])),'job_id':key,'evidence_id':job['evidence_id']}

    def _reference_pipeline(self, folder, task, graph):
        from native3d.perception.reference_geometry import interpret_reference
        selected=[i for i in graph.get('inventory',[]) if i.get('role')=='shell' or (i.get('role','host')=='host' and i.get('importance')=='primary')]
        boxes=[{'instance_id':i['instance_id'],'label':i['label'],'bbox_xyxy':i['reference_bbox_xyxy']} for i in selected if i.get('reference_bbox_xyxy')]
        missing=[i for i in selected if not i.get('reference_bbox_xyxy')]
        if missing:
            detected=self._inline(folder,'detect',{'prompt':' . '.join(dict.fromkeys(i['label'] for i in missing))})
            from native3d.verifier.geometry.measurements import match_instances
            with Image.open(task['reference_image']) as im: size=im.size
            matches=match_instances({'inventory':missing},detected.get('detections',[]),size)
            for iid,d in matches.items():
                b=d['bbox_xyxy']; boxes.append({'instance_id':iid,'label':next(i['label'] for i in missing if i['instance_id']==iid),
                                                'bbox_xyxy':[b[0]/size[0],b[1]/size[1],b[2]/size[0],b[3]/size[1]],'localization_source':'detector_match'})
        segmentation=self._inline(folder,'segment',{'boxes':boxes,'detection_job_id':None}) if boxes else {'status':'partial','detections':[]}
        vggt=self._inline(folder,'vggt',{})
        try:result=interpret_reference(graph,vggt,segmentation)
        except Exception as exc:result={'status':'partial','objects':[],'limitations':['Reference interpretation unavailable: '+str(exc)]}
        result['dependencies']={k:{'status':v.get('status'),'evidence_id':v.get('evidence_id'),'cache':v.get('cache')} for k,v in [('segmentation',segmentation),('vggt',vggt)]}
        result['image_paths']=[vggt['depth_image']] if vggt.get('depth_image') and Path(vggt['depth_image']).is_file() else []
        result['image_roles']=['reference_geometry']*len(result['image_paths'])
        write(folder/'reference_geometry.json',result)
        return result

    def _compute_workflow(self,folder,task,job):
        action=job['action']; args=job['args']
        if action=='workflow_reference':
            return self._reference_pipeline(folder,task,read(folder/'stages/graph.json'))
        if action=='workflow_refine':
            from native3d.perception.geometry.refinement import request_from_graph
            graph=read(folder/'stages/layout.json'); safe=copy.deepcopy(graph); nodes={i['instance_id']:i for i in graph['inventory']}
            # A host bbox top is NOT a seat, inset, container rim or multiple support surface.
            unsafe={e['subject'] for e in graph['relations'] if e['relation'] in ('on','on_top_of','supported_by')
                    and nodes[e['target']].get('role')!='shell' and e.get('support_surface') not in ('host_top','top') and e.get('support_z') is None}
            # Retain hierarchy and all other relationships. Unknown contact
            # height is not a reason to freeze a descendant in world space.
            for edge in safe['relations']:
                if edge['subject'] in unsafe and edge['relation'] in ('on','on_top_of'):
                    edge['relation']='supported_by'
            request, omitted=request_from_graph(safe)
            request['_omitted_ids']=omitted
            if not request['estimates']:return {'status':'partial','limitations':['No reliable known boxes to refine.'],'omitted_unknown_ids':omitted}
            result=self._inline(folder,'refine',request)
            result['limitations']=result.get('limitations',[])+['Unreliable host-top contact preserved: '+i for i in sorted(unsafe)]
            return result
        if action=='workflow_observe':
            result=self._inline(folder,'render',{'standard':True,'view':None,'resolution':1024})
            current_paths=result.get('image_paths',[])[:1]
            return {'status':result.get('status'),'render_job_id':result.get('job_id'),'evidence_ids':[result.get('evidence_id')],
                    'image_paths':[task['reference_image']]+current_paths,'image_roles':['reference']+(['current'] if current_paths else []),
                    'limitations':[result.get('error','Official view unavailable')] if not current_paths else []}
        if action=='workflow_verification':
            spec=read(folder/'frozen_context.json')
            if 'geometry3d' in task['requested_checks']:
                try:self._reference_pipeline(folder,task,spec['target_graph'])
                except Exception as exc:write(folder/'reference_geometry.json',{'status':'partial','limitations':[str(exc)]})
            numeric=[x for x in task['requested_checks'] if x!='visual']
            result=self._inline(folder,'checks',{'checks':numeric}) if numeric else {'branches':{}}
            paths=[];roles=[];eids=[]
            for view in args['views']:
                r=self._inline(folder,'render',{'standard':False,'view':view,'resolution':1024})
                paths+=r.get('image_paths',[])[:1];roles+=['current'] if r.get('image_paths') else [];eids.append(r.get('evidence_id'))
            official=next((k for k,j in read(folder/'session.json')['jobs'].items() if j['action']=='render' and j['args'].get('standard') and j['status']=='completed'),None)
            for region in args['regions']:
                r=self._inline(folder,'pair',{'reference_bbox':region['reference_bbox'],'current_bbox':region.get('current_bbox',region['reference_bbox']),'render_job_id':official})
                paths+=r.get('image_paths',[]);roles+=r.get('image_roles',[]);eids.append(r.get('evidence_id'))
            return {'status':'completed','branches':{k:{'status':b.get('status'),'limitations':b.get('limitations',[])[:4]} for k,b in result.get('branches',{}).items()},
                    'image_paths':paths,'image_roles':roles,'evidence_ids':[e for e in eids if e]}
        raise ValueError('Unknown staged action')

    def prepare_verification(self,run_id,task_id,views=None,regions=None):
        from native3d.modeling import cameras
        folder,task=self._workflow_task(run_id,task_id,'verifier')
        views=cameras.validate_requests(views if views is not None else task['requested_views'],task['max_views'])
        if task['view_policy']=='requested_only' and any(v not in task['requested_views'] for v in views):raise ValueError('Additional views disabled')
        spec=read(folder/'frozen_context.json');manifest=copy.deepcopy(spec['manifest'])
        manifest['logical_assets']={b['instance_id']:f for b in spec['asset_bindings'] if (f:=self._asset_fact(b,manifest))}
        for view in views:cameras.resolve(view,manifest)
        previous_views={json.dumps(j['args']['view'],sort_keys=True) for j in task['jobs'].values() if j['action']=='render' and not j['args'].get('standard')}
        if len(previous_views|{json.dumps(v,sort_keys=True) for v in views})>task['max_views']:raise ValueError('Diagnostic view budget exhausted')
        regions=regions or []
        if len(regions)>8: raise ValueError('At most eight paired regions per observation plan')
        for r in regions:self._box(r['reference_bbox']);self._box(r.get('current_bbox',r['reference_bbox']))
        with locked(folder/'session.lock'):
            task=read(folder/'session.json');self._active(task);flow=task['workflow']
            payload={'views':views,'regions':regions};sig=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
            old=flow.get('observation_signature')
            if old==sig:return self._stage_packet(folder,task)
            if flow['stage'] not in ('observe','adjudicate'):raise ValueError('E_STAGE_ORDER: await current evidence')
            if old and flow.get('observation_updates',0)>=1:raise ValueError('One diagnostic observation-plan update is permitted')
            flow.update(stage='checking',observation_signature=sig,observation_plan=payload,observation_updates=flow.get('observation_updates',0)+(1 if old else 0),revision=flow['revision']+1)
            write(folder/'session.json',task)
        job=self._queue(run_id,task_id,'workflow_verification',payload)
        with locked(folder/'session.lock'):
            task=read(folder/'session.json');task['workflow']['pending_job_id']=job['job_id'];write(folder/'session.json',task)
        return self._stage_packet(folder,task)

    def await_specialist_result(self,run_id,task_id,timeout_seconds=600):
        from native3d.runtime.execution import pause,check_cancelled
        if not 0<=timeout_seconds<=3000:raise ValueError('timeout_seconds must be 0..3000')
        folder,task=self._workflow_task(run_id,task_id);until=min(time.time()+timeout_seconds,task['deadline_epoch'])
        key=task['workflow'].get('pending_job_id')
        # Recover the crash window between durable stage commit and job linkage.
        flow=task['workflow']; action={'geometry':'workflow_reference','refining':'workflow_refine','checking':'workflow_verification'}.get(flow['stage'])
        if action and (not key or task['jobs'][key]['action']!=action):
            args=flow['observation_plan'] if action=='workflow_verification' else {'stage_revision':flow['revision']}
            key=self._queue(run_id,task_id,action,args)['job_id']
            with locked(folder/'session.lock'):
                task=read(folder/'session.json');task['workflow']['pending_job_id']=key;write(folder/'session.json',task)
        if key:self._start_job(folder,key)
        while key:
            check_cancelled();task=read(folder/'session.json');job=task['jobs'][key]
            if job['status'] in ('completed','failed') or time.time()>=until:break
            pause(min(.25,max(0,until-time.time())))
        if not key:return self._stage_packet(folder,task)
        job=task['jobs'][key]
        if job['status'] not in ('completed','failed'):return self._stage_packet(folder,task)|{'pending':True}
        result=read(Path(job.get('result_path',folder/'missing.json')),{'status':'failed'})
        with locked(folder/'session.lock'):
            task=read(folder/'session.json');flow=task['workflow']
            if flow['pending_job_id']==key:
                flow['stage']={'geometry':'layout','refining':'review','checking':'adjudicate'}.get(flow['stage'],flow['stage'])
                flow['last_result_job_id']=key
                write(folder/'session.json',task)
        card=self._stage_packet(folder,task)
        card.update(job_status=job['status'],computation_status=result.get('status','completed'),limitations=result.get('limitations',[]),
                    result_path=job.get('result_path'),evidence_id=job.get('evidence_id'))
        if job['action']=='workflow_reference':
            card['geometry']={k:v for k,v in result.items() if k not in ('objects','image_paths')}
            card['geometry']['objects']=[{k:v for k,v in r.items() if k!='plane_camera'} for r in result.get('objects',[])]
        elif job['action']=='workflow_refine':
            card['refinement']={k:result.get(k) for k in ('status','job_id','limitations','energy','omitted_unknown_ids')}
            card['refinement']['changes']=[r for r in result.get('changes',[]) if any(abs(v)>.001 for v in r['delta_xyz']) or abs(r['delta_yaw_deg'])>.1]
        elif job['action']=='workflow_verification':
            evidence=self.inspect_verification_evidence(run_id,task_id)
            card.update({k:v for k,v in evidence.items() if k in ('candidate_revision','candidate_count','candidates','candidate_ids','omitted_ids','branches')})
            card['paired_evidence_ids']=[eid for eid,e in task['evidence'].items() if set(e.get('roles',[])) & {'reference','current'}]
        # Explicit image artifacts, not serialized image bytes. Include deep BEVs too.
        paths=result.get('image_paths',[]);arts=[a for a in task['artifacts'].values() if a['path'] in paths]
        if job['action']=='workflow_refine':
            for raw in paths:
                if not any(a['path']==raw for a in arts): arts+=self._add_artifacts(task,folder,[Path(raw)])
            with locked(folder/'session.lock'):
                current=read(folder/'session.json');current['artifacts'].update({a['artifact_id']:a for a in arts});write(folder/'session.json',current)
        card['artifacts']=arts
        return card

    def inspect_reference_batch(self,run_id,task_id,regions=None):
        folder,task=self._workflow_task(run_id,task_id);regions=regions or [None]
        if len(regions)>8:raise ValueError('At most eight reference regions')
        paths=[]
        for region in regions:
            box=self._box(region);key=hashlib.sha256(json.dumps(box).encode()).hexdigest()[:12];path=folder/'crops'/('reference_'+key+'.png');path.parent.mkdir(exist_ok=True)
            with Image.open(task['reference_image']) as im:
                w,h=im.size;im.crop(tuple(round(b*s) for b,s in zip(box,[w,h,w,h]))).save(path)
            paths.append(path)
        with locked(folder/'session.lock'):
            task=read(folder/'session.json');arts=self._add_artifacts(task,folder,paths);eid=self._receipt(task,arts,'Reference crops','reference');write(folder/'session.json',task)
        return self._card(folder,task,artifacts=arts,evidence_id=eid,regions=regions)

    def crop_verification_pairs(self,run_id,task_id,regions):
        folder,task=self._workflow_task(run_id,task_id,'verifier')
        if not regions or len(regions)>8:raise ValueError('Provide one to eight paired regions')
        artifacts=[];evidence=[]
        for r in regions:
            self._box(r['reference_bbox']);self._box(r.get('current_bbox',r['reference_bbox']))
            # Crop synchronously: no model-visible background job for PIL I/O.
            out=folder/'crops'/hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()[:12];out.mkdir(parents=True,exist_ok=True)
            state=read(folder/'session.json')
            official=next((k for k,j in state['jobs'].items() if j['action']=='render' and j['args'].get('standard') and j['status']=='completed'),None)
            rendered=self._completed(folder,state,'render',r.get('render_job_id',official))
            paths=[]
            for role,source,box in [('reference',task['reference_image'],r['reference_bbox']),('current',rendered['image_paths'][0],r.get('current_bbox',r['reference_bbox']))]:
                with Image.open(source) as im:
                    w,h=im.size;path=out/(role+'.png');im.crop(tuple(round(b*s) for b,s in zip(box,[w,h,w,h]))).save(path);paths.append(path)
            with locked(folder/'session.lock'):
                task=read(folder/'session.json');arts=self._add_artifacts(task,folder,paths)
                eid=self._receipt(task,arts,'Paired crop',extra={'roles':['reference','current'],'reference_bbox':r['reference_bbox'],'current_bbox':r.get('current_bbox',r['reference_bbox'])})
                write(folder/'session.json',task);artifacts+=arts;evidence.append(eid)
        return self._card(folder,task,artifacts=artifacts,evidence_ids=evidence,regions=regions)

    def _stage_verification_submission(self,folder,task,revision,result,result_path):
        if task['workflow']['stage']!='adjudicate': raise ValueError('E_STAGE_ORDER: complete automatic checks before adjudication')
        raw=self._submission(folder,result,result_path); visual=raw.pop('visual_observation',None)
        old,_,current=self._candidates(task)
        decision_ids=[d.get('issue_id') for d in raw.get('candidate_decisions',[])]
        if len(decision_ids)!=len(set(decision_ids)):raise ValueError('Duplicate candidate decision IDs')
        # Idempotent failed validation retries may follow visual ingestion.
        signature=hashlib.sha256(json.dumps(visual,sort_keys=True).encode()).hexdigest() if visual is not None else None
        previous=task['workflow'].get('visual_ingestion')
        if revision!=current and not (previous and previous['base_revision']==revision and previous['signature']==signature):
            raise ValueError('E_CANDIDATES_CHANGED: use current evidence packet')
        if visual is not None:
            self.record_visual_findings(task['run_id'],task['task_id'],visual.get('findings',[]),visual.get('coverage',{}),
                visual.get('evidence_ids',[]),status=visual.get('status','completed'),positive_rechecks=visual.get('positive_rechecks'))
            with locked(folder/'session.lock'):
                task=read(folder/'session.json');task['workflow']['visual_ingestion']={'base_revision':revision,'signature':signature};write(folder/'session.json',task)
        task=read(folder/'session.json');candidates,aliases,new_revision=self._candidates(task)
        decisions={aliases.get(d['issue_id'],d['issue_id']):dict(d,issue_id=aliases.get(d['issue_id'],d['issue_id'])) for d in raw.get('candidate_decisions',[])}
        for row in task['branches'].get('visual',{}).get('issues',[]):
            iid=aliases.get(row['issue_id'],row['issue_id'])
            if iid not in decisions:decisions[iid]={'issue_id':iid,'decision':'keep','reason':'Expert submitted this paired visual observation in the final judgement.'}
            if decisions[iid]['decision']!='reject' and not any(aliases.get(i.get('issue_id'),i.get('issue_id'))==iid for i in raw.get('issues',[])):
                raw.setdefault('issues',[]).append({**row,'issue_id':iid})
        # Keeping a measured candidate is not by itself a request to move it.
        # Explicit issues carry repair intent; otherwise retain for review.
        listed={aliases.get(i.get('issue_id'),i.get('issue_id')) for i in raw.get('issues',[])}
        for row in candidates:
            iid=row['issue_id'];decision=decisions.get(iid,{})
            if iid not in listed and decision.get('decision') in ('keep','uncertain'):
                raw.setdefault('issues',[]).append({**row,'status':'needs_review',
                    'actionability':'diagnostic' if row.get('actionability')=='diagnostic' else 'review',
                    'recommendation':decision.get('reason','Review candidate evidence before editing.')})
        raw['candidate_decisions']=list(decisions.values())
        for i in raw.get('issues',[]):i['issue_id']=aliases.get(i.get('issue_id'),i.get('issue_id'))
        return raw,new_revision
