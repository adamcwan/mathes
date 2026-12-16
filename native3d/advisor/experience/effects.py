"""One independent short effect judgment per formal issue; exact snapshot evidence."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import json
import math
from native3d.runtime.storage import read,write,digest,locked
from native3d.verifier.compact_policy import key
from native3d.verifier.ranking.candidates import family,compact_measurement,obj_schema

PROMPT='''[Core Objective & Principles]
You are an independent 3D repair effect scorer: evaluate strictly the single specified original defect by comparing REFERENCE, BEFORE, and CURRENT renders together with local numerical evidence, scoring the true visual improvement toward REFERENCE objectively (never trust executor self-claims).
1. Appearance/geometry defects include an isolated white-background before/after strip (left BEFORE | right CURRENT, shared camera & neutral light) plus annotated full-scene views; weigh both to judge whether the target defect moved closer to REFERENCE.
2. Reward ONLY genuine improvement toward REFERENCE: edits that do not move closer score `0`, wrong-direction or degraded edits score negative; if the original defect had multiple unresolved sub-conditions and only a small part improved, give a modest positive score rather than full marks.
3. Interpret physics and numerical evidence within objective limits: AABB overlap does not prove solid penetration, zero finite samples does not certify absence of penetration, and conditional registration is not metric ground truth.

[Format & Explicit Prohibitions]
- Return JSON only: `{"score": float_or_null, "code": "OK"|"PARTIAL_VISIBILITY"|"EVIDENCE_CONFLICT"|"INSUFFICIENT_EVIDENCE"}`
  - `score` in `[-1, 1]`: `+1` fully resolved or tightly matching REFERENCE, `0` no substantial change, `-1` severe regression; use continuous intermediate values proportional to visible improvement; set `null` when unobservable or evidence conflicts.
- Explicit prohibitions: never output repair advice, strategy classification, or long prose; never count changes on unrelated parts of the same asset toward this target's score.

[Examples]
- Example 1 (Clearly resolved toward REFERENCE):
  - Scenario: Original defect was "armchair rotated 180° away from coffee table"; CURRENT turns the seat squarely toward the coffee table center matching REFERENCE.
  - Output: {"score": 0.9, "code": "OK"}
  - Rationale: Orientation error is clearly eliminated and matches REFERENCE.
- Example 2 (Partial improvement):
  - Scenario: Original defect was "dining table right end 0.4m from rear wall"; CURRENT cuts the gap in half with ~0.2m remaining.
  - Output: {"score": 0.4, "code": "OK"}
  - Rationale: Correct direction with visible reduction, yet noticeable residual gap remains.
- Example 3 (Wrong direction / regression):
  - Scenario: Original defect was "wood floor lacks wide plank grain"; CURRENT replaces flat brown with a black-and-white checkerboard.
  - Output: {"score": -0.35, "code": "OK"}
  - Rationale: Never reward arbitrary texture changes that move farther from REFERENCE.
- Example 4 (Occluded / unobservable):
  - Scenario: Original defect was "bar stool feet floating"; CURRENT camera shift hides stool feet behind counter with no new support elevation data.
  - Output: {"score": null, "code": "PARTIAL_VISIBILITY"}
  - Rationale: Target region is hidden without reliable numerical substitute, so honestly return `null` and `PARTIAL_VISIBILITY`.'''
SCHEMA=obj_schema({'score':{'type':['number','null'],'minimum':-1,'maximum':1},
                   'code':{'type':'string','enum':['OK','PARTIAL_VISIBILITY','EVIDENCE_CONFLICT','INSUFFICIENT_EVIDENCE']}})
EXECUTED={'executed','completed','succeeded','partial'}

def _asset_signatures(manifest, bindings):
    objects=(manifest or {}).get('objects',{})
    sigs={}
    for b in bindings or ():
        iid=b.get('instance_id')
        if not iid:continue
        names=b.get('objects',[])
        roots=[n for n in names if objects.get(n,{}).get('native3d_is_root')]
        root=roots[0] if len(roots)==1 else (iid if iid in objects else None)
        obj=objects.get(root,{}) if root else {}
        sha=obj.get('native3d_asset_sha256') or ''
        src=b.get('source_asset_id') or obj.get('native3d_source_asset_id') or ''
        if sha or src:sigs[iid]=(sha,src)
    return sigs


def replaced_instances(task):
    """Detect instances whose Creator asset package sha/source changed vs baseline."""
    before=_asset_signatures(task.get('baseline_manifest'),task.get('baseline_asset_bindings'))
    current=_asset_signatures(task.get('manifest'),task.get('asset_bindings'))
    changed=set()
    for iid,(c_sha,c_src) in current.items():
        b_sha,b_src=before.get(iid,('',''))
        if c_sha and c_sha!=b_sha:changed.add(iid)
        elif c_src and b_src and c_src!=b_src:changed.add(iid)
    return changed


def formal_batch(task, ledger):
    """Keep the previous formal batch, including missing submissions, exactly once."""
    from native3d.advisor.bank import attempt_id
    prior=ledger.get('recommendations') or []
    if not prior:prior=[r for r in task.get('verifier_history',[]) if any(r['issue_id'] in a.get('issue_ids',[]) for a in task.get('compact_attempts',[]))]
    from native3d.verifier.reporting.report_groups import expand
    prior=expand(prior)
    lookup={r['issue_id']:r for r in task.get('verifier_history',[])}
    lookup.update(ledger.get('issues',{})); lookup.update({r['issue_id']:r for r in prior})
    replaced=replaced_instances(task)
    batch=[];seen=set()
    for original in prior:
        iid=original['issue_id']
        if iid in seen:continue
        seen.add(iid);issue=deepcopy(lookup[iid]);attempts=[]
        for a in task.get('compact_attempts',[]):
            if a.get('record_kind')=='strategy_feedback':continue
            if iid in (a.get('issue_ids') or [a.get('issue_id')]):
                a=deepcopy(a);a['attempt_id']=attempt_id(a,task.get('version'));attempts.append(a)
        if len(attempts)==1:actual=attempts[0]
        elif len(attempts)>1:
            executed=[a for a in attempts if a.get('execution_status') in EXECUTED]
            actual=dict(attempt_id='joint:'+key([a['attempt_id'] for a in attempts]),issue_ids=[iid],
                actual_operation='combined',method='; '.join(a.get('method') or a.get('actual_operation','') for a in executed),
                motivation='; '.join(a.get('motivation','') for a in executed),
                mechanism='Joint interval; no intermediate effect isolation. '+'; '.join(a.get('mechanism','') for a in executed),
                execution_status='executed' if len(executed)==len(attempts) else 'partial' if executed else 'not_executed',
                execution_ref='; '.join(a.get('execution_ref','') for a in executed),combined=True,
                parameters={'sequence':[a.get('parameters',{}) for a in executed]},
                instance_ids=sorted({iid for a in executed for iid in a.get('instance_ids',[])}),
                steps=[s for a in executed for s in a.get('steps',[])],source_attempt_ids=[a['attempt_id'] for a in attempts])
        else:actual=dict(attempt_id='missing:'+key([task.get('version'),iid]),issue_ids=[iid],actual_operation='',execution_status='not_executed')
        # Shared attempt retains one source ID; effects remain per distinct issue target.
        actual['issue_ids']=[iid]
        if actual.get('execution_status') in EXECUTED and not actual.get('asset_replaced'):
            touched=set(issue.get('objects',[]))|set(actual.get('instance_ids',[]))
            if touched & replaced:actual['asset_replaced']=True
        batch.append({'issue':issue,'attempt':actual,'family':family(issue)})
    return batch

def outcome(item, score=None, code='INSUFFICIENT_EVIDENCE', refs=()):
    label = ('not_executed' if code == 'NOT_EXECUTED' else 'unknown') if score is None else ('improved' if score > 0 else 'regressed' if score < 0 else 'unchanged')
    result=dict(issue_id=item['issue']['issue_id'],attempt_id=item['attempt']['attempt_id'],
        effect_score=score,outcome=label,
        reason=code,evidence_refs=list(refs),score_source='independent_effect_vlm',
        evaluated_family=item['family'])
    if item.get('target_scope'):result['target_scope']=deepcopy(item['target_scope'])
    return result

def marked_image(path,bounds,ids,dest):
    from PIL import Image,ImageDraw
    im=Image.open(path).convert('RGB');draw=ImageDraw.Draw(im);w,h=im.size
    found=[]
    for iid in ids:
        box=bounds.get(iid)
        if not isinstance(box,list) or len(box)!=4:continue
        box=[max(0,min(w-1,int(box[0]*w))),max(0,min(h-1,int(box[1]*h))),
             max(0,min(w-1,int(box[2]*w))),max(0,min(h-1,int(box[3]*h)))]
        if box[2]<=box[0] or box[3]<=box[1]:continue
        draw.rectangle(box,outline='red',width=3);draw.text((box[0]+2,box[1]+2),iid,fill='red');found.append(iid)
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True);im.save(dest)
    return str(dest),found

GALLERY_CODE=r'''
import math,os
from mathutils import Vector,Matrix
scene=bpy.context.scene;original_camera=scene.camera
rotation=Matrix(spec['camera_matrix']).to_euler()
for name,value in spec.get('view_settings',{}).items():setattr(scene.view_settings,name,value)
scene.render.engine='BLENDER_EEVEE';scene.render.resolution_x=320;scene.render.resolution_y=320
scene.render.resolution_percentage=100;scene.render.film_transparent=True
scene.render.threads_mode='FIXED';scene.render.threads=4
scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGBA'
if hasattr(scene,'eevee') and hasattr(scene.eevee,'taa_render_samples'):scene.eevee.taa_render_samples=16
for obj in bpy.data.objects:
    if obj.type=='LIGHT':obj.hide_render=True
world=bpy.data.worlds.new('VerifierNeutralWorld');scene.world=world;world.use_nodes=True
world.node_tree.nodes.get('Background').inputs['Color'].default_value=(1,1,1,1)
world.node_tree.nodes.get('Background').inputs['Strength'].default_value=.8
camera_data=bpy.data.cameras.new('VerifierAssetCamera');camera=bpy.data.objects.new('VerifierAssetCamera',camera_data)
scene.collection.objects.link(camera);camera.rotation_euler=rotation;camera_data.type='ORTHO';scene.camera=camera
light_data=bpy.data.lights.new('VerifierNeutralLight','AREA');light=bpy.data.objects.new('VerifierNeutralLight',light_data)
scene.collection.objects.link(light);light.rotation_euler=rotation;light_data.energy=500;light_data.shape='DISK';light_data.size=5
renderable=[o for o in bpy.data.objects if o.type in ('MESH','CURVE','SURFACE','FONT','VOLUME','META')]
base_hidden={o.name:o.hide_render for o in renderable}
out={}
for row in spec['rows']:
    wanted=set(row['objects'])
    for obj in renderable:obj.hide_render=base_hidden[obj.name] or obj.name not in wanted
    center=Vector(row['center']);radius=row['radius']
    camera.location=center+rotation.to_matrix()@Vector((0,0,max(4.,radius*4)))
    light.location=camera.location;camera_data.ortho_scale=radius*2.3
    path=os.path.join(spec['output'],row['id']+'.png');scene.render.filepath=path
    bpy.ops.render.render(write_still=True);out[row['id']]=path
manifest={'status':'completed','images':out}
'''

def gallery(task,engine,folder,batch,current_probe,before_probe):
    """Render the exact before/current scene assets at one union framing, cache by content."""
    from native3d.verifier.compact_policy import key
    from PIL import Image,ImageDraw
    bindings={b['instance_id']:b for b in task['asset_bindings']};rows=[]
    before_bindings={b['instance_id']:b for b in task.get('baseline_asset_bindings',[])}
    for item in batch:
        if item['family']!='appearance_geometry' or item['attempt'].get('execution_status') not in EXECUTED:continue
        ids=item['issue'].get('objects',[]);objects=[];before_objects=[];extents=[]
        for iid in ids:
            binding=bindings.get(iid,{})
            # Embedded members require an independently mapped member; whole host is not a substitute.
            objects+=binding.get('objects',[])
            # Never use current membership for BEFORE: a repair may replace/rename parts.
            old=before_bindings.get(iid)
            before_objects+=(old.get('objects',[]) if old is not None else
                             [part['name'] for part in before_probe.get('assets',{}).get(iid,{}).get('parts',[])])
            for probe in (before_probe,current_probe):
                a=probe.get('assets',{}).get(iid,{})
                if 'bbox_min' in a:extents.extend([a['bbox_min'],a['bbox_max']])
        if not objects or not before_objects or not extents:continue
        import numpy as np
        arr=np.asarray(extents);lo=arr.min(0);hi=arr.max(0)
        rows.append({'id':item['issue']['issue_id'],'objects':sorted(set(objects)),'before_objects':sorted(set(before_objects)),
                     'center':((lo+hi)/2).tolist(),'radius':max(.05,float(np.linalg.norm(hi-lo))/2)})
    if not rows:return {},{'status':'no_eligible_assets','cache_hit':False}
    sources=[task.get('baseline'),task['target']]
    if not sources[0] or not Path(sources[0]).is_file():return {},{'status':'before_scene_missing'}
    camera=task['manifest'].get('cameras',{}).get(task['manifest'].get('active_camera'),{})
    if not camera.get('matrix_world'):return {},{'status':'shared_camera_unavailable'}
    view={k:v for k,v in task['manifest'].get('render_settings',{}).items() if k in ('view_transform','look','exposure','gamma')}
    from native3d.modeling.shared_snapshots import scene_digest
    source_hashes=[scene_digest(task,role) for role in ('baseline','target')]
    signature=key(source_hashes+[rows,GALLERY_CODE,camera['matrix_world'],view])
    root=Path(task['run_root'])/'state/effect_gallery_cache'/signature
    with locked(root/'cache.lock'):
        saved=read(root/'receipt.json');paths={}
        if saved and all(Path(p).is_file() and digest(Path(p))==s for p,s in saved['files'].items()):
            return saved['pairs'],{'status':'completed','cache_hit':True,'key':signature}
        # One Blender process, two immutable scenes. Avoid concurrent GPU render contexts.
        for n in (0,1):(root/str(n)).mkdir(parents=True,exist_ok=True)
        body="""
all_images=[]
for n,source in enumerate(spec['sources']):
    if n:bpy.ops.wm.open_mainfile(filepath=source)
    rows=[{**r,'objects':r['before_objects'] if n==0 else r['objects']} for r in spec['rows']]
    scope={'bpy':bpy,'spec':{'rows':rows,'output':str(Path(spec['output'])/str(n)),
        'camera_matrix':spec['camera_matrix'],'view_settings':spec['view_settings']}}
    exec(spec['gallery_code'],scope)
    all_images.append(scope['manifest'])
manifest={'renders':all_images}
"""
        renders=engine._run(Path(sources[0]),root/'blender',body,
            {'rows':rows,'sources':sources,'output':str(root),'gallery_code':GALLERY_CODE,
             'camera_matrix':camera['matrix_world'],'view_settings':view},timeout=150)['renders']
        files={}
        for row in rows:
            images=[Image.open(r['images'][row['id']]).convert('RGBA') for r in renders]
            pair=Image.new('RGB',(640,344),'white');draw=ImageDraw.Draw(pair)
            for n,im in enumerate(images):pair.paste(im,(320*n,24),im);draw.text((320*n+8,6),'BEFORE' if n==0 else 'CURRENT',fill='black')
            path=root/(row['id']+'_pair.png');pair.save(path);paths[row['id']]=str(path);files[str(path)]=digest(path)
        write(root/'receipt.json',{'pairs':paths,'files':files,'source_hashes':source_hashes})
        return paths,{'status':'completed','cache_hit':False,'key':signature,'assets':len(rows)}

def spatial_packet(ids, probe, branches, manifest=None, bindings=(), family_name=None):
    assets=probe.get('assets',{});chosen=set(ids)
    for iid in ids:
        a=assets.get(iid)
        if not a:continue
        center=a.get('center',[0,0,0])
        near=sorted(((sum((float(b.get('center',[0,0,0])[i])-center[i])**2 for i in range(3)),name)
                     for name,b in assets.items() if name!=iid))[:2]
        chosen.update(name for _,name in near)
    poses={iid:{k:[round(float(x),2) for x in a[k]] for k in ('center','dimensions','front_world') if isinstance(a.get(k),list)}
           for iid in sorted(chosen) if (a:=assets.get(iid))}
    objects=(manifest or {}).get('objects',{});registered={b['instance_id']:b for b in bindings}
    include_matrix=family_name in (None,'orientation','pose')
    for iid,pose in poses.items():
        names=registered.get(iid,{}).get('objects',[])
        roots=[n for n in names if objects.get(n,{}).get('native3d_is_root')]
        if not roots and iid in names:roots=[iid]
        pose['geometry_center_not_root']=True
        if include_matrix and len(roots)==1 and objects.get(roots[0],{}).get('matrix_world'):
            pose['root_object']=roots[0]
            pose['root_matrix_world']=[[round(float(v),2) for v in row] for row in objects[roots[0]]['matrix_world']]
    evidence=[]
    for module,branch in branches.items():
        for row in branch.get('issues',[]):
            if set(ids).intersection(row.get('objects',[])):
                evidence.append({'module':module,'issue_id':row.get('issue_id'),'kind':row.get('kind'),
                    'objects':row.get('objects',[]),'severity':row.get('severity'),'status':row.get('status'),
                    'description':str(row.get('description',''))[:180]})
                if len(evidence)>=4:break
        if len(evidence)>=4:break
    # mm prevents a two-decimal metre pose display from erasing a small support gap.
    support_keys=('subject','target','relation','status','gap_m','gap_lower_bound_m','support_absence_confirmed')
    supports=[{**{k:compact_measurement(s[k]) for k in support_keys if k in s},
               'gap_mm':None if s.get('gap_m') is None else round(s['gap_m']*1000,2)}
              for s in probe.get('supports',[]) if set(ids).intersection([s.get('subject'),s.get('target')])][:6]
    pair_keys=('a','b','status','penetration_lower_bound_m','triangle_hits','inside_samples','surface_intrusion_ratio_estimate')
    pairs=[{**{k:compact_measurement(p[k]) for k in pair_keys if k in p},
            'penetration_lower_bound_mm':round(p.get('penetration_lower_bound_m',0)*1000,2)}
           for p in probe.get('pairs',[]) if set(ids).intersection([p.get('a'),p.get('b')])][:6]
    return {'poses':poses,'frame':'world','pose_unit':'m','pose_precision':2,'evidence':evidence,'supports':supports,'pairs':pairs}

def judge(item,task,before,current,folder,request,numeric,probe,before_probe,before_branches,pairs,bounds,before_bounds):
    a=item['attempt'];iid=item['issue']['issue_id']
    if a.get('execution_status') not in EXECUTED:return outcome(item,code='NOT_EXECUTED')
    if a.get('assessment_blocker'):return outcome(item,code=a['assessment_blocker'])
    if not before:return outcome(item,code='BEFORE_MISSING')
    ids=item['issue'].get('objects',[])
    from native3d.advisor.policy import enabled
    autonomous=enabled(task) or enabled(task.get('compact_ledger',{}))
    if autonomous:
        actual=set(a.get('instance_ids',[]))
        for step in a.get('steps',[]):
            targets=step.get('target',step.get('targets',[]))
            actual.update([targets] if isinstance(targets,str) else targets or [])
        known=set(probe.get('assets',{}))|set(before_probe.get('assets',{}))
        ids=list(dict.fromkeys(ids+sorted(actual&known)))
    images=[task['reference_image'],before,current]
    payload={'issue':item['issue'].get('description',''),'family':item['family'],
        'actual':{'operation':a.get('actual_operation') or a.get('method'),'execution_status':a.get('execution_status')},
        'image_roles':['REFERENCE','BEFORE','CURRENT']}
    if item['family']=='appearance_geometry':
        pair=pairs.get(iid)
        if not pair and not autonomous:return outcome(item,code='ISOLATED_COMPARISON_UNAVAILABLE')
        images[1],seen_before=marked_image(before,before_bounds,ids,folder/'before_marked.png')
        images[2],seen_current=marked_image(current,bounds,ids,folder/'current_marked.png')
        missing_before=sorted(set(ids)-set(seen_before));missing_current=sorted(set(ids)-set(seen_current))
        if missing_before or missing_current:
            if not autonomous:return outcome(item,code='TARGET_BOX_UNAVAILABLE')
            payload['unmarked_objects']={'before':missing_before,'current':missing_current}
            payload['visibility_limit']='Missing target boxes are not proof of absence or resolution. Judge only visible supported changes; return null if the original defect is unobservable.'
        if pair:images.append(pair);payload['image_roles'].append('WHITE_BEFORE_LEFT_CURRENT_RIGHT')
        payload['actual_edit_objects']=ids
        payload['scope_note']='Judge the original defect in scene context; related edited objects are evidence, not additional automatically resolved issues.'
    elif item['family'] not in ('lighting','camera'):
        payload['before_evidence']=spatial_packet(ids,before_probe,before_branches,task.get('baseline_manifest'),task.get('baseline_asset_bindings',[]),family_name=item['family'])
        payload['current_evidence']=spatial_packet(ids,probe,numeric,task['manifest'],task['asset_bindings'],family_name=item['family'])
    if item.get('target_scope'):
        payload['target_scope']=item['target_scope']
        payload['scope_rule']='Evaluate only this previous formal target and its conditions, not all children of the coarse parent. A positive score does not resolve other subtypes.'
    result=request('effect_'+iid,PROMPT,payload,SCHEMA,images,folder,'effect')['result']
    return outcome(item,result['score'],result['code'],[str(folder/'request.json'),str(folder/'response.json')])
