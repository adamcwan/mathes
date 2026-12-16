"""Single-writer handoff for approved build plans. Provider work never runs here."""
from __future__ import annotations
import copy
import json
from pathlib import Path
from native3d.runtime.storage import read, write, locked, digest
from .build_plans import BuildPlans, fingerprint
from .scene_contract import validate_bindings


def instantiate_code(source_root, instance_id, placement, job_id, assembly_id):
    """Copy hierarchy, retaining linked geometry; detach geometry on later edits."""
    return '\n'+f'''
import bpy
from mathutils import Vector
_source=bpy.data.objects[{source_root!r}]
_members=[_source]+list(_source.children_recursive)
_mapping={{}}
if {source_root!r} != {instance_id!r}:
    if bpy.data.objects.get({instance_id!r}): raise RuntimeError('E_INSTANCE_ALREADY_EXISTS: '+{instance_id!r})
    for _old in _members:
        _new=_old.copy();bpy.context.scene.collection.objects.link(_new);_mapping[_old]=_new
    for _old,_new in _mapping.items():
        if _old.parent in _mapping:_new.parent=_mapping[_old.parent]
    _root=_mapping[_source];_root.name={instance_id!r}
    _members=list(_mapping.values())
else:
    _root=_source
_root.location={placement['location']!r}
_root.rotation_euler={placement['rotation_euler']!r}
for _o in _members:
    _o['native3d_creator_job_id']={job_id!r}
    _o['native3d_instance_id']={instance_id!r}
    _o['native3d_assembly_id']={assembly_id!r}
    _o['ca3d_asset_id']={instance_id!r}
bpy.context.view_layer.update()
'''


def commit_planned_batch(service, run_id, batch_id, result):
    p=service.paths(run_id);folder=p.root/'assets/batches'/batch_id
    with locked(folder/'handoff.lock'):
        batch=read(folder/'batch.json');plan=read(BuildPlans(service).path(p,batch['plan_id']))
        # Status queries/worker callbacks never call this function. Await is the
        # host's explicit scene handoff; pending generation is never resubmitted.
        if result['generation_status']=='running' or result.get('counts',{}).get('pending',0):
            return {**result,'handoff_status':'waiting' if result['generation_status']=='running' else 'blocked',
                    'scene_verified':False,'next':'Continue the same batch or inspect its retained deadline/error; pending work is never regenerated.'}
        full=read(folder/'result.json'); rows={r['asset_id']:r for r in full['items']}
        decisions=[]; prepared=[]; rejections=[]
        creator_units=[u for u in plan['resolved_units'] if u['route']=='creator']
        for u,spec in zip(creator_units,batch['specs']):
            row=rows[spec['asset_id']]
            if any(x['asset_id']==row['asset_id'] for x in result.get('publication_exceptions',[])):
                decisions.append({'unit_id':u['id'],'job_id':row.get('job_id'),'reason':'publication_incomplete'})
                continue
            if row.get('delivery_policy')=='binary_v1' and row.get('delivery_decision')=='reject':
                rejections.append({'unit_id':u['id'],'job_id':row.get('job_id'),
                                   'reasons':row.get('rejection_reasons',[])})
                continue
            accepted=batch.get('host_acceptances',{}).get(row.get('job_id'),{})
            explicitly_accepted=row.get('host_accepted') or (accepted.get('accepted') and accepted.get('candidate_revision')==row.get('candidate_revision'))
            usable=bool(explicitly_accepted or row.get('visual_verdict')=='pass' or
                        (row.get('visual_verdict')=='revise' and row.get('delivery_decision')=='keep'))
            ready=(row['status'] in ('REVIEW_READY','PUBLISHED') or
                   row['status']=='PUBLISHING' and row.get('publication_recovery_pending'))
            if ready and usable:
                if row['status']!='PUBLISHED':
                    try:accepted=service.specialists.manage(p,'accept',row['job_id'],service.engine)
                    except Exception as exc:accepted={'ok':False,'error':str(exc)[:500]}
                    if not accepted.get('ok'):
                        decisions.append({'unit_id':u['id'],'reason':'accept_failed','details':accepted.get('error')});continue
                    row.update(service._asset_batches()._item(p,row))
                prepared.append((u,row))
            else: decisions.append({'unit_id':u['id'],'job_id':row.get('job_id'),'reason':row.get('error_code') or 'quality_review_required'})
        if not prepared:
            # Accept/recovery may have changed the durable job state. Do not
            # hand the host an old "ready" card that requires another query.
            result={**result,**service._asset_batches().get(run_id,batch_id,include_previews=False)}
            return {**result,'handoff_status':'blocked' if rejections else 'decision_required',
                    'decision_required':decisions,'quality_rejections':rejections,'scene_verified':False}
        try:
            receipt=_commit(service,p,plan,batch_id,prepared)
        except Exception as exc:
            receipt={'ok':False,'error':str(exc),'scene_unchanged':True}
        receipt={k:v for k,v in receipt.items() if k not in ('context','run_root','artifact_index','resume_packet_path')}
        write(folder/'handoff.json',receipt)
        result={**result,**service._asset_batches().get(run_id,batch_id,
                 include_previews=bool(result.get('contact_sheet_paths')))}
        return {**result,'handoff_status':'imported' if receipt['ok'] else 'blocked', 'import_result':receipt,
                'decision_required':decisions,'scene_imported':bool(receipt['ok']) and not decisions and not rejections,
                'quality_rejections':rejections,
                'qualified_import_complete':bool(receipt['ok']), 'scene_verified':False,
                'next':'Begin scene verification after all imports/independent edits. Resolve exceptions without regenerating retained candidates.'}


def _commit(service,p,plan,batch_id,prepared):
    with locked(p.lock):
        state=service._load(p);service._check_scene(p,state)
        BuildPlans(service).check(state,plan)
        if state.get('build_plan_id')!=plan['plan_id']:raise ValueError('E_PLAN_NOT_ACTIVE: retain candidates and hand off the latest reviewed plan')
        all_requested=[];pending=[]
        actual={o.get('instance_id') for o in state['manifest']['objects'].values()}
        for unit,row in prepared:
            signature=fingerprint([row['job_id'],row.get('candidate_revision'),
                (row.get('published') or {}).get('version_id'),unit['bounds'],unit['fit_mode'],
                [(u['id'],u['placements']) for u in plan['resolved_units'] if u['id']==unit['id'] or
                    (u['route']=='reuse' and u['reuse_of']==unit['id'])]])
            row['_import_identity']=signature
            places=[place for u in plan['resolved_units'] if u['id']==unit['id'] or
                    (u['route']=='reuse' and u['reuse_of']==unit['id']) for place in u['placements']]
            ids={x['instance_id'] for x in places};all_requested.extend(sorted(ids))
            records=[state.get('assemblies',{}).get(i) for i in ids]
            if any(records):
                # Read-only compatibility for pre-v3, first-revision imports.
                # A legacy receipt plus unchanged bounds/placements/tags is enough
                # to SKIP existing instances, never to re-normalize/re-import them.
                legacy=state['requests'].get('handoff_'+batch_id,{}).get('result',{})
                old_ids=set(legacy.get('imported_instances',[]))
                legacy_matches=(row.get('candidate_revision')==1 and row['job_id'] in legacy.get('imported_job_ids',[])
                    and ids.issubset(old_ids) and all(r and r.get('job_id')==row['job_id'] and not r.get('import_identity')
                        and fingerprint(r.get('bounds_hypothesis'))==fingerprint(unit['bounds'])
                        and any(fingerprint(r.get('placement'))==fingerprint(place) for place in places) for r in records))
                if not legacy_matches and not all(r and r.get('import_identity')==signature for r in records):
                    raise ValueError('E_IMPORT_CANDIDATE_CHANGED: retain candidates and review a new placement plan')
                if not ids.issubset(actual):
                    raise ValueError('E_IMPORT_HISTORY_STALE: imported instances were removed; retain candidates and review placement')
                continue
            pending.append((unit,row))
        if not pending:
            return {'ok':True,'replayed':True,'current_version':state['version'],
                    'imported_instances':all_requested,'scene_verified':False}
        prepared=pending
        request_key='handoff_'+batch_id+'_'+fingerprint([(u['id'],r['_import_identity']) for u,r in prepared])[:16]
        codes=[];instances=[];registered=[];by_unit={u['id']:(u,r) for u,r in prepared}
        all_units=plan['resolved_units']
        for u,row in prepared:
            spec=next(x for x in read(p.root/'assets/batches'/batch_id/'batch.json')['specs'] if x['asset_id']==row['asset_id'])
            params={'target_size_wdh':u['bounds']['size_wdh'],'fit_mode':u['fit_mode']}
            codes.append(service.specialists.import_code(p,row['job_id'],{'location':[0,0,0]},service.engine,**params))
            source_key=(row.get('published') or {}).get('asset_key') or spec['asset_id']
            temporary='__native3d_source_'+fingerprint([batch_id,u['id']])[:16]
            codes.append('\nbpy.data.objects['+repr(source_key)+'].name='+repr(temporary)+'\n')
            for unit in [u]+[x for x in all_units if x['route']=='reuse' and x['reuse_of']==u['id']]:
                for place in unit['placements']:
                    iid=place['instance_id']
                    existing=state['manifest']['objects'].get(iid)
                    if existing:
                        if existing.get('creator_job_id')!=row['job_id'] or existing.get('instance_id')!=iid:
                            raise ValueError('E_INSTANCE_ALREADY_EXISTS: '+iid)
                        codes.append('\n_root=bpy.data.objects['+repr(iid)+']\n_root.location='+repr(place['location'])+'\n_root.rotation_euler='+repr(place['rotation_euler'])+'\nbpy.context.view_layer.update()\n')
                    else:codes.append(instantiate_code(temporary,iid,place,row['job_id'],unit['id']))
                    instances.append(iid);registered.append((unit,row,place))
            # Remove only the temporary source instance; copied hierarchies retain
            # their linked mesh/material data. No extra unbound prototype in scene.
            codes.append('\n_root=bpy.data.objects['+repr(temporary)+']\nfor _o in list(_root.children_recursive)+[_root]:bpy.data.objects.remove(_o,do_unlink=True)\n')
        code='\n'.join(codes);payload={'kind':'planned_import','plan_id':plan['plan_id'],'batch_id':batch_id}
        signature,cached=service._cached(state,request_key,payload)
        path=p.root/'scripts'/(request_key+'.py');path.write_text(code,encoding='utf-8')
        candidate=p.root/'scratch'/('h_'+fingerprint(request_key)[:12])/'candidate.blend';candidate.parent.mkdir(parents=True,exist_ok=True)
        manifest=service.engine.execute(p.checkpoint(state['version']),candidate,code)
        replaced=set(instances)|{member for unit,_,_ in registered for member in unit['includes']}
        bindings=[copy.deepcopy(b) for b in state.get('asset_bindings',[]) if b['instance_id'] not in replaced]
        assembly_records=[]
        for unit,row,place in registered:
            iid=place['instance_id'];objects=[n for n,o in manifest['objects'].items() if o.get('instance_id')==iid]
            if not any(manifest['objects'][n]['type']=='MESH' for n in objects): raise ValueError('E_IMPORT_MISSING_MESH: '+iid)
            front=None;front_evidence=''
            descriptor=(row.get('published') or {}).get('pose_descriptor') or row.get('front_descriptor') or {}
            # Semantic axes are only accepted with evidence, not default +Y prose.
            verified=[x for x in descriptor.get('front_axis_candidates',[]) if x.get('confidence',0)>=.8 and 'verified' in x.get('evidence','').lower()]
            if verified and max(verified,key=lambda x:x['confidence'])['axis']=='+Y':
                front=(0,1,0);front_evidence='Creator verified canonical front: '+row['job_id']
            bindings.append({'instance_id':iid,'objects':objects,'source_asset_id':row['asset_id'],
                             'front_local':front,'front_object':iid if front else None,'front_evidence':front_evidence,
                             'assembly_id':unit['id'],'measurement_scope':'assembly' if unit['includes'] else 'instance'})
            # Members embedded in one mesh stay unmapped geometrically, never
            # assigned the parent's bbox/front as an individual measurement.
            if iid==unit['id']:
                for member in unit['includes']:
                    bindings.append({'instance_id':member,'objects':[],'representation':'embedded','represented_by':iid,
                                     'assembly_id':unit['id'],'measurement_scope':'unresolved_member'})
            assembly_records.append({'assembly_id':unit['id'],'instance_id':iid,'job_id':row['job_id'],
                                     'creator_delivery_policy':row.get('delivery_policy','legacy'),
                                     'non_blocking_differences':row.get('non_blocking_differences',[]),
                                     'members':[iid,*unit['includes']],'placement':place,'bounds_hypothesis':unit['bounds'],
                                     'candidate_revision':row.get('candidate_revision'),'import_identity':row['_import_identity']})
        validated=validate_bindings(bindings,manifest,state['target_graph'])
        # A deterministic check of ACTUAL evaluated meshes; no image/LLM work.
        # Its evidence is reusable by Verifier when geometry/bindings are unchanged.
        check_folder=candidate.parent/'post_import'
        try:
            from native3d.perception.evidence_cache import mesh_probe
            from native3d.verifier.geometry.measurements import physics_checks
            measured=mesh_probe(service.engine,candidate,check_folder,validated,state['target_graph'],manifest,p.root/'state/probe_cache')
            checks=physics_checks(measured)
            checks['limitations']=list(checks.get('limitations',[]))+['Static sampled evidence; contact/assembly intent requires independent adjudication.']
        except Exception as exc:
            checks={'status':'partial','issues':[],'error':str(exc)[:500],'limitations':['Post-import geometry evidence unavailable; not a clean bill of health.']}
        check_folder.mkdir(parents=True,exist_ok=True);write(check_folder/'report.json',checks)
        check_summary={'status':checks['status'],'issue_count':len(checks['issues']),
                       'report_path':str(check_folder/'report.json'),'visual_verification_run':False}
        from .observations import signature as observation_signature
        check_summary.update(scene_sha256=digest(candidate),bindings_sha256=observation_signature(validated),
                             relations_sha256=observation_signature(state['target_graph'].get('relations',[])),
                             report_sha256=digest(check_folder/'report.json'))
        # State mutation occurs only after execution AND registry validation.
        state['asset_bindings']=validated;state.setdefault('assemblies',{}).update({x['instance_id']:x for x in assembly_records})
        a=p.artifact(check_folder/'report.json',state['version']+1,'deterministic_checks','Post-import evaluated-mesh support/contact evidence')
        state['artifacts'][a['artifact_id']]=a
        a=p.artifact(path,state['version'],'script','Automatic planned assembly import');state['artifacts'][a['artifact_id']]=a
        return service._commit(p,state,candidate,manifest,'import_asset_batch','Import reviewed build-plan assemblies',[],request_key,signature,
                               extra={'imported_instances':instances,'imported_job_ids':[r['job_id'] for _,r in prepared], 'post_import_checks':check_summary,'scene_verified':False})
