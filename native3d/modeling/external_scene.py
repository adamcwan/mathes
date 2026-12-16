"""Native file snapshots and tag-based identity, never a scene-writing planner."""
from copy import deepcopy
import hashlib,json,shutil,uuid
from collections import deque
from pathlib import Path
from native3d.runtime.storage import read,write,digest,locked
from .scene_contract import validate_bindings
from native3d.verifier.reporting.issue_protocol import fingerprint
from native3d.advisor import memory


def _json(value,default):
    try:return json.loads(value) if isinstance(value,str) else value if value is not None else default
    except (ValueError,TypeError):return default


def bindings_from_tags(manifest,graph,excluded_objects=None):
    """No fuzzy name matching and no inherited member measurements."""
    objects={n:o for n,o in manifest['objects'].items() if n not in (excluded_objects or set())};known={n['instance_id'] for n in graph.get('inventory',[])}
    groups={};warnings=[];rows=[];used=set()
    for name,obj in objects.items():
        iid=obj.get('instance_id')
        if iid:groups.setdefault(iid,[]).append(name)
    for iid,names in groups.items():
        roots=[n for n in names if objects[n].get('native3d_is_root')]
        if len(roots)!=1:
            warnings.append({'instance_id':iid,'reason':'missing_or_conflicting_root_tag','objects':names})
            continue
        root=roots[0];obj=objects[root];members=_json(obj.get('native3d_members_json'),[])
        front=_json(obj.get('native3d_front_local'),None);evidence=obj.get('native3d_front_evidence') or ''
        row={'instance_id':iid,'objects':names,'source_asset_id':obj.get('native3d_source_asset_id'),
             'structural_role':obj.get('structural_role'),'target_status':'matched' if iid in known else 'uncertain',
             'measurement_scope':'assembly' if members else 'instance','assembly_id':iid if members else None}
        if front is not None and evidence:row.update(front_local=front,front_object=root,front_evidence=evidence)
        if front is not None and not evidence:warnings.append({'instance_id':iid,'reason':'front_without_evidence_ignored'})
        rows.append(row);used.update(names)
        for member in members:
            if member==iid or member in groups:
                warnings.append({'instance_id':member,'reason':'embedded_member_conflicts_with_real_instance'});continue
            if any(r['instance_id']==member for r in rows):
                warnings.append({'instance_id':member,'reason':'embedded_member_has_multiple_hosts'})
                for row in rows:
                    if row['instance_id']==member:row.update(representation='unresolved',represented_by=None)
                continue
            rows.append({'instance_id':member,'objects':[],'representation':'embedded','represented_by':iid,
                'assembly_id':iid,'measurement_scope':'unresolved_member',
                'target_status':'matched' if member in known else 'uncertain'})
    # Unlabelled geometry remains observable; it is never matched to a reference name.
    untagged={n for n,o in objects.items() if o.get('type') in ('MESH','CURVE','SURFACE','FONT') and n not in used}
    unknown={}
    for name in sorted(untagged):
        root=name;seen=set()
        while objects.get(root,{}).get('parent') and root not in seen:
            seen.add(root);root=objects[root]['parent']
        unknown.setdefault(root,[]).append(name)
    for root,names in unknown.items():
        iid='unmapped_'+hashlib.sha256(root.encode()).hexdigest()[:14]
        rows.append({'instance_id':iid,'objects':names,'target_status':'uncertain'})
        warnings.append({'instance_id':iid,'reason':'unmapped_geometry','objects':names})
    return validate_bindings(rows,manifest,graph),warnings


def _remove_relations(rows, selectors):
    """Match predicate identity, never incidental confidence/notes/defaults."""
    from native3d.perception.contracts import Relation
    def predicate(value):return 'faces' if value in ('faces','facing') else value
    def key(row):return (row['subject'],predicate(row['relation']),row['target'],row.get('frame','unspecified'))
    removed=set();seen=set()
    for raw in selectors:
        if not isinstance(raw,dict):raise ValueError('E_TARGET_PATCH_RELATION: removal must be an object')
        # Selectors need no evidence confidence. This validation-only default
        # is never inserted into the graph or used to score a relation.
        Relation.model_validate({'confidence':0,**raw})
        has_frame='frame' in raw
        identity=(raw['subject'],predicate(raw['relation']),raw['target'],raw.get('frame') if has_frame else None)
        if identity in seen:continue
        seen.add(identity)
        matches={key(r) for r in rows if key(r)[:3]==identity[:3] and (not has_frame or key(r)[3]==identity[3])}
        if not matches:raise ValueError('E_TARGET_PATCH_NO_MATCH: relation removal matched zero relations: '+str(identity))
        if len(matches)>1:raise ValueError('E_TARGET_PATCH_AMBIGUOUS: specify frame for relation removal: '+str(identity[:3]))
        removed.update(matches)
    return [r for r in rows if key(r) not in removed]


def _target(source,overrides,patch_summary=None):
    graph=deepcopy(source)
    # Suggestions must never become metric target truth for numerical checks.
    for key in ('estimated_layout','estimates','camera','scene','raw_estimates','refine'):
        graph.pop(key,None)
    # Preserve domain/applicability, never estimated room dimensions or poses.
    # Dropping all scene metadata made outdoor ground-only checks require walls.
    scene=source.get('scene') or {};domain={}
    if scene.get('scene_type') in ('indoor','outdoor','partial'):domain['scene_type']=scene['scene_type']
    if isinstance(scene.get('has_ceiling'),bool):domain['has_ceiling']=scene['has_ceiling']
    if domain:graph['scene']=domain
    graph.setdefault('inventory',[]);graph.setdefault('relations',[])
    if overrides:
        allowed={'base_sha256','inventory_upsert','inventory_remove','relations_add','relations_remove','count_constraints','reason'}
        if set(overrides)-allowed:raise ValueError('E_TARGET_PATCH_FIELDS: target patches cannot write actual scene/layout')
        if not overrides.get('reason'):raise ValueError('Target correction needs a reference-evidence reason')
        removed=set(overrides.get('inventory_remove',[]))
        inventory={x['instance_id']:x for x in graph['inventory'] if x['instance_id'] not in removed}
        from native3d.perception.contracts import InventoryItem,Relation,CountConstraint
        for node in overrides.get('inventory_upsert',[]):
            if set(node)-set(InventoryItem.model_fields):raise ValueError('E_TARGET_PATCH_FIELDS: inventory cannot contain actual layout')
            combined={**inventory.get(node['instance_id'],{}),**node}
            combined.setdefault('category',combined.get('label','unknown'))
            inventory[node['instance_id']]=InventoryItem.model_validate(combined).model_dump(mode='json')
        graph['inventory']=list(inventory.values())
        before_relations=len(graph['relations'])
        graph['relations']=_remove_relations(graph['relations'],overrides.get('relations_remove',[]))
        explicit_removed=before_relations-len(graph['relations'])
        graph['relations']=[r for r in graph['relations'] if not removed.intersection((r['subject'],r['target']))]
        before_added=len(graph['relations'])
        added=[Relation.model_validate(r).model_dump(mode='json') for r in overrides.get('relations_add',[])]
        graph['relations']+= [r for r in added if r not in graph['relations']]
        if patch_summary is not None:patch_summary.update(relation_removals=explicit_removed,
            relation_additions=len(graph['relations'])-before_added,inventory_removals=len(removed))
        if 'count_constraints' in overrides:
            graph['count_constraints']=[CountConstraint.model_validate(r).model_dump(mode='json') for r in overrides['count_constraints']]
    ids=[n['instance_id'] for n in graph['inventory']]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate reference instance ID')
    if any(r['subject'] not in ids or r['target'] not in ids for r in graph['relations']):raise ValueError('Unknown reference relation endpoint')
    if any(set(c['instance_ids'])-set(ids) for c in graph.get('count_constraints',[])):
        raise ValueError('E_TARGET_COUNT_SCOPE: update affected count_constraints explicitly')
    return graph


def ingest(service,run_id,scene_path,perception_ref=None,target_overrides_path=None,addresses_issue_ids=None,asset_bindings=None,asset_bindings_path=None):
    p=service.paths(run_id)
    with locked(p.lock):
        state=service._load(p)
        scene_path=scene_path or state.get('external_scene',{}).get('path')
    source=Path(scene_path or '').resolve()
    if not scene_path or not source.is_file() or source.suffix.lower()!='.blend':raise ValueError('E_SCENE_PATH_REQUIRED: provide an existing absolute blend path')
    if not Path(scene_path).is_absolute():raise ValueError('scene_path must be absolute')
    if source==p.scene.resolve() or p.root/'checkpoints' in source.parents:raise ValueError('E_SCENE_PATH_INTERNAL: use your own working blend file')
    from .shared_snapshots import current,inspector_fingerprint
    from native3d.runtime.storage import write_if_changed
    from contextlib import nullcontext
    session=current();publish=write_if_changed if session else write
    initial_revision=(state['version'],state.get('graph_version',0),state.get('binding_revision',0))
    with session.span('source_guard_before',path=str(source),bytes=source.stat().st_size) if session else nullcontext():
        before=digest(source)
    parallel=getattr(service.specialists,'config',{}).get('verification',{}).get('pipeline')=='parallel_v1'
    inspector=fingerprint([inspector_fingerprint(),parallel,type(service.engine).__name__]) if session else None
    previous_capture=state.get('external_scene',{})
    # Identical .blend bytes in a different directory can resolve //textures to
    # different files. Reuse across source paths only for a known packed copy.
    same_source=bool(previous_capture.get('path') and source==Path(previous_capture['path']).resolve())
    packed_copy=not previous_capture.get('dependencies') and state['manifest'].get('snapshot_transport')=='exact_byte_copy_all_dependencies_embedded'
    def dependencies_current(rows):
        try:return all(digest(Path(x['path']))==x['sha256'] for x in rows)
        except OSError:return False
    reused=bool(session and (same_source or packed_copy) and before==previous_capture.get('sha256') and
                inspector==previous_capture.get('snapshot_inspector') and
                dependencies_current(previous_capture.get('dependencies',[])))
    if reused:
        frozen=p.checkpoint(state['version'])
        session.validate(frozen,state['scene_sha256'],state['version'],state['manifest'])
        manifest=deepcopy(state['manifest'])
        session.reuses.append({'stage':'capture','scene_version':state['version'],'reason':'source_and_dependencies_unchanged'})
    else:
        folder=p.root/'scratch'/('external_'+uuid.uuid4().hex);folder.mkdir(parents=True)
        frozen=folder/'scene.blend'
        with session.span('capture',source=str(source),target=str(frozen)) if session else nullcontext():
            if hasattr(service.engine,'snapshot_external'):
                manifest=service.engine.snapshot_external(source,frozen,fast=True,mesh_cache_root=getattr(service.specialists,'config',{}).get('mesh_cache',{}).get('root')) if parallel and hasattr(service.engine,'inspect_fast') else service.engine.snapshot_external(source,frozen)
            else:
                shutil.copy2(source,frozen)
                manifest=service.engine.inspect_fast(frozen) if parallel and hasattr(service.engine,'inspect_fast') else service.engine.inspect(frozen)
                if digest(frozen)!=before:raise ValueError('E_INSPECT_MUTATED_SNAPSHOT')
    with session.span('source_guard_after',path=str(source),bytes=source.stat().st_size) if session else nullcontext():
        if digest(source)!=before:raise ValueError('E_SCENE_CHANGED_DURING_SNAPSHOT')
    if session and not dependencies_current(manifest.get('external_dependencies',[])):
        raise ValueError('E_DEPENDENCY_CHANGED_DURING_SNAPSHOT')
    with locked(p.lock):
        state=service._load(p)
        if session and initial_revision!=(state['version'],state.get('graph_version',0),state.get('binding_revision',0)):
            raise ValueError('E_STALE_CAPTURE: scene/context changed during capture; snapshot was not published')
        service._check_scene(p,state)
        ref=perception_ref or state.get('perception_source',{}).get('path')
        raw={};base_hash=None
        if ref:
            if not Path(ref).is_absolute():raise ValueError('perception_ref must be absolute')
            base_hash=digest(Path(ref));raw=read(Path(ref))
            from native3d.perception.contracts import adapt
            raw=adapt(raw)
            declared=raw.get('reference_sha256') or (read(Path(ref).parent/'session.json',{}).get('snapshot') or {}).get('reference_sha256')
            if raw.get('stale') and declared!=digest(Path(state['reference_image'])):raise ValueError('E_PERCEPTION_REFERENCE_STALE')
            if declared and declared!=digest(Path(state['reference_image'])):
                raise ValueError('E_PERCEPTION_REFERENCE_IMAGE_MISMATCH')
            publish(p.root/'state/reference_hypotheses'/(base_hash+'.json'),raw)
        same_base=base_hash==state.get('perception_source',{}).get('sha256')
        patch_path=target_overrides_path if target_overrides_path is not None else state.get('target_patch_path') if same_base else None
        if patch_path and not Path(patch_path).is_absolute():raise ValueError('target_overrides_path must be absolute')
        patch=read(Path(patch_path)) if patch_path else None
        if patch and patch.get('base_sha256')!=base_hash:raise ValueError('E_TARGET_PATCH_BASE_CHANGED')
        patch_summary={}
        graph=_target(raw,patch,patch_summary)
        from native3d.verifier.semantic.bindings import resolve
        explicit,specs=resolve(state,manifest,graph,asset_bindings,asset_bindings_path)
        from native3d.modeling.construction import mapping_preflight
        state['dhs_identity_preflight']=mapping_preflight(graph,manifest,explicit,specs)
        excluded={n for r in explicit for n in r['objects']}
        automatic,limitations=bindings_from_tags(manifest,graph,excluded)
        ids={r['instance_id'] for r in explicit}
        bindings=validate_bindings(explicit+[r for r in automatic if r['instance_id'] not in ids],manifest,graph)
        limitations=[r for r in limitations if r['instance_id'] not in ids]
        if specs!=state.get('verification_binding_specs',{}):state['binding_revision']=state.get('binding_revision',0)+1
        state['verification_binding_specs']=specs
        graph_changed=fingerprint(graph)!=fingerprint(state.get('target_graph') or {})
        if graph_changed:
            state['target_graph']=graph;state['graph_version']=state.get('graph_version',0)+1
            state.update(latest_verified=None,latest_full_verified=None)
            memory.invalidate(state,{},full=True)
            write(p.root/'state/reference_targets'/f'{state["graph_version"]:06d}.json',graph)
            write(p.root/'state'/f'target_graph_v{state["graph_version"]:04d}.json',graph)
        state['perception_source']={'path':str(ref) if ref else None,'sha256':base_hash,'layout_role':'suggestion_only'}
        state['target_patch_path']=str(patch_path) if patch_path else None
        bindings_changed=bindings!=state.get('asset_bindings',[]);state['asset_bindings']=bindings
        previous=state.get('external_scene',{})
        cfg=getattr(service.specialists,'config',{}).get('verification',{})
        assumed=cfg.get('registration_policy')=='assume_established_v1'
        state['external_scene']={'path':str(source),'sha256':before,'mapping_limitations':limitations,
            'dependencies':manifest.get('external_dependencies',[]),
            'reference_hypothesis':{'path':str(ref),'sha256':base_hash} if ref else None,
            'target_patch':{'path':str(patch_path),'sha256':digest(Path(patch_path))} if patch_path else None,
            'target_patch_summary':patch_summary if patch_path else None,
            'reference_target_available':bool(ref),'geometry_registration':'established' if assumed else 'unestablished',
            'registration_source':'assumed_default' if assumed else 'unestablished','metric_accuracy_verified':False}
        state['external_scene']['reference_target_status']=raw.get('status','unknown') if ref else 'unavailable'
        state['external_scene']['perception_scene_stale']=bool(raw.get('stale'))
        if session:state['external_scene']['snapshot_inspector']=inspector
        state['external_change']=False
        if before!=previous.get('sha256') or state['external_scene']['dependencies']!=previous.get('dependencies',[]) or bindings_changed or (session and inspector!=previous.get('snapshot_inspector')):
            ids=list(addresses_issue_ids or [])
            journal=source.with_suffix('.native3d.jsonl')
            shared_journal=source.parent/'native3d_repair_journal.jsonl'
            def _load_journal(jpath):
                if not jpath.is_file():return []
                with jpath.open(encoding='utf-8') as stream:lines=list(deque(stream,maxlen=2000))
                return [r for r in (_json(s,{}) for s in lines) if isinstance(r,dict) and isinstance(r.get('sha256'),str)]
            saved=_load_journal(shared_journal)
            local_saved=_load_journal(journal)
            if saved:
                seen_keys={(r.get('sha256'),r.get('saved_at'),json.dumps(r.get('repair_attempts',[]),sort_keys=True)) for r in saved}
                for r in local_saved:
                    k=(r.get('sha256'),r.get('saved_at'),json.dumps(r.get('repair_attempts',[]),sort_keys=True))
                    if k not in seen_keys:saved.append(r);seen_keys.add(k)
                saved.sort(key=lambda r:float(r.get('saved_at') or 0))
                journal_source=str(shared_journal)
            else:
                saved=local_saved;journal_source=str(journal)
                prev_sha=previous.get('sha256')
                if prev_sha and not any(r.get('sha256')==prev_sha for r in saved):
                    sibling_rows=[]
                    for sp in sorted(source.parent.glob('*.native3d.jsonl')):
                        sibling_rows.extend(_load_journal(sp))
                    if any(r.get('sha256')==prev_sha for r in sibling_rows):
                        dedup={}
                        for r in sorted(sibling_rows,key=lambda x:float(x.get('saved_at') or 0)):
                            k=(r.get('sha256'),r.get('saved_at'),json.dumps(r.get('repair_attempts',[]),sort_keys=True))
                            dedup.setdefault(k,r)
                        saved=list(dedup.values())
                        journal_source=str(source.parent/'*.native3d.jsonl')
            records=[]
            if saved:
                end=max((i+1 for i,x in enumerate(saved) if x.get('sha256')==before),default=0)
                begin=max((i+1 for i,x in enumerate(saved[:end]) if x.get('sha256')==previous.get('sha256')),default=0)
                records=saved[begin:end]
                ids=list(dict.fromkeys(ids+[i for record in records for i in record.get('addresses_issue_ids',[])]))
            journal_path=p.root/'state/native_saves'/(before+'.json')
            if records:write(journal_path,{'records':records,'intermediate_snapshots_retained':False,'source_journal':journal_source})
            payload={'kind':'external_snapshot','scene_sha256':before,'graph_version':state.get('graph_version',0),'bindings':bindings}
            key='external_'+fingerprint(payload)
            # A real return to older bytes is a new observation, not an edit replay.
            key+='_'+str(state['version'])
            service._commit(p,state,frozen,manifest,'external_snapshot',
                'Observe native Blender file; intermediate edits may be unrecorded',ids,key,fingerprint(payload),
                extra={'bindings_changed':bindings_changed,'external_scene_path':str(source),
                       **({'native_save_record_path':str(journal_path)} if session and records else {})})
            if records and not session:
                state['events'][-1]['native_save_record_path']=str(journal_path)
                service._save(p,state)
        else:service._save(p,state)
        return state['version']


def freshness(state):
    external=state.get('external_scene')
    if not external:return True
    try:return digest(Path(external['path']))==external['sha256'] and all(digest(Path(x['path']))==x['sha256'] for x in
        [*external.get('dependencies',[]),*[v for v in (external.get('reference_hypothesis'),external.get('target_patch')) if v]])
    except OSError:return False


def export_scene(service,run_id,summary,scene_path=None):
    """Export is permitted independently of quality; never invent a pass."""
    if scene_path:ingest(service,run_id,scene_path)
    p=service.paths(run_id)
    with locked(p.lock):
        state=service._load(p)
        if not state.get('external_scene'):raise ValueError('E_SCENE_PATH_REQUIRED')
        if not freshness(state):raise ValueError('E_EXPORT_STALE: submit scene_path to snapshot the current file')
        service._check_scene(p,state)
        path=p.root/'exports'/f'scene_v{state["version"]:06d}.blend';shutil.copy2(p.checkpoint(state['version']),path)
        from native3d.runtime.transport.delivery import snapshot_receipt
        report=state['reports'][-1] if state['reports'] else {}
        snapshot=snapshot_receipt(p,state,report,path)
        current=snapshot.get('last_review',{}).get('applies_to_export',False)
        verified=current and state.get('latest_full_verified')==state['version']
        limitations=list(report.get('limitations',[])) if current else []
        if report and not current:
            limitations.append('The last review is not current. Its open issues are historical. Final edits have no independent outcome.')
        result=service._card(p,state,summary=summary,quality_status='fully_verified' if verified else 'not_fully_verified',
            verification_status=snapshot['verification_status'],unresolved_issues=[x for x in state['issues'].values() if x['status'] not in ('resolved','dismissed')],
            coverage={k:{'status':v.get('status'),'issue_count':len(v.get('issues',[]))} for k,v in report.get('branches',{}).items()} if current else {},
            limitations=limitations,artifacts=[p.artifact(path,state['version'],'export')])
        result['delivery_snapshot']=snapshot
        if result['delivery_snapshot'].get('image_path'):
            result['artifacts'].append(p.artifact(result['delivery_snapshot']['image_path'],state['version'],'image','Current verification snapshot; see delivery_snapshot receipt'))
        write(p.root/'exports/report.json',result);return result
