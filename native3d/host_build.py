"""Small bpy library for native construction. No service, LLM or provider calls.

Run inside Blender after adding the NativeAgent3D project to sys.path.
"""
import hashlib,json,math,re,time
from pathlib import Path


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def _vector(value,name):
    if not isinstance(value,(list,tuple)) or len(value)!=3 or any(not math.isfinite(float(x)) for x in value):
        raise ValueError('Invalid '+name)
    return tuple(float(x) for x in value)


def tag_instance(objects,instance_id,*,source_asset_id=None,members=None,front_local=None,front_evidence='',structural_role=None):
    """Tag actual membership; names alone never imply reference identity."""
    import bpy
    objects=[objects] if isinstance(objects,bpy.types.Object) else list(objects)
    if not objects or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',instance_id):raise ValueError('Invalid instance ID/membership')
    if front_local is not None and (not front_evidence or sum(x*x for x in _vector(front_local,'front_local'))<1e-12):
        raise ValueError('Semantic front needs a nonzero direction and evidence')
    for i,o in enumerate(objects):
        existing=o.get('native3d_instance_id')
        if existing and existing!=instance_id:raise ValueError('E_INSTANCE_MEMBERSHIP_CONFLICT')
    root=objects[0]
    # Retagging after a pose edit must not erase Creator provenance or assembly
    # membership. Explicit '' / [] still clears those fields when requested.
    if source_asset_id is None:source_asset_id=root.get('native3d_source_asset_id') or ''
    if members is None:members=json.loads(root.get('native3d_members_json') or '[]')
    for i,o in enumerate(objects):
        o['native3d_instance_id']=instance_id;o['native3d_is_root']=(i==0)
        o['native3d_source_asset_id']=source_asset_id or ''
        if structural_role:o['ca3d_structural_role']=structural_role
    root['native3d_members_json']=json.dumps(members or [])
    if front_local is not None:
        root['native3d_front_local']=list(front_local);root['native3d_front_evidence']=front_evidence
    return root


from .host_refinement import (
    inspect_asset_geometry, extract_asset_components, cut_asset_region,
    repair_asset_surface, prepare_decomposition_source,
)


def enroll_refined_decomposition(root,asset_index,index_path):
    """Enroll the exact reviewed revision before continuing with other edits."""
    from .host_decomposition import enroll
    return bool(enroll(root,asset_index,index_path))


def get_ready_decompositions(index_path):
    from native3d.host_decomposition import get_ready_decompositions as ready
    return ready(index_path)


def apply_ready_decompositions(index_path,instance_ids=None):
    from native3d.host_decomposition import apply_ready_decompositions as apply
    return apply(index_path,instance_ids)


def import_assets(asset_index,instances,*,decomposition_index=None):
    """Import explicit placements atomically in memory; caller owns scene saving.

    instances: asset_id, instance_id, position_xyz, exactly one of yaw_deg or
    facing_xyz; optional target_size_wdh, fit_mode=uniform_width|axis_wdh,
    anchor=assembly_bottom_center|host. Never adopts a Perception transform.
    """
    import bpy
    from mathutils import Matrix,Vector
    index=json.loads(Path(asset_index).read_text(encoding='utf-8'))
    if index.get('schema_version')!='native3d_asset_package.v1':
        raise ValueError(
            "Unsupported asset index (expected schema_version='native3d_asset_package.v1'). "
            "Pass asset_package.index_path from the await_asset_batch receipt, not library/index.json."
        )
    assets={a['asset_id']:a for a in index['assets']}
    if not instances or len({x['instance_id'] for x in instances})!=len(instances):raise ValueError('Duplicate/empty instances')
    prepared=[]
    for item in instances:
        a=assets[item['asset_id']];iid=item['instance_id']
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',iid):raise ValueError('Invalid instance ID')
        if a.get('quality_status')!='keep' or sha256(a['blend_path'])!=a['sha256']:raise ValueError('E_ASSET_PACKAGE_CHANGED_OR_UNQUALIFIED')
        pos=_vector(item.get('position_xyz'),'position_xyz')
        if ('yaw_deg' in item)==('facing_xyz' in item):raise ValueError('Choose yaw_deg OR facing_xyz')
        if 'facing_xyz' in item:
            if a.get('front_axis')!='+Y':raise ValueError('E_FRONT_UNKNOWN: choose yaw based on preview instead')
            f=_vector(item['facing_xyz'],'facing_xyz')
            if abs(f[2])>1e-6 or math.hypot(f[0],f[1])<1e-6:raise ValueError('Facing must be a nonzero horizontal vector')
            yaw=math.atan2(-f[0],f[1])
        else:
            yaw=math.radians(float(item['yaw_deg']))
            if not math.isfinite(yaw):raise ValueError('Invalid yaw')
        scale=(1.,1.,1.);mode=item.get('fit_mode','uniform_width')
        if mode not in ('uniform_width','axis_wdh'):raise ValueError('Invalid fit_mode')
        if item.get('target_size_wdh') is not None:
            size=_vector(item['target_size_wdh'],'target_size_wdh');actual=_vector(a['size_wdh'],'measured dimensions')
            if min(*size,*actual)<=0:raise ValueError('Positive dimensions required')
            scale=(size[0]/actual[0],)*3 if mode=='uniform_width' else tuple(size[i]/actual[i] for i in range(3))
        anchor=item.get('anchor','assembly_bottom_center')
        if anchor not in ('host','assembly_bottom_center'):raise ValueError('Unknown anchor')
        offset=a.get('host_anchor_local') if anchor=='host' else [0,0,0]
        if offset is None:raise ValueError('E_HOST_ANCHOR_UNKNOWN: only assembly bottom center is measured')
        matrix=Matrix.Translation(Vector(pos))@Matrix.Rotation(yaw,4,'Z')@Matrix.Diagonal((*scale,1.))@Matrix.Translation(-Vector(offset))
        signature=hashlib.sha256(json.dumps([a['sha256'],item],sort_keys=True).encode()).hexdigest()
        matches=[o for o in bpy.context.scene.objects if o.get('native3d_instance_id')==iid and o.get('native3d_is_root')]
        if len(matches)>1:raise ValueError('E_INSTANCE_TAG_CONFLICT')
        existing=matches[0] if matches else None
        if existing and existing.get('native3d_import_signature')!=signature:raise ValueError('E_INSTANCE_ALREADY_EXISTS: edit the existing root explicitly')
        if not existing and any(o.name==iid or o.get('native3d_instance_id')==iid for o in bpy.context.scene.objects):raise ValueError('E_INSTANCE_NAME_OR_TAG_CONFLICT')
        prepared.append((item,a,iid,matrix,signature,existing))
    kinds=('objects','collections','meshes','curves','materials','images','node_groups','armatures','actions','cameras','lights')
    before={k:set(getattr(bpy.data,k)) for k in kinds};result=[]
    try:
        for item,a,iid,matrix,signature,existing in prepared:
            if existing:
                result.append({'instance_id':iid,'root_object':existing.name,'replayed':True});continue
            prior=set(bpy.data.objects)
            with bpy.data.libraries.load(a['blend_path'],link=False) as (source,data):
                if a['collection'] not in source.collections:raise ValueError('E_PACKAGE_COLLECTION_MISSING')
                data.collections=[a['collection']]
            collection=data.collections[0];bpy.context.scene.collection.children.link(collection)
            members=list(collection.all_objects)
            # Blender may suffix datablock names when another prototype is present.
            root=next((o for o in members if o.parent not in members and o.type=='EMPTY'),None)
            if root is None or any(o.type=='MESH' and o not in members for o in set(bpy.data.objects)-prior):raise ValueError('E_PACKAGE_ROOT_INVALID')
            root.name=iid;collection.name='ASSET__'+iid;root.matrix_world=matrix
            front=[0,1,0] if a.get('front_axis')=='+Y' and a.get('semantic_front_evidence') else None
            tag_instance([root]+[o for o in members if o!=root],iid,source_asset_id=a['asset_id'],members=a.get('members',[]),
                front_local=front,front_evidence=json.dumps(a.get('semantic_front_evidence')) if front else '')
            root['native3d_import_signature']=signature;root['native3d_asset_sha256']=a['sha256']
            root['native3d_asset_version']=str(a.get('version') or '')
            bpy.context.view_layer.update()
            if decomposition_index is not None:
                from native3d.host_decomposition import enroll
                enroll(root,asset_index,decomposition_index)
            result.append({'instance_id':iid,'root_object':root.name,'replayed':False})
        return result
    except BaseException:
        for kind in kinds:
            container=getattr(bpy.data,kind)
            for item in set(container)-before[kind]:container.remove(item,do_unlink=True)
        raise


def save_scene(path,*,intent='',addresses_issue_ids=None,repair_attempts=None):
    """Save and journal actual repairs; no verification or API.

    mechanism_v2 records accept motivation, mechanism, actual_operation, structured
    steps/parameters with units, preserve, attempt_id and execution_status. Record
    executed facts, not advice or self-assessed success. Reuse an ID only when
    resubmitting the same execution. Legacy issue_ids/method stays compatible.
    Execution receipt references are optional: ingestion binds the saved journal
    automatically. Singular execution_ref or plural execution_refs are accepted.
    """
    import bpy
    from native3d.advisor.experience.history import clean_attempts
    attempts,warnings=clean_attempts(repair_attempts)
    linked=list(dict.fromkeys(list(addresses_issue_ids or [])+[i for r in attempts for i in r['issue_ids']]))
    path=Path(path).resolve();path.parent.mkdir(parents=True,exist_ok=True)
    parent_file=str(Path(bpy.data.filepath).resolve()) if bpy.data.filepath else None
    bpy.context.scene['native3d_change_meta']=json.dumps({'intent':intent,'addresses_issue_ids':linked,'repair_attempts':attempts})
    binding_audit=None
    try:
        from native3d.host_helpers import audit_bindings
        binding_audit=audit_bindings(include_hidden=False)['summary']
        if not binding_audit['ok']:
            print(
                f"[BINDING_AUDIT] unmapped={binding_audit['unmapped_count']} "
                f"(parent_inheritable={binding_audit['parent_inheritable_count']}, "
                f"orphan={binding_audit['orphan_mesh_count']}) "
                f"empty_roots={binding_audit['empty_roots_count']} "
                f"nested={binding_audit['nested_conflicts_count']}",
                flush=True,
            )
    except Exception:
        binding_audit=None
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    receipt={'scene_path':str(path),'sha256':sha256(path),'saved_at':time.time(),'intent':intent,
             'addresses_issue_ids':linked,'scene_verified':False}
    if binding_audit is not None:receipt['binding_audit']=binding_audit
    if parent_file:receipt['parent_scene_path']=parent_file
    if attempts:receipt['repair_attempts']=attempts
    if warnings:receipt['metadata_warnings']=warnings
    line=json.dumps(receipt)+'\n'
    with path.with_suffix('.native3d.jsonl').open('a',encoding='utf-8') as f:f.write(line)
    with (path.parent/'native3d_repair_journal.jsonl').open('a',encoding='utf-8') as f:f.write(line)
    return receipt
