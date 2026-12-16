"""Persist explicit identity, not scene coordinates or fuzzy label matching."""
import json
from copy import deepcopy
from pathlib import Path
from native3d.modeling.scene_contract import VerificationBinding, validate_bindings
from native3d.runtime.storage import read


_GEOMETRY = ('MESH', 'CURVE', 'SURFACE', 'FONT')


def _normalize_member(row):
    """Translate host-only declarations at the boundary, before persisting them."""
    if row['representation'] not in ('alias', 'composite_member'):
        return
    host = row.get('represented_by')
    if not host or host == row['instance_id'] or row.get('assembly_id') not in (None, host):
        raise ValueError('member needs a distinct, consistent represented_by host')
    if row.get('objects') or row.get('root_object'):
        raise ValueError('a member with its own objects needs a geometry binding')
    row.update(representation='embedded', assembly_id=host, measurement_scope='unresolved_member')


def _validate_hosts(rows, objects):
    embedded = [r for r in rows if r['representation'] == 'embedded']
    if not embedded:
        return
    explicit = {r['instance_id']: r for r in rows}
    claimed = {name for r in rows for name in r['objects']}
    tagged = {}
    owners = {}
    for name, obj in objects.items():
        iid = obj.get('instance_id')
        if not iid:
            continue
        if obj.get('native3d_is_root'):
            members = obj.get('native3d_members_json', [])
            if isinstance(members, str):
                try:
                    members = json.loads(members)
                except ValueError:
                    members = []
            if isinstance(members, list):
                for member in members:
                    if isinstance(member, str):
                        owners.setdefault(member, set()).add(iid)
        if name not in claimed:
            tagged.setdefault(iid, []).append(obj)
    for r in embedded:
        iid, host = r['instance_id'], r['represented_by']
        if (iid == host or iid in tagged or owners.get(iid, set()) - {host}
                or r.get('assembly_id') not in (None, host)):
            raise ValueError(f'E_BINDINGS_INPUT: conflicting member identity for {iid}')
        # Ingest merges tagged hosts after explicit bindings. Require the same
        # unique unclaimed root and actual geometry before accepting that host.
        if host in explicit:
            valid = explicit[host]['representation'] == 'geometry'
        else:
            group = tagged.get(host, [])
            valid = (sum(bool(o.get('native3d_is_root')) for o in group) == 1
                     and any(o.get('type') in _GEOMETRY for o in group))
        if not valid:
            raise ValueError(f'E_BINDINGS_INPUT: {iid} needs a unique geometry host: {host}')


def resolve(state, manifest, graph, supplied=None, path=None):
    if supplied is not None and path is not None:raise ValueError('E_BINDINGS_INPUT: use asset_bindings OR asset_bindings_path')
    if path is not None:
        p=Path(path)
        if not p.is_absolute():raise ValueError('E_BINDINGS_INPUT: binding path must be absolute')
        supplied=read(p)
        if isinstance(supplied,dict):
            if supplied.get('base_revision',state.get('binding_revision',0))!=state.get('binding_revision',0):raise ValueError('E_BINDINGS_REVISION')
            supplied=supplied.get('bindings')
    specs=deepcopy(state.get('verification_binding_specs',{}));errors=[]
    if supplied is not None:
        if not isinstance(supplied,list):raise ValueError('E_BINDINGS_INPUT: expected a list')
        seen=set()
        for j,raw in enumerate(supplied):
            try:
                row=VerificationBinding.model_validate(raw).model_dump(mode='json');iid=row['instance_id']
                if iid in seen:raise ValueError('duplicate instance_id in update')
                seen.add(iid)
                if row.pop('remove'):specs.pop(iid,None)
                else:
                    _normalize_member(row)
                    specs[iid]=row
            except ValueError as exc:errors.append(f'row {j}: {exc}')
    objects=manifest['objects'];roots={r.get('root_object') for r in specs.values()}-{None}
    explicit_names={n for r in specs.values() for n in r.get('objects',[])}
    rows=[]
    for iid,spec in specs.items():
        row=deepcopy(spec);root=row.pop('root_object',None);children=row.pop('include_children',True)
        names=set(row.get('objects',[]))
        # Imported packages tag their EMPTY root and every member. An explicit
        # roots-only objects list must not erase that authoritative membership.
        tagged_root=False
        if not root and children and len(names)==1:
            candidate=next(iter(names));obj=objects.get(candidate,{})
            if obj.get('type')=='EMPTY' and obj.get('native3d_is_root') and obj.get('instance_id')==iid:
                root=candidate;tagged_root=True
        if root:
            if root not in objects:errors.append(f'{iid}: root_object missing: {root}')
            else:
                names.add(root)
                if children:
                    pending=[root];visited=set()
                    while pending:
                        parent=pending.pop()
                        if parent in visited:continue
                        visited.add(parent)
                        for name,obj in objects.items():
                            if obj.get('parent')!=parent or name in roots-{root} or name in explicit_names-set(row.get('objects',[])):continue
                            if tagged_root and obj.get('instance_id')!=iid:continue
                            names.add(name);pending.append(name)
        missing=names-objects.keys()
        if missing:errors.append(f'{iid}: missing objects: '+', '.join(sorted(missing)))
        row['objects']=sorted(names)
        if row.get('representation','geometry')=='geometry' and names and not any(objects.get(n,{}).get('type') in _GEOMETRY for n in names):
            errors.append(f'{iid}: E_BINDINGS_ROOT_ONLY: no geometry members; use root_object with include_children or an explicit unresolved representation')
        if row.get('front_local') is not None and not row.get('front_object'):row['front_object']=root
        rows.append(row)
    if errors:raise ValueError('E_BINDINGS_INPUT: '+'; '.join(errors))
    rows=validate_bindings(rows,manifest,graph)
    _validate_hosts(rows, objects)
    return rows,specs
