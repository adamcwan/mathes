"""Reviewed build units and deterministic assembly placement; no model calls.

Ported conceptually from 1019 assets/import_scale.py and asset_pipeline.py.
Unlike the old size-only union, the assembly bottom-centre offset is retained.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
import re
from pathlib import Path
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal
from native3d.runtime.storage import read, write, locked


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


class Instance(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    instance_id: str
    position_xyz: tuple[float, float, float] | None = None
    yaw_deg: float | None = None


class BuildUnit(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    route: Literal['creator', 'procedural', 'reuse']
    description: str = ''
    includes: list[str] = Field(default_factory=list)
    excludes: list[str] = Field(default_factory=list)
    reuse_of: str | None = None
    instances: list[Instance] = Field(default_factory=list)
    group_size_wdh: tuple[float, float, float] | None = None
    fit_mode: Literal['uniform_width', 'axis_wdh'] = 'uniform_width'
    reference_image_uri: str | None = None
    reason: str = ''
    generation_revision: int = Field(default=1, ge=1)


class BuildPlan(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    units: list[BuildUnit] = Field(min_length=1, max_length=80)
    scene_from_reference: list[list[float]] = Field(description='Explicit rigid transform; identity only when scene uses the reference frame.')
    auto_import: bool = True


def assembly_bounds(layouts, host_id, includes):
    """Oriented member boxes expressed in host coordinates, bottom-centre origin."""
    missing = [i for i in [host_id, *includes] if i not in layouts or
               layouts[i].get('position_xyz') is None or layouts[i].get('size_wdh') is None]
    if missing:
        raise ValueError('E_LAYOUT_REQUIRED: ' + ', '.join(missing))
    host = layouts[host_id]; origin = np.asarray(host['position_xyz'], dtype=float)
    angle = math.radians(float(host.get('yaw_deg') or 0))
    rot = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    points = []
    for iid in [host_id, *includes]:
        row = layouts[iid]; size = np.asarray(row['size_wdh'], dtype=float); pos = np.asarray(row['position_xyz'], dtype=float)
        if size.shape != (3,) or pos.shape != (3,) or not np.isfinite([*size, *pos]).all() or (size <= 0).any():
            raise ValueError('Invalid positive layout: ' + iid)
        yaw = math.radians(float(row.get('yaw_deg') or 0))
        r = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        for x in (-size[0]/2, size[0]/2):
            for y in (-size[1]/2, size[1]/2):
                for z in (0, size[2]): points.append(rot.T @ (pos + r @ [x, y, z] - origin))
    lo = np.min(points, axis=0); hi = np.max(points, axis=0)
    offset = np.array([(lo[0]+hi[0])/2, (lo[1]+hi[1])/2, lo[2]])
    return {'min_local': lo.tolist(), 'max_local': hi.tolist(), 'size_wdh': (hi-lo).tolist(),
            'bottom_center_local': offset.tolist(), 'bottom_center_reference': (origin + rot @ offset).tolist(),
            'members': [host_id, *includes], 'source': 'reviewed_layout_hypothesis_not_measurement'}


def graph_slice(graph, ids):
    return {'inventory': [x for x in graph.get('inventory', []) if x['instance_id'] in ids],
            'layout': [x for x in graph.get('estimated_layout', graph.get('estimates', [])) if x['instance_id'] in ids],
            'relations': [x for x in graph.get('relations', []) if x['subject'] in ids or x['target'] in ids]}


class BuildPlans:
    def __init__(self, service): self.service = service

    def path(self, p, plan_id):
        if not re.fullmatch(r'P[0-9a-f]{24}', plan_id): raise ValueError('Invalid build plan ID')
        return p.root/'state/build_plans'/(plan_id+'.json')

    def set(self, run_id, graph_version, plan, idempotency_key):
        model = BuildPlan.model_validate(plan); normalized = model.model_dump(mode='json')
        matrix = np.asarray(model.scene_from_reference, dtype=float)
        if matrix.shape != (4,4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0,0,0,1]) or not np.allclose(matrix[:3,:3].T@matrix[:3,:3], np.eye(3), atol=1e-6) or np.linalg.det(matrix[:3,:3]) < .999:
            raise ValueError('scene_from_reference must be a right-handed rigid 4x4 transform')
        if not idempotency_key: raise ValueError('idempotency_key required')
        p = self.service.paths(run_id)
        with locked(p.lock):
            state = self.service._load(p); self.service._check_scene(p, state)
            pid = 'P'+fingerprint([run_id, idempotency_key])[:24]; path = self.path(p, pid)
            signature = fingerprint([graph_version, normalized]); existing = read(path)
            if existing:
                if existing['signature'] != signature: raise ValueError('Build plan idempotency key reused with different specification')
                return self.card(existing)
            if state.get('graph_version') != graph_version: raise ValueError('E_STALE_GRAPH')
            graph = state.get('target_graph') or {}; inventory = {x['instance_id']: x for x in graph.get('inventory', [])}
            layouts = {x['instance_id']: x for x in graph.get('estimated_layout', graph.get('estimates', []))}
            owners = {}; resolved = []; unit_ids = {u.id for u in model.units}
            if len(unit_ids) != len(model.units): raise ValueError('Duplicate build unit ID')
            for u in model.units:
                if len(set(u.includes)) != len(u.includes) or set(u.includes)&set(u.excludes) or u.id in u.includes: raise ValueError('Invalid includes/excludes')
                instances = u.instances or [Instance(instance_id=u.id)]
                if instances[0].instance_id != u.id: raise ValueError('First instance_id must equal build unit id')
                for iid in [x.instance_id for x in instances]+u.includes:
                    if iid not in inventory: raise ValueError('Unknown graph instance: '+iid)
                    if iid in owners: raise ValueError('E_OWNERSHIP_CONFLICT: '+iid)
                    owners[iid] = u.id
                if any(i not in inventory for i in u.excludes): raise ValueError('Unknown excluded graph instance')
                if u.route == 'reuse' and (u.reuse_of not in unit_ids or u.reuse_of == u.id): raise ValueError('Invalid reuse_of')
                if u.route == 'procedural':
                    resolved.append({**u.model_dump(mode='json'), 'instances': [x.model_dump(mode='json') for x in instances]}); continue
                bounds = assembly_bounds(layouts, u.id, u.includes)
                if u.group_size_wdh:
                    if any(x <= 0 for x in u.group_size_wdh): raise ValueError('Positive group_size_wdh required')
                    bounds['size_wdh'] = list(u.group_size_wdh); bounds['size_source'] = 'explicit_group_override'
                placements = []
                for instance in instances:
                    row = layouts.get(instance.instance_id, {})
                    pos = instance.position_xyz if instance.position_xyz is not None else row.get('position_xyz')
                    yaw = instance.yaw_deg if instance.yaw_deg is not None else row.get('yaw_deg')
                    if pos is None or yaw is None: raise ValueError('E_LAYOUT_REQUIRED: '+instance.instance_id)
                    a = math.radians(float(yaw)); r = np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])
                    centre = np.asarray(pos) + r @ np.asarray(bounds['bottom_center_local'])
                    rotation = matrix[:3,:3]@r
                    if not np.allclose(rotation[2], [0,0,1], atol=1e-6): raise ValueError('Placement currently requires Z-up yaw-only scene transform')
                    placements.append({'instance_id':instance.instance_id, 'location':(matrix[:3,:3]@centre+matrix[:3,3]).tolist(),
                                       'rotation_euler':[0,0,math.atan2(rotation[1,0],rotation[0,0])]})
                resolved.append({**u.model_dump(mode='json'), 'bounds': bounds, 'placements': placements})
            for u in model.units:
                if u.route == 'reuse' and next(x for x in model.units if x.id == u.reuse_of).route != 'creator':
                    raise ValueError('Reuse must refer directly to a creator unit')
            relevant = set(owners)
            generated={iid for iid,owner in owners.items() if next(u for u in model.units if u.id==owner).route!='procedural'}
            supports = {e['target'] for e in graph.get('relations', []) if e['subject'] in generated and
                        e['relation'] in ('on','supported_by','on_top_of','against','mounted_on','hang','hangs_from') and e['target'] not in generated}
            relevant |= supports
            record = {'schema_version':'build_plan.v1','plan_id':pid,'signature':signature,'graph_version':graph_version,
                      'plan':normalized,'resolved_units':resolved,'owners':owners,'related_ids':sorted(relevant),
                      'graph_fingerprint':fingerprint(graph_slice(graph,relevant)), 'support_ids':sorted(supports),
                      'anchor_fingerprints':self.service._anchor_fingerprints(state,supports),
                      'manifest_path':str(path),'auto_import':model.auto_import,
                      'reference_image':state.get('reference_image'),
                      'reference_inputs':graph_slice(graph,relevant)}
            write(path, record); state['build_plan_id']=pid
            a=p.artifact(path,state['version'],'build_plan');state['artifacts'][a['artifact_id']]=a;self.service._save(p,state)
            return self.card(record)

    def card(self, record):
        return {'plan_id':record['plan_id'],'graph_version':record['graph_version'], 'manifest_path':record['manifest_path'],
                'unit_count':len(record['resolved_units']), 'creator_units':[x['id'] for x in record['resolved_units'] if x['route']=='creator'],
                'auto_import':record['auto_import'], 'next':'create_asset_batch(plan_id=..., idempotency_key=...) once; build only procedural-owned units meanwhile.'}

    def check(self, state, record):
        if fingerprint(graph_slice(state.get('target_graph',{}),set(record['related_ids']))) != record['graph_fingerprint']:
            raise ValueError('E_PLAN_DEPENDENCY_CHANGED: reviewed layout/content/relations changed; retain candidates and update placement, do not regenerate')
        current = self.service._anchor_fingerprints(state,record['support_ids'])
        for iid, expected in record['anchor_fingerprints'].items():
            if current.get(iid) != expected: raise ValueError('E_PLAN_ANCHOR_CHANGED: '+iid)
        # A support not built at planning time is allowed only if its measured
        # extent contains the declared support point. It is never silently snapped.
        from .scene_contract import asset_facts
        facts=asset_facts(state['manifest'],state.get('asset_bindings',[]))
        layouts={x['instance_id']:x for x in state.get('target_graph',{}).get('estimated_layout',[])}
        mat=np.asarray(record['plan']['scene_from_reference'])
        for iid in record['support_ids']:
            if iid in record['anchor_fingerprints']: continue
            fact=facts.get(iid); row=layouts.get(iid)
            if not fact or not row or row.get('position_xyz') is None: raise ValueError('E_PLAN_SUPPORT_UNREGISTERED: '+iid)
            point=mat[:3,:3]@np.asarray(row['position_xyz'])+mat[:3,3]
            if np.any(point < np.asarray(fact['bbox_min'])-.1) or np.any(point > np.asarray(fact['bbox_max'])+.1):
                raise ValueError('E_PLAN_ANCHOR_CHANGED: '+iid)

    def specs(self, record):
        result=[]
        for u in record['resolved_units']:
            if u['route'] != 'creator': continue
            description=u['description'] or u['id']
            related=[x for x in record['reference_inputs']['inventory'] if x['instance_id'] in [u['id'],*u['includes']]]
            poses=[x for x in record['reference_inputs']['layout'] if x['instance_id'] in [u['id'],*u['includes']]]
            description+='\nGenerate one assembly. Include logical members: '+', '.join([u['id'],*u['includes']])+'.'
            description+='\nReference observations: '+json.dumps(related,ensure_ascii=False)
            description+='\nApproximate member layout (do not turn hidden/uncertain estimates into invented details): '+json.dumps(poses,ensure_ascii=False)
            if u['excludes']: description+=' Exclude separately built members: '+', '.join(u['excludes'])+'.'
            ref=u.get('reference_image_uri') or record.get('reference_image')
            from native3d.runtime.storage import digest
            reference_identity=digest(Path(ref)) if ref and Path(ref).is_file() else ref
            # World placement/target scale are not a reason to pay for a new mesh.
            generation_key=fingerprint([u['id'],u['description'],u['includes'],u['excludes'],reference_identity,u['generation_revision']])
            result.append({'asset_id':u['id']+'_'+generation_key[:8], 'description':description,
                           'size_wdh':u['bounds']['size_wdh'], 'idempotency_key':'planned_'+generation_key[:32],
                           'reference_image_uri':u.get('reference_image_uri') or record.get('reference_image'), 'required_parts':['whole_asset'],
                           'strategy':'3d_gen'})
        if not result: raise ValueError('Plan has no Creator units')
        return result

    def auto_import(self, run_id, batch_id, result):
        """Only called at explicit await handoff, never from worker refresh."""
        from .assembly_import import commit_planned_batch
        return commit_planned_batch(self.service,run_id,batch_id,result)
