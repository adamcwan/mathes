"""Versioned semantic identities and compact, model-facing scene facts."""
from __future__ import annotations
import hashlib
import json
import re
from collections import Counter
import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class AssetBinding(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    instance_id: str = Field(min_length=1)
    objects: list[str] = Field(default_factory=list)
    source_asset_id: str | None = None
    structural_role: str | None = None
    front_world: tuple[float, float, float] | None = None
    front_local: tuple[float, float, float] | None = None
    front_object: str | None = None
    front_evidence: str = ''
    confidence: float = Field(default=1, ge=0, le=1)
    target_status: str = 'matched'
    representation: str = 'geometry'
    represented_by: str | None = None
    assembly_id: str | None = None
    measurement_scope: str = 'instance'


class VerificationBinding(AssetBinding):
    """Optional first-call identity declaration; never edits the input blend."""
    root_object: str | None = None
    include_children: bool = True
    remove: bool = False


def validate_bindings(bindings, manifest, graph):
    rows = [AssetBinding.model_validate(x).model_dump(mode='json') for x in bindings]
    known = {x['instance_id'] for x in graph.get('inventory', [])}
    used = set(); ids = set()
    for row in rows:
        if row['instance_id'] in ids: raise ValueError('Duplicate asset instance')
        if known and row['instance_id'] not in known and row['target_status'] not in ('extra','uncertain'): raise ValueError('Instance is absent from target graph; explicitly mark extra/uncertain')
        ids.add(row['instance_id'])
        if not row['objects'] and row['representation'] not in ('embedded','unresolved'):raise ValueError('Geometry binding needs actual object membership')
        if row['representation']=='embedded' and not row['represented_by']:raise ValueError('Embedded concept needs represented_by')
        for name in row['objects']:
            if name not in manifest['objects']: raise ValueError('Unknown Blender object: '+name)
            if name in used: raise ValueError('Object assigned to multiple assets: '+name)
            used.add(name)
        if row['front_world'] is not None:
            if np.linalg.norm(row['front_world']) < 1e-8 or not row['front_evidence']:
                raise ValueError('A semantic front needs a nonzero direction and evidence')
        if row['front_local'] is not None:
            if row['front_object'] not in row['objects'] or not row['front_evidence'] or np.linalg.norm(row['front_local'])<1e-8:
                raise ValueError('A local semantic front needs a member anchor object, nonzero direction and evidence')
        elif row['front_world'] is not None and row['objects']:
            anchor=row['front_object'] or row['objects'][0]
            if anchor not in row['objects']:raise ValueError('Semantic front anchor must be an asset member')
            matrix=manifest['objects'][anchor].get('matrix_world')
            if matrix is not None:
                local=np.linalg.solve(np.asarray(matrix)[:3,:3],row['front_world'])
                row.update(front_local=(local/np.linalg.norm(local)).tolist(),front_object=anchor)
    return rows


def current_front(row,manifest):
    if row.get('front_local') is not None:
        matrix=manifest['objects'].get(row.get('front_object'),{}).get('matrix_world')
        if matrix is None:return None
        direction=np.asarray(matrix)[:3,:3]@row['front_local'];norm=np.linalg.norm(direction)
        return (direction/norm).tolist() if norm>1e-8 else None
    return row.get('front_world')


def asset_facts(manifest, bindings):
    result = {}
    for row in bindings:
        objects = [manifest['objects'][n] for n in row['objects'] if n in manifest['objects']]
        boxes = [o for o in objects if o.get('type') in ('MESH','CURVE','SURFACE','FONT') and o.get('visible',True)]
        if not boxes: continue
        lo=np.min([o['bbox_min'] for o in boxes],axis=0);hi=np.max([o['bbox_max'] for o in boxes],axis=0)
        result[row['instance_id']] = {**row,'front_world':current_front(row,manifest),'bbox_min':lo.tolist(),'bbox_max':hi.tolist(),
            'center':((lo+hi)/2).tolist(),'bottom_center':[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,float(lo[2])],
            'dimensions':(hi-lo).tolist(),'part_count':len(boxes)}
    return result


def compact_manifest(manifest, bindings=None, targets=None, max_chars=16000):
    """Never inject material graphs or per-vertex data into an LLM task."""
    objects=manifest.get('objects',{}); targets=set(targets or [])
    assets=asset_facts(manifest,bindings or [])
    rows=assets
    if not assets:
        rows={}
        for name,o in objects.items():
            if o.get('type') in ('LIGHT','CAMERA'):continue
            root=name;seen=set()
            while objects.get(root,{}).get('parent') and root not in seen:
                seen.add(root);root=objects[root]['parent']
            root=re.sub(r'\.\d{3,}$','',root)
            row=rows.setdefault(root,{'type':'unregistered_group','part_count':0,'bbox_min':o['bbox_min'],'bbox_max':o['bbox_max']})
            row['part_count']+=1
            row['bbox_min']=np.minimum(row['bbox_min'],o['bbox_min']).tolist();row['bbox_max']=np.maximum(row['bbox_max'],o['bbox_max']).tolist()
    if targets: rows={k:v for k,v in rows.items() if k in targets}
    out={'object_count':len(objects),'types':dict(Counter(o.get('type','unknown') for o in objects.values())),
         'active_camera':manifest.get('active_camera'),'cameras':manifest.get('cameras',{}),
         'assets':{},'omitted_count':0,'note':'Read full manifest through artifact index; names are not proof of semantic identity.'}
    for key,row in rows.items():
        # Detailed part membership is an indexed artifact, not repeated in prompts.
        row={k:v for k,v in row.items() if k!='objects'}
        out['assets'][key]=row
        if len(json.dumps(out,ensure_ascii=False))>max_chars:
            del out['assets'][key];break
    out['omitted_count']=len(rows)-len(out['assets'])
    return out


def stable_issue(kind, objects, identity=''):
    return 'I'+hashlib.sha256(json.dumps([kind,sorted(objects),identity],ensure_ascii=False).encode()).hexdigest()[:14]


def finding(kind, objects, description, evidence_ids, confidence=.8, severity='major', identity='', **extra):
    return {'issue_id':stable_issue(kind,objects,identity),'kind':kind,'objects':objects,'description':description,
            'evidence_ids':evidence_ids,'confidence':confidence,'severity':severity,'status':'open',**extra}
