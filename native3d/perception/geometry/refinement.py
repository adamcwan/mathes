"""Conservative relation refinement of estimates; no scene-specific pose priors."""
from __future__ import annotations
import math
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field
from native3d.verifier.semantic.relations import FACING_TOLERANCE_DEG

class Estimate(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    instance_id:str
    position_xyz:tuple[float,float,float]
    size_wdh:tuple[float,float,float]
    yaw_deg:float|None=0
    confidence:float=Field(default=.5,ge=0,le=1)
    support_class:Literal['gravity','on','hang','inside','float','floor','wall','ceiling']=Field(default='gravity',description='floor/wall/ceiling mean structural surfaces themselves, NEVER furniture supported by them; use on for furniture on a floor.')
    structural_role:Literal['floor','wall','ceiling']|None=None

class Edge(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    subject:str
    relation:str
    target:str
    confidence:float=Field(default=1,ge=0,le=1)
    frame:str='unspecified'
    support_surface:str='unknown'
    support_z:float|None=None
    containment:str='unspecified'
    angular_tolerance_deg:float|None=Field(default=None,ge=0,le=90)

class RefineRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    estimates:list[Estimate]=Field(min_length=1,max_length=400)
    edges:list[Edge]=Field(default_factory=list)
    host_ids:list[str]=Field(default_factory=list)
    walls:list[dict]=Field(default_factory=list,description='Optional explicit wall inner planes: instance_id, point, inward_normal.')
    groups:list[dict]=Field(default_factory=list)
    parents:dict[str,str]=Field(default_factory=dict)
    fixed_ids:list[str]=Field(default_factory=list)
    max_axis_shift_m:float=Field(default=.5,gt=0,le=5)
    max_yaw_change_deg:float=Field(default=180,gt=0,le=180)
    facing_tolerance_deg:float=Field(default=FACING_TOLERANCE_DEG,ge=0,le=90)
    coordinate_frame:Literal['reference_camera_canonical']='reference_camera_canonical'

def refine(**kwargs):
    request=RefineRequest.model_validate(kwargs)
    ids=[r.instance_id for r in request.estimates]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate instance IDs')
    for r in request.estimates:
        if any(v<=0 for v in r.size_wdh):raise ValueError('Dimensions must be positive')
    for edge in request.edges:
        if edge.subject not in ids or edge.target not in ids:raise ValueError('Relation refers to unknown object')
    if not set(request.host_ids).issubset(ids):raise ValueError('Unknown host ID')
    from .relation_refine import solve
    return solve(request)


def legacy_refine(**kwargs):
    """Explicit engineering comparison only; not the normal refinement path."""
    request=RefineRequest.model_validate(kwargs)
    if any(r.yaw_deg is None for r in request.estimates):raise ValueError('Legacy solver requires known yaw')
    from native3d.specialists import legacy_imports
    legacy_imports()
    from tools.perception.bbox_refine import boxes_from_estimates,refine_layout_hierarchical,estimates_from_boxes
    raw=[r.model_dump() for r in request.estimates]
    # Explicit on/inside edges distinguish support relation from structural identity.
    supported={e.subject for e in request.edges if e.relation in ('on','on_top_of','supported_by','inside')}
    classes={r.instance_id:(r.structural_role or ('on' if r.instance_id in supported and r.support_class in ('floor','wall','ceiling') else r.support_class)) for r in request.estimates}
    boxes=boxes_from_estimates(raw,tree_classes=classes)
    from tools.perception.bbox_refine import walls_from_payload
    wall_rows,limitations=wall_planes(request.estimates,request.walls,classes)
    walls=walls_from_payload(wall_rows)
    edges=[]
    aliases={'on_top_of':'on','supported_by':'on','mounted_on':'hang','hangs_on':'hang','hangs_from':'hang'}
    supported_relations={'on','hang','inside','float','against','next_to','left_of','right_of','in_front_of','behind','faces','above','below'}
    for edge in request.edges:
        row=edge.model_dump();rel=aliases.get(edge.relation,edge.relation)
        if rel=='attached_to':
            if edge.target in walls:rel='against'
            else:
                limitations.append('Ambiguous attachment, not projected: '+edge.subject+' -> '+edge.target);continue
        if rel in ('hang','against') and edge.target not in walls:
            limitations.append('Missing reliable wall plane: '+edge.subject+' -> '+edge.target);continue
        if rel not in supported_relations:
            limitations.append('Unsupported relation: '+edge.relation);continue
        row['relation']=rel;edges.append(row)
    # Mounted/attached pairs need wall contact even when the original class was gravity.
    for edge in edges:
        if edge['relation']=='hang':boxes[edge['subject']].support_class='hang'
    refined,energy=refine_layout_hierarchical(boxes,edges=edges,walls=walls,groups=request.groups,host_ids=set(request.host_ids),seed=7)
    result=estimates_from_boxes(refined);lookup={r.instance_id:r for r in request.estimates}
    # Row/column preservation is conservative: never let the optimizer break
    # an already declared row or its visible fronts to improve bbox energy.
    by_id={r['instance_id']:r for r in result}
    for group in request.groups:
        if group.get('kind') not in ('row','column'):continue
        members=[i for i in group.get('members',[]) if i in by_id]
        if len(members)<2:continue
        changed_front=any(abs(by_id[i]['yaw_deg']-lookup[i].yaw_deg)>.1 for i in members)
        if changed_front:
            for iid in members:
                by_id[iid].update(position_xyz=list(lookup[iid].position_xyz),yaw_deg=lookup[iid].yaw_deg)
            limitations.append('Preserved declared row/column after optimizer changed its fronts: '+','.join(members))
    changes=[]
    for row in result:
        original=lookup[row['instance_id']]
        row['confidence']=original.confidence
        changes.append({'instance_id':row['instance_id'],'delta_xyz':[b-a for a,b in zip(original.position_xyz,row['position_xyz'])],
                        'delta_yaw_deg':row['yaw_deg']-original.yaw_deg})
    return {'coordinate_frame':request.coordinate_frame,'frame_note':'Reference camera on +Y looking -Y, image-left +X, Z up; bottom-centre positions, metres and degrees. Convert before applying to arbitrary scene coordinates.',
            'raw_estimates':raw,'refined_estimates':result,'changes':changes,'energy':energy,
            'normalized_support_classes':classes,'wall_planes':wall_rows,'effective_edges':edges,'limitations':limitations,
            'note':'Geometric consistency refinement; confidence is not increased and correctness is not guaranteed. Energy is the optimizer objective before conservative acceptance guards.'}


def wall_planes(estimates,explicit,classes):
    """Inner faces from actual declared structural boxes, no canonical-room fallback."""
    rows={};limitations=[];ids={r.instance_id for r in estimates}
    for row in explicit:
        iid=row.get('instance_id');pt=row.get('point');normal=row.get('inward_normal')
        if iid not in ids or classes.get(iid)!='wall' or not pt or not normal or len(pt)!=3 or len(normal)!=3:
            raise ValueError('Explicit wall needs a structural wall ID and 3D point/normal')
        vals=[float(v) for v in [*pt,*normal]]
        if not all(math.isfinite(v) for v in vals) or math.hypot(*normal[:2])<1e-6 or abs(normal[2])>1e-5:
            raise ValueError('Wall inward normal must be finite, horizontal and nonzero')
        length=math.hypot(*normal[:2]);rows[iid]={'instance_id':iid,'point':list(pt),'inward_normal':[normal[0]/length,normal[1]/length,0.]}
    floors=[r for r in estimates if classes[r.instance_id]=='floor']
    anchors=floors or [r for r in estimates if classes[r.instance_id] not in ('wall','ceiling')]
    for r in estimates:
        if classes[r.instance_id]!='wall' or r.instance_id in rows:continue
        if not anchors:
            limitations.append('Wall interior unknown: '+r.instance_id);continue
        cx=sum(a.position_xyz[0] for a in anchors)/len(anchors);cy=sum(a.position_xyz[1] for a in anchors)/len(anchors)
        if r.yaw_deg is None:
            limitations.append('Wall orientation unknown: '+r.instance_id);continue
        w,d,h=r.size_wdh;theta=math.radians(r.yaw_deg)
        if min(w,d)/max(w,d)>.35:
            limitations.append('Wall thin axis ambiguous: '+r.instance_id);continue
        nx,ny=(math.cos(theta),math.sin(theta)) if w<d else (-math.sin(theta),math.cos(theta))
        toward=(cx-r.position_xyz[0])*nx+(cy-r.position_xyz[1])*ny
        if abs(toward)<1e-5:
            limitations.append('Wall inner side ambiguous: '+r.instance_id);continue
        if toward<0:nx,ny=-nx,-ny
        half=min(w,d)/2
        rows[r.instance_id]={'instance_id':r.instance_id,'point':[r.position_xyz[0]+nx*half,r.position_xyz[1]+ny*half,r.position_xyz[2]+h/2],
                             'inward_normal':[nx,ny,0.]}
    return list(rows.values()),limitations


def request_from_graph(graph):
    """Select known boxes; retain omissions instead of guessing origin/size/yaw."""
    inventory={r['instance_id']:r for r in graph.get('inventory',[])};estimates=[];omitted=[]
    for row in graph.get('estimated_layout',[]):
        if any(row.get(k) is None for k in ('position_xyz','size_wdh')):
            omitted.append(row['instance_id']);continue
        item=inventory.get(row['instance_id'],{});category=item.get('category','').lower()
        structural=category if category in ('floor','wall','ceiling') and item.get('role')=='shell' else None
        estimates.append({k:row[k] for k in ('instance_id','position_xyz','size_wdh','yaw_deg','confidence')})
        support=row.get('support_class','gravity')
        if support in ('floor','wall','ceiling') and not structural:
            support='on' if any(e['subject']==row['instance_id'] and e['relation'] in ('on','supported_by','on_top_of') for e in graph.get('relations',[])) else 'gravity'
        estimates[-1].update(support_class=support,structural_role=structural)
    ids={r['instance_id'] for r in estimates}
    edges=[{k:e[k] for k in ('subject','relation','target','confidence','frame','support_surface','support_z','containment') if k in e} for e in graph.get('relations',[])
           if e['subject'] in ids and e['target'] in ids and e.get('confidence',1)>=.5]
    parents={i:inventory[i]['parent_id'] for i in ids if inventory.get(i,{}).get('parent_id') in ids}
    return {'estimates':estimates,'edges':edges,'groups':graph.get('layout_groups',[]),'parents':parents,
            'host_ids':[i for i in ids if inventory.get(i,{}).get('role')=='host'],
            'coordinate_frame':graph.get('coordinate_frame','reference_camera_canonical')},omitted
