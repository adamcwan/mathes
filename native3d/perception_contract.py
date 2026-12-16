"""Complete scene layout contract shared by tool schema, validation and host context."""
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field,model_validator

class Strict(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)

class InventoryItem(Strict):
    instance_id:str=Field(min_length=1)
    label:str=Field(min_length=1)
    category:str
    role:Literal['host','child','shell']='host'
    importance:Literal['primary','secondary','background']='secondary'
    parent_id:str|None=None
    visual_notes:str=''
    visibility:Literal['visible','partly_occluded','inferred']='visible'
    reference_bbox_xyxy:tuple[float,float,float,float]|None=Field(default=None,description='Optional normalized [0,1] image bbox; null if not localized.')

    @model_validator(mode='after')
    def localized_box(self):
        box=self.reference_bbox_xyxy
        if box and (not all(0<=v<=1 for v in box) or box[2]<=box[0] or box[3]<=box[1]):raise ValueError('Reference bbox must be positive normalized xyxy')
        return self

class Relation(Strict):
    subject:str
    relation:str
    target:str
    confidence:float=Field(ge=0,le=1)
    notes:str=''
    frame:Literal['unspecified','camera_depth','horizontal_camera','object_front','world_horizontal']='unspecified'
    containment:Literal['unspecified','full','center']='unspecified'
    support_surface:Literal['host_top','explicit_plane','unknown']='unknown'
    support_z:float|None=None


class CountConstraint(Strict):
    constraint_id:str=Field(min_length=1)
    instance_ids:list[str]=Field(min_length=1)
    expected_count:int=Field(ge=0)
    mode:Literal['exact','visible']='exact'
    evidence:str=Field(min_length=1)

    @model_validator(mode='after')
    def unique_scope(self):
        if len(set(self.instance_ids))!=len(self.instance_ids):raise ValueError('Count scope has duplicate instances')
        return self

class LayoutEstimate(Strict):
    instance_id:str
    position_xyz:tuple[float,float,float]|None
    size_wdh:tuple[float,float,float]|None
    yaw_deg:float|None
    confidence:float=Field(ge=0,le=1)
    source:Literal['vlm_estimate','vlm_refined']='vlm_estimate'
    support_class:Literal['gravity','on','hang','inside','float','floor','wall','ceiling']='gravity'
    notes:str=''

    @model_validator(mode='after')
    def dimensions(self):
        if self.size_wdh is not None and any(v<=0 for v in self.size_wdh):raise ValueError('Dimensions must be positive')
        return self

class CameraEstimate(Strict):
    projection:Literal['perspective','orthographic','unknown']
    position_xyz:tuple[float,float,float]|None
    look_at:tuple[float,float,float]|None
    focal_length_mm:float|None=Field(default=None,gt=0)
    confidence:float=Field(ge=0,le=1)
    notes:str

class SceneStructure(Strict):
    scene_type:Literal['indoor','outdoor','partial','unknown']
    shell_layout:Literal['none','back_only','corner','three_walls','other','unknown']
    has_ceiling:bool|None
    room_size_wdh:tuple[float,float,float]|None
    scale_assumption:str
    notes:str=''

    @model_validator(mode='after')
    def dimensions(self):
        if self.room_size_wdh is not None and any(v<=0 for v in self.room_size_wdh):raise ValueError('Room dimensions must be positive')
        return self

class Coverage(Strict):
    inventory_complete:bool
    omitted_regions:list[str]
    notes:str=''

class RefinementReview(Strict):
    selection:Literal['refined','original','mixed','unavailable']
    reason:str=Field(min_length=1)
    refine_job_id:str|None=None
    inspected_bev:bool=False

class ScenePerception(Strict):
    status:Literal['completed','partial']
    summary:str
    scope:Literal['scene','local']
    coordinate_frame:Literal['reference_camera_canonical']
    units:Literal['metres_degrees']='metres_degrees'
    inventory:list[InventoryItem]
    relations:list[Relation]
    estimated_layout:list[LayoutEstimate]
    camera:CameraEstimate
    scene:SceneStructure
    coverage:Coverage
    uncertainties:list[str]
    refinement_review:RefinementReview|None=None
    layout_groups:list[dict]=Field(default_factory=list)
    count_constraints:list[CountConstraint]=Field(default_factory=list)
    geometry_review:dict=Field(default_factory=dict)

    @model_validator(mode='after')
    def coherent(self):
        ids=[i.instance_id for i in self.inventory]
        layout=[i.instance_id for i in self.estimated_layout]
        if len(ids)!=len(set(ids)) or len(layout)!=len(set(layout)):raise ValueError('Duplicate object IDs')
        if set(ids)!=set(layout):raise ValueError('Every inventoried object needs exactly one layout row; use null for unknown pose/size')
        for item in self.inventory:
            if item.parent_id is not None and (item.parent_id not in ids or item.parent_id==item.instance_id):raise ValueError('Invalid parent reference')
        parents={i.instance_id:i.parent_id for i in self.inventory}
        for iid in ids:
            seen=set();cur=iid
            while cur is not None:
                if cur in seen:raise ValueError('Cyclic support hierarchy')
                seen.add(cur);cur=parents.get(cur)
        for edge in self.relations:
            if edge.subject not in ids or edge.target not in ids or edge.subject==edge.target:raise ValueError('Invalid scene relation endpoints')
        if self.status=='completed' and (not self.coverage.inventory_complete or self.coverage.omitted_regions):
            raise ValueError('Incomplete inventory coverage must be reported as partial')
        return self


def validate_result(raw,task,refinements):
    model=ScenePerception.model_validate(raw)
    if model.scope!=task.get('scope','scene'):raise ValueError('Perception response scope differs from requested scope')
    if model.scope=='local' and not task.get('targets'):raise ValueError('Local perception requires explicit target IDs')
    refined_ids={r['instance_id'] for call in refinements for r in call['refined_estimates']}
    for row in model.estimated_layout:
        if row.source=='vlm_refined' and row.instance_id not in refined_ids:raise ValueError('Claimed refinement has no actual tool evidence')
    data=model.model_dump(mode='json')
    data['refinement_history']=refinements
    adopted=[r for r in model.estimated_layout if r.source=='vlm_refined']
    for row in adopted:
        candidates=[r for c in refinements for r in c['refined_estimates'] if r['instance_id']==row.instance_id]
        if not any(row.position_xyz is not None and all(abs(a-b)<1e-3 for a,b in zip(row.position_xyz,c['position_xyz'])) for c in candidates):
            raise ValueError('Claimed refinement differs from executed position; use vlm_estimate for revised hypotheses')
    data['refinement_status']='applied' if adopted else ('rejected' if refinements else 'not_requested')
    # Retain a read-only alias for older host scripts; the rich contract is canonical.
    data['estimates']=data['estimated_layout']
    return data
