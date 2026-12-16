"""Typed camera requests. Resolve once on the target; reuse exactly for both snapshots."""
from __future__ import annotations
import math
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

Vector = tuple[float, float, float]

class CameraBase(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    purpose: str = ''

class ExistingCamera(CameraBase):
    mode: Literal['existing']
    camera_id: str

class OrbitCamera(CameraBase):
    mode: Literal['orbit']
    target_id: str
    azimuth: float = 0
    elevation: float = Field(default=25, gt=-90, lt=90)
    distance: float = Field(gt=0)
    lens_mm: float = Field(default=50, gt=0)

class ExactCamera(CameraBase):
    mode: Literal['exact']
    position: Vector
    look_at: Vector
    up: Vector = (0, 0, 1)
    projection: Literal['perspective','orthographic'] = 'perspective'
    lens_mm: float = Field(default=50, gt=0)
    ortho_scale: float = Field(default=5, gt=0)

    @model_validator(mode='after')
    def nondegenerate(self):
        d = [b-a for a,b in zip(self.position,self.look_at)]
        cross = [d[1]*self.up[2]-d[2]*self.up[1], d[2]*self.up[0]-d[0]*self.up[2], d[0]*self.up[1]-d[1]*self.up[0]]
        if sum(x*x for x in cross) < 1e-16:
            raise ValueError('Camera direction and up must be nonzero and not parallel')
        return self

CameraRequest = Annotated[ExistingCamera | OrbitCamera | ExactCamera, Field(discriminator='mode')]
adapter = TypeAdapter(list[CameraRequest])


def validate_requests(views, max_views=3):
    if not 0 <= max_views <= 3: raise ValueError('max_views must be between 0 and 3')
    values = adapter.validate_python(views or [])
    if len(values) > max_views: raise ValueError('Requested views exceed diagnostic budget')
    return [v.model_dump() for v in values]


def resolve(request, manifest):
    mode = request['mode']
    if mode == 'existing':
        camera = manifest.get('cameras', {}).get(request['camera_id'])
        if camera is None: raise ValueError(f"Unknown camera: {request['camera_id']}")
        return dict(camera, purpose=request.get('purpose',''))
    if mode == 'exact':
        return dict(request)
    obj = manifest.get('logical_assets', {}).get(request['target_id']) or manifest.get('objects', {}).get(request['target_id'])
    if obj is None: raise ValueError(f"Unknown orbit target: {request['target_id']}")
    center = obj['center']
    a,e = math.radians(request['azimuth']), math.radians(request['elevation'])
    r = request['distance']
    offset = [r*math.cos(e)*math.cos(a),r*math.cos(e)*math.sin(a),r*math.sin(e)]
    return ExactCamera(mode='exact', position=tuple(c+v for c,v in zip(center,offset)),
                       look_at=tuple(center), lens_mm=request['lens_mm'],
                       purpose=request.get('purpose','')).model_dump()
