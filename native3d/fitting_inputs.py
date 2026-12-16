"""Cached reference observations for camera/light fitting. Never starts inference."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from .storage import read, digest

ALIASES = {'wall_back':'back_wall', 'wall_left':'left_wall', 'wall_right':'right_wall'}

def resolve_inputs(perception_ref, reference_image=None, overrides=None):
    p=Path(perception_ref).resolve(); folder=p if p.is_dir() else p.parent
    override=dict(overrides or {})
    context=read(folder/'reference_geometry.json',{})
    request=read(folder/'geometry3d_request.json',{}).get('reference',{})
    reference=Path(reference_image or folder/'reference.png').resolve()
    checksum=digest(reference)
    expected=override.get('reference_sha256') or context.get('reference_sha256')
    if expected and expected!=checksum: raise ValueError('Reference and perception cache differ')
    geometry=override.get('depth') or context.get('geometry_path') or request.get('geometry_path')
    camera=override.get('camera') or context.get('camera_path') or request.get('camera_path')
    masks=override.get('masks') or read(folder/'reference_mask_bindings.json',{})
    # These are retained explicit instance bindings, never guessed from mask order.
    if not geometry or not masks: raise ValueError('Cached depth/instance masks unavailable; supply retained evidence bindings, no inference was started')
    geometry=Path(geometry).resolve(); geometry_sha=digest(geometry)
    if context.get('geometry_sha256') and not override.get('depth') and context['geometry_sha256']!=geometry_sha:
        raise ValueError('Cached reference geometry changed')
    aliases={**ALIASES,**override.get('instance_aliases',{})}
    masks={aliases.get(k,k):str(Path(v).resolve()) for k,v in masks.items() if v}
    groups=list(masks)
    cam=read(Path(camera),{}) if camera else {}
    with Image.open(reference) as im: size=list(im.size)
    mask_hashes={k:digest(Path(v)) for k,v in masks.items()}
    for v in masks.values():
        with Image.open(v) as im:
            if list(im.size)!=size: raise ValueError('Mask and reference pixel frames differ; provide aligned retained masks')
    return dict(reference=str(reference),reference_sha256=checksum,reference_size=size,
        depth=str(geometry),depth_sha256=geometry_sha,camera=str(camera) if camera else None,
        camera_sha256=digest(Path(camera)) if camera else None,
        cached_fov_deg=cam.get('horizontal_fov_deg'),groups=groups,masks=masks,mask_hashes=mask_hashes,
        instance_aliases=aliases,object_groups=override.get('object_groups',{}),
        anchors=override.get('anchors',[]),light_ids=override.get('light_ids',groups),
        correspondence_note='Retained instance bindings; inspect ambiguity rather than guessing a wall ID')

def prepare_arrays(cfg, out):
    """Keep original RGB untouched; small arrays are numerical probes only."""
    with np.load(cfg['depth']) as g:
        pts=g['points_camera']; valid=g['valid_mask'].astype(bool)
        K=g['K'].copy() if 'K' in g else None
    depth=pts[:,:,2];valid &= np.isfinite(pts).all(2)&(depth>0)
    du=np.roll(pts,-1,axis=1)-np.roll(pts,1,axis=1)
    dv=np.roll(pts,-1,axis=0)-np.roll(pts,1,axis=0)
    normals=np.cross(du,dv);normals/=np.maximum(np.linalg.norm(normals,axis=2,keepdims=True),1e-9)
    normals[np.sum(normals*pts,axis=2)>0]*=-1
    valid[[0,-1],:]=False;valid[:,[0,-1]]=False
    if not cfg.get('cached_fov_deg') and K is not None:
        cfg['cached_fov_deg']=float(np.degrees(2*np.arctan(depth.shape[1]/(2*K[0,0]))))
    for w in (64,128,256):
        h=round(w*cfg['reference_size'][1]/cfg['reference_size'][0]);sz=(w,h)
        ids=np.zeros((h,w),np.int16)
        rows=[(k,np.asarray(Image.open(v).convert('L').resize(sz,Image.Resampling.NEAREST))>127) for k,v in cfg['masks'].items()]
        for k,m in sorted(rows,key=lambda x:-x[1].sum()):ids[m]=cfg['groups'].index(k)+1
        ys=np.minimum(((np.arange(h)+.5)*depth.shape[0]/h).astype(int),depth.shape[0]-1)
        xs=np.minimum(((np.arange(w)+.5)*depth.shape[1]/w).astype(int),depth.shape[1]-1)
        index=(ys[:,None],xs)
        np.savez(out/f'ref_{w}.npz',ids=ids,depth=depth[index],valid=valid[index],
            points=pts[index],normals=normals[index],
            distance=np.array([distance_transform_edt(ids!=i)/w for i in range(1,len(cfg['groups'])+1)]),
            rgb=np.asarray(Image.open(cfg['reference']).convert('RGB').resize(sz,Image.Resampling.LANCZOS))/255.)
