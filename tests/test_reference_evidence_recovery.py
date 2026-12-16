"""Actual camera I/O and fallback reconstruction; no GPU/API test substitutes."""
from copy import deepcopy
from pathlib import Path
import os

import numpy as np
import pytest
from PIL import Image

from native3d import reference_bricks as rb
from native3d.storage import read, write, digest


def fixture(tmp_path):
    rb.modules()
    from pipeline.camera_fit import reference_camera
    folder=tmp_path/'run';evidence=folder/'inference/evidence';evidence.mkdir(parents=True)
    image=folder/'reference.png';Image.new('RGB',(40,40),'gray').save(image)
    yy,xx=np.indices((40,40));points=np.stack([(xx-20)/10,(yy-20)/10,np.full((40,40),4)],-1).astype(float)
    floor=yy>=20;points[floor,1]=1.;points[floor,2]=2+yy[floor]/20
    left=(yy<20)&(xx<20);points[left,0]=-2.;points[left,2]=2+xx[left]/20
    geometry=evidence/'moge2_geometry.npz'
    np.savez(geometry,points_camera=points,valid_mask=np.ones((40,40),bool),K=np.diag([30.,30.,1.]))
    masks=[]
    for label,role,mask in [('wood floor','floor',floor),('left wall','wall',left),('right wall','wall',(yy<20)&~left)]:
        path=evidence/(role+str(len(masks))+'.png');Image.fromarray((mask*255).astype('uint8')).save(path)
        masks.append({'label':label,'surface_role':role,'mask_path':str(path)})
    raw=[{k:v for k,v in m.items() if k!='surface_role'} for m in masks]
    write(evidence/'results.json',{'results':[{'masks':raw}]})
    write(folder/'perception.json',{'assets':{},'scene_graph':[],'layout':{}})
    camera=reference_camera(image,geometry,masks,tmp_path/'fitted')
    private={'image':str(image),'reference_sha256':digest(image),'geometry':str(geometry),
             'geometry_provider':'moge2','candidates':dict(enumerate(masks)),'camera':camera}
    return folder,private


def test_long_camera_output_uses_safe_directory_and_writes_real_preview(tmp_path,monkeypatch):
    if os.name!='nt':pytest.skip('Windows MAX_PATH regression')
    folder,private=fixture(tmp_path)
    from pipeline.camera_fit import reference_camera
    monkeypatch.setenv('NATIVE3D_PERCEPTION_CACHE_ROOT',str(tmp_path/'short'))
    out=tmp_path/('nested_'*15)/('nested_'*15)
    camera=reference_camera(private['image'],private['geometry'],list(private['candidates'].values()),out)
    assert len(camera['planes'])==3 and camera['frame']
    assert len(camera['evidence_path'])<260 and Path(camera['evidence_path']).is_file()
    assert read(Path(camera['cache_path']))['input_signature']==camera['input_signature']
    with Image.open(camera['evidence_path']) as preview:assert preview.size==(40,40)


@pytest.mark.parametrize('retained_legacy_bundle',[False,True])
def test_fallback_reuses_typed_camera_without_refit_or_inference(tmp_path,monkeypatch,retained_legacy_bundle):
    folder,private=fixture(tmp_path)
    if retained_legacy_bundle:
        bundle=folder/'chain/selected/evidence';write(bundle/'bundle_private.json',private)
        write(folder/'perception_evidence.json',{'reference_sha256':private['reference_sha256'],
              'candidate_overlay_path':str(bundle/'candidates.jpg')})
    else:
        rb.publish_geometry_context(folder,private)
    from pipeline import camera_fit
    def forbidden(*a,**k):raise AssertionError('Validated camera must not refit or rerun providers')
    monkeypatch.setattr(camera_fit,'fit_plane',forbidden)
    monkeypatch.setattr(rb.subprocess,'run',forbidden)
    result=rb.prepare(folder/'perception.json',{'geometry_provider':'moge2'},run_sam=False)
    assert result['reference_context']['status']=='validated'
    assert len(result['camera_evidence']['planes'])==3
    assert result['camera_evidence']['delivery']['reused_context']
    assert result['request']['reference']['camera_path']==private['camera']['cache_path']


@pytest.mark.parametrize('changed',['reference','geometry','mask'])
def test_stale_context_is_not_reused(tmp_path,changed):
    folder,private=fixture(tmp_path);rb.publish_geometry_context(folder,private)
    if changed=='reference':Image.new('RGB',(40,40),'red').save(private['image'])
    elif changed=='mask':Image.new('L',(40,40),0).save(private['candidates'][0]['mask_path'])
    else:
        with np.load(private['geometry']) as old:arrays={k:old[k] for k in old.files}
        arrays['points_camera']=arrays['points_camera']+.1;np.savez(private['geometry'],**arrays)
    result=rb.prepare(folder/'perception.json',{'geometry_provider':'moge2','allow_auto_geometry':False},run_sam=False)
    assert result['reference_context']['status']=='rejected'
    assert not result['camera_evidence']['frame']
    assert not result['camera_evidence']['delivery'].get('reused_context')


def test_surface_role_change_invalidates_camera_cache(tmp_path):
    folder,private=fixture(tmp_path)
    from pipeline.camera_fit import reference_camera
    rows=deepcopy(list(private['candidates'].values()));rows[0]['surface_role']='object'
    result=reference_camera(private['image'],private['geometry'],rows,tmp_path/'fitted',reuse=private['camera']['cache_path'])
    assert not result['frame'] and len(result['planes'])==2
    assert not result['delivery'].get('reused_context')


def test_missing_cached_preview_is_regenerated(tmp_path):
    folder,private=fixture(tmp_path);Path(private['camera']['evidence_path']).unlink()
    rb.publish_geometry_context(folder,private)
    result=rb.prepare(folder/'perception.json',{'geometry_provider':'moge2','allow_auto_geometry':False},run_sam=False)
    assert len(result['camera_evidence']['planes'])==3
    assert Path(result['camera_evidence']['evidence_path']).is_file()
    assert not result['camera_evidence']['delivery'].get('reused_context')
