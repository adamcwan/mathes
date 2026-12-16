import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from native3d.fitting_inputs import resolve_inputs, prepare_arrays
from native3d.scene_fitting import _lighting_validation
from native3d.storage import digest
from native3d.delivery import project

def evidence(tmp_path):
    Image.new('RGB',(32,32),'gray').save(tmp_path/'reference.png')
    Image.new('L',(32,32),255).save(tmp_path/'mask.png')
    y,x=np.mgrid[:32,:32];pts=np.stack([x/32,y/32,np.ones_like(x)],-1)
    np.savez(tmp_path/'geometry.npz',points_camera=pts,valid_mask=np.ones((32,32),bool),K=np.array([[32,0,16],[0,32,16],[0,0,1]]))
    (tmp_path/'reference_geometry.json').write_text(json.dumps({'reference_sha256':digest(tmp_path/'reference.png'),'geometry_path':str(tmp_path/'geometry.npz'),'geometry_sha256':digest(tmp_path/'geometry.npz')}))
    (tmp_path/'reference_mask_bindings.json').write_text(json.dumps({'wall_left':str(tmp_path/'mask.png')}))
    return tmp_path

def test_reference_identity_and_pixel_frames(tmp_path):
    evidence(tmp_path);cfg=resolve_inputs(tmp_path)
    assert cfg['groups']==['left_wall']
    Image.new('RGB',(32,32),'white').save(tmp_path/'reference.png')
    with pytest.raises(ValueError,match='Reference and perception'):resolve_inputs(tmp_path)

def test_misaligned_mask_is_not_silently_stretched(tmp_path):
    evidence(tmp_path);Image.new('L',(16,32),255).save(tmp_path/'mask.png')
    with pytest.raises(ValueError,match='pixel frames'):resolve_inputs(tmp_path)

def test_numerical_probe_preserves_reference(tmp_path):
    evidence(tmp_path);cfg=resolve_inputs(tmp_path);before=digest(tmp_path/'reference.png')
    prepare_arrays(cfg,tmp_path)
    assert digest(tmp_path/'reference.png')==before
    with np.load(tmp_path/'ref_64.npz') as a:
        assert a['points'].shape==(64,64,3) and a['ids'].max()==1
    assert 50<cfg['cached_fov_deg']<60

def test_actual_light_holdout_is_measured_not_predicted(tmp_path):
    np.savez(tmp_path/'ref_256.npz',rgb=np.ones((4,4,3))*.5)
    (tmp_path/'light_tiles.json').write_text(json.dumps([{'yy':[1],'xx':[1],'split':False,'target':[.5]*3},{'yy':[2],'xx':[2],'split':True,'target':[.5]*3}]))
    Image.new('RGB',(4,4),(128,128,128)).save(tmp_path/'camera_fit.png')
    Image.new('RGB',(4,4),(220,220,220)).save(tmp_path/'camera_light_fit.png')
    r=_lighting_validation(tmp_path)
    assert r['after']['holdout_rgb_mae']>r['before']['holdout_rgb_mae']+.3

def test_public_card_retains_tradeoffs_and_patch_without_hash_dump():
    data={'run_root':'x','status':'tradeoff','metrics':{'regressions':['chair']},'patch_path':'p','output_hashes':{'large':'hash'}}
    r=project(data,operation='fit_camera')
    assert r['metrics']==data['metrics'] and r['patch_path']=='p' and 'output_hashes' not in r
