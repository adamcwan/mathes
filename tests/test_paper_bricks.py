"""Synthetic, network-free checks of the Perception ports and optional consumers."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import time

import numpy as np
from PIL import Image
import pytest

from native3d import brick_geometry as g
from native3d import creator_routes as creator
from native3d import verifier_routes as verifier
from native3d.brick_chain import complete_paper, validate_paper, resolve_recommended_chain, PlanError
from native3d.brick_inference import Providers, compatible_box
from native3d.chain_plan import InvalidRoute
from native3d.paper_trace import macro_plan
from native3d.perception_bricks import run
from native3d.storage import digest, read, write


@pytest.mark.parametrize('task,names',[
    ('localization','get_bbox'),
    ('segmentation_boxes','get_bbox get_mask'),
    ('segmentation_text','get_mask'),
    ('camera','get_camera'),
    ('asset_depth','get_depth get_bbox get_mask sample_depth'),
    ('asset_points','get_point_map get_bbox get_mask sample_points'),
    ('bounds_from_depth','get_depth get_bbox get_mask sample_depth camera_to_scene get_layout'),
    ('bounds_from_points','get_point_map get_bbox get_mask sample_points camera_to_scene get_layout'),
    ('oriented_layout','get_bbox get_mask get_point_map get_layout camera_to_scene'),
    ('depth','get_depth'),('point_map','get_point_map')])
def test_minimal_graph(task,names):
    plan=complete_paper([task])
    assert [n['brick'] for n in plan['nodes']]==names.split()
    assert plan['nodes'][-1]['id']==plan['outputs'][task]


def test_graph_validation_and_sharing():
    plan=complete_paper(['asset_depth','asset_points','bounds_from_depth','bounds_from_points',
                         'segmentation_boxes','localization','segmentation_text'])
    nodes=plan['nodes']
    assert sum(n['brick']=='get_bbox' for n in nodes)==1
    assert sum(n['provider']=='sam2' for n in nodes)==1
    assert sum(n['provider']=='sam3' for n in nodes)==1
    assert sum(n['brick'].startswith('sample_') for n in nodes)==2
    nodes[-1]['inputs']={'boxes':nodes[0]['id']}
    with pytest.raises(PlanError):validate_paper(nodes)
    for t,p in [('segmentation_text','sam2'),('segmentation_boxes','sam3')]:
        with pytest.raises(PlanError):complete_paper([t],mask=p)
    with pytest.raises(PlanError):complete_paper(['trace','localization'])
    with pytest.raises(PlanError):complete_paper(['localization'],detector='unlisted')


def test_recommended_macro_plan_still_has_early_inventory_and_fused_layout():
    original=resolve_recommended_chain()
    macro=macro_plan(original['providers'])
    ids=set()
    for n in macro['nodes']:
        assert set(n['inputs'].values())<=ids
        ids.add(n['id'])
    assert macro['nodes'][0]['provider']=='moge2'
    assert next(n for n in macro['nodes'] if n['id']=='inventory')['publishes']=='inventory_ready'
    assert next(n for n in macro['nodes'] if n['id']=='fg_masks')['provider']=='sam2'
    assert macro['nodes'][-1]['output']=='audited_obb'
    assert resolve_recommended_chain()==original


def test_resize_crop_and_letterbox():
    im=Image.new('L',(12,8))
    im.paste(255,(3,2,5,4))
    transform=g.pixel_transform(im.size,(14,12),crop=(2,1,8,5),pad_xy=(1,2))
    actual=g.resample_mask(im,(14,12),transform)
    expected=np.zeros((12,14),bool)
    expected[4:8,3:7]=True
    assert np.array_equal(actual,expected)
    with pytest.raises(ValueError):g.pixel_transform(im.size,(14,12),crop=(2,1,20,8))


def test_true_scene_extrema_and_axial_z():
    k=np.array([[3,0,1],[0,5,2],[0,0,1.]])
    uv=np.array([[1,2],[4,7],[1,7]],float)
    z=np.array([1,2,3])
    pts=np.array([[0.,0,1],[2,2,2],[0,3,3]])
    assert np.allclose(g.backproject(uv,z,k),pts)
    t=np.array([[0,-2,0,4],[0,0,2,7],[-2,0,0,9],[0,0,0,1]])
    frame=dict(camera_to_scene=t)
    a=g.scene_points(dict(uv=uv,z=z),dict(K=k),frame)
    b=g.scene_points(dict(points_camera=pts),None,frame)
    assert np.allclose(a,b)
    assert np.allclose(g.visible_bounds(a)['min'],[-2,9,5])
    assert np.allclose(g.visible_bounds(a)['max'],[4,13,9])
    # A non-axis-aligned rotation must use the actual points, not the box corners.
    r=np.sqrt(.5)
    t=np.array([[r,-r,0,0],[r,r,0,0],[0,0,1,0],[0,0,0,1.]])
    result=g.scene_points(dict(points_camera=pts),None,dict(camera_to_scene=t))
    assert g.visible_bounds(result)['max'][0]==pytest.approx(0)
    with pytest.raises(ValueError):g.backproject(uv,-z,k)


def test_full_pose_and_invalid_transforms():
    m=np.array([[0,-2,0,3],[1,0,0,5],[0,0,3,6],[0,0,0,1.]])
    pose=g.oriented_pose(m)
    assert pose['translation']==[3,5,6] and pose['scale_xyz']==[1,2,3]
    assert pose['semantic_front']=='unverified'
    for bad in [np.diag([-1,1,1,1]),np.zeros((3,4)),np.eye(3),np.ones((4,4))]:
        with pytest.raises(ValueError):g.oriented_pose(bad)
    m[1,2]=1
    with pytest.raises(ValueError):g.oriented_pose(m)


@pytest.fixture
def sample(tmp_path):
    image=tmp_path/'rgb.png'
    Image.new('RGB',(16,8),'white').save(image)
    mask=tmp_path/'a.png'
    Image.new('L',(16,8),255).save(mask)
    labels=tmp_path/'objects.json'
    write(labels,[dict(id='one',query='one',bbox_xyxy=[0,0,1,1])])
    path=tmp_path/'grid.npz'
    valid=np.ones((4,8),bool)
    valid[0,0]=False
    conf=np.ones(valid.shape)
    conf[1,1]=np.nan
    np.savez(path,depth=np.ones(valid.shape),K=np.eye(3),valid_mask=valid,
             confidence=conf,points_camera=np.ones((*valid.shape,3)),extrinsic=np.eye(4))
    return image,mask,labels,path


def test_one_forward_two_ports_and_no_hidden_inference(tmp_path,sample,monkeypatch):
    image,mask,labels,path=sample
    batch=Mock(return_value=[dict(geometry_path=str(path))])
    monkeypatch.setattr(Providers,'batch',batch)
    r=run(image,tmp_path/'two',{'perception':{}},['depth','point_map'],geometry='da3_small')
    assert batch.call_count==1 and r['status']=='completed'
    assert read(Path(r['outputs']['depth']))['path']==str(path)
    assert read(Path(r['outputs']['point_map']))['path']==str(path)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='geometry changed'):
        run(image,tmp_path/'cached',{'perception':{}},['depth'],grid_cache=tmp_path/'two',cache_only=True)


def test_text_mask_then_branch_without_second_mask_call(tmp_path,sample,monkeypatch):
    image,mask,labels,path=sample
    def batch(tag,requests):
        if tag=='get_mask_sam3':
            return [dict(masks=[dict(label='one',mask_path=str(mask),bbox_xyxy=[0,0,1,1])])]
        assert tag=='geometry_da3_small'
        return [dict(geometry_path=str(path))]
    calls=Mock(side_effect=batch)
    monkeypatch.setattr(Providers,'batch',calls)
    r=run(image,tmp_path/'initial',{'perception':{}},['segmentation_text','depth'],targets_file=labels)
    assert calls.call_count==2
    args=dict(targets_file=labels,reuse_masks=Path(r['outputs']['segmentation_text']),
              grid_cache=tmp_path/'initial',cache_only=True)
    out=run(image,tmp_path/'second',{'perception':{}},['asset_depth'],**args)
    assert calls.call_count==2 and out['calls']==[]
    row=read(Path(out['outputs']['asset_depth']))['items']['one']
    assert row['count']==30
    with np.load(row['path']) as data:
        assert set(data.files)=={'confidence','uv','z'}
    write(labels,[dict(id='one',query='different',bbox_xyxy=[0,0,1,1])])
    with pytest.raises(ValueError,match='query or box'):
        run(image,tmp_path/'bad',{'perception':{}},['asset_depth'],**args)
    write(labels,[dict(id='one',query='one',bbox_xyxy=[0,0,1,1])])
    Image.new('L',(16,8),0).save(mask)
    with pytest.raises(ValueError,match='content changed'):
        run(image,tmp_path/'bad',{'perception':{}},['asset_depth'],**args)


def test_strict_detector_and_explicit_prior_disclosure(tmp_path,sample,monkeypatch):
    image,mask,labels,path=sample
    batch=Mock(return_value=[dict(boxes=[])])
    monkeypatch.setattr(Providers,'batch',batch)
    strict=run(image,tmp_path/'s',{'perception':{}},['localization'],targets_file=labels)
    assert strict['status']=='partial' and strict['missing']=={'n1':['one']}
    prior=run(image,tmp_path/'p',{'perception':{}},['localization'],targets_file=labels,allow_priors=True)
    assert prior['status']=='partial' and prior['prior_substitutions']=={'n1':['one']}
    assert read(Path(prior['outputs']['localization']))['items']['one']['source']=='inventory'
    assert batch.call_count==2
    assert not compatible_box([.1,.1,.2,.2],[0,0,1,1])
    for opts in [dict(target_ids=['unknown']),dict(cache_only=True,detector='dino',inventory_boxes=True)]:
        with pytest.raises(ValueError):run(image,tmp_path/'bad',{'perception':{}},['localization'],targets_file=labels,**opts)
    assert batch.call_count==2


def test_immutable_source_and_pose_guard(tmp_path,sample):
    image,mask,labels,path=sample
    Image.new('RGB',(16,8),'black').save(tmp_path/'reference.png')
    with pytest.raises(ValueError,match='another reference'):
        run(image,tmp_path/'bad',{'perception':{}},['camera'],source=tmp_path)
    with pytest.raises(ValueError,match='target-ids'):
        run(image,tmp_path/'bad',{'perception':{}},['oriented_layout'],fresh_pose=True)
    with pytest.raises(ValueError,match='Cache-only'):
        run(image,tmp_path/'missing',{'perception':{}},['camera'],cache_only=True)
    assert read(tmp_path/'missing/brick_report.json')['status']=='failed'
    with pytest.raises(FileExistsError):
        run(image,tmp_path/'missing',{'perception':{}},['camera'])


def test_verifier_aliases_preserve_partial_scope():
    for name,legacy in verifier.PAPER_CHECKS.items():
        route=verifier.compile_scope([name],{})
        assert route['resolved']==verifier.compile_scope([legacy],{})['resolved']
        assert route['resolved']['diagnostic']
        assert route['bricks']==[name]
    assert verifier.normalize(['check_collision','check_floating'])==['physics']
    full=verifier.compile_scope(verifier.FULL,{})
    assert set(full['bricks'])==set(verifier.PAPER_CHECKS) and not full['resolved']['diagnostic']


@pytest.mark.parametrize('mode',['direct','refine_mask'])
def test_masked_creator_pair(tmp_path,mode):
    from native3d.specialists import legacy_imports
    legacy_imports()
    from tools.asset.generate_clean_view import run_generate_clean_view_set
    image=tmp_path/'input.png'
    mask=tmp_path/'source.png'
    rgb=Image.new('RGB',(200,160),'blue')
    rgb.paste('red',(60,40,150,110))
    rgb.save(image)
    m=Image.new('L',rgb.size,0)
    m.paste(255,(60,40,150,110))
    m.save(mask)
    cfg=dict(expert_chains=dict(creator=dict(enabled=True,selection='explicit')),
             generation={k:dict(enabled=True) for k in ['hunyuan3d','image']})
    item=dict(asset_id='a',idempotency_key='a',reference_image_uri=str(image),
              creator_route=dict(input_mode=mode,mask_path=str(mask),mesh_provider='hunyuan3d'))
    route=creator.resolve([item],cfg,tmp_path,time.time()+30,Mock())['a']
    job=SimpleNamespace(reference_images=[SimpleNamespace(uri=str(image))],usage=SimpleNamespace(rounds=0))
    args=creator.arguments(tmp_path,job,dict(prompt='test'),route)
    assert route['bricks']==['get_mask']+(['refine_mask'] if mode=='refine_mask' else [])+['image2mesh']
    assert 'mask_crop' in route['resolved']['steps']
    assert route['resolved']['refine']==(mode=='refine_mask')
    assert Path(args['reference_image_uri']).name=='masked_reference.png'
    matte=tmp_path/'conditioning_mask.png'
    with Image.open(matte) as mask_out,Image.open(args['reference_image_uri']) as crop:
        assert crop.size==mask_out.size
        assert np.array_equal(np.asarray(mask_out)>0,np.asarray(crop)[:,:,1]==0)
    if mode=='direct':
        sub=Mock()
        creator.generate(sub,job,Mock(),args)
        assert sub._run_mesh_generation.call_args.args[2]['reference_image_uri']==args['reference_image_uri']
        assert not sub._generate_clean_view.called
    else:
        client=Mock(provider="fixture")
        def save(**kwargs):
            assert kwargs['reference_image_uris']==[args['reference_image_uri'],str(matte)]
            Image.new('RGB',(128,128),'red').save(kwargs['output_path'])
        client.generate.side_effect=save
        kwargs=dict(masks_dir=tmp_path/'masks',target_description='test',prompt='test',image_client=client,
                    view_strategy='front_only',reference_image_uri=args['reference_image_uri'],
                    conditioning_mask_sha256=args['conditioning_mask_sha256'])
        run_generate_clean_view_set(**kwargs)
        assert client.generate.call_count==1
        matte.write_bytes(b'changed')
        with pytest.raises(ValueError,match='matte changed'):run_generate_clean_view_set(**kwargs)
        assert client.generate.call_count==1
    mask.write_bytes(b'changed')
    with pytest.raises(InvalidRoute):creator.arguments(tmp_path,job,{},route)


def test_scene_registration_scale_and_ray_warning(tmp_path):
    ref=tmp_path/'depth.npy'
    np.save(ref,np.full((10,10),3.0))
    grid=dict(depth=np.full((10,10),2.0),valid=np.ones((10,10),bool),grid_wh=(10,10),
              K=np.array([[5,0,5],[0,5,5],[0,0,1.]]))
    camera=dict(position_m=[1,2,3],yaw_deg=20,pitch_deg=-10,roll_deg=5,scale_source='anchors',fov_x_deg=90)
    result=g.register(grid,camera,ref,post_scale=2)
    assert not result['uncertain'] and result['scale']==3
    transform=np.asarray(result['camera_to_scene'])
    assert np.allclose(transform[:3,3],[1,2,3])
    assert np.allclose(np.linalg.det(transform[:3,:3]),27)
    camera['fov_x_deg']=40
    camera['scale_source']='unanchored'
    result=g.register(grid,camera,ref)
    assert result['uncertain'] and result['units']=='relative'
    assert 'camera_rays_disagree' in result['warnings']


def test_id_and_mask_bytes_must_both_match(tmp_path,sample):
    image,mask,labels,path=sample
    (tmp_path/'reference.png').write_bytes(image.read_bytes())
    write(tmp_path/'reference_mask_bindings.json',dict(one=str(mask)))
    write(tmp_path/'reference_geometry.json',dict(reference_sha256=digest(image),geometry_provider='moge2',
          geometry_path=str(path),geometry_sha256=digest(path),
          masks=[dict(instance_id='two',mask_path=str(mask),mask_sha256=digest(mask))]))
    api=Providers(image,tmp_path/'new',{'perception':{}},10,source=tmp_path,offline=True)
    with pytest.raises(ValueError,match='mask changed'):
        api.masks('retained',read(labels))


def test_unchanged_plans_refuse_cache_for_a_different_frame(tmp_path,sample):
    image,mask,labels,path=sample
    (tmp_path/'reference.png').write_bytes(image.read_bytes())
    api=Providers(image,tmp_path/'new',{'perception':{}},10,source=tmp_path,offline=True)
    api.records['moge2']=dict(sha256=digest(path))
    frame=dict(id='predicted_floor_camera_relative',units='relative',camera_to_relative=np.eye(4).tolist())
    write(tmp_path/'evidence/bundle_private.json',dict(reference_sha256=digest(image),geometry_provider='moge2',
          geometry=str(path),camera=dict(frame=frame)))
    write(tmp_path/'old.json',dict(reference_sha256=digest(image),geometry_sha256=digest(path),frame_sha256='stale'))
    with pytest.raises(ValueError,match='frame changed'):
        api.poses({'one':str(mask)},dict(provider='moge2'),cached=tmp_path/'old.json')
