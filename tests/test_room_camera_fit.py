import numpy as np
import pytest
from native3d.reference_bricks import modules

def room(rotation=12):
    reference_camera,_,_=modules()
    from pipeline.camera_fit import fit_room_camera
    angle=np.radians(rotation);Q=np.array([[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]])
    scale=1.7;t=np.array([.1,.2,.3]);a=[];b=[]
    # The fourth wall is intentionally oblique; no Manhattan-room constraint.
    normals=[[0,-1,0],[0,0,-1],[1,0,0],[-.98,0,.2]]
    points=[[0,1,3],[0,0,5],[-2,0,3],[3,0,3]]
    for i,(n,p) in enumerate(zip(normals,points)):
        n=np.array(n,float);n/=np.linalg.norm(n);p=np.array(p,float)
        base={'kind':'floor' if i==0 else 'wall','centroid_uv':[.1+.2*i,.7-.15*i],
            'residual_p50':0.,'heldout_residual_p50':0.}
        a.append({**base,'plane_id':str(i),'normal_camera':n,'point_camera':p,'offset':-n@p})
        nc=Q@n;pc=scale*Q@p+t;b.append({**base,'instance_id':str(i),'normal_camera':nc,'point_camera':pc,'offset':-nc@pc})
    ref={'planes':a,'horizontal_fov_deg':50.,'image_size_wh':[100,100]}
    return fit_room_camera,ref,b,Q,scale,t

def test_oblique_room_recovers_known_camera_similarity_without_forcing_right_angles():
    fit,ref,current,Q,scale,t=room();out=fit(ref,current,np.diag([100,100,1]),np.eye(4))
    assert out['rotation_difference_deg']==pytest.approx(12)
    assert out['position_observable']
    T=np.array(out['reference_to_current_camera'])
    np.testing.assert_allclose(T[:3,:3],scale*Q,atol=1e-8);np.testing.assert_allclose(T[:3,3],t,atol=1e-8)
    assert max(out['normal_fit_residual_deg'])<1e-5

def test_two_planes_disclose_unobservable_position_but_keep_camera_angle_evidence():
    fit,ref,current,_,_,_=room(3);ref['planes']=ref['planes'][:2]
    out=fit(ref,current[:2],np.diag([100,100,1]),np.eye(4))
    assert not out['position_observable'] and out['predicted_position_world'] is None
    assert out['rotation_difference_deg']==pytest.approx(3)
    # Three degrees is returned for the reviewer; no hard significance gate.
    assert out['status']=='measured'

def test_insufficient_planes_do_not_fabricate_camera_position():
    fit,ref,current,*_=room();ref['planes']=ref['planes'][:1]
    out=fit(ref,current[:1],np.eye(3),np.eye(4));assert out['status']=='unavailable'
