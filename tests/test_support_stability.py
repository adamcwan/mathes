import time
import numpy as np
import pytest
from native3d.support_stability import measure_support, support_candidates, positive_rechecks
from native3d.geometry import physics_checks
from native3d.verification import measured_card
from native3d.contact_metrics import preserve_mesh_warnings


def box(x=0, z=1, half=.2):
    return {'instance_id':'cup','bbox_min':[x-half,-half,z], 'bbox_max':[x+half,half,z+.3]}


def measure(x=0, z=1, circle=False, hosts=('table',), gap=0):
    a=box(x,z)
    def ray(i, p, d, distance):
        if i=='cup':
            if circle and (p[0]-x)**2+p[1]**2>.2**2:return None
            return ([p[0],p[1],z],[0,0,-1])
        if (i=='table' and -1<=p[0]<=1) or (i=='left' and p[0]<0) or (i=='right' and p[0]>=0):
            return ([p[0],p[1],1-gap],[0,0,1])
        return None
    return measure_support(a,hosts,ray,np.array([[x,-.2,z],[x,.2,z],[x+.2,0,z],[x-.2,0,z]]))


def test_full_support_is_not_a_stability_certificate():
    m=measure();assert m['base_coverage_ratio']==1 and not m['risk_flags']
    assert m['stability_certified'] is False and m['centre_proxy_margin_m']>.1


def test_overhang_and_centre_outside_are_measured():
    m=measure(x=1.08)
    assert m['base_coverage_ratio']<.5
    assert m['centre_proxy_margin_m']<0
    assert 'base_overhang_or_missing_support' in m['risk_flags']
    assert m['unsupported_witnesses_xyz']


def test_circular_base_does_not_count_empty_box_corners():
    m=measure(circle=True)
    assert m['base_samples']<81 and m['base_coverage_ratio']==1 and not m['risk_flags']


def test_gap_differs_from_underlying_coverage():
    m=measure(gap=.035)
    assert m['base_coverage_ratio']==1 and m['near_contact_fraction']==0
    assert m['gap_p95_m']==pytest.approx(.035)
    assert 'limited_near_contact' in m['risk_flags']


def test_multiple_supports_use_union_not_individual_false_overhang():
    m=measure(hosts=('left','right'))
    assert m['base_coverage_ratio']==1 and not m['risk_flags']
    assert m['observed_hosts']==['left','right']


def test_expired_budget_is_unknown_not_zero_or_pass():
    m=measure_support(box(),['table'],lambda *a:None,[],until=time.monotonic()-1)
    assert m['status']=='unavailable_budget' and 'base_coverage_ratio' not in m


def test_wall_vertical_face_not_a_support():
    a=box()
    def ray(i,p,d,t):return ([p[0],p[1],1],[0,0,-1] if i=='cup' else [1,0,0])
    m=measure_support(a,['wall'],ray,[])
    assert m['base_coverage_ratio']==0 and m['near_contact_fraction']==0


def test_thin_legs_use_vertices_and_disclose_non_area_sampling():
    a=box();vertices=[[-.2,-.2,1],[-.2,.2,1],[.2,-.2,1],[.2,.2,1]]
    def ray(i,p,d,t):return None if i=='cup' else ([p[0],p[1],1],[0,0,1])
    m=measure_support(a,['table'],ray,vertices)
    assert m['sampling_basis']=='lower_mesh_vertices_not_area_uniform'
    assert m['base_samples']==4 and m['base_coverage_ratio']==1


def test_parent_nominates_host_without_fabricating_relation():
    assets={'cup':box(),'table':{'bbox_min':[-1,-1,0],'bbox_max':[1,1,1]}}
    graph={'inventory':[{'instance_id':'cup','parent_id':'table'}],'relations':[]}
    c=next(x for x in support_candidates(assets,graph) if x['subject']=='cup')
    assert c['host_sources']['table']=='inventory_parent_candidate' and graph['relations']==[]


def test_mounted_asset_not_mistaken_for_gravity_supported_object():
    assets={'cup':box(),'table':{'bbox_min':[-1,-1,0],'bbox_max':[1,1,1]}}
    assert not support_candidates(assets,{'relations':[{'subject':'cup','target':'table','relation':'mounted_on'}]})


def risky_row():
    return {'subject':'cup','targets':['table'],'identity_targets':['table'], **measure(x=1.08)}


def test_finding_is_review_and_metrics_survive_model_projection():
    p=physics_checks({'support_stability':{'measurements':[risky_row()]}})
    i=p['issues'][0];assert i['kind']=='physics_support_stability' and i['actionability']=='review'
    assert i['objects']==['cup','table']
    m=measured_card(i['measurement'])
    assert m['base_coverage_ratio']<.5 and m['centre_proxy_margin_m']<0 and 'support_polygon_xy' not in m
    d=preserve_mesh_warnings([{'issue_id':i['issue_id'],'decision':'reject','reason':'on table'}],[i])
    assert d[0]['decision']=='uncertain'


def test_positive_recheck_needs_same_host_and_current_positive_evidence():
    issue=physics_checks({'support_stability':{'measurements':[risky_row()]}})['issues'][0]
    fixed={**risky_row(),**measure()}
    rows=positive_rechecks({'support_stability':{'measurements':[fixed]}},[issue])
    assert len(rows)==1
    assert not positive_rechecks({'support_stability':{'measurements':[]}},[issue])
    assert not positive_rechecks({'support_stability':{'measurements':[risky_row()]}},[issue])
    assert not positive_rechecks({'support_stability':{'measurements':[{**fixed,'identity_targets':['other']}]}},[issue])


def test_default_card_exposes_bounded_support_risk_index():
    from native3d.delivery import project
    issue=physics_checks({'support_stability':{'measurements':[risky_row()]}})['issues'][0]
    card=project({'ok':True,'run_root':'unused','report':{'issues':[issue]*10}},persist=False,operation='verify_scene')
    r=card['report'];assert r['support_risk_count']==10
    assert len(r['support_risk_index']['rows'])==6 and r['support_risk_index']['omitted_count']==4
    assert 'unsupported_witnesses_xyz' not in str(r['support_risk_index'])


def test_zero_budget_is_disclosed_not_fabricated_pass():
    from native3d.support_stability import assess_supports
    assets={'cup':box(),'table':{'bbox_min':[-1,-1,0],'bbox_max':[1,1,1]}}
    r=assess_supports(assets,{'inventory':[{'instance_id':'cup','parent_id':'table'}]},lambda *a:None,{},budget_seconds=0)
    assert r['coverage']['unavailable']==r['coverage']['candidates']>0
    assert all('base_coverage_ratio' not in m for m in r['measurements'])


@pytest.mark.skipif(not __import__('os').environ.get('NATIVE3D_TEST_BLENDER'),reason='Real Blender required')
def test_real_blender_probe_parent_support_and_overhang(tmp_path):
    import os
    from native3d.blender import BlenderEngine
    from native3d.scene_probe import probe
    engine=BlenderEngine(os.environ['NATIVE3D_TEST_BLENDER']);empty=tmp_path/'empty.blend'
    engine.initialize(None,empty);scene=tmp_path/'fixture/scene.blend';scene.parent.mkdir()
    engine.execute(empty,scene,"""import bpy
for name,loc,scale in [('table',(0,0,.5),(1,1,.5)),('safe',(0,0,1.1),(.1,.1,.1)),('edge',(1.05,0,1.1),(.1,.1,.1))]:
    bpy.ops.mesh.primitive_cube_add(size=2,location=loc)
    o=bpy.context.object;o.name=name;o.scale=scale
""")
    graph={'inventory':[{'instance_id':'table'},{'instance_id':'safe','parent_id':'table'},{'instance_id':'edge','parent_id':'table'}],'relations':[]}
    bindings=[{'instance_id':n,'objects':[n]} for n in ('table','safe','edge')]
    measured=probe(engine,scene,tmp_path/'probe',bindings,graph)
    rows={m['subject']:m for m in measured['support_stability']['measurements']}
    assert rows['safe']['base_coverage_ratio']==1 and not rows['safe']['risk_flags']
    assert rows['edge']['base_coverage_ratio']<.5 and rows['edge']['centre_proxy_margin_m']<0
    issue=next(i for i in physics_checks(measured)['issues'] if i['kind']=='physics_support_stability')
    assert issue['objects']==['edge','table']
