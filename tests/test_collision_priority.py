from copy import deepcopy
from native3d.collision_priority import overlap_metric, numeric_candidates, workset
from native3d.compact_policy import initial, select, record_effects

def box(x):
    return {'bbox_min': [0,0,0], 'bbox_max': [x,x,x]}

def collision(i, objects, depth=.01, **kw):
    return dict(issue_id=i, objects=objects, kind='physics_penetration', status='open',
        actionability='repair', severity='major', measurement={
        'penetration_lower_bound_m': depth, 'witnesses': [{'point':[0,0,0]}]}, **kw)

def test_world_intersection_not_object_volume():
    assets={'a':box(10), 'b':{'bbox_min':[9,9,9], 'bbox_max':[11,11,11]}}
    assert overlap_metric(['a','b'], assets)['bbox_overlap_volume_m3']==1
    assert overlap_metric(['a','missing'], assets) is None
    assets['b']['bbox_min']=[float('nan'),0,0]
    assert overlap_metric(['a','b'],assets) is None

def test_size_and_depth_magnitude_replaces_box_volume_and_review_count():
    assets={'big':box(2),'small':box(.1),'host':box(4)}
    small=collision('a',['small','host'],.9,review_count=100)
    big=collision('z',['big','host'],.001,review_count=0)
    result=numeric_candidates(initial(),[small,big],assets)
    # A 90cm intrusion into a 10cm object outranks a 1mm intrusion into a 2m object.
    assert [r['issue_id'] for r in result]==['a','z']
    assert result[1]['measurement']['bbox_overlap_volume_m3']==8

def test_broadphase_does_not_become_supported_collision():
    big=collision('big',['big','host']);big['measurement']={'penetration_lower_bound_m':0}
    small=collision('small',['small','host'])
    assert numeric_candidates(initial(),[big,small],{'big':box(2),'small':box(.1),'host':box(4)})[0]['issue_id']=='small'

def test_three_visual_two_numeric_unselected_not_review():
    visual=[dict(issue_id='v'+str(i),kind='visual_shape',objects=[str(i)],
        impact_score=50+i,status='open',actionability='repair') for i in range(8)]
    numeric=[collision('n'+str(i),[str(i),'host']) for i in range(6)]
    assets={str(i):box(i+1) for i in range(6)}|{'host':box(20)}
    source=deepcopy(numeric);ledger=initial()
    pool,meta=workset(ledger,visual,numeric,assets,{})
    assert len(meta['visual_ids'])==3 and len(meta['numeric_ids'])==2
    assert meta['numeric_ids']==['n5','n4'] and len(pool)==5
    assert len(select(ledger,pool))==1 and numeric==source
    assert meta['unselected_is_not_uncertain_or_passed']

def test_exhausted_goal_not_reintroduced_by_large_volume():
    ledger=initial();r=collision('big',['a','b'])
    for i in range(3):
        record_effects(ledger,str(i),[{'issue_ids':['big'],'method':'move'}],
                      [{'issue_id':'big','outcome':'unchanged','reason':'same'}])
    assert numeric_candidates(ledger,[r],{'a':box(4),'b':box(4)})==[]

def test_critical_coverage_kept():
    high=collision('high',['small','host']);high['severity']='critical'
    assert numeric_candidates(initial(),[collision('large',['large','host']),high],
        {'small':box(.1),'large':box(10),'host':box(20)})[0]['issue_id']=='high'
