from copy import deepcopy
from native3d import recommendation_closure as rc
from native3d.recommendations import recommendations

def fixture():
    def issue(i,predicate):
        return {'issue_id':i,'kind':'visual_'+predicate,'objects':['wall','table'],
            'description':'Current independent observation','severity':'major',
            'status':'open','actionability':'repair','confidence':.9,
            'measurement':{'predicate':predicate}}
    rows=[issue('cam1','camera_projection'),issue('cam2','camera_projection'),
          issue('cam3','camera_projection'),issue('art','functional_facing')]
    state={'version':1,'events':[],'recommendation_policy':'additive_v1',
        'recommendation_closure':{'enabled':True},'issues':{r['issue_id']:deepcopy(r) for r in rows}}
    report={'verification_id':'V0','verified_version':1,'snapshot':{'reference_sha256':'ref'},
        'issues':rows,'repair_experience':{'repair_action_groups':[{
            'issue_ids':['cam1','cam2','cam3','art'],
            'shared_action':'Adjust the camera pose','reason':'Same camera intervention addresses visible projection.'}]}}
    return state,report

def test_preserve_explicit_compatible_subset_and_independent_art():
    state,report=fixture();rc.apply(state,report,{})
    grouped=[state['issues'][i]['repair_group_id'] for i in ['cam1','cam2','cam3']]
    assert len(set(grouped))==1
    assert not state['issues']['art'].get('repair_group_id')
    result=recommendations(state,list(state['issues'].values()),lambda i:0,limit=6)
    assert len(result)==2
    assert sorted(len(r['member_issue_ids']) for r in result)==[1,3]
    assert result[0]['priority_score']==80  # max, never sum three issues
    assert report['recommendation_closure_status']['grouped_issue_count']==3
    assert 'action_group_partially_applied' in report['recommendation_closure_status']['warnings']
    assert len(state['issues'])==4 and all(i['status']=='open' for i in state['issues'].values())

def test_does_not_invent_a_group_without_vlm_proposal():
    state,report=fixture();report['repair_experience']['repair_action_groups']=[]
    rc.apply(state,report,{})
    assert all(not r.get('repair_group_id') for r in state['issues'].values())

def test_singletons_and_stale_report_do_not_group():
    state,report=fixture();report['repair_experience']['repair_action_groups'][0]['issue_ids']=['cam1','art']
    rc.apply(state,report,{})
    assert all(not r.get('repair_group_id') for r in state['issues'].values())
    state,report=fixture();report['stale']=True;rc.apply(state,report,{})
    assert all(not r.get('repair_group_id') for r in state['issues'].values())

def test_grouping_is_idempotent_and_critical_member_is_preserved():
    state,report=fixture();state['issues']['cam2']['severity']='critical';report['issues'][1]['severity']='critical'
    rc.apply(state,report,{});first=deepcopy(state);rc.apply(state,report,{})
    assert state==first
    result=recommendations(state,list(state['issues'].values()),lambda i:0,limit=1)
    assert result[0]['severity']=='critical' and set(result[0]['member_issue_ids'])=={'cam1','cam2','cam3'}
