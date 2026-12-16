"""Shadow utility must never become a hidden selector, inference, or scene writer."""
from copy import deepcopy
from pathlib import Path
import pytest
from native3d import repair_priority as rp, memory
from native3d.storage import read, write, digest
from native3d.delivery import project
from test_service import Engine, Verifier, SceneService, CAM


def case():
    state={'version':1,'scene_sha256':'scene','recommendation_policy':'native_v2',
           'repair_priority':rp.initial({'mode':'shadow','time_price_per_second':.001,'credit_price':.02})}
    report={'verification_id':'V1','verified_version':1,'status':'partial','stale':False,
            'snapshot':{'scene_sha256':'scene','reference_sha256':'ref','graph_version':2,'camera':'official'}}
    rows=[{'issue_id':i,'member_issue_ids':[i],'severity':'major','source_branches':['visual'],
           'objects':[i],'priority_score':score} for i,score in [('I1',3),('I2',2),('I3',1)]]
    doc={'protocol':rp.PROTOCOL,'quality_scale':rp.SCALE,'snapshot':deepcopy(report['snapshot']),
         'scene_sha256':'scene','estimates':[estimate('I1',.3),estimate('I2',.6)]}
    return state,report,rows,doc


def estimate(i,delta,method='M1',seconds=10,credits=1):
    return {'estimate_id':i+method,'issue_ids':[i],'method_id':method,'method':'Move a known root',
            'expected_quality_delta':delta,'delta_includes_regression':True,
            'expected_seconds':seconds,'expected_credits':credits,
            'basis':'prior','basis_ref':'synthetic://explicit-test-only','conditions':{}}


def test_formula_best_method_and_no_authoritative_mutations():
    s,r,rows,d=case();d['estimates'].append(estimate('I1',.8,'M2',100,2))
    before=deepcopy((s,r,rows,d));result=rp.evaluate(s,r,rows,d)
    assert result['applied'] is False and result['status']=='computed'
    chosen={x['issue_id']:x for x in result['issues']}
    assert chosen['I1']['method_id']=='M2'
    assert chosen['I1']['utility']==pytest.approx(.8-.001*100-.02*2)
    assert chosen['I1']['calibration']=='not_established'
    assert chosen['I3']['status']=='unknown'
    assert (s,r,rows,d)==before


def test_shadow_reorders_scored_slots_only_and_never_critical_or_branches():
    s,r,rows,d=case();rows.insert(1,{'issue_id':'Ic','severity':'critical','source_branches':['physics'],'priority_score':1})
    result=rp.evaluate(s,r,rows,d,limit=10)
    assert result['baseline_issue_ids']==['Ic','I1','I2','I3']
    assert result['shadow_issue_ids']==['Ic','I2','I1','I3']
    rows[2]['source_branches']=['physics']
    assert rp.evaluate(s,r,rows,d,10)['shadow_issue_ids']==rp.evaluate(s,r,rows,None,10)['baseline_issue_ids']


def test_all_critical_retained_and_ties_deterministic():
    s,r,rows,d=case()
    for row in rows:row['severity']='critical'
    assert len(rp.evaluate(s,r,rows,d,limit=1)['shadow_issue_ids'])==3
    for row in rows:row['severity']='major'
    d['estimates'][0]['expected_quality_delta']=.6
    assert rp.evaluate(s,r,rows,d)['shadow_issue_ids']==['I1','I2','I3']


def test_cost_can_reverse_gain_and_negative_value_is_only_disclosed():
    s,r,rows,d=case();d['estimates'][1]['expected_seconds']=1000
    out=rp.evaluate(s,r,rows,d)
    assert out['shadow_issue_ids']==out['baseline_issue_ids']
    assert out['issues'][1]['positive_net_value'] is False
    assert out['issues'][1]['utility']==pytest.approx(-.42)
    assert out['applied'] is False


@pytest.mark.parametrize('field,value',[
    ('expected_quality_delta',float('nan')),('expected_quality_delta',True),('expected_quality_delta',1.1),
    ('expected_seconds',-1),('expected_seconds',float('inf')),('expected_credits',None),
    ('expected_credits',False),('delta_includes_regression',False),('basis_ref',''),
    ('conditions',[]),('issue_ids',['I1','I1']),('method',''),('extra_success_probability',.9)])
def test_invalid_estimates_are_isolated(field,value):
    s,r,rows,d=case();d['estimates'][0][field]=value
    out=rp.evaluate(s,r,rows,d)
    assert out['scored_issue_count']==1 and out['input_errors']
    assert out['issues'][0]['status']=='unknown'


@pytest.mark.parametrize('change',['stale','version','failed','snapshot','scale','scene','empty_identity'])
def test_snapshot_and_status_gates(change):
    s,r,rows,d=case()
    if change=='stale':r['stale']=True
    if change=='version':r['verified_version']=0
    if change=='failed':r['status']='failed'
    if change=='snapshot':d['snapshot']['graph_version']=3
    if change=='scale':d['quality_scale']='incomparable'
    if change=='scene':s['scene_sha256']='different'
    if change=='empty_identity':r['snapshot']=d['snapshot']=None
    out=rp.evaluate(s,r,rows,d)
    assert out['status'] in ('skipped','unscored') and out['scored_issue_count']==0
    assert out['shadow_issue_ids']==out['baseline_issue_ids']


def test_missing_inputs_never_infer_from_confidence_or_experience_score():
    s,r,rows,d=case();rows[0].update(confidence=.99,solution_experience={'score':1})
    assert rp.evaluate(s,r,rows)['reason']=='missing_estimates'
    s['repair_priority']['credit_price']=None
    assert rp.evaluate(s,r,rows,d)['reason']=='resource_prices_not_configured'
    assert rp.evaluate(s,r,rows,d)['scored_issue_count']==0


def test_group_requires_one_joint_estimate_and_matching_known_conditions():
    s,r,rows,d=case();rows[0]['member_issue_ids']=['I1','I1b']
    assert rp.evaluate(s,r,rows,d)['issues'][0]['status']=='unknown'
    d['estimates'][0]['issue_ids']=['I1','I1b']
    assert rp.evaluate(s,r,rows,d)['issues'][0]['utility']==pytest.approx(.27)
    d['estimates'][0]['conditions']={'front_confirmed':True}
    assert rp.evaluate(s,r,rows,d)['issues'][0]['status']=='unknown'
    s['asset_bindings']=[{'instance_id':'I1','semantic_front':[0,1,0],'front_evidence':'E'}]
    assert rp.evaluate(s,r,rows,d)['issues'][0]['status']=='scored'
    d['estimates'][0]['conditions']={'invented_condition':True}
    assert rp.evaluate(s,r,rows,d)['issues'][0]['status']=='unknown'


@pytest.mark.parametrize('config',[{'mode':'active'},{'mode':'shadow','credit_price':-1},
                                  {'mode':'shadow','time_price_per_second':True},'invalid'])
def test_invalid_optional_config_falls_back_off(config):
    assert rp.initial(config)['mode']=='off'


def test_old_run_stays_off_and_no_file_written(tmp_path):
    s,r,rows,d=case();s.pop('repair_priority')
    assert rp.record(tmp_path,s,r) is None and not list(tmp_path.iterdir())


def test_record_failures_do_not_touch_state_or_memories(tmp_path,monkeypatch):
    s,r,rows,d=case();s.update(issues={},events=[])
    before=deepcopy(s)
    path=tmp_path/rp.ESTIMATE_FILE;path.parent.mkdir(parents=True)
    path.write_text('{bad json')
    assert rp.record(tmp_path,s,r)['status']=='unavailable' and s==before
    path.unlink()
    monkeypatch.setattr(rp,'write',lambda *a,**kw:(_ for _ in ()).throw(OSError('disk unavailable')))
    assert rp.record(tmp_path,s,r)['status']=='unavailable' and s==before


def test_record_is_repeatable_persisted_but_default_card_hides_it(tmp_path):
    s,r,rows,d=case();s.update(issues={},events=[])
    first=rp.record(tmp_path,s,r);second=rp.record(tmp_path,s,r)
    assert first['path']==second['path'] and first['status']=='unscored'
    assert read(Path(first['path']))['reason']=='missing_estimates'
    result=project({'run_root':str(tmp_path),'report':{**r,'repair_priority_shadow':first}},operation='verify_scene')
    assert 'repair_priority_shadow' not in result['report']


def make_service(tmp_path,mode='shadow',memory_mode='dual'):
    v=Verifier();v.config={'verification':{'mode':'api_fixed','repair_priority':{'mode':mode}},'recommendation_policy':'native_v2'}
    svc=SceneService(tmp_path,Engine(),v,memory_mode=memory_mode)
    reference=tmp_path/'ref.png'
    from PIL import Image
    Image.new('RGB',(8,8)).save(reference)
    svc.initialize('run','test',reference_image=reference)
    p=svc.paths('run');s=read(p.state)
    s.update(target_graph={'inventory':[{'instance_id':'chair'}]},graph_version=1,
             asset_bindings=[{'instance_id':'chair','objects':[]}],
             calibration={'accepted_camera':deepcopy(CAM),'reference_sha256':digest(Path(s['reference_image'])),
                          'graph_version':1,'fitted_instances':[],'anchor_records':{}})
    write(p.state,s)
    return svc,v


def test_service_observation_preserves_ranking_and_makes_no_extra_inference(tmp_path):
    svc,v=make_service(tmp_path)
    result=svc.verify_scene('run',0);state=read(svc.paths('run').state)
    assert v.calls==1
    assert state['repair_priority']['mode']=='shadow'
    shadow=result['report']['repair_priority_shadow']
    assert shadow['status']=='unscored' and shadow['applied'] is False
    assert read(Path(shadow['path']))['baseline_issue_ids']==[x['issue_id'] for x in memory.context(state)['recommendations']]
    assert state['latest_verified']==0 and result['ok']
    assert 'repair_priority_shadow' not in project(result,operation='verify_scene')['report']


@pytest.mark.parametrize('change',['global_off','old_run','basic','callback_error'])
def test_service_kill_switch_resume_and_optional_failure(tmp_path,monkeypatch,change):
    svc,v=make_service(tmp_path,memory_mode='basic' if change=='basic' else 'dual')
    if change=='global_off':v.config['verification']['repair_priority']['mode']='off'
    if change=='old_run':
        s=read(svc.paths('run').state);s.pop('repair_priority');write(svc.paths('run').state,s)
        svc.initialize('run','resume');assert 'repair_priority' not in read(svc.paths('run').state)
    if change=='callback_error':
        monkeypatch.setattr(rp,'record',lambda *a:(_ for _ in ()).throw(OSError('optional failure')))
    result=svc.verify_scene('run',0)
    assert result['ok'] and v.calls==1
    if change=='callback_error':assert result['report']['repair_priority_shadow']['status']=='unavailable'
    else:assert 'repair_priority_shadow' not in result['report']
