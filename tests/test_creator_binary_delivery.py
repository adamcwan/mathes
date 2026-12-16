import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from native3d.creator_delivery import classify
from native3d.specialists import legacy_imports
from native3d.delivery import project
from native3d.storage import read
from test_planned_handoff import ready, plan

legacy_imports()
from agents.asset_verifier import AssetVerifier, AssetVerifierConfig


def quality(**updates):
    q=dict(verdict='pass',delivery_decision='keep',critical_structure_errors=[],
           non_blocking_differences=[],sofa_identity=4.8,part_completeness=4.5,
           proportion_and_layout=4.3,reference_similarity=3.2,material_and_style=3.3,
           multi_view_consistency=4.8,render_legibility=4.7,confidence=.91,
           blocking_findings=[],edit_suggestions='')
    return {**q,**updates}


@pytest.mark.parametrize('raw_verdict',['pass','revise','fail'])
def test_usable_asset_kept_despite_minor_defects_or_old_verdict(raw_verdict):
    result=classify(quality(verdict=raw_verdict,delivery_decision='reject',
        blocking_findings=['Sails slightly pale'],non_blocking_differences=['Hull too light'],
        edit_suggestions='Replace the entire ship'))
    assert result['verdict']=='pass' and result['delivery_decision']=='keep'
    assert result['blocking_findings']==[] and result['edit_suggestions']==''
    assert result['accepted_variations']==['Hull too light','Sails slightly pale']


@pytest.mark.parametrize('kind',['duplicate_main_body','wrong_identity','missing_major_part',
                                 'incorrect_major_assembly','unusable_geometry'])
def test_evidenced_structure_error_rejects_even_with_high_scores(kind):
    result=classify(quality(reference_similarity=4.9,
        critical_structure_errors=[{'kind':kind,'evidence':'View A shows two independent machine bodies instead of one'}]))
    assert result['delivery_decision']=='reject' and result['verdict']=='fail'
    assert result['blocking_findings'] and not result['accepted_variations']


@pytest.mark.parametrize('updates',[{'reference_similarity':2.1},{'sofa_identity':2.9}])
def test_low_reference_or_identity_is_not_hidden_by_average(updates):
    assert classify(quality(**updates))['delivery_decision']=='reject'


def test_boundary_and_intentional_group_are_kept():
    result=classify(quality(reference_similarity=2.5,sofa_identity=3,
        non_blocking_differences=['Rack contains requested attached bottles; small arrangement variation']))
    assert result['delivery_decision']=='keep'


@pytest.mark.parametrize('updates',[{'confidence':.1},{'render_legibility':1},
    {'critical_structure_errors':None},{'critical_structure_errors':[{'kind':'duplicate_main_body','evidence':''}]},
    {'non_blocking_differences':None},{'reference_similarity':float('nan')}])
def test_incomplete_technical_evidence_never_becomes_acceptance_or_quality_rejection(updates):
    result=classify(quality(**updates))
    assert result['assessment_status']=='incomplete' and result['delivery_decision'] is None


def test_binary_verifier_schema_and_prompt_are_one_final_decision(tmp_path):
    backend=SimpleNamespace(decide=Mock(return_value=SimpleNamespace(tool='submit_asset_verdict',
        arguments=quality(non_blocking_differences=['Pale sails']))))
    verifier=AssetVerifier(backend,config=AssetVerifierConfig(delivery_policy='binary_v1'))
    job=SimpleNamespace(asset_id='ship',display_name='Ship',description='One model ship',internal_plan=None,reference_images=[])
    report=verifier.verify(job,render_paths=[])
    assert report.verdict=='pass' and report.delivery_decision=='keep' and report.accepted_variations==['Pale sails']
    call=backend.decide.call_args.kwargs
    assert call['tools'][0]['function']['parameters']['properties']['verdict']['enum']==['pass','fail']
    assert 'critical_structure_errors' in call['tools'][0]['function']['parameters']['required']
    assert 'do not ask the main agent' in call['messages'][0]['content'].lower()
    backend.decide.assert_called_once()


def test_joint_and_independent_binary_assessments_agree(tmp_path):
    from test_creator_joint_review import setup
    from native3d.creator_joint_review import assess_joint
    verifier,job,calls,kw=setup(tmp_path,q=quality(non_blocking_differences=['Minor finish variation']))
    verifier.config.delivery_policy='binary_v1'
    first=assess_joint(verifier,job,**kw)
    second=assess_joint(verifier,job,**kw)
    assert first.quality.delivery_decision=='keep' and first.quality.accepted_variations==['Minor finish variation']
    assert len(calls)==1 and second.model_calls==0
    assert 'critical_structure_errors' in calls[0]['tools'][0]['function']['parameters']['properties']['quality']['required']


def test_incomplete_joint_quality_is_not_cached_as_a_success(tmp_path):
    from test_creator_joint_review import setup
    from native3d.creator_joint_review import assess_joint
    verifier,job,calls,kw=setup(tmp_path,q=quality(confidence=.1))
    verifier.config.delivery_policy='binary_v1'
    first=assess_joint(verifier,job,**kw);second=assess_joint(verifier,job,**kw)
    assert first.quality.assessment_status=='incomplete' and second.quality.delivery_decision is None
    assert len(calls)==2 and first.cache_path is None and second.cache_path is None


def test_single_job_wait_publishes_without_a_host_acceptance_vote(tmp_path):
    from native3d.specialists import Specialists
    from native3d.storage import RunPaths
    sp=Specialists({});paths=RunPaths(tmp_path);paths.ensure()
    data={'status':'REVIEW_READY','delivery_policy':'binary_v1','delivery_decision':'keep'}
    fake=SimpleNamespace(store=SimpleNamespace(load=lambda _:SimpleNamespace(status='REVIEW_READY')),
        _result_from_job=lambda **kw:SimpleNamespace(model_dump=lambda **kw2:{'ok':True,'data':data}))
    sp.creator=lambda *a:fake;sp._pump=lambda *a:None
    sp.manage=Mock(return_value={'ok':True,'data':{'status':'PUBLISHED'}})
    engine=SimpleNamespace()
    result=Specialists.manage(sp,paths,'wait','job',engine)
    assert result['ok']
    sp.manage.assert_called_once_with(paths,'accept','job',engine,acceptance_source='creator_binary_keep')


def prepare(ready,decision='keep'):
    service,jobs,engine=ready
    pid=service.set_build_plan('r',1,'plan',plan=plan())['build_plan']['plan_id']
    batch=service.create_asset_batch('r',idempotency_key='batch',plan_id=pid)['batch']['batch_id']
    j=jobs.items['J0'];j.update(status='REVIEW_READY' if decision=='keep' else 'FAILED_FINAL',
        visual_verdict='pass' if decision=='keep' else 'fail',delivery_policy='binary_v1',
        delivery_decision=decision,non_blocking_differences=['Minor finish variation'] if decision=='keep' else [],
        rejection_reasons=['View A shows duplicate body'] if decision=='reject' else [])
    original=jobs.manage;calls=[]
    def manage(paths,action,jid,eng,acceptance_source=None):
        calls.append(acceptance_source)
        return original(paths,action,jid,eng)
    jobs.manage=manage
    return service,jobs,engine,batch,calls


def test_await_publishes_and_imports_kept_asset_without_host_acceptance_vote(ready):
    service,jobs,engine,batch,calls=prepare(ready)
    result=service.await_asset_batch('r',batch,timeout_seconds=0,include_previews=False)['batch']
    assert calls==['creator_binary_keep'] and jobs.items['J0']['status']=='PUBLISHED'
    assert result['scene_imported'] and not result['decision_required']
    assert result['items'][0]['non_blocking_differences']==['Minor finish variation']
    again=service.await_asset_batch('r',batch,timeout_seconds=0,include_previews=False)['batch']
    assert calls==['creator_binary_keep'] and jobs.submissions==1
    assert not again['decision_required']


def test_rejected_asset_is_not_published_imported_or_offered_for_host_approval(ready):
    service,jobs,engine,batch,calls=prepare(ready,'reject')
    result=service.await_asset_batch('r',batch,timeout_seconds=0,include_previews=False)['batch']
    assert calls==[] and not result.get('scene_imported') and result['decision_required']==[]
    assert result['rejected_assets']==[jobs.items['J0']['asset_id']] and result['quality_rejections']
    assert jobs.accepts==0 and engine.calls==0


def test_publication_failure_is_technical_and_not_retried_twice_in_one_handoff(ready):
    service,jobs,engine,batch,calls=prepare(ready)
    jobs.manage=Mock(return_value={'ok':False})
    result=service.await_asset_batch('r',batch,timeout_seconds=0,include_previews=False)['batch']
    jobs.manage.assert_called_once()
    assert result['publication_exceptions'] and jobs.items['J0']['delivery_decision']=='keep'
    assert not result.get('scene_imported') and engine.calls==0


def test_short_card_discloses_differences_without_acceptance_request(tmp_path):
    rows=[dict(asset_id='ship',delivery_policy='binary_v1',delivery_decision='keep',
               non_blocking_differences=['gap'+str(i) for i in range(40)],review_required=False)]
    card=project({'run_root':str(tmp_path),'batch':{'items':rows,'decision_required':[]}},operation='await_asset_batch')['batch']
    disclosure=card['accepted_differences'][0]
    assert disclosure['action_required'] is False and disclosure['difference_count']==40
    assert len(disclosure['differences'])==3 and card['decision_required']==[]
