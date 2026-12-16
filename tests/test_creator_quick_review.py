from pathlib import Path
from types import SimpleNamespace
import pytest
from PIL import Image
from native3d.specialists import legacy_imports
legacy_imports()
from agents.asset_verifier import AssetVerifier,AssetVerifierConfig
from assets.contracts import AssetJob,VisualVerificationReport
from native3d.creator_joint_review import assess_joint
from native3d.creator_quick_review import PROTOCOL,validate,report
from native3d.creator_joint_flow import review_and_apply,completed_joint_report
from native3d.storage import read


@pytest.mark.parametrize('decision,issues,verdict',[('keep',[],'pass'),('reject',['Missing the chair back'],'fail')])
def test_three_images_tiny_contract_no_invented_scores_and_cache(tmp_path,decision,issues,verdict):
    paths={}
    for name in ['ref','P','Q']:
        p=tmp_path/(name+'.png');Image.new('RGB',(30,30),'white').save(p);paths[name]=str(p)
    calls=[]
    class Backend:
        model='offline';base_url='offline';reasoning_effort='low';temperature=0;max_completion_tokens=256
        def decide(self,**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(tool='submit_asset_and_front',arguments={'decision':decision,'front':'A','issues':issues})
    verifier=AssetVerifier(Backend(),config=AssetVerifierConfig(delivery_policy='binary_v1',review_mode=PROTOCOL))
    job=AssetJob(job_id='j',request_id='r',idempotency_key='k',parent_run_id='r',asset_id='chair',display_name='chair',
        strategy_requested='3d_gen',reference_images=[{'uri':paths['ref']}])
    result=assess_joint(verifier,job,quality_paths=[],front_paths={k:paths[k] for k in 'PQ'},folder=tmp_path/'cache')
    assert len(result.evidence)==3 and result.quality.verdict==verdict
    parts=calls[0]['messages'][1]['content']
    assert sum(p['type']=='image_url' for p in parts)==3
    assert set(calls[0]['tools'][0]['function']['parameters']['properties'])=={'decision','front','issues'}
    assert result.quality.average_score is None and result.quality.sofa_identity is None and result.quality.confidence is None
    restored=VisualVerificationReport.model_validate(result.quality.model_dump())
    assert restored.compute_average() is None
    job.verifier_reports.append(restored)
    assert AssetJob.model_validate(job.model_dump()).verifier_reports[0].average_score is None
    cached=assess_joint(verifier,job,quality_paths=[],front_paths={k:paths[k] for k in 'PQ'},folder=tmp_path/'cache')
    assert cached.model_calls==0 and len(calls)==1
    # Same small result can be recovered through the existing report interface.
    recovered=verifier.report_from_decision(job,SimpleNamespace(arguments=result.raw['quality']))
    assert recovered.verdict==verdict and recovered.average_score is None
    full=AssetVerifier(Backend(),config=AssetVerifierConfig(delivery_policy='binary_v1'))
    assert full.report_from_decision(job,SimpleNamespace(tool='submit_asset_verdict',arguments=result.raw['quality'])).assessment_status=='incomplete'


@pytest.mark.parametrize('raw',[
    {'decision':'keep','front':'C','issues':['please edit']},
    {'decision':'reject','front':'C','issues':[]},
    {'decision':'keep','front':'P','issues':[]},
    {'decision':'keep','front':'none','issues':[],'score':5},
])
def test_malformed_quick_decisions_are_not_fabricated_passes(raw):
    with pytest.raises(ValueError):validate(raw)


def test_quick_report_can_finish_without_score_ranking(tmp_path):
    from agents.asset_subagent import _visual_feedback,AssetSubagent
    r=report({'decision':'keep','front':'none','issues':[]})
    assert 'avg=' not in _visual_feedback(r)
    assert 'confidence=' not in _visual_feedback(r)
    # A basic verdict does not become a zero-score best-of snapshot.
    AssetSubagent._record_scored_snapshot(None,None,SimpleNamespace(latest_visual=r))
