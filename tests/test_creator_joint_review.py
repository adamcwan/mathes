import copy
from types import SimpleNamespace

from PIL import Image
import pytest

from native3d.creator_joint_review import assess_joint,validate_joint_arguments
from native3d.specialists import legacy_imports

legacy_imports()
from agents.asset_verifier import AssetVerifier,AssetVerifierConfig
from assets.contracts import AssetJob


def quality(**updates):
    q={'verdict':'pass','sofa_identity':4.5,'part_completeness':4.5,
       'proportion_and_layout':4.0,'reference_similarity':4.2,'material_and_style':4.1,
       'multi_view_consistency':4.0,'render_legibility':4.5,'confidence':.9,
       'blocking_findings':[],'edit_suggestions':''}
    return {**q,**updates}


def setup(tmp_path,q=None,front='B'):
    paths=[]
    for i in range(9):
        p=tmp_path/f'view{i}.png';Image.new('RGB',(20,20),(i*20,40,60)).save(p);paths.append(str(p))
    job=AssetJob(job_id='a',request_id='r',idempotency_key='k',parent_run_id='run',
        asset_id='a',display_name='cabinet with contents',description='cabinet, two bottles on shelf',
        strategy_requested='3d_gen',reference_images=[{'uri':paths[0]}])
    calls=[]
    class Backend:
        model='model';base_url='http://localhost/v1';reasoning_effort='high';temperature=0;max_completion_tokens=4096
        def decide(self,**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(tool='submit_asset_and_front',arguments={
                'quality':q or quality(),'front':{'choice':front,'reason':'door face' if front!='none' else 'not observable'}})
    verifier=AssetVerifier(Backend(),config=AssetVerifierConfig())
    kwargs={'quality_paths':paths[1:5],'front_paths':dict(zip('ABCD',paths[5:9])),'folder':tmp_path/'joint'}
    return verifier,job,calls,kwargs


@pytest.mark.parametrize('q,expected',[(quality(),'pass'),(quality(confidence=.2),'revise'),
    (quality(sofa_identity=2),'revise'),(quality(blocking_findings=['missing major member']),'revise'),
    (quality(verdict='fail'),'fail')])
def test_joint_uses_exact_existing_numeric_gates(tmp_path,q,expected):
    verifier,job,calls,kw=setup(tmp_path,q)
    result=assess_joint(verifier,job,**kw)
    assert result.quality.verdict==expected and result.front_choice=='B'
    reference=verifier.report_from_decision(job,SimpleNamespace(tool='submit_asset_verdict',arguments=q))
    assert result.quality.model_dump()==reference.model_dump()
    assert len(calls)==1
    images=[p for p in calls[0]['messages'][1]['content'] if p['type']=='image_url']
    assert len(images)==9 and len(result.evidence)==9


def test_unknown_front_does_not_change_independent_quality(tmp_path):
    verifier,job,calls,kw=setup(tmp_path,front='none')
    result=assess_joint(verifier,job,**kw)
    assert result.quality.verdict=='pass' and result.front_choice=='none'


def test_joint_recovery_reuses_the_completed_model_result(tmp_path):
    verifier,job,calls,kw=setup(tmp_path)
    first=assess_joint(verifier,job,**kw);second=assess_joint(verifier,job,**kw)
    assert first.model_calls==1 and second.model_calls==0 and len(calls)==1
    assert first.quality.model_dump()==second.quality.model_dump()
    Image.new('RGB',(20,20),'yellow').save(kw['front_paths']['C'])
    assert assess_joint(verifier,job,**kw).model_calls==1 and len(calls)==2


def test_missing_actual_view_stops_before_model(tmp_path):
    verifier,job,calls,kw=setup(tmp_path);kw['front_paths'].pop('D')
    with pytest.raises(ValueError,match='four labeled'):assess_joint(verifier,job,**kw)
    assert not calls


def test_changed_image_during_model_call_is_not_saved_as_current_pass(tmp_path):
    verifier,job,calls,kw=setup(tmp_path)
    decide=verifier.backend.decide
    def mutate(**args):
        answer=decide(**args)
        Image.new('RGB',(20,20),'yellow').save(kw['front_paths']['B'])
        return answer
    verifier.backend.decide=mutate
    with pytest.raises(ValueError,match='E_JOINT_EVIDENCE_STALE'):
        assess_joint(verifier,job,**kw)
    assert len(calls)==1 and not list(kw['folder'].glob('*.json'))


@pytest.mark.parametrize('mutation',[
    lambda a:a['quality'].pop('confidence'),
    lambda a:a['quality'].update(confidence=float('nan')),
    lambda a:a['quality'].update(sofa_identity=True),
    lambda a:a['front'].update(choice='rotate freely'),
    lambda a:a.pop('front')])
def test_malformed_assessment_cannot_become_an_asset_pass(mutation):
    args={'quality':quality(),'front':{'choice':'A','reason':'front'}}
    mutation(args)
    with pytest.raises(ValueError):validate_joint_arguments(args)
