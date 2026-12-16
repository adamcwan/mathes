"""Text-led generation retains an explicit, provenance-labelled review target."""
from types import SimpleNamespace
from unittest.mock import Mock
import time
import pytest
from PIL import Image
from native3d.specialists import legacy_imports
legacy_imports()
from assets.contracts import AssetJob
from native3d.creator_quick_review import assess,QuickReviewInputError,PROTOCOL
from native3d.creator_review_cache import file_digest
from native3d.creator_review_recovery import record_failure,request_resume
from native3d.storage import write,read


def fixture(tmp_path):
    root=tmp_path/'j';folder=root/'j/views/cache'
    target=root/'generator/masks/m1/front.png'
    target.parent.mkdir(parents=True)
    Image.new('RGB',(20,20),'white').save(target)
    write(root/'generator/reference_operation.json',{'mask_id':'m1','stage':'mesh'})
    write(target.parent/'multiview_manifest.json',{'primary_view':'front',
        'view_paths':{'front':str(target)},'view_sha256':{'front':file_digest(target)}})
    views={}
    for label in 'PQ':
        p=root/(label+'.png');Image.new('RGB',(20,20),'gray').save(p);views[label]=str(p)
    job=AssetJob(job_id='j',request_id='r',idempotency_key='k',parent_run_id='run',
        asset_id='person',display_name='person',description='one standing person',strategy_requested='3d_gen')
    backend=Mock()
    backend.decide.return_value=SimpleNamespace(tool='submit_asset_and_front',arguments={
        'decision':'keep','front':'A','issues':[]})
    verifier=SimpleNamespace(backend=backend)
    return root,folder,target,views,job,verifier


def test_optional_reference_reviews_three_images_with_truthful_provenance(tmp_path):
    root,folder,target,views,job,verifier=fixture(tmp_path)
    result=assess(verifier,job,views,folder)
    assert result.quality.verdict=='pass'
    assert result.evidence[0]['role']=='generated_conditioning_not_original_reference'
    parts=verifier.backend.decide.call_args.kwargs['messages'][1]['content']
    assert sum(p['type']=='image_url' for p in parts)==3
    assert any('do not claim fidelity' in p.get('text','') for p in parts)
    assert job.reference_images==[]


@pytest.mark.parametrize('change',['missing','hash','outside','declared_unreadable'])
def test_bad_conditioning_never_sends_review_or_claims_a_pass(tmp_path,change):
    root,folder,target,views,job,verifier=fixture(tmp_path)
    if change=='missing':target.unlink()
    if change=='hash':target.write_bytes(b'changed')
    if change=='outside':
        manifest=read(target.parent/'multiview_manifest.json');manifest['view_paths']['front']=str(tmp_path/'outside.png')
        write(target.parent/'multiview_manifest.json',manifest)
    if change=='declared_unreadable':
        from assets.contracts import ReferenceImageRef
        job.reference_images=[ReferenceImageRef(uri=str(tmp_path/'missing.png'))]
    with pytest.raises(QuickReviewInputError):assess(verifier,job,views,folder)
    verifier.backend.decide.assert_not_called()


def test_review_resume_has_new_bounded_deadline_not_generation_deadline(tmp_path):
    root,folder,target,views,job,verifier=fixture(tmp_path)
    source=root/'candidate.blend';source.write_bytes(b'retained')
    job.status='FAILED_RETRYABLE';job.error_code='E_FAST_VERIFY'
    record_failure(root,job,source,{'request_id':'local','request_delivery':'not_sent','unknown_outcome':False})
    now=time.time();request_resume(root,job)
    saved=read(root/'generator/review_resume.json')
    assert now<saved['deadline_epoch']<=time.time()+600
    assert saved['review_only'] and source.read_bytes()==b'retained'


def test_review_worker_ignores_expired_generation_batch_only_for_explicit_recovery(tmp_path):
    from native3d.specialists import Specialists
    from native3d.storage import RunPaths
    paths=RunPaths(tmp_path/'run');paths.ensure()
    root,folder,target,views,job,verifier=fixture(paths.root/'asset_jobs')
    job.status='QUEUED'
    sp=Specialists({})
    sp._creator_batch_owner=lambda *a:{'batch_id':'old','deadline_epoch':time.time()-100}
    sp._run_creator_pipeline=Mock(return_value='review-result')
    service=SimpleNamespace(store=SimpleNamespace(load=lambda _:job,job_dir=lambda _:root,append_event=Mock()))
    write(root/'generator/review_resume.json',{'review_only':True,'deadline_epoch':time.time()+100})
    assert sp._process_creator_job(paths,service,None,'j',0)=='review-result'
    sp._run_creator_pipeline.assert_called_once()
    (root/'generator/review_resume.json').unlink()
    sp._run_creator_pipeline.reset_mock()
    sp._process_creator_job(paths,service,None,'j',0)
    assert job.error_code=='E_BATCH_DEADLINE'
    sp._run_creator_pipeline.assert_not_called()
