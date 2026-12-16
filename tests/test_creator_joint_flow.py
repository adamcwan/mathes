import shutil
from types import SimpleNamespace

from PIL import Image
import pytest

from native3d.creator_joint_flow import prepare_front, review_and_apply, completed_joint_report
from native3d.storage import read, write
from native3d.specialists import legacy_imports

legacy_imports()
from agents.asset_verifier import AssetVerifier, AssetVerifierConfig
from assets.front_yaw_picker import FrontYawPicker
from assets.scheduler import AssetScheduler
from assets.contracts import AssetJob


def fixture(tmp_path, monkeypatch):
    ref = tmp_path / 'ref.png'
    Image.new('RGB', (20,20), 'red').save(ref)
    source = tmp_path / 'candidate.blend'
    source.write_bytes(b'geometry-before-yaw')
    current = tmp_path / 'workspace.blend'
    shutil.copy2(source, current)
    calls = {'render':0, 'model':0, 'apply':0, 'sync':0}
    class Backend:
        model='offline'; base_url='offline'; reasoning_effort='high'; temperature=0; max_completion_tokens=4096
        def decide(self, **kw):
            calls['model'] += 1
            assert kw['tools'][0]['function']['name'] == 'submit_asset_and_front'
            return SimpleNamespace(tool='submit_asset_and_front', arguments={'quality':{
                'verdict':'pass','sofa_identity':4.5,'part_completeness':4.5,
                'proportion_and_layout':4.5,'reference_similarity':4.5,'material_and_style':4.5,
                'multi_view_consistency':4.5,'render_legibility':4.5,'confidence':.9,
                'blocking_findings':[],'edit_suggestions':''},
                'front':{'choice':'B','reason':'offline fixed response'}})
    job = AssetJob(job_id='j',request_id='r',idempotency_key='k',parent_run_id='run',
                   asset_id='cabinet',display_name='cabinet',description='cabinet with contents',
                   strategy_requested='3d_gen',reference_images=[{'uri':str(ref)}])
    scheduler = AssetScheduler()
    picker = FrontYawPicker(Backend(),blender_command=tmp_path / 'not-used')
    def render(blend, folder):
        assert scheduler._counters.blender == 1
        calls['render'] += 1
        folder.mkdir(parents=True,exist_ok=True)
        paths={}
        for i,label in enumerate('ABCD'):
            path=folder/(label+'.png')
            Image.new('RGB',(20,20),(i*40,40,60)).save(path)
            paths[label]=path
        return paths
    def apply(**kw):
        calls['apply'] += 1
        with kw['blender_guard']():
            kw['blend_path'].write_bytes(b'geometry-after-canonical-yaw')
        return SimpleNamespace(ok=True,to_dict=lambda:{'ok':True,'choice':'B','applied':True})
    monkeypatch.setattr(picker,'render_four_views',render)
    monkeypatch.setattr(picker,'finish_choice',apply)
    def sync(loop,blend_path):
        assert scheduler._counters.blender == 1
        calls['sync'] += 1
        shutil.copy2(blend_path,current)
    sub=SimpleNamespace(store=SimpleNamespace(job_dir=lambda _:tmp_path/'job',save=lambda _:None,
        append_event=lambda *a:None),scheduler=scheduler,front_yaw_picker=picker,
        verifier=AssetVerifier(Backend(),config=AssetVerifierConfig()),_sync_workspace_manifest=sync)
    front=prepare_front(sub,job,source,tmp_path/'ignored-deep-path')
    candidate=SimpleNamespace(blend_path=str(source),metadata={'front_pick':front})
    loop=SimpleNamespace(workspace=SimpleNamespace(current_candidate_path=lambda:current))
    views=[]
    for i in range(4):
        path=tmp_path/f'quality{i}.png'
        Image.new('RGB',(20,20),(i*30,100,50)).save(path)
        views.append(str(path))
    return sub,job,loop,candidate,views,calls


def test_repeat_submission_never_repeats_model_or_yaw(tmp_path,monkeypatch):
    sub,job,loop,candidate,views,calls=fixture(tmp_path,monkeypatch)
    report,journal=review_and_apply(sub,job,loop,candidate,views,round_index=0)
    assert report.verdict=='pass' and calls=={'render':1,'model':1,'apply':1,'sync':1}
    assert job.usage.verifier_calls==1
    assert journal['before_sha256']!=journal['after_sha256']
    assert journal['status']=='completed' and len(journal['evidence'])==9
    # Normal verification folders may be overwritten on another local attempt.
    Image.new('RGB',(20,20),'yellow').save(views[0])
    again,receipt=review_and_apply(sub,job,loop,candidate,views,round_index=1)
    assert again.verdict=='pass' and receipt['cache_reused']
    assert calls=={'render':1,'model':1,'apply':1,'sync':1}


@pytest.mark.parametrize('change',['front_image','task','backend','receipt'])
def test_stale_submission_stops_before_repeat_yaw(tmp_path,monkeypatch,change):
    sub,job,loop,candidate,views,calls=fixture(tmp_path,monkeypatch)
    review_and_apply(sub,job,loop,candidate,views,round_index=0)
    if change=='front_image':
        Image.new('RGB',(20,20),'yellow').save(candidate.metadata['front_pick']['image_paths']['A'])
    elif change=='task':job.description='different members'
    elif change=='backend':sub.verifier.backend.temperature=.5
    else:
        path=tmp_path/'job'/'j'/next((tmp_path/'job'/'j').iterdir()).name/'joint_application.json'
        row=read(path);row['quality']['verdict']='fail';write(path,row)
    with pytest.raises(RuntimeError,match='E_JOINT_(EVIDENCE_STALE|SPEC_CHANGED)'):
        review_and_apply(sub,job,loop,candidate,views,round_index=1)
    assert calls['apply']==1 and calls['model']==1


def test_failed_local_apply_reuses_assessment_without_new_model(tmp_path,monkeypatch):
    sub,job,loop,candidate,views,calls=fixture(tmp_path,monkeypatch)
    apply=sub.front_yaw_picker.finish_choice
    monkeypatch.setattr(sub.front_yaw_picker,'finish_choice',lambda **kw:(_ for _ in ()).throw(OSError('local processing failed')))
    with pytest.raises(OSError):review_and_apply(sub,job,loop,candidate,views,round_index=0)
    assert calls['model']==1 and calls['apply']==0
    monkeypatch.setattr(sub.front_yaw_picker,'finish_choice',apply)
    report,_=review_and_apply(sub,job,loop,candidate,views,round_index=1)
    assert report.verdict=='pass' and calls['model']==calls['apply']==1
    assert job.usage.verifier_calls==1


def test_sync_failure_after_yaw_never_applies_yaw_again(tmp_path,monkeypatch):
    sub,job,loop,candidate,views,calls=fixture(tmp_path,monkeypatch)
    sub._sync_workspace_manifest=lambda *a,**kw:(_ for _ in ()).throw(OSError('sync failed'))
    with pytest.raises(OSError):review_and_apply(sub,job,loop,candidate,views,round_index=0)
    with pytest.raises(RuntimeError,match='E_JOINT_EVIDENCE_STALE'):
        review_and_apply(sub,job,loop,candidate,views,round_index=1)
    assert calls['apply']==calls['model']==1


def test_render_configuration_change_invalidates_front_reuse(tmp_path,monkeypatch):
    sub,job,loop,candidate,views,calls=fixture(tmp_path,monkeypatch)
    first=candidate.metadata['front_pick']
    assert prepare_front(sub,job,candidate.blend_path,tmp_path)['folder']==first['folder']
    assert calls['render']==1
    sub.front_yaw_picker.config.elevation_deg=30
    newer=prepare_front(sub,job,candidate.blend_path,tmp_path)
    assert calls['render']==2 and first['folder']!=newer['folder']
    assert all(__import__('pathlib').Path(p).is_file() for p in first['image_paths'].values())


def test_completed_canonical_mesh_recovers_quality_without_front_or_model(tmp_path,monkeypatch):
    sub,job,loop,candidate,views,calls=fixture(tmp_path,monkeypatch)
    review_and_apply(sub,job,loop,candidate,views,round_index=0)
    copied=tmp_path/'recovery.blend'
    shutil.copy2(candidate.blend_path,copied)
    report,evidence=completed_joint_report(sub,job,copied)
    assert report.verdict=='pass' and evidence['model_calls_this_call']==0
    assert evidence['front_result']['applied'] and calls['model']==calls['apply']==1
    assert completed_joint_report(sub,job,copied,record_path=evidence['record_path'])[0].verdict=='pass'
    copied.write_bytes(b'different-geometry')
    with pytest.raises(RuntimeError,match='E_JOINT_EVIDENCE_STALE'):
        completed_joint_report(sub,job,copied,record_path=evidence['record_path'])


def test_unconfirmed_yaw_cannot_be_reapplied_by_task_restart(tmp_path,monkeypatch):
    sub,job,loop,candidate,views,calls=fixture(tmp_path,monkeypatch)
    review_and_apply(sub,job,loop,candidate,views,round_index=0)
    path=next((tmp_path/'job'/'j').glob('*/joint_application.json'))
    row=read(path);row['status']='applying';row.pop('record_digest');row.pop('after_sha256');write(path,row)
    with pytest.raises(RuntimeError,match='E_JOINT_APPLY_UNKNOWN'):
        completed_joint_report(sub,job,candidate.blend_path)
    assert calls['model']==calls['apply']==1


def test_fused_rendering_requires_joint_judgment():
    from agents.asset_subagent import AssetSubagentConfig
    with pytest.raises(ValueError,match='requires joint_quality_front'):
        AssetSubagentConfig(fused_review_rendering=True)
