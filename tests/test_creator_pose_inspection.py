"""Merged rigid yaw keeps the original transform, full probe and fail-closed recovery."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from native3d import creator_pose_inspection as pose
from native3d.creator_review_cache import digest,file_digest
from native3d.storage import read,write
from native3d.specialists import legacy_imports
legacy_imports()
from assets.apply_yaw import build_apply_yaw_z_code
from assets.front_yaw_picker import FrontYawPicker
from agents.asset_subagent import AssetSubagentConfig
from state.sync_coordinator import ExecutionResult


def fixture(tmp_path,monkeypatch):
    exe=tmp_path/'blender.exe';exe.write_bytes(b'never launched')
    blend=tmp_path/'candidate.blend';blend.write_bytes(b'before exact bytes')
    folder=tmp_path/'front';calls=[]
    def execute(blender,source,target,code,**kw):
        assert blender==exe and source==blend.resolve()==target
        assert code==build_apply_yaw_z_code(90)
        assert kw=={'timeout_seconds':300,'capture_kind':'pose'}
        assert read(folder/'pose_apply.json')['status']=='applying'
        assert next(folder.glob('before_*.blend')).read_bytes()==b'before exact bytes'
        calls.append(code);blend.write_bytes(b'after canonical yaw')
        return ExecutionResult(ok=True)
    monkeypatch.setattr(pose,'normalize_with_inspection',execute)
    return exe,blend,folder,calls


def test_single_apply_records_exact_completed_mesh_and_does_not_repeat(tmp_path,monkeypatch):
    exe,blend,folder,calls=fixture(tmp_path,monkeypatch)
    for _ in range(2):
        assert pose.apply_with_inspection(exe,blend,folder,build_apply_yaw_z_code(90)).ok
    assert len(calls)==1
    row=read(folder/'pose_apply.json')
    assert row['status']=='completed' and row['after_sha256']==file_digest(blend)
    assert row['before_sha256']==file_digest(row['backup'])
    assert row['record_digest']==digest({k:v for k,v in row.items() if k!='record_digest'})


def test_returned_failure_restores_before_image_and_allows_only_explicit_retry(tmp_path,monkeypatch):
    exe,blend,folder,calls=fixture(tmp_path,monkeypatch)
    execute=pose.normalize_with_inspection
    def fail(*a,**kw):
        execute(*a,**kw)
        return ExecutionResult(ok=False,error_code='E_MANIFEST_INSPECT')
    monkeypatch.setattr(pose,'normalize_with_inspection',fail)
    result=pose.apply_with_inspection(exe,blend,folder,build_apply_yaw_z_code(90))
    assert not result.ok and len(calls)==1 and blend.read_bytes()==b'before exact bytes'
    assert read(folder/'pose_apply.json')['status']=='failed_restored'
    monkeypatch.setattr(pose,'normalize_with_inspection',execute)
    assert pose.apply_with_inspection(exe,blend,folder,build_apply_yaw_z_code(90)).ok
    assert len(calls)==2 and blend.read_bytes()==b'after canonical yaw'


@pytest.mark.parametrize('changed',[False,True])
def test_unknown_child_never_restores_or_runs_again_even_if_bytes_look_original(tmp_path,monkeypatch,changed):
    exe,blend,folder,calls=fixture(tmp_path,monkeypatch)
    def unknown(*a,**kw):
        calls.append('unknown spawn')
        if changed:blend.write_bytes(b'partially saved scene')
        raise OSError('child ownership unknown')
    monkeypatch.setattr(pose,'normalize_with_inspection',unknown)
    with pytest.raises(OSError):pose.apply_with_inspection(exe,blend,folder,build_apply_yaw_z_code(90))
    retained=blend.read_bytes()
    assert read(folder/'pose_apply.json')['status']=='applying'
    with pytest.raises(RuntimeError,match='E_FRONT_APPLY_UNKNOWN'):
        pose.apply_with_inspection(exe,blend,folder,build_apply_yaw_z_code(90))
    assert len(calls)==1 and blend.read_bytes()==retained
    assert next(folder.glob('before_*.blend')).read_bytes()==b'before exact bytes'


@pytest.mark.parametrize('change',['mesh','code','receipt','backup','blender'])
def test_changed_pose_contract_or_record_cannot_reapply(tmp_path,monkeypatch,change):
    exe,blend,folder,calls=fixture(tmp_path,monkeypatch)
    pose.apply_with_inspection(exe,blend,folder,build_apply_yaw_z_code(90))
    code=build_apply_yaw_z_code(90)
    if change=='mesh':blend.write_bytes(b'separately edited')
    elif change=='code':code=build_apply_yaw_z_code(-90)
    elif change=='receipt':
        row=read(folder/'pose_apply.json');row['after_sha256']='forged';write(folder/'pose_apply.json',row)
    elif change=='backup':
        # Restoration is only allowed after the returned child failure; a
        # pre-existing but changed before-image cannot be overwritten/reused.
        blend.write_bytes(b'before exact bytes')
        row=read(folder/'pose_apply.json');row['status']='failed_restored'
        row['record_digest']=digest({k:v for k,v in row.items() if k!='record_digest'})
        write(folder/'pose_apply.json',row);Path(row['backup']).write_bytes(b'changed backup')
    else:exe.write_bytes(b'different Blender identity')
    with pytest.raises(RuntimeError,match='E_FRONT_APPLY_UNKNOWN'):
        pose.apply_with_inspection(exe,blend,folder,code)
    assert len(calls)==1


def test_completion_write_failure_retains_unknown_state_not_fake_success(tmp_path,monkeypatch):
    exe,blend,folder,calls=fixture(tmp_path,monkeypatch)
    original=pose.write
    def fail_completed(path,row):
        if row['status']=='completed':raise PermissionError('receipt blocked')
        return original(path,row)
    monkeypatch.setattr(pose,'write',fail_completed)
    with pytest.raises(PermissionError):pose.apply_with_inspection(exe,blend,folder,build_apply_yaw_z_code(90))
    assert read(folder/'pose_apply.json')['status']=='applying' and len(calls)==1
    with pytest.raises(RuntimeError,match='E_FRONT_APPLY_UNKNOWN'):
        pose.apply_with_inspection(exe,blend,folder,build_apply_yaw_z_code(90))
    assert blend.read_bytes()==b'after canonical yaw'


@pytest.mark.parametrize('enabled',[False,True])
def test_picker_uses_original_yaw_code_and_only_opt_in_combined_path(tmp_path,monkeypatch,enabled):
    from assets import front_yaw_picker as front
    blend=tmp_path/'mesh.blend';blend.write_bytes(b'before')
    calls=[]
    def original(exe,source,target,code,**kw):
        assert code==build_apply_yaw_z_code(90);calls.append('original')
        target.write_bytes(b'old-route-yaw');return ExecutionResult(ok=True)
    def combined(exe,source,folder,code,**kw):
        assert code==build_apply_yaw_z_code(90);calls.append('combined')
        source.write_bytes(b'new-route-yaw');return ExecutionResult(ok=True)
    monkeypatch.setattr(front,'execute_candidate',original)
    monkeypatch.setattr(pose,'apply_with_inspection',combined)
    picker=FrontYawPicker(SimpleNamespace(),blender_command=tmp_path/'unused')
    result=picker.finish_choice(blend_path=blend,out_dir=tmp_path/'front',choice='B',reason='mock',raw={},
        paths={},blender_guard=nullcontext,capture_manifest=enabled)
    assert result.ok and result.applied and result.pending_yaw_deg==0
    assert calls==['combined' if enabled else 'original']


@pytest.mark.parametrize('choice',['A','none'])
def test_no_rotation_choices_do_not_start_combined_processing(tmp_path,monkeypatch,choice):
    blend=tmp_path/'mesh.blend';blend.write_bytes(b'unmodified')
    monkeypatch.setattr(pose,'apply_with_inspection',Mock(side_effect=AssertionError('No yaw required')))
    picker=FrontYawPicker(SimpleNamespace(),blender_command=tmp_path/'unused')
    result=picker.finish_choice(blend_path=blend,out_dir=tmp_path/'front',choice=choice,reason='mock',raw={},
        paths={},capture_manifest=True)
    assert result.ok and not result.applied and blend.read_bytes()==b'unmodified'


def test_combined_picker_does_not_retry_a_failed_full_inspection(tmp_path,monkeypatch):
    blend=tmp_path/'mesh.blend';blend.write_bytes(b'original restored')
    apply=Mock(return_value=ExecutionResult(ok=False,error_code='E_MANIFEST_INSPECT'))
    monkeypatch.setattr(pose,'apply_with_inspection',apply)
    picker=FrontYawPicker(SimpleNamespace(),blender_command=tmp_path/'unused')
    result=picker.finish_choice(blend_path=blend,out_dir=tmp_path/'front',choice='B',reason='mock',raw={},
        paths={},capture_manifest=True)
    assert not result.ok and not result.applied and result.pending_yaw_deg==90
    assert apply.call_count==1


def test_combined_pose_inspection_default_is_off():
    assert not AssetSubagentConfig().fused_pose_inspection


def test_joint_review_passes_opt_in_without_changing_model_or_verdict(tmp_path,monkeypatch):
    from test_creator_joint_flow import fixture as joint_fixture
    from native3d.creator_joint_flow import review_and_apply
    sub,job,loop,candidate,views,calls=joint_fixture(tmp_path,monkeypatch)
    sub.config=SimpleNamespace(fused_pose_inspection=True)
    original=sub.front_yaw_picker.finish_choice;forwarded=[]
    def apply(**kw):
        forwarded.append(kw.pop('capture_manifest'));return original(**kw)
    monkeypatch.setattr(sub.front_yaw_picker,'finish_choice',apply)
    report,journal=review_and_apply(sub,job,loop,candidate,views,round_index=0)
    assert forwarded==[True] and report.verdict=='pass' and journal['status']=='completed'
    assert calls['model']==calls['apply']==1


def test_pose_capture_updates_workspace_without_a_second_inspection(tmp_path,monkeypatch):
    from test_creator_normalization import prepared
    from agents.asset_subagent import AssetSubagent,_LoopState
    result,target,inspector,raw,_=prepared(tmp_path,monkeypatch)
    path=target.parent/'ninspect.json';row=read(path);row['capture_kind']='pose'
    row['record_digest']=digest({k:v for k,v in row.items() if k!='record_digest'});write(path,row)
    monkeypatch.setattr(inspector,'inspect_blend',Mock(side_effect=AssertionError('No second Blender probe')))
    folder=tmp_path/'ws'
    paths=SimpleNamespace(scene_blend=folder/'scene.blend',scene_manifest=folder/'manifest.json',
        manifest_history_dir=folder/'history',checkpoint=lambda n:folder/f'checkpoint{n}.blend')
    saved=[];workspace=SimpleNamespace(paths=paths,inspector=inspector,
        load_state=lambda:{'next_checkpoint_id':2,'manifest_version':3},save_state=lambda s:saved.append(s))
    sub=object.__new__(AssetSubagent);sub.config=AssetSubagentConfig(fused_pose_inspection=True)
    sub._sync_workspace_manifest(_LoopState(workspace=workspace),blend_path=target)
    assert sub._pose_manifest_hits==1 and getattr(sub,'_normalization_manifest_hits',0)==0
    assert saved[0]['manifest_version']==4 and read(paths.scene_manifest)['checkpoint_id']==2
