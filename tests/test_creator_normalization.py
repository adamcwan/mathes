"""Full normalization inspection is reusable only for the exact saved bytes."""
import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from native3d import creator_normalization as capture
from native3d.storage import read,write
from native3d.specialists import legacy_imports
legacy_imports()
from assets.contracts import AssetJob
from agents.asset_subagent import AssetSubagent,AssetSubagentConfig,_LoopState
from state.manifest_inspector import ManifestInspector,INSPECT_SCRIPT
from state.sync_coordinator import ExecutionResult
from state.tool_result import ToolResult,ToolError
from tools.blender import candidate_exec
from test_creator_finalization import payload


def prepared(tmp_path,monkeypatch,*,fault=None):
    exe=tmp_path/'blender.exe';exe.write_bytes(b'offline-only')
    source=tmp_path/'empty.blend';source.write_bytes(b'empty-source'*20)
    target=tmp_path/'normalize/candidate.blend';target.parent.mkdir()
    calls=[];raw=payload()
    def execute(blender,src,dst,code,**kwargs):
        calls.append((src,dst,code,kwargs))
        inspect=kwargs['post_save_script']
        assert kwargs['timeout_seconds']==420
        output=next(n.value.args[0].value for n in ast.parse(inspect).body if isinstance(n,ast.Assign)
                    and any(getattr(t,'id',None)=='OUT' for t in n.targets))
        assert inspect==INSPECT_SCRIPT.replace('__OUT_JSON__',str(Path(output)).replace('\\','\\\\'))
        target.write_bytes(b'known-normalized-mesh'*20)
        if fault!='missing-json':Path(output).write_text('{bad' if fault=='bad-json' else json.dumps(raw),encoding='utf-8')
        return ExecutionResult(ok=fault!='execute',stdout='partial' if fault=='marker' else 'CA3D_INSPECT_OK')
    monkeypatch.setattr(candidate_exec,'execute_candidate',execute)
    result=capture.normalize_with_inspection(exe,source,target,'original-normalization-code')
    return result,target,ManifestInspector(exe),raw,calls


def test_capture_uses_original_script_and_rebinds_only_runtime_versions(tmp_path,monkeypatch):
    result,target,inspector,raw,calls=prepared(tmp_path,monkeypatch)
    assert result.ok and len(calls)==1 and calls[0][2]=='original-normalization-code'
    man=capture.captured_manifest(target,inspector,checkpoint_id=7,manifest_version=8)
    expected=inspector.manifest_from_payload(raw,target,checkpoint_id=7,manifest_version=8)
    assert man.model_dump()==expected.model_dump()
    assert man.checkpoint_id==7 and man.manifest_version==8


@pytest.mark.parametrize('change',['blend','payload','policy','blender','corrupt-json','custom-inspector'])
def test_changed_evidence_cannot_reuse_a_normalization_manifest(tmp_path,monkeypatch,change):
    _,target,inspector,_,_=prepared(tmp_path,monkeypatch)
    path=target.parent/'ninspect.json'
    if change=='blend':target.write_bytes(b'a yaw or other edit changes the bytes')
    elif change=='payload':
        row=read(path);row['payload']['scene']['mesh_count']=99;write(path,row)
    elif change=='policy':monkeypatch.setattr(capture,'policy',lambda:['different-policy'])
    elif change=='blender':
        other=tmp_path/'other.exe';other.write_bytes(b'other');inspector=ManifestInspector(other)
    elif change=='corrupt-json':path.write_text('{broken-json',encoding='utf-8')
    else:
        class Custom(ManifestInspector):pass
        inspector=Custom(inspector.blender_command)
    assert capture.captured_manifest(target,inspector,checkpoint_id=1,manifest_version=2) is None


@pytest.mark.parametrize('fault',['execute','missing-json','bad-json','marker'])
def test_partial_normalization_inspection_never_produces_a_receipt(tmp_path,monkeypatch,fault):
    result,target,_,_,_=prepared(tmp_path,monkeypatch,fault=fault)
    assert not result.ok and target.is_file() and not (target.parent/'ninspect.json').exists()


def test_wrong_payload_shape_is_a_cache_miss_even_with_a_valid_record_digest(tmp_path,monkeypatch):
    _,target,inspector,_,_=prepared(tmp_path,monkeypatch)
    path=target.parent/'ninspect.json';row=read(path);row['payload']=[]
    row['record_digest']=capture.digest({k:v for k,v in row.items() if k!='record_digest'});write(path,row)
    assert capture.captured_manifest(target,inspector,checkpoint_id=1,manifest_version=2) is None


def test_byte_identical_renamed_file_does_not_inherit_another_path_context(tmp_path,monkeypatch):
    _,target,inspector,_,_=prepared(tmp_path,monkeypatch)
    renamed=target.parent/'other.blend';renamed.write_bytes(target.read_bytes())
    assert capture.captured_manifest(renamed,inspector,checkpoint_id=1,manifest_version=2) is None


@pytest.mark.parametrize('cache_enabled,edit,expected_fresh',[(True,False,False),(True,True,True),(False,False,True)])
def test_workspace_sync_uses_current_versions_and_falls_back_after_edit(tmp_path,monkeypatch,cache_enabled,edit,expected_fresh):
    _,target,inspector,raw,_=prepared(tmp_path,monkeypatch)
    if edit:target.write_bytes(b'changed-real-geometry'*20)
    fresh=Mock(side_effect=lambda path,**kw:inspector.manifest_from_payload(raw,path,**kw))
    monkeypatch.setattr(inspector,'inspect_blend',fresh)
    folder=tmp_path/'workspace';folder.mkdir()
    paths=SimpleNamespace(scene_blend=folder/'scene.blend',scene_manifest=folder/'manifest.json',
        manifest_history_dir=folder/'manifests',checkpoint=lambda n:folder/'checkpoints'/f'{n}.blend')
    saved=[]
    ws=SimpleNamespace(paths=paths,inspector=inspector,
        load_state=lambda:{'next_checkpoint_id':4,'current_checkpoint_id':3,'manifest_version':7},
        save_state=lambda s:saved.append(copy.deepcopy(s)))
    sub=object.__new__(AssetSubagent);sub.config=AssetSubagentConfig(fused_normalization=cache_enabled)
    sub._sync_workspace_manifest(_LoopState(workspace=ws),blend_path=target)
    assert fresh.called==expected_fresh
    assert getattr(sub,'_normalization_manifest_hits',0)==int(not expected_fresh)
    man=read(paths.scene_manifest)
    assert man['checkpoint_id']==4 and man['manifest_version']==8
    assert paths.scene_blend.read_bytes()==target.read_bytes()==paths.checkpoint(4).read_bytes()
    assert saved[0]['current_checkpoint_id']==4 and saved[0]['next_checkpoint_id']==5


@pytest.mark.parametrize('code',['E_MANIFEST_INSPECT','E_MANIFEST_INVALID_JSON','E_BLENDER_TIMEOUT',
                               'E_BLENDER_NOT_FOUND','E_BLENDER_NO_SUCCESS_MARKER','E_BLEND_PROMOTE',
                               'E_ASSET_MISSING','E_ASSET_NOT_FOUND'])
def test_local_inspection_failures_never_open_paid_text_generation(code):
    sub=object.__new__(AssetSubagent);sub.config=AssetSubagentConfig(sub_creator_fast=True)
    sub.store=SimpleNamespace(append_event=Mock(),save=Mock())
    sub._resolve_generation_provider=Mock(side_effect=AssertionError('No upstream lookup or new task'))
    job=AssetJob(job_id='j',request_id='r',idempotency_key='k',parent_run_id='run',asset_id='box',display_name='box',strategy_requested='3d_gen')
    loop=_LoopState(workspace=SimpleNamespace())
    result=sub._fast_after_generation(job,loop,ToolResult(ok=False,tool='reference_to_mesh',
        summary='Existing mesh requires local recovery',error=ToolError.of(code,'Controlled local failure')),round_idx=0)
    assert not result.data['fast_fallback_allowed'] and result.data['fast_do_not_count']
    assert job.status=='FAILED_RETRYABLE' and job.error_code==code and loop.finished
    sub._resolve_generation_provider.assert_not_called()


@pytest.mark.parametrize('fault',['exit','post-marker'])
def test_execution_success_marker_alone_cannot_hide_a_failed_post_save(tmp_path,monkeypatch,fault):
    exe=tmp_path/'blender.exe';exe.write_bytes(b'fixture')
    target=tmp_path/'candidate.blend'
    def execute(command,**kw):
        script=Path(command[-1]).read_text(encoding='utf-8')
        assert 'bpy.ops.wm.open_mainfile(filepath=' in script and 'post_save_inspection' in script
        target.write_bytes(b'normalized-but-not-accepted')
        return SimpleNamespace(returncode=1 if fault=='exit' else 0,
            stdout='CA3D_EXEC_OK\n'+('CA3D_EXEC_POST_SAVE_OK' if fault=='exit' else ''),stderr='')
    monkeypatch.setattr(candidate_exec,'managed_run',execute)
    result=candidate_exec.execute_candidate(exe,tmp_path/'source.blend',target,'original-code',post_save_script='print("full inspection")')
    assert not result.ok and result.error_code=='E_MANIFEST_INSPECT'


def test_new_normalization_capture_is_default_off():
    assert not AssetSubagentConfig().fused_normalization


def test_optional_receipt_write_failure_keeps_original_fresh_inspection_route(tmp_path,monkeypatch):
    monkeypatch.setattr(capture,'write',Mock(side_effect=PermissionError('Optional cache receipt blocked')))
    result,target,inspector,_,_=prepared(tmp_path,monkeypatch)
    assert result.ok and target.is_file()
    assert capture.captured_manifest(target,inspector,checkpoint_id=1,manifest_version=2) is None


def test_optional_receipt_policy_io_failure_is_not_an_asset_rejection(tmp_path,monkeypatch):
    monkeypatch.setattr(capture,'policy',Mock(side_effect=PermissionError('Cache policy file is temporarily locked')))
    result,target,inspector,_,_=prepared(tmp_path,monkeypatch)
    assert result.ok and target.is_file()
    assert capture.captured_manifest(target,inspector,checkpoint_id=1,manifest_version=2) is None
