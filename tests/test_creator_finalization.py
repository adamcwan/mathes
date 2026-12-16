"""One-process finalization preserves the full inspector and numerical gates."""
import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from native3d import creator_finalization as finalization
from native3d.creator_finish_cache import write_canonical_receipt, canonical_receipt_current
from native3d.specialists import legacy_imports
legacy_imports()
from assets.validator import AssetValidator
from assets.canonicalize import build_canonicalize_bpy
from state.manifest_inspector import ManifestInspector,INSPECT_SCRIPT
from tools.blender.candidate_exec import _normalize_llm_bpy
from state.tool_result import ToolFailure
from test_creator_publication_cache import fixture as publication_fixture


def payload():
    return {'blender_version':'fixture','scene':{'mesh_count':2},'assets':[{
        'asset_id':'box','display_name':'Box','root_collection':'ASSET__box',
        'parts':[{'part_id':'whole_asset','object':'mesh'}],
        'bbox':{'min':[0,0,0],'max':[1,2,3],'center':[.5,1,1.5],'size':[1,2,3]}}],
        'orphan_objects':[{'name':'orphan','type':'MESH','mesh_stats':{'polygons':25}}]}


def prepared(tmp_path,monkeypatch,*,fault=None):
    candidate=tmp_path/'asset.blend';candidate.write_bytes(b'retained-mesh'*20)
    executable=tmp_path/'blender.exe';executable.write_bytes(b'fixture-only')
    inspector=ManifestInspector(executable)
    validator=AssetValidator(executable,inspector)
    raw=payload();calls=[]
    def run(args,**kwargs):
        calls.append(args)
        script=Path(args[-1]).read_text(encoding='utf-8');tree=ast.parse(script)
        statements=[n for n in tree.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
                    and getattr(n.value.func,'id',None)=='exec']
        assert len(statements)==2
        assert 'bpy.ops.wm.open_mainfile(filepath=' in script
        wrapper=statements[0].value.args[0].args[0].value
        code_path=next(n.value.args[0].value for n in ast.parse(wrapper).body if isinstance(n,ast.Assign)
                       and any(getattr(t,'id',None)=='code_path' for t in n.targets))
        assert Path(code_path).read_text(encoding='utf-8')==_normalize_llm_bpy(build_canonicalize_bpy(asset_id='box'))
        inspect=statements[1].value.args[0].args[0].value
        output=next(n.value.args[0].value for n in ast.parse(inspect).body if isinstance(n,ast.Assign)
                    and any(getattr(t,'id',None)=='OUT' for t in n.targets))
        assert inspect==INSPECT_SCRIPT.replace('__OUT_JSON__',str(Path(output)).replace('\\','\\\\'))
        if fault!='missing-json':
            Path(output).write_text('{bad-json' if fault=='invalid-json' else json.dumps(raw),encoding='utf-8')
        stdout='CA3D_EXEC_OK\nCA3D_INSPECT_OK\nCA3D_FINALIZATION_OK'
        if fault=='marker':stdout=stdout.replace('CA3D_INSPECT_OK','partial')
        return SimpleNamespace(returncode=1 if fault=='exit' else 0,stdout=stdout,stderr='')
    monkeypatch.setattr(finalization,'managed_run',run)
    return candidate,executable,inspector,validator,raw,calls


@pytest.mark.parametrize('budget',[None,10,100])
def test_bundled_report_exactly_matches_existing_full_validator(tmp_path,monkeypatch,budget):
    candidate,exe,inspector,validator,raw,calls=prepared(tmp_path,monkeypatch)
    manifest=inspector.manifest_from_payload(raw,candidate,checkpoint_id=0,manifest_version=0)
    monkeypatch.setattr(inspector,'inspect_blend',lambda *a,**kw:manifest)
    arguments={'asset_id':'box','required_parts':['missing-member'],
               'target_dimensions_m':[1,3,2],'poly_budget':budget}
    baseline=validator.validate_blend(candidate,**arguments)
    result=finalization.canonicalize_and_validate(exe,candidate,validator=validator,**arguments)
    assert result.model_dump()==baseline.model_dump()
    assert len(calls)==1 and result.poly_count==25
    assert (not result.ok)==(budget==10)
    assert any(w.code=='E_REQUIRED_PART_MISSING' for w in result.warnings)


@pytest.mark.parametrize('fault',['exit','marker','missing-json','invalid-json'])
def test_partial_local_operation_never_becomes_a_successful_gate(tmp_path,monkeypatch,fault):
    candidate,exe,_,validator,_,calls=prepared(tmp_path,monkeypatch,fault=fault)
    with pytest.raises(ToolFailure):
        finalization.canonicalize_and_validate(exe,candidate,asset_id='box',validator=validator)
    assert len(calls)==1


def test_requires_full_inspector_instead_of_a_reduced_manifest(tmp_path,monkeypatch):
    candidate,exe,_,validator,_,calls=prepared(tmp_path,monkeypatch)
    validator.inspector=SimpleNamespace(inspect_blend=lambda *a,**k:pytest.fail('No second process'))
    with pytest.raises(ToolFailure) as error:
        finalization.canonicalize_and_validate(exe,candidate,asset_id='box',validator=validator)
    assert error.value.error.code=='E_VALIDATOR_NO_INSPECTOR' and not calls


def test_missing_mesh_does_not_start_a_process(tmp_path,monkeypatch):
    candidate,exe,_,validator,_,calls=prepared(tmp_path,monkeypatch)
    candidate.unlink()
    with pytest.raises(ToolFailure):
        finalization.canonicalize_and_validate(exe,candidate,asset_id='box',validator=validator)
    assert not calls


@pytest.mark.parametrize('problem',['validator-unconfigured','validator-executable','inspector-executable','custom-inspector'])
def test_does_not_silently_replace_a_different_inspector_policy(tmp_path,monkeypatch,problem):
    candidate,exe,inspector,validator,_,calls=prepared(tmp_path,monkeypatch)
    if problem=='validator-unconfigured':validator.blender_command=None
    elif problem=='validator-executable':validator.blender_command=tmp_path/'different.exe'
    elif problem=='inspector-executable':inspector.blender_command=tmp_path/'different.exe'
    else:
        class CustomInspector(ManifestInspector):
            def inspect_blend(self,*args,**kwargs):raise AssertionError('Custom policy may not be bypassed')
        validator.inspector=CustomInspector(exe)
    with pytest.raises(ToolFailure) as error:
        finalization.canonicalize_and_validate(exe,candidate,asset_id='box',validator=validator)
    assert error.value.error.code=='E_VALIDATOR_NO_INSPECTOR' and not calls


def test_canonical_receipt_cannot_cross_candidate_revisions(tmp_path):
    _,job,candidate,validation=publication_fixture(tmp_path)
    write_canonical_receipt(candidate,job,validation)
    assert canonical_receipt_current(candidate,job,validation)
    job.revision+=1
    assert not canonical_receipt_current(candidate,job,validation)


def test_original_manifest_extractor_and_gate_source_is_not_reduced():
    # A full structural gate still covers asset root, parts, bbox/pose and
    # orphan polygon limits. Both callers must pass through the SAME checker.
    import inspect
    source=inspect.getsource(AssetValidator.validate_blend)
    assert 'self.inspector.inspect_blend' in source and 'self.validate_inspected_manifest' in source
    assert 'self.validate_manifest' in inspect.getsource(AssetValidator.validate_inspected_manifest)


def test_candidate_option_is_off_by_default_and_reaches_the_worker(tmp_path,monkeypatch):
    from agents.asset_subagent import AssetSubagentConfig
    from native3d.specialists import Specialists
    from native3d.storage import RunPaths
    from test_service import Engine
    assert not AssetSubagentConfig().fused_finalization
    monkeypatch.setenv('NATIVE3D_MODEL','offline');monkeypatch.setenv('NATIVE3D_API_KEY','offline')
    p=RunPaths(tmp_path);p.ensure();engine=Engine();engine.executable='unused'
    creator=Specialists({'asset_subagent':{'fused_finalization':True},
                        'clean_view_gate':{'enabled':False},'front_yaw_picker':{'enabled':False}}).creator(p,engine)
    assert creator.worker.llm_runner.__self__.config.fused_finalization
