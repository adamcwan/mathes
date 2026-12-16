"""Offline prompt-stop and target-correction regression; no paid requests."""
import copy
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from native3d.specialists import legacy_imports
from native3d.external_scene import _target
from native3d.storage import read,write,digest
from native3d.delivery import project
from test_assisted_build import setup_assisted
legacy_imports()
from agents.asset_subagent import AssetSubagent,_LoopState
from agents.asset_tool_schemas import asset_tool_schemas_for_strategy
from state.tool_result import ToolResult,ToolFailure
from test_creator_efficiency import job


@pytest.mark.parametrize('text',['x'*900,'x'*1024,'x'*1066,'中'*900])
def test_overflow_fails_before_provider_resolution_or_workspace(text):
    sub=object.__new__(AssetSubagent)
    sub._resolve_generation_provider=Mock(side_effect=AssertionError('must stop before provider'))
    with pytest.raises(ToolFailure) as exc:
        sub._run_mesh_generation(job(),_LoopState(workspace=None),
            {'mode':'text_to_3d','provider':'hunyuan3d','prompt':text},tool_name='text2mesh',round_idx=0,require_plan=False)
    assert exc.value.error.code=='E_PROMPT_TOO_LONG'
    assert exc.value.error.details['max_characters']==899
    assert not exc.value.error.retryable and not exc.value.error.details['provider_submitted']
    sub._resolve_generation_provider.assert_not_called()


@pytest.mark.parametrize('text',['x'*899,'中'*899])
def test_899_characters_pass_prompt_gate(text):
    sub=object.__new__(AssetSubagent);sub.replay_glb_path=None
    sub._fixture_forbidden_for_3d_gen=lambda *a:False
    sub._resolve_generation_provider=Mock(side_effect=RuntimeError('passed prompt gate'))
    with pytest.raises(RuntimeError,match='passed prompt gate'):
        sub._run_mesh_generation(job(),_LoopState(workspace=None),
            {'mode':'text_to_3d','provider':'hunyuan3d','prompt':text},tool_name='text2mesh',round_idx=0,require_plan=False)
    sub._resolve_generation_provider.assert_called_once()


def test_prompt_error_immediately_terminates_without_another_decision():
    sub=object.__new__(AssetSubagent);sub.store=SimpleNamespace(append_event=Mock(),save=Mock())
    sub.backend=SimpleNamespace(decide=Mock());j=job();loop=_LoopState(workspace=None)
    e=ToolFailure.of('E_PROMPT_TOO_LONG','stop immediately').error
    result=ToolResult(ok=False,tool='text2mesh',summary='overlong',error=e)
    assert sub._prompt_limit_terminal(j,loop,result) is j
    assert j.status=='FAILED_FINAL' and j.error_code=='E_PROMPT_TOO_LONG' and loop.finished
    sub.backend.decide.assert_not_called()
    assert sub._prompt_limit_terminal(j,loop,ToolResult(ok=True,tool='text2mesh',summary='ok')) is None


@pytest.mark.parametrize('fast',[False,True])
def test_tool_schema_and_description_give_same_prompt_limit(fast):
    rows=asset_tool_schemas_for_strategy('3d_gen',sub_creator_fast=fast)
    schema=next(t['function']for t in rows if t['function']['name']=='text2mesh')
    assert schema['parameters']['properties']['prompt']['maxLength']==899
    assert '900' in schema['description']


def graph():
    from native3d.perception_contract import Relation
    return {'inventory':[{'instance_id':'chair','label':'chair'},{'instance_id':'table','label':'table'}],
        'relations':[Relation(subject='chair',relation='facing',target='table',frame='object_front',confidence=.69).model_dump(mode='json')]}


def test_short_relation_patch_removes_full_saved_relation_and_deduplicates_aliases():
    source=graph();before=copy.deepcopy(source);summary={}
    patch={'reason':'Reference shows side arrangement','relations_remove':[
        {'subject':'chair','relation':'faces','target':'table','frame':'object_front'},
        {'subject':'chair','relation':'facing','target':'table','frame':'object_front'}]}
    assert _target(source,patch,summary)['relations']==[]
    assert summary['relation_removals']==1 and source==before
    assert _target(source,patch)['relations']==[]


def test_missing_frame_is_allowed_only_when_unambiguous():
    source=graph();selector={'subject':'chair','relation':'faces','target':'table'}
    assert _target(source,{'reason':'reference','relations_remove':[selector]})['relations']==[]
    source['relations'].append({**source['relations'][0],'frame':'world_horizontal'})
    with pytest.raises(ValueError,match='AMBIGUOUS'):_target(source,{'reason':'reference','relations_remove':[selector]})
    selector['frame']='object_front'
    assert len(_target(source,{'reason':'reference','relations_remove':[selector]})['relations'])==1


def test_zero_match_returns_error_instead_of_silent_success():
    with pytest.raises(ValueError,match='NO_MATCH'):
        _target(graph(),{'reason':'reference','relations_remove':[{'subject':'table','relation':'faces','target':'chair'}]})


def test_first_verify_correction_persists_and_returns_compact_count(setup_assisted):
    s,e,v,scene,source=setup_assisted
    g=read(source);g['inventory'].append({'instance_id':'table','label':'table'});g['relations']=graph()['relations'];write(source,g)
    patch=source.parent/'correction.json';write(patch,{'base_sha256':digest(source),'reason':'Reference is side arrangement',
        'relations_remove':[{'subject':'chair','relation':'faces','target':'table'}]})
    before=digest(source)
    card=s.verify_scene('run',scene_path=str(scene),perception_ref=str(source),target_overrides_path=str(patch))
    assert card['target_patch_summary']['relation_removals']==1
    assert project(card,persist=False)['target_patch_summary']['relation_removals']==1
    assert read(s.paths('run').state)['target_graph']['relations']==[]
    s.verify_scene('run',scene_path=str(scene))
    assert read(s.paths('run').state)['target_graph']['relations']==[] and digest(source)==before
