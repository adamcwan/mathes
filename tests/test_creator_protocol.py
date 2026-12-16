from types import SimpleNamespace
import pytest
from native3d.protocol import validate_decision
from native3d.specialists import legacy_imports


def test_replay_premature_finish_is_rejected_before_dispatch():
    # Same shape as the first real response, but there are no actual tool results.
    bad=SimpleNamespace(tool='finish_asset',arguments={'final_summary':'Created and verified','rationale':'Done'})
    offered=[{'function':{'name':'set_plan','parameters':{'type':'object'}}}]
    with pytest.raises(ValueError,match='UNAVAILABLE_ACTION'):validate_decision(bad,offered)


def test_wrong_arguments_cannot_reach_executor():
    offered=[{'function':{'name':'execute_code','parameters':{'type':'object','properties':{'code':{'type':'string'}},'required':['code']}}}]
    with pytest.raises(ValueError):validate_decision(SimpleNamespace(tool='execute_code',arguments={}),offered)


@pytest.mark.parametrize('geometry,visual,verified,expected',[(0,None,-1,'E_ASSET_EMPTY'),(1,None,1,'E_VERIFY_REQUIRED'),(2,'pass',1,'E_VERIFY_STALE')])
def test_completion_requires_real_fresh_geometry_and_visual_evidence(geometry,visual,verified,expected):
    legacy_imports()
    from agents.asset_subagent import AssetSubagent
    from state.tool_result import ToolFailure
    job=SimpleNamespace(strategy_requested='procedural',internal_plan=SimpleNamespace(parts=['cover']))
    loop=SimpleNamespace(last_geometry_action_id=geometry,last_verified_action_id=verified,
                         latest_visual=SimpleNamespace(verdict=visual) if visual else None)
    sub=SimpleNamespace(config=SimpleNamespace(tool_profile='v2'))
    with pytest.raises(ToolFailure) as exc:AssetSubagent._finish(sub,job,loop,{},require_visual_pass=True)
    assert exc.value.error.code==expected
