import ast
from copy import deepcopy
import inspect

from native3d import repair_experience as rx, repair_packets as pk, verification_evidence as ve
from test_validation_plumbing import ready


def test_known_transaction_state_contract_covers_direct_reads():
    fields = set()
    for fn in (rx._commit_v1, rx._facts, rx.enabled):
        for node in ast.walk(ast.parse(inspect.getsource(fn))):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == 'state':
                assert isinstance(node.slice, ast.Constant)
                fields.add(node.slice.value)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'state':
                assert node.func.attr == 'get' and isinstance(node.args[0], ast.Constant)
                fields.add(node.args[0].value)
    assert fields <= set(ve.EXPERIENCE_TRANSACTION_FIELDS)


def test_unneeded_history_is_not_copied_and_facts_remain_isolated():
    class NeverCopy:
        def __deepcopy__(self, memo):
            raise AssertionError('Unrelated scene history must not enter experience transaction')
    state = {'version': 1, 'repair_experience': {'cases': {}},
             'manifest': {'objects': {'a': {'x': [1]}}}, 'reports': NeverCopy()}
    trial = ve._experience_trial_state(state, rx._commit_v1)
    assert 'reports' not in trial
    trial['manifest']['objects']['a']['x'].append(2)
    trial['repair_experience']['cases']['x'] = 1
    assert state['manifest']['objects']['a']['x'] == [1]
    assert state['repair_experience']['cases'] == {}


def test_unknown_callback_retains_full_state_isolation():
    state = {'reports': [{'x': [1]}], 'repair_experience': {'cases': {}}}
    trial = ve._experience_trial_state(state, lambda *args: None)
    trial['reports'][0]['x'].append(2)
    assert state['reports'][0]['x'] == [1]


def test_complete_commit_matches_original_full_copy(monkeypatch):
    state, context, report, iid = ready()
    state['unrelated_history'] = [{'unchanged': [1, 2, 3]}]
    original_state, original_report = deepcopy(state), deepcopy(report)
    expected_state, expected_report = deepcopy(state), deepcopy(report)
    with monkeypatch.context() as patch:
        patch.setattr(ve, '_experience_trial_state', lambda s, cb: deepcopy(s))
        expected = pk.commit(expected_state, expected_report, deepcopy(context), rx._commit_v1)
    result = pk.commit(state, report, deepcopy(context), rx._commit_v1)
    assert result == expected and state == expected_state and report == expected_report
    assert state['unrelated_history'] == original_state['unrelated_history']
    assert state['repair_experience']['cases']
    # Repeated receipt remains idempotent under the optimized implementation.
    again = pk.commit(state, report, deepcopy(context), rx._commit_v1)
    assert len(state['repair_experience']['cases']) == 1
    assert again['repair_receipts'][0]['case_id'] == result['repair_receipts'][0]['case_id']
