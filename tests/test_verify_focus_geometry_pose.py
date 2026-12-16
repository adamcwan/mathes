from copy import deepcopy
import json

import pytest

from native3d import advisor_bank as bank
from native3d import hierarchical_issues as hierarchy
from native3d import recommendation_priority as scoring
from native3d.verifier_runtime import ROOT, _validate


def setup(focus=True, decay=False):
    ledger = {'scene_identity': 'focus_test', 'pipeline': 'parallel_v1'}
    scoring.configure(ledger, {'parallel': {scoring.FOCUS_KEY: focus,
        'recommendation_decay': {'enabled': decay, 'weight': 10}}})
    return ledger


def row(ledger, name, family, subtype, score=80, objects=None):
    value = {'issue_id': name, 'objects': [name] if objects is None else objects,
        'family': family, 'subtype': subtype, 'severity_score': score, 'description': name,
        'global_decision': 'keep', 'status': 'open', 'actionability': 'repair'}
    bank.identify(ledger, value)
    return value


@pytest.mark.parametrize('subtype', ['shape', 'structure', 'proportion', 'pattern',
    'base_color', 'material_response', 'geometric_detail'])
def test_single_asset_appearance_family_has_ninety_percent_weight(subtype):
    ledger = setup()
    original = row(ledger, 'object', 'appearance_geometry', subtype)
    result = scoring.priority(ledger, original)
    assert result['priority_score'] == 72
    assert result['focus_multiplier'] == .9
    assert result['focus_scope'] == 'single_asset_appearance_geometry'
    assert result['severity_score'] == result['impact_score'] == original['severity_score'] == 80


@pytest.mark.parametrize('family,subtype', [('camera', 'framing'), ('lighting', 'distribution'),
    ('appearance_geometry', 'background_structure')])
def test_global_is_discounted_once(family, subtype):
    ledger = setup()
    result = scoring.priority(ledger, row(ledger, 'global', family, subtype, objects=[]))
    assert result['priority_score'] == 72
    assert result['focus_scope'] == 'global'


@pytest.mark.parametrize('family,subtype,objects', [('pose', 'position', ['p']),
    ('pose', 'scale', ['p']), ('orientation', 'orientation', ['p']),
    ('missing', 'missing', ['p']), ('collision', 'collision', ['p']),
    ('collision', 'collision', []), ('appearance_geometry', 'shape', ['a', 'b'])])
def test_other_scopes_and_unassigned_collision_are_not_discounted(family, subtype, objects):
    ledger = setup()
    result = scoring.priority(ledger, row(ledger, 'test', family, subtype, objects=objects))
    assert result['priority_score'] == 80 and result['focus_multiplier'] == 1


def test_weight_follows_unique_executed_repair_decay():
    ledger = setup(decay=True)
    value = row(ledger, 'shape', 'appearance_geometry', 'shape')
    iid = value['issue_instance_id']
    attempts = bank.bank(ledger)['attempts']
    attempts['a'] = {'attempt_id': 'one', 'issue_instance_id': iid, 'executed': True}
    attempts['alias'] = deepcopy(attempts['a'])
    result = scoring.priority(ledger, value)
    assert result['attempt_count'] == 1
    assert result['priority_before_focus'] == 70 and result['priority_score'] == 63
    assert result['severity_score'] == 80


def test_focus_alone_changes_actual_selection_before_asset_deduplication(monkeypatch):
    ledger = setup(decay=False)
    appearance = row(ledger, 'shape', 'appearance_geometry', 'shape', 85, ['same_asset'])
    pose = row(ledger, 'pose', 'pose', 'position', 80, ['same_asset'])
    diagnostic = row(ledger, 'diagnostic', 'collision', 'collision', 99)
    diagnostic.update(global_decision='review', actionability='diagnostic')
    for value in [appearance, pose, diagnostic]:
        value.update(scoring.priority(ledger, value))
    monkeypatch.setattr(hierarchy, 'executable', lambda *args: True)
    chosen, _ = hierarchy.select(ledger, [appearance, pose, diagnostic], {}, {}, set(), 6)
    assert chosen == [pose]
    assert not scoring.enabled(ledger) and scoring.ranking_enabled(ledger)


def test_disabled_switch_preserves_existing_decay_and_version():
    ledger = setup(focus=False, decay=True)
    result = scoring.priority(ledger, row(ledger, 'shape', 'appearance_geometry', 'shape'))
    assert result['priority_score'] == 80
    assert scoring.version(ledger) == 'parallel_v1:severity_minus_attempts'
    scoring.configure(ledger, {'parallel': {}})
    assert ledger[scoring.FOCUS_KEY] is False


@pytest.mark.parametrize('value', [None, 0, 1, 'true', {}])
def test_invalid_switch_cannot_silently_enable_focus(value):
    with pytest.raises(ValueError, match=scoring.FOCUS_KEY):
        scoring.configure({}, {'parallel': {scoring.FOCUS_KEY: value}})
    config = json.loads((ROOT/'configs/deployed_codex_compact.json').read_text('utf8'))
    config['verification']['parallel'][scoring.FOCUS_KEY] = value
    with pytest.raises(ValueError, match=scoring.FOCUS_KEY):
        _validate(config, 'compact')


@pytest.mark.parametrize('name', ['deployed_codex_compact.json'])
def test_active_profiles_enable_focus_without_changing_verifier_baseline(name):
    config = json.loads((ROOT/'configs'/name).read_text('utf8'))
    effective = _validate(config, 'compact')
    assert effective[scoring.FOCUS_KEY] is True
    assert effective['recommendation_decay'] == {'enabled': True, 'weight': 10}
    assert all(
        r['reasoning_effort'] == {'visual_overview':'high', 'visual_plausibility':'low', 'visual_global_priority':'medium'}.get(name,'low')
        for name, r in effective['roles'].items()
    )
