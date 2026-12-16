"""Save/verify adapters supply bookkeeping without asking agents for audit tokens."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import pytest

from native3d import repair_records as rr, advisor_bank as bank
from native3d import strategy_taxonomy_v3 as tax
from native3d.compact_policy import initial
from native3d.host_build import save_scene
from native3d.storage import write


def attempt(**extra):
    return dict(issue_ids=['I1'], attempt_id='A1', actual_operation='material_edit',
                motivation='Reference paving is irregular; current paving is a grid.',
                mechanism='Use irregular cell boundaries in the editable floor shader.',
                parameters={'cell_scale': 4.2}, execution_status='completed', **extra)


def issue():
    return dict(issue_id='I1', objects=['floor'], family='appearance_geometry',
                category='asset_appearance', kind='visual_appearance_geometry',
                description='Paving pattern is too regular')


def test_plural_receipts_survive_save_and_ingestion(tmp_path, monkeypatch):
    def save(**kw):
        Path(kw['filepath']).write_bytes(b'saved scene')
    monkeypatch.setitem(sys.modules, 'bpy', SimpleNamespace(
        data=SimpleNamespace(filepath=''),
        context=SimpleNamespace(scene={}),
        ops=SimpleNamespace(wm=SimpleNamespace(save_as_mainfile=save))))
    path = tmp_path/'scene.blend'
    save_scene(path, repair_attempts=[attempt(execution_refs=['log:1', 'receipt:2'])])
    saved = json.loads(path.with_suffix('.native3d.jsonl').read_text())
    journal = tmp_path/'state/native_saves/s.json'
    write(journal, {'records': [saved]})
    task = dict(run_root=str(tmp_path), compare_version=1, version=2,
                events=[dict(ok=True, action_id=7, after_version=2,
                             native_save_record_path=str(journal))])
    row, = rr.collect(task, {}, None)
    assert row['execution_ref'] == 'log:1'
    assert row['source_refs'] == ['log:1', 'receipt:2']
    assert tax.invalid_reason(row) is None


def test_journal_supplies_missing_reference_and_dedupes_explicit_report(tmp_path):
    a = attempt()
    journal = tmp_path/'state/native_saves/s.json'
    write(journal, {'records': [{'sha256': 'saved-sha', 'repair_attempts': [a]}]})
    task = dict(run_root=str(tmp_path), compare_version=1, version=2,
                snapshot={'scene_sha256': 'current-sha'},
                events=[dict(ok=True, action_id=7, after_version=2,
                             native_save_record_path=str(journal))])
    row, = rr.collect(task, {}, [a])
    assert row['execution_ref'].startswith('repair:')
    assert row['execution_provenance']['scene_sha256'] == 'saved-sha'
    assert row['execution_provenance']['kind'] == 'native_save_journal'
    assert row['event_ids'] == [7]
    assert task['repair_ingestion']['duplicate_records'] == 1
    assert tax.invalid_reason(row) is None


def test_explicit_report_uses_snapshot_without_claiming_individual_execution_proof(tmp_path):
    row, = rr.collect({'run_root':str(tmp_path), 'snapshot':{'scene_sha256':'s'}}, {}, [attempt()])
    assert row['execution_provenance']['kind'] == 'host_report_bound_to_snapshot'
    assert tax.invalid_reason(row) is None
    unbound, = rr.collect({'run_root':str(tmp_path)}, {}, [attempt()])
    assert tax.invalid_reason(unbound) == 'EXECUTION_UNCONFIRMED'


@pytest.mark.parametrize('status,reason', [
    ('not_executed','NOT_EXECUTED'), ('proposed','EXECUTION_UNCONFIRMED'),
    ('unknown','EXECUTION_UNCONFIRMED'), ('failed','EXECUTION_UNCONFIRMED')])
def test_binding_a_saved_scene_never_promotes_execution_status(tmp_path, status, reason):
    a=attempt();a['execution_status']=status
    row, = rr.collect({'run_root':str(tmp_path), 'snapshot':{'scene_sha256':'s'}}, {}, [a])
    assert row['execution_status']==status and tax.invalid_reason(row)==reason


def test_false_executed_alias_does_not_default_to_executed():
    a=attempt(executed=False);a.pop('execution_status')
    assert rr.clean(a)['execution_status']=='not_executed'


def test_missing_actual_method_or_basis_is_not_fabricated(tmp_path):
    a=attempt();a.pop('motivation')
    row, = rr.collect({'run_root':str(tmp_path), 'snapshot':{'scene_sha256':'s'}}, {}, [a])
    assert tax.invalid_reason(row)=='MISSING_BASIS'
    a.pop('actual_operation')
    with pytest.raises(ValueError): rr.clean(a)


def test_richer_duplicate_attaches_real_receipts_without_an_extra_attempt(tmp_path):
    task={'run_root':str(tmp_path),'snapshot':{'scene_sha256':'s'}}
    row, = rr.collect(task, {}, [attempt(), attempt(execution_refs=['log:1','receipt:2'])])
    assert row['execution_ref']=='log:1' and 'execution_provenance' not in row
    assert row['source_refs']==['log:1','receipt:2']


def test_receipt_repair_unblocks_classification_without_duplicating_effect(tmp_path):
    ledger=initial();b=bank.bank(ledger);b['mechanism_protocol']='mechanism_v2'
    q=issue();bank.identify(ledger,q)
    a=attempt()
    effects=[dict(issue_id='I1',attempt_id='A1',outcome='improved',effect_score=.5,evidence_refs=['E'])]
    bank.record(ledger,2,[a],effects)
    payload,qs,ats,rejected,_=tax.prepare(ledger,[],[{'issue':q,'attempt':a}],{})
    assert rejected=={'A1':'EXECUTION_UNCONFIRMED'}
    fixed, = rr.collect({'run_root':str(tmp_path),'snapshot':{'scene_sha256':'s'}},{},[a])
    bank.record(ledger,2,[fixed],effects)
    case, = b['attempts'].values()
    assert case['classification_status']=='pending' and case['effect_score']==.5
    assert case['execution_ref']==fixed['execution_ref']
    payload,qs,ats,rejected,_=tax.prepare(ledger,[],[{'issue':q,'attempt':fixed}],{})
    assert not rejected and len(payload['a'])==1
    # Deterministic model stub tests the contract, not semantic model quality.
    card=dict(ref='N1',problem='appearance_geometry',name='Irregular surface pattern',
              basis='Pattern differs from reference',rule='Use irregular cell boundaries',
              action='Edit native surface shader',when='Editable surface pattern',exclude='',op='material_edit')
    result=tax.commit(ledger,{'p':[['Q1','appearance_geometry']],'a':[['A1','N1']],'n':[card]},qs,ats,rejected)
    assert result['attempt_bindings']==1 and result['new_strategies']==1
    assert len(b['attempts'])==1 and case['effect_score']==.5


def test_subtype_scope_survives_normalization():
    scope={'subtype':'pattern','member_ref':'self'}
    assert rr.clean(attempt(target_scope=scope))['target_scope']==scope


def test_global_camera_permission_survives_repeated_attempts():
    from native3d.parallel_advice import allowed_for
    ledger=initial();b=bank.bank(ledger);b['mechanism_protocol']='mechanism_v2'
    q=issue();q.update(objects=[],family='camera',category='global',kind='visual_camera')
    bank.identify(ledger,q)
    for i in range(3):
        a=attempt();a.update(attempt_id='A'+str(i),actual_operation='camera',parameters={'quota_used':1})
        bank.record(ledger,i,[a],[])
    allowed,note=allowed_for(ledger,q,{}, {}, set())
    assert 'camera' in allowed
