"""Controlled reviews, cache isolation and real optional CPU encoder checks."""
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from native3d import advisor_similarity as sim, advisor_bank, hierarchical_issues as hierarchy
from native3d import strategy_taxonomy_v3 as tax, parallel_verifier as pv, visual_regions
from native3d.compact_policy import initial
from native3d.storage import write
from native3d.verifier_runtime import _validate

CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'deployed_codex_compact.json'
DARK = 'The whole room is much darker than the bright reference.'
DIM = 'The room is too dark throughout compared to the bright reference.'


def repairs():
    ledger = initial()
    ledger.update(scene_identity='demo', problem_policy='hierarchical_v1')
    b = advisor_bank.bank(ledger)
    b['mechanism_protocol'] = 'mechanism_v2'
    batch = []
    for i, desc in enumerate([DARK, DIM, 'The lamp leaves the left corner in shadow.']):
        issue = dict(issue_id=f'light{i}', objects=[], kind='visual_lighting', family='lighting',
                     subtype='brightness' if i < 2 else 'distribution', description=desc)
        hierarchy.bind(ledger, issue)
        attempt = dict(attempt_id=f'repair{i}', issue_ids=[issue['issue_id']],
                       execution_status='executed', execution_ref=f'receipt{i}', parameters={},
                       motivation='Mean reference brightness exceeds rendered brightness.',
                       mechanism='Adjust lamp power in proportion to the measured brightness deficit.',
                       actual_operation=f'Increase lamp energy from 200 to {240+40*i} W.')
        if i == 2:
            attempt.update(motivation='The unlit corner is occluded by a beam.',
                           mechanism='Translate the source to clear the obstruction at fixed power.',
                           actual_operation='Move the light along the X axis by 0.3 m.')
        batch.append(dict(issue=issue, attempt=attempt))
        advisor_bank.record(ledger, i, [attempt], [], [issue])
    return ledger, batch


def scene(index, desc, **extra):
    return dict(i=index, family='lighting', subtype='brightness', facets=[dict(description=desc)], **extra)


def finish(hints):
    # Synchronization for controlled inputs only. Production takes ready batches.
    for job in hints.jobs:
        job.result(timeout=15)


@pytest.fixture
def unit_encoder(monkeypatch):
    batches = []
    def embed(texts, cfg):
        batches.append(texts)
        return [[0.,1.] if 'Translate' in t else [1.,0.] for t in texts]
    monkeypatch.setattr(sim, '_load', lambda: (embed, None))
    sim._cache.cache_clear()
    yield batches
    sim._cache.cache_clear()


def test_switch_and_profile():
    cfg = json.loads(CONFIG.read_text('utf8'))
    parallel = cfg['verification']['parallel']
    assert parallel.pop('similarity_hints') is False
    original = _validate(cfg, 'compact')
    parallel['similarity_hints'] = False
    assert _validate(cfg, 'compact') == original
    parallel['similarity_hints'] = True
    assert _validate(cfg, 'compact') == dict(original, similarity_hints=True)
    parallel['similarity_hints'] = 'false'
    with pytest.raises(ValueError, match='similarity_hints'):
        _validate(cfg, 'compact')


def test_batch_scopes_and_limits(unit_encoder):
    hints = sim.SimilarityHints('scope')
    future = Future()
    future.set_result({'result':{'f':[[-1,8,'self',1,DARK,90],[-1,9,'self',1,DIM,80]]}})
    hints.observe(future)
    finish(hints)
    def trial(**extra):
        return hints.global_review([scene(0,DARK),scene(1,DIM,**extra)],'test')
    assert trial()['issues'] == [[0,1,1.]]
    assert not trial(objects=['chair'])
    assert not trial(presence_conflict=True)
    assert not trial(context_objects=['lamp'])
    assert not trial(relation_scope=True)
    assert not hints.global_review([scene(0,DARK)], 'other_split')
    assert not hints.global_review([scene(0,DARK),dict(scene(1,DARK),family='camera')], 'other')
    pairs = hints.global_review([scene(i,DARK) for i in range(12)], 'bounded')['issues']
    assert 0 < len(pairs) <= 6
    assert all(sum(i in p[:2] for p in pairs) <= 2 for i in range(12))


def test_full_review_only_changes_first_global_packet(tmp_path, monkeypatch, unit_encoder):
    def submit(fn, *args):
        future = Future()
        future.set_result(fn(*args))
        return future
    monkeypatch.setattr(sim, '_WORKER', SimpleNamespace(submit=submit))
    monkeypatch.setattr(pv, 'official_image', lambda *a: {'path':'current.png'})
    monkeypatch.setattr(pv, 'prepare_numeric', lambda *a: {})
    monkeypatch.setattr(visual_regions, 'prepare_regions', lambda *a,**kw: {'regions': [
        dict(region_id=f'R{i}', owner_ids=[], reference_roi=[(i-1)/2,0,i/2,1], pair_path=f'pair{i}.png')
        for i in (1, 2)]})
    monkeypatch.setattr(visual_regions, 'overview_images', lambda *args: ['reference.png', 'current.png'])
    calls = {}
    def fixed(system, payload, schema, images, dest, api):
        name = dest.name
        calls[name] = (system, payload, schema, images, api['model'], api['reasoning_effort'], api['max_output_tokens'])
        if name == 'global_round1_api':
            result = {'r': [[p['i'],0,0,'no visual evidence',0,0] for p in payload['candidates']]}
        else:
            items = [('brightness',DARK),('distribution',DIM)] if name == 'visual_region_1_api' else []
            result = {'f':[[-1,list(hierarchy.CATALOG).index(t),'self',1,d,60,0,0] for t,d in items], 'new':[]}
        write(dest/'result.json',dict(state='completed',model_requests=1,usage={}))
        return dict(result=result)
    monkeypatch.setattr(pv, 'structured_request', fixed)

    def run(enabled):
        calls.clear()
        cfg = json.loads(CONFIG.read_text('utf8'))
        cfg['verification']['parallel']['similarity_hints'] = enabled
        folder = tmp_path / str(enabled)
        task = dict(version=1, run_id='global', checks=['visual'], folder=str(folder),
                    snapshot={}, reference_image='reference.png', target_graph={'inventory':[]},
                    asset_bindings=[], manifest={'objects':{}})
        result = pv.verify(SimpleNamespace(config=cfg),task,None)
        assert result['status'] == 'completed'
        assert (folder/'advisor_similarity.json').exists() == enabled
        return deepcopy(calls), result['compact_verifier']
    plain, before = run(False)
    for i in (1, 2):
        assert plain[f'visual_region_{i}_api'][3] == [f'pair{i}.png']
    assert not unit_encoder
    enhanced, after = run(True)
    hints = enhanced['global_round1_api'][1].pop('similarity_hints')
    assert hints['issues'] == [[0,1,1.]]
    assert enhanced == plain and before == after
    assert run(False) == (plain,before)


def test_late_or_absent_never_waits_or_retries(monkeypatch):
    unresolved = Future()
    monkeypatch.setattr(sim, '_WORKER', SimpleNamespace(submit=lambda *a: unresolved))
    # Any attempt to wait for a result before completion would fail this test.
    def forbidden(*a, **kw):
        pytest.fail('waited for a blocked worker')
    monkeypatch.setattr(unresolved, 'result', forbidden)
    hints = sim.SimilarityHints('slow')
    rows = [scene(0,DARK),scene(1,DIM)]
    assert hints.global_review(rows,'test') is None
    assert hints.global_review(rows,'test') is None
    assert len(hints.jobs) == 1
    unresolved.set_exception(RuntimeError('worker stopped'))
    monkeypatch.delattr(unresolved, 'result')
    assert hints.global_review(rows,'test') is None
    assert len(hints.jobs) == 1


def test_run_local_cache_and_failure(unit_encoder, monkeypatch):
    for run in ('first','first','other'):
        hints = sim.SimilarityHints(run)
        hints._submit([DARK,DIM,DARK])
        finish(hints)
    assert unit_encoder == [[DARK,DIM],[DARK,DIM]]
    monkeypatch.setattr(sim, '_load', lambda: (None, 'FileNotFoundError'))
    hints = sim.SimilarityHints('absent')
    hints._submit([DARK,DIM])
    finish(hints)
    assert not hints.global_review([scene(0,DARK),scene(1,DIM)], 'test')
    assert hints._snapshot()[1] == [{'error':'FileNotFoundError'}]


def test_taxonomy_request_cache_and_execution_boundary(unit_encoder, tmp_path):
    ledger, batch = repairs()
    batch[2]['attempt']['execution_status'] = 'not_executed'
    calls = []
    def request(name, system, payload, *args, **kw):
        assert system == tax.CORE
        calls.append(deepcopy(payload))
        return dict(result=dict(p=[], a=[], n=[], m=[], v=[], invalid=[], pending=[]))
    hints = sim.SimilarityHints('taxonomy')
    hints.prefetch(batch, advisor_bank.bank(ledger), [])
    finish(hints)
    def run(h):
        return tax.run(ledger, [], batch, tmp_path, request, {}, similarity=h)
    assert run(hints)['model_requests'] == 1
    actual = calls[0].pop('similarity_hints')
    assert actual['issues'] == [['Q1','Q2',1.]]
    assert actual['strategies'] == [['A1','A2',1.]]
    assert run(hints)['cache_hit']
    assert run(None)['model_requests'] == 1
    assert calls[0] == calls[1]
    assert run(None)['cache_hit'] and len(calls) == 2
    assert len(ledger['taxonomy_cache']) == 2
    assert all(not c.get('strategy_type_id') for c in advisor_bank.bank(ledger)['attempts'].values())


def test_catalog_only_within_confirmed_scope_and_no_assignments(unit_encoder):
    ledger, batch = repairs()
    b = advisor_bank.bank(ledger)
    for sid,pid in [('S1','P_lighting'),('S2','P_camera')]:
        b['strategy_types'][sid] = dict(version=tax.VERSION, problem_type_id=pid,
            source_attempt_ids=['prior'], rule='Increase lamp power', action='Raise energy', basis='Too dim')
    hints = sim.SimilarityHints('one')
    hints.prefetch(batch[:1], b, [])
    finish(hints)
    payload, q, a, _, _ = tax.prepare(ledger, [], batch[:1], {})
    before = deepcopy(ledger)
    assert hints.taxonomy(payload, q, a, b)['strategies'] == [['A1','S1',1.]]
    assert ledger == before
    b['attempts'].clear()
    assert not hints.taxonomy(payload, q, a, b)


def test_different_assets_keep_attempt_counts(unit_encoder):
    ledger = dict(scene_identity='two', problem_policy='hierarchical_v1')
    targets = []
    for asset in ['one','two']:
        r = dict(issue_id=asset, objects=[asset], family='pose', subtype='support', severity_score=80,
                 description='Foot floats above the floor.')
        hierarchy.bind(ledger,r)
        targets.append(r)
    b = advisor_bank.bank(ledger)
    b['attempts']['C'] = dict(attempt_id='r', issue_instance_id=targets[0]['issue_instance_id'], executed=True)
    hints = sim.SimilarityHints('two')
    hints._submit([r['description'] for r in targets])
    finish(hints)
    before = deepcopy(ledger)
    q = {f'Q{i}':r for i,r in enumerate(targets)}
    data = dict(q=[[k,v['description'],'pose'] for k,v in q.items()],a=[],catalog={})
    assert hints.taxonomy(data,q,{},b)['issues'] == [['Q0','Q1',1.]]
    assert ledger == before
    assert targets[0]['issue_instance_id'] != targets[1]['issue_instance_id']
    assert [advisor_bank.priority(ledger,r)['attempt_count'] for r in targets] == [1,0]


@pytest.mark.skipif(not all((sim.MODEL_DIR/f).is_file() for f in sim.FILES), reason='optional model absent')
def test_actual_cpu_encoder_in_existing_taxonomy_request(tmp_path):
    pytest.importorskip('onnxruntime')
    pytest.importorskip('tokenizers')
    import os
    from pathlib import Path
    folder = Path(os.environ.get('MATHES_ADVISOR_DIR', sim.MODEL_DIR))
    if not all((folder / name).is_file() for name in sim.FILES):
        pytest.skip("Optional advisor model not installed")
    ledger, batch = repairs()
    hints = sim.SimilarityHints('real')
    hints.prefetch(batch, advisor_bank.bank(ledger), [])
    finish(hints)
    got = []
    def request(name, system, payload, *args, **kw):
        got.append(payload['similarity_hints'])
        return dict(result=dict(p=[],a=[],n=[],m=[],v=[],invalid=[],pending=[]))
    tax.run(ledger,[],batch,tmp_path,request,{},similarity=hints)
    assert len(got) == 1
    # A content cache must give identical vectors with and without neighbors.
    encoder, _ = sim._load()
    assert encoder([DARK], None)[0] == encoder([DIM, DARK], None)[1]
    assert len(encoder.tokens.encode('lamp').ids) < 10
    assert [p[:2] for p in got[0]['strategies']] == [['A1','A2']]
    assert [p[:2] for p in got[0]['issues']] == [['Q1','Q2']]
    assert hints.global_review([scene(0,DARK),scene(1,DIM)], 'global')['issues'][0][:2] == [0,1]
