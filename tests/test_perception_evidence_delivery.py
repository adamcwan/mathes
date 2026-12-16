"""Regression: invalid advisory layout must not orphan selected reference caches."""
from pathlib import Path

import pytest
from PIL import Image

from native3d import reference_bricks as rb
from native3d.geometry_auto import resolve_request
from native3d.storage import read, write, digest
from test_bounded_perception import OfflineRun


def test_zero_thickness_yields_partial_report_and_retains_typed_inputs(tmp_path):
    run = OfflineRun(tmp_path)
    original = run.call

    def call(cfg, role, *args, **kwargs):
        result = original(cfg, role, *args, **kwargs)
        if role == 'spatial':
            result['layout']['ground'] = {'position_xyz': [0, 0, 0], 'size_wdh': [4, 5, 0]}
        return result

    run.call = call
    receipt = run.invoke()
    folder = tmp_path/'run'
    assert receipt['status'] == 'partial' and receipt['submission_accepted']
    report = read(folder/'perception.json')
    assert report['layout']['ground'] is None
    assert report['layout']['piano']['size_wdh'] == [1, 1, 1]
    invalid = read(folder/'layout_validation.json')['invalid_rows']
    assert invalid[0]['raw_layout']['size_wdh'] == [4, 5, 0]
    context, status = rb._load_geometry_context(folder, folder/'reference.png', None, 'moge2')
    assert status['status'] == 'validated' and Path(context['geometry_path']).is_file()
    assert read(folder/'reference_mask_bindings.json')
    assert len(run.executions) == 1 and run.roles.count('spatial') == 1 and run.closed


def test_selected_cache_published_even_if_unrelated_merge_fails(tmp_path, monkeypatch):
    from native3d import perception_fixed_flow as base
    run = OfflineRun(tmp_path, revise=True)
    folder = tmp_path/'run'

    def fail(*args):
        selected = read(folder/'selected_evidence.json')
        assert selected['attempt_dir'].endswith('attempt_2')
        context = read(folder/'reference_geometry.json')
        assert context['geometry_provider'] == 'vggt'
        assert context['reference_sha256'] == digest(folder/'reference.png')
        assert read(folder/'reference_mask_bindings.json')
        raise ValueError('Unrelated semantic merge failure')

    monkeypatch.setattr(base, 'merge_result', fail)
    with pytest.raises(ValueError, match='Unrelated semantic'):
        run.invoke()
    receipt = read(folder/'receipt.json')
    assert receipt['status'] == 'failed' and not receipt['submission_accepted']
    assert receipt['report_path'] is None and Path(receipt['evidence_ref']).is_file()
    assert not (folder/'perception.json').exists() and run.closed
    assert read(folder/'perception_evidence.json')['raw_measurements_ref'].endswith('attempt_2\\measurements.json')


def test_invalid_semantic_binding_does_not_orphan_valid_reference_evidence(tmp_path):
    run = OfflineRun(tmp_path)
    original = run.call

    def call(cfg, role, *args, **kwargs):
        result = original(cfg, role, *args, **kwargs)
        if role == 'spatial':
            result['bindings'] = {'piano': 'nonexistent_mask_candidate'}
        return result

    run.call = call
    with pytest.raises(ValueError, match='unknown candidate'):
        run.invoke()
    folder = tmp_path/'run'
    context, status = rb._load_geometry_context(folder, folder/'reference.png', None, 'moge2')
    assert context and status['status'] == 'validated'
    assert read(folder/'reference_mask_bindings.json')
    assert read(folder/'receipt.json')['status'] == 'failed'
    assert len(run.executions) == 1 and run.closed


def test_verifier_cache_miss_never_starts_geometry_or_pose_inference(tmp_path, monkeypatch):
    folder = tmp_path/'retained'
    folder.mkdir()
    Image.new('RGB', (40, 40), 'gray').save(folder/'reference.png')
    write(folder/'perception.json', {'assets': {}, 'scene_graph': [], 'layout': {}})
    calls = []
    prepare = rb.prepare

    def inspect(source, config, *, run_sam=True):
        calls.append((config['allow_auto_geometry'], run_sam))
        return prepare(source, config, run_sam=run_sam)

    def forbidden(*args, **kwargs):
        pytest.fail('Cache-only verification must not launch a provider subprocess')

    monkeypatch.setattr(rb, 'prepare', inspect)
    monkeypatch.setattr(rb.subprocess, 'run', forbidden)
    task = {'reference_image': str(folder/'reference.png'), 'perception_source': str(folder/'perception.json'),
            'folder': str(tmp_path/'verification'), 'target_graph': {'inventory': []}}
    result = resolve_request(task, {'activation': 'auto_cached_reference', 'precompute_reference': True,
                                    'allow_auto_geometry': True, 'reference_timeout_seconds': 600})
    assert calls == [(False, False)]
    assert result['reference'] == {}


def test_verifier_reuses_published_context_without_new_inference(tmp_path, monkeypatch):
    from test_reference_evidence_recovery import fixture
    folder, private = fixture(tmp_path)
    from pipeline import camera_fit
    rb.publish_geometry_context(folder, private)

    def forbidden(*args, **kwargs):
        pytest.fail('Valid retained evidence must not refit or invoke providers')

    monkeypatch.setattr(rb.subprocess, 'run', forbidden)
    monkeypatch.setattr(camera_fit, 'fit_plane', forbidden)
    task = {'reference_image': str(folder/'reference.png'), 'perception_source': str(folder/'perception.json'),
            'folder': str(tmp_path/'verification'), 'target_graph': {'inventory': []}}
    result = resolve_request(task, {'activation': 'auto_cached_reference', 'precompute_reference': True,
                                    'geometry_provider': 'moge2'})
    assert result['reference']['camera_path'] == private['camera']['cache_path']
    assert result['reference']['geometry_path'] == private['geometry']
