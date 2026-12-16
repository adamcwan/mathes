import importlib.util
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from native3d.specialists import legacy_imports

legacy_imports()
from tools.asset.generate_clean_view import run_generate_clean_view_set, CleanViewReviewUnavailable

ROOT = Path(__file__).resolve().parents[1]


def generator(calls):
    def generate(**kw):
        calls.append(kw)
        kw['output_path'].parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (8, 8), 'blue').save(kw['output_path'])
    return SimpleNamespace(generate=generate)


@pytest.mark.parametrize('first', ['unavailable', 'hard_fail'])
def test_second_anchor_correction_then_pass_keeps_multiview(tmp_path, first):
    calls = []
    verdicts = iter([first, 'pass'])
    def gate(**kw):
        return {'classification': next(verdicts), 'score_total': 20, 'correction_prompt': 'Remove the second machine.'}
    result = run_generate_clean_view_set(masks_dir=tmp_path, target_description='one machine',
        prompt='one target', image_client=generator(calls), view_strategy='front_lr', anchor_gate=gate)
    assert len(calls) == 4  # two anchors and two supplementary views
    assert len(result.view_paths) == 3 and result.gate_status == 'pass'
    assert 'FINAL' in calls[1]['prompt']
    if first == 'hard_fail':assert 'Remove the second machine.' in calls[1]['prompt']
    else:assert 'reviewer was unavailable' in calls[1]['prompt'] and 'number of main bodies' in calls[1]['prompt']


def test_two_unknown_reviews_block_mesh_and_resume_without_new_images(tmp_path):
    calls = []
    kwargs = dict(masks_dir=tmp_path, target_description='one machine', prompt='one target',
                  image_client=generator(calls), view_strategy='front_lr', output_id='mask_stable')
    with pytest.raises(CleanViewReviewUnavailable) as error:
        run_generate_clean_view_set(**kwargs, anchor_gate=lambda **kw: {'classification': 'unavailable'})
    assert len(calls) == 2
    manifest = json.loads(Path(error.value.manifest_path).read_text(encoding='utf-8'))
    assert manifest['anchor_gate']['status'] == 'unavailable' and not manifest['view_paths']
    assert not (tmp_path/'mask_stable/front.png').exists()
    result = run_generate_clean_view_set(**kwargs, anchor_gate=lambda **kw: {'classification': 'pass'})
    assert result.gate_status == 'pass' and len(calls) == 4
    assert sum('anchor_attempt' in str(c['output_path']) for c in calls) == 2


def test_review_outage_is_retryable_and_never_opens_text_fallback():
    from agents.asset_subagent import AssetSubagent
    from state.tool_result import ToolResult
    from state.tool_result import ToolError
    sub = object.__new__(AssetSubagent)
    sub.config = SimpleNamespace(sub_creator_fast=True)
    sub.store = SimpleNamespace(append_event=Mock(), save=Mock())
    job = SimpleNamespace(status='RUNNING')
    loop = SimpleNamespace(finished=False)
    result = ToolResult(ok=False, tool='reference_to_mesh', summary='review unavailable',
                        error=ToolError.of('E_CLEAN_VIEW_REVIEW_UNAVAILABLE', 'retained images'))
    result = sub._fast_after_generation(job, loop, result, round_idx=0)
    assert job.status == 'FAILED_RETRYABLE' and loop.finished
    assert result.data['fast_do_not_count'] and not result.data['fast_fallback_allowed']


def test_legacy_unavailable_view_cannot_bypass_gate_on_resume(tmp_path):
    from agents.asset_subagent import AssetSubagent
    from state.tool_result import ToolFailure
    views = run_generate_clean_view_set(masks_dir=tmp_path, target_description='machine',
        prompt=None, image_client=generator([]), view_strategy='front_only', output_id='mask_legacy')
    manifest = Path(views.manifest_path)
    data = json.loads(manifest.read_text(encoding='utf-8'))
    data['anchor_gate']['status'] = 'unavailable'
    manifest.write_text(json.dumps(data), encoding='utf-8')
    sub = object.__new__(AssetSubagent)
    sub._masks_dir = lambda job: tmp_path
    sub.store = SimpleNamespace(save=Mock())
    sub._run_mesh_generation = Mock(side_effect=AssertionError('No mesh allowed'))
    loop = SimpleNamespace(workspace=SimpleNamespace(stage_texture_image=lambda path:path))
    job = SimpleNamespace(active_mask_id=views.primary_record.mask_id)
    with pytest.raises(ToolFailure) as error:
        sub._image2mesh(job, loop, {}, round_idx=0)
    assert error.value.error.code == 'E_CLEAN_VIEW_REVIEW_UNAVAILABLE'
    sub._run_mesh_generation.assert_not_called()
