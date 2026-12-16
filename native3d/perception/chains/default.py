"""Subagent-Brick Chain Perception orchestrator (Mathes Algorithm 1 + Recommended Chain).

Executes the validated Camera-0 Z-up 3-stage pipeline as the default Recommended Chain
(`camera0_constrained_3stage`) with parallel indoor/outdoor Scene Graph + Fronts
orientation constraints and localized SAM3 mask repair. Only triggers bounded Revise
attempts (geometry provider swap or bounded fallback) when explicit observable health
gates fail or the primary attempt crashes.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import shutil
import time

from native3d.perception.chains import single_chain
from native3d.perception.bricks.chain import resolve_recommended_chain
from native3d.perception.bricks.executor import macro_plan
from native3d.runtime.storage import digest, read, write

PROTOCOL = 'subagent_brick_chain_v1'
RECOMMENDED_CHAIN_NAME = 'camera0_constrained_3stage'


def _review_attempt_health(receipt: dict, *, wall_residual_limit: float = 0.15, min_median_iou: float = 0.65) -> dict:
    """Deterministic observable health review for Algorithm 1 Review step."""
    wall_res = receipt.get('wall_residual_median_m')
    med_iou = float(receipt.get('median_shape_iou', 0.0) or 0.0)
    low_cnt = int(receipt.get('low_iou_count', 0) or 0)
    is_outdoor = 'outdoor' in str(receipt.get('scene_topology', ''))
    eff_wall_limit = max(wall_residual_limit, 1.50) if is_outdoor else wall_residual_limit
    reasons = []
    if wall_res is not None and float(wall_res) > eff_wall_limit:
        reasons.append(f'high_wall_plane_residual:{wall_res:.3f}m>{eff_wall_limit:.2f}m')
    if med_iou < min_median_iou:
        reasons.append(f'low_median_shape_iou:{med_iou:.3f}<{min_median_iou:.2f}')
    if reasons:
        return {
            'decision': 'revise',
            'reasons': reasons,
            'wall_residual_median_m': wall_res,
            'median_shape_iou': med_iou,
            'low_iou_count': low_cnt,
        }
    return {
        'decision': 'accept',
        'reasons': ['recommended_chain_healthy'],
        'wall_residual_median_m': wall_res,
        'median_shape_iou': med_iou,
        'low_iou_count': low_cnt,
    }


def _next_geometry_provider(current: str, constraints: dict | None = None, installed=None) -> str | None:
    if constraints and constraints.get('geometry'):
        return None
    order = ['moge2', 'vggt', 'da3_small']
    for cand in order:
        if cand != current and (installed is None or cand in installed):
            return cand
    return None


def _is_attempt_better(cand_receipt: dict, base_receipt: dict) -> bool:
    """Monotonic chain-level comparison: only promote Attempt 2 if it genuinely improves health."""
    c_iou = float(cand_receipt.get('median_shape_iou', 0.0) or 0.0)
    b_iou = float(base_receipt.get('median_shape_iou', 0.0) or 0.0)
    c_res = cand_receipt.get('wall_residual_median_m')
    b_res = base_receipt.get('wall_residual_median_m')
    if c_iou >= b_iou + 0.03:
        return True
    if c_res is not None and b_res is not None and float(c_res) + 0.03 < float(b_res) and c_iou >= b_iou - 0.02:
        return True
    return False


def _archive_attempt_dir(folder: Path, dest: Path) -> None:
    """Move top-level attempt artifacts into chain/attempt_1_failed before cleanly re-running in folder."""
    dest.mkdir(parents=True, exist_ok=True)
    for item in list(folder.iterdir()):
        if item.name == 'chain':
            continue
        target = dest / item.name
        if target.exists():
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        shutil.move(str(item), str(target))


def _promote_attempt_dir(src_dir: Path, folder: Path) -> None:
    """Promote winning attempt directory outputs to canonical top-level folder paths."""
    for item in list(src_dir.iterdir()):
        if item.name == 'chain':
            continue
        dst = folder / item.name
        if dst.exists():
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        shutil.copytree(item, dst) if item.is_dir() else shutil.copy2(item, dst)
    # Rewrite path pointers inside top-level receipt & perception_evidence
    receipt = read(folder / 'receipt.json', {})
    if receipt:
        for k, fname in (
            ('report_path', 'perception.json'),
            ('package_path', 'perception_package.json'),
            ('evidence_ref', 'perception_evidence.json'),
            ('reprojection_overlay_path', 'reprojection_overlay.png'),
            ('bev_overview_path', 'bev_overview.png'),
        ):
            if (folder / fname).exists():
                receipt[k] = str(folder / fname)
        write(folder / 'receipt.json', receipt)


def run(
    image,
    folder,
    config,
    *,
    selected,
    model,
    effort,
    with_sam,
    worker_factory,
    call,
    constraints=None,
    scale_reference=None,
):
    cfg = config['perception']
    policy = cfg.get('subagent_chain', {})
    max_attempts = max(1, min(2, int(policy.get('max_attempts', 2))))
    deadline = float(policy.get('deadline_seconds', cfg.get('single_chain_3stage', {}).get('deadline_seconds', 900)))
    wall_residual_limit = float(policy.get('wall_residual_revise_m', 0.15))
    min_median_iou = float(policy.get('min_median_shape_iou', 0.65))
    enable_mask_repair = bool(policy.get('enable_mask_repair', True)) and 'sam3' in config.get('mathes',{}).get('install',['sam3'])

    folder, image = Path(folder).resolve(), Path(image).resolve()
    started, clock = time.time(), time.monotonic()

    def left() -> float:
        return max(0.0, deadline - (time.monotonic() - clock))

    primary_geo = (constraints or {}).get('geometry') or selected.get('geometry', 'moge2')
    plan1 = resolve_recommended_chain(
        RECOMMENDED_CHAIN_NAME,
        provider_overrides={'geometry': primary_geo},
        constraints={'geometry': constraints['geometry']} if (constraints and constraints.get('geometry')) else None,
    )
    trace: dict = {
        'protocol': PROTOCOL,
        'planning_mode': 'subagent_chain',
        'recommended_chain': RECOMMENDED_CHAIN_NAME,
        'max_attempts': max_attempts,
        'reference_sha256': digest(image),
        'attempts': [],
        'selected_attempt': None,
        'status': 'running',
    }

    # Attempt 1: Execute Recommended Chain directly in `folder` (preserves early inventory_ready)
    attempt1_row: dict = {
        'attempt': 1,
        'plan_id': plan1['plan_id'],
        'chain': RECOMMENDED_CHAIN_NAME,
        'providers': dict(plan1['providers']),
        'paper_plan': macro_plan(plan1['providers'], repairs=enable_mask_repair),
        'status': 'running',
    }
    trace['attempts'].append(attempt1_row)
    receipt1 = None
    attempt1_err = None
    try:
        receipt1 = single_chain.run(
            image,
            folder,
            config,
            selected={**selected, 'geometry': primary_geo},
            model=model,
            effort=effort,
            with_sam=with_sam,
            worker_factory=worker_factory,
            call=call,
            constraints=constraints,
            scale_reference=scale_reference,
            enable_pre_relations=True,
            enable_mask_repair=enable_mask_repair,
            planning_mode_label='subagent_chain',
            protocol_label=PROTOCOL,
            chain_meta={'attempt': 1, 'recommended_chain': RECOMMENDED_CHAIN_NAME, 'plan_id': plan1['plan_id']},
            write_receipt=False,
        )
        write(folder / 'chain/attempt_1/completed_plan.json', plan1)
        review1 = _review_attempt_health(
            receipt1,
            wall_residual_limit=wall_residual_limit,
            min_median_iou=min_median_iou,
        )
        attempt1_row.update(
            status='completed',
            review=review1,
            mask_repair=receipt1.get('mask_repair'),
            intra_chain_revisions=receipt1.get('intra_chain_revisions', []),
            wall_seconds=receipt1.get('wall_seconds'),
        )
    except Exception as exc:
        import traceback
        attempt1_err = f'{type(exc).__name__}: {exc}'
        folder.mkdir(parents=True, exist_ok=True)
        write(folder / 'chain/attempt_1/completed_plan.json', plan1)
        write(folder / 'chain/attempt_1/error.json', {'error': attempt1_err, 'traceback': traceback.format_exc()})
        review1 = {'decision': 'revise', 'reasons': [f'primary_chain_exception:{type(exc).__name__}'], 'error': attempt1_err}
        attempt1_row.update(status='failed', error=attempt1_err, review=review1)
        write(folder / 'chain/chain_trace.json', trace)

    # Fast accept path (normal healthy scenes: zero extra attempts)
    if receipt1 is not None and review1['decision'] == 'accept':
        trace.update(status='completed', selected_attempt=1, wall_seconds=round(time.monotonic() - clock, 3))
        write(folder / 'chain/chain_trace.json', trace)
        receipt1.update(
            chain_ref=str(folder / 'chain/chain_trace.json'),
            recommended_chain=RECOMMENDED_CHAIN_NAME,
            chain_attempts=1,
            chain_review=review1,
        )
        write(folder / 'run_summary.json', {**receipt1, 'entry_epoch': started, 'exit_epoch': time.time()})
        write(folder / 'progress.json', {'stage': 'completed', 'elapsed_seconds': round(time.monotonic() - clock, 3), 'median_shape_iou': receipt1.get('median_shape_iou')})
        write(folder / 'receipt.json', receipt1)
        return receipt1

    # Attempt 2 (Algorithm 1 Revise): Swap geometry provider or fallback to bounded
    alt_geo = _next_geometry_provider(primary_geo, constraints, config.get('mathes',{}).get('install'))
    if max_attempts >= 2 and left() > 90.0:
        if receipt1 is None and alt_geo:
            # Primary chain crashed: archive failed artifacts & retry cleanly in `folder` with fallback geometry provider
            _archive_attempt_dir(folder, folder / 'chain/attempt_1_failed')
            plan2 = resolve_recommended_chain(RECOMMENDED_CHAIN_NAME, provider_overrides={'geometry': alt_geo})
            attempt2_row: dict = {
                'paper_plan': macro_plan(plan2['providers'], repairs=enable_mask_repair),
                'attempt': 2,
                'plan_id': plan2['plan_id'],
                'chain': RECOMMENDED_CHAIN_NAME,
                'revise_action': f'swap_geometry_provider:{primary_geo}->{alt_geo}',
                'providers': dict(plan2['providers']),
                'status': 'running',
            }
            trace['attempts'].append(attempt2_row)
            try:
                # Re-run cleanly in temporary subdir then promote into `folder` (since `folder` already exists)
                a2_dir = folder / 'chain/attempt_2_run'
                receipt2 = single_chain.run(
                    image,
                    a2_dir,
                    config,
                    selected={**selected, 'geometry': alt_geo},
                    model=model,
                    effort=effort,
                    with_sam=with_sam,
                    worker_factory=worker_factory,
                    call=call,
                    constraints=constraints,
                    scale_reference=scale_reference,
                    enable_pre_relations=True,
                    enable_mask_repair=enable_mask_repair,
                    planning_mode_label='subagent_chain',
                    protocol_label=PROTOCOL,
                    chain_meta={'attempt': 2, 'recommended_chain': RECOMMENDED_CHAIN_NAME, 'plan_id': plan2['plan_id'], 'fallback_from': primary_geo},
                )
                write(folder / 'chain/attempt_2/completed_plan.json', plan2)
                _promote_attempt_dir(a2_dir, folder)
                review2 = _review_attempt_health(receipt2, wall_residual_limit=wall_residual_limit, min_median_iou=min_median_iou)
                attempt2_row.update(status='completed', review=review2, wall_seconds=receipt2.get('wall_seconds'))
                trace.update(status='completed', selected_attempt=2, wall_seconds=round(time.monotonic() - clock, 3))
                write(folder / 'chain/chain_trace.json', trace)
                final_rec = read(folder / 'receipt.json')
                final_rec.update(
                    chain_ref=str(folder / 'chain/chain_trace.json'),
                    recommended_chain=RECOMMENDED_CHAIN_NAME,
                    chain_attempts=2,
                    chain_review=review2,
                    fallback_geometry_used=alt_geo,
                )
                write(folder / 'receipt.json', final_rec)
                return final_rec
            except Exception as exc2:
                attempt2_row.update(status='failed', error=f'{type(exc2).__name__}: {exc2}')

        elif receipt1 is not None and alt_geo:
            # Primary chain completed but tripped health gate -> run Attempt 2 in isolated subdir and only promote if better!
            plan2 = resolve_recommended_chain(RECOMMENDED_CHAIN_NAME, provider_overrides={'geometry': alt_geo})
            attempt2_row = {
                'paper_plan': macro_plan(plan2['providers'], repairs=enable_mask_repair),
                'attempt': 2,
                'plan_id': plan2['plan_id'],
                'chain': RECOMMENDED_CHAIN_NAME,
                'revise_action': f'swap_geometry_provider:{primary_geo}->{alt_geo}',
                'providers': dict(plan2['providers']),
                'status': 'running',
            }
            trace['attempts'].append(attempt2_row)
            a2_dir = folder / 'chain/attempt_2_run'
            try:
                receipt2 = single_chain.run(
                    image,
                    a2_dir,
                    config,
                    selected={**selected, 'geometry': alt_geo},
                    model=model,
                    effort=effort,
                    with_sam=with_sam,
                    worker_factory=worker_factory,
                    call=call,
                    constraints=constraints,
                    scale_reference=scale_reference,
                    enable_pre_relations=True,
                    enable_mask_repair=enable_mask_repair,
                    planning_mode_label='subagent_chain',
                    protocol_label=PROTOCOL,
                    chain_meta={'attempt': 2, 'recommended_chain': RECOMMENDED_CHAIN_NAME, 'plan_id': plan2['plan_id'], 'revised_from': primary_geo},
                )
                write(folder / 'chain/attempt_2/completed_plan.json', plan2)
                review2 = _review_attempt_health(receipt2, wall_residual_limit=wall_residual_limit, min_median_iou=min_median_iou)
                promoted = _is_attempt_better(receipt2, receipt1)
                attempt2_row.update(status='completed', review=review2, promoted=promoted, wall_seconds=receipt2.get('wall_seconds'))
                if promoted:
                    _archive_attempt_dir(folder, folder / 'chain/attempt_1_retained')
                    _promote_attempt_dir(a2_dir, folder)
                    trace.update(status='completed', selected_attempt=2, wall_seconds=round(time.monotonic() - clock, 3))
                    write(folder / 'chain/chain_trace.json', trace)
                    final_rec = read(folder / 'receipt.json')
                    final_rec.update(
                        chain_ref=str(folder / 'chain/chain_trace.json'),
                        recommended_chain=RECOMMENDED_CHAIN_NAME,
                        chain_attempts=2,
                        chain_review=review2,
                        fallback_geometry_used=alt_geo,
                    )
                    write(folder / 'receipt.json', final_rec)
                    return final_rec
            except Exception as exc2:
                attempt2_row.update(status='failed', error=f'{type(exc2).__name__}: {exc2}')

        # Final safety-net fallback to bounded perception if primary chain crashed and alt geometry failed/unavailable
        if receipt1 is None and left() > 90.0:
            from native3d.perception.chains import bounded
            fb_dir = folder / 'chain/bounded_fallback'
            fb_row = {'attempt': len(trace['attempts']) + 1, 'chain': 'bounded_fallback', 'status': 'running'}
            trace['attempts'].append(fb_row)
            try:
                fb_rec = bounded.run(
                    image,
                    fb_dir,
                    config,
                    selected=selected,
                    model=model,
                    effort=effort,
                    with_sam=with_sam,
                    worker_factory=worker_factory,
                    call=call,
                    constraints=constraints,
                )
                _promote_attempt_dir(fb_dir, folder)
                fb_row.update(status='completed', wall_seconds=fb_rec.get('wall_seconds'))
                trace.update(status='completed', selected_attempt=fb_row['attempt'], fallback_mode='bounded', wall_seconds=round(time.monotonic() - clock, 3))
                write(folder / 'chain/chain_trace.json', trace)
                final_rec = read(folder / 'receipt.json')
                final_rec.update(chain_ref=str(folder / 'chain/chain_trace.json'), recommended_chain=RECOMMENDED_CHAIN_NAME, fallback_mode='bounded')
                write(folder / 'receipt.json', final_rec)
                return final_rec
            except Exception as exc_fb:
                fb_row.update(status='failed', error=f'{type(exc_fb).__name__}: {exc_fb}')

    if receipt1 is not None:
        # Retain Attempt 1 when Revise didn't improve or budget/time didn't allow Revise
        trace.update(status='completed', selected_attempt=1, wall_seconds=round(time.monotonic() - clock, 3))
        write(folder / 'chain/chain_trace.json', trace)
        receipt1.update(
            chain_ref=str(folder / 'chain/chain_trace.json'),
            recommended_chain=RECOMMENDED_CHAIN_NAME,
            chain_attempts=len(trace['attempts']),
            chain_review=review1,
        )
        write(folder / 'receipt.json', receipt1)
        return receipt1

    trace.update(status='failed', wall_seconds=round(time.monotonic() - clock, 3))
    write(folder / 'chain/chain_trace.json', trace)
    raise RuntimeError(f'subagent_chain failed after {len(trace["attempts"])} attempts: {attempt1_err}')
