"""Optional expert planning. No provider imports or model calls on the original path."""
from __future__ import annotations

from concurrent.futures import Future, TimeoutError
from copy import deepcopy
import hashlib
import json
import math
import threading
import time
from pathlib import Path

from .storage import write

MODES = ('recommended', 'explicit', 'auto')


class InvalidRoute(ValueError):
    pass


def require(choice, allowed, field):
    if choice not in allowed:
        raise InvalidRoute(f'Unsupported {field}: {choice!r}')
    return choice


def plan_id(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def compile_steps(goals, cards, available=(), forbidden=()):
    """Expand a task-local allowlist into ordered steps. No arbitrary callables from models."""
    order, visiting, done = [], set(), set(available)

    def visit(name):
        if name in done:
            return
        if name in visiting or name in forbidden or name not in cards:
            raise InvalidRoute(f'Unavailable or cyclic dependency: {name}')
        visiting.add(name)
        for item in cards[name]:
            visit(item)
        visiting.remove(name)
        done.add(name)
        order.append(name)

    for goal in goals:
        visit(goal)
    return order


def route_record(expert, source, requested, resolved):
    data = dict(expert=expert, requested=deepcopy(requested), resolved=deepcopy(resolved))
    return dict(protocol='expert_chain_v1', source=source, plan_id=plan_id(data),
                **data, executed=[], skipped=[], consumed=[], revisions=[])


def planner_options(api, *, model=None, tokens=1536):
    """Use the expert's deployment and keep the selector's own reasoning budget."""
    return dict(model=api.get('plan_model') or model or api.get('model'),
                effort='high', max_output_tokens=tokens)


def suggest(api, role, system, packet, images, destination, *, timeout=15, tokens=1536):
    """One JSON decision. The role does not inherit the internal verifier presets."""
    from native3d.perception.inference import api_call
    if not api.get('base_url') or not (api.get('api_key_file') or api.get('api_key_env')):
        raise InvalidRoute('Missing planner API configuration')
    return api_call(api, role, system, packet, images, Path(destination),
                    timeout=timeout, **planner_options(api, tokens=tokens))


class Decision:
    """Only the owner can commit a plan. A late worker can finish but cannot submit jobs."""
    def __init__(self, fn):
        self.start = time.monotonic()
        self.future = Future()

        def run():
            if not self.future.set_running_or_notify_cancel():
                return
            try:
                self.future.set_result(fn())
            except Exception as exc:
                self.future.set_exception(exc)

        threading.Thread(target=run, name='expert-plan', daemon=True).start()

    def consume(self, wait_seconds=0):
        if not math.isfinite(wait_seconds) or not 0 <= wait_seconds <= 15:
            raise InvalidRoute('Planner wait must be in [0, 15]')
        before = time.monotonic()
        try:
            value, status = self.future.result(timeout=wait_seconds), 'model'
        except TimeoutError:
            value, status = None, 'timeout'
        except Exception as exc:
            value, status = None, 'error:' + type(exc).__name__
        return value, dict(status=status, blocked_seconds=round(time.monotonic()-before, 4),
                           elapsed_seconds=round(time.monotonic()-self.start, 4))


def publish(folder, record):
    write(Path(folder) / 'expert_chain.json', record)
