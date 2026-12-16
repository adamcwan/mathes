"""Cooperative cancellation and deadlines for bounded operations."""

from contextvars import ContextVar
import time
from threading import Event


local_deadline=ContextVar('native3d_local_deadline',default=None)


def remaining_timeout(limit):
    deadline=local_deadline.get()
    if deadline is None:return limit
    remaining=deadline-time.time()
    if remaining<=0:raise TimeoutError('Verification total deadline exceeded')
    return min(limit,remaining)


def check_deadline():
    remaining_timeout(float('inf'))


cancel_event: ContextVar[Event | None] = ContextVar('native3d_cancel_event', default=None)


def check_cancelled():
    event = cancel_event.get()
    if event is not None and event.is_set():
        raise InterruptedError('E_WAIT_INTERRUPTED: retained task IDs; resume the same task, do not regenerate')


def pause(seconds):
    event = cancel_event.get()
    if event is None:
        from time import sleep
        sleep(max(0, seconds))
    else:
        event.wait(max(0, seconds))
    check_cancelled()
