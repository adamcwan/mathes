"""Cooperative cancellation shared by MCP worker threads and bounded waits."""
from contextvars import ContextVar
from threading import Event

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
