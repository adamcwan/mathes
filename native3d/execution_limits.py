"""One verification deadline, propagated explicitly into local worker contexts."""
from contextvars import ContextVar
import time

local_deadline=ContextVar('native3d_local_deadline',default=None)


def remaining_timeout(limit):
    deadline=local_deadline.get()
    if deadline is None:return limit
    remaining=deadline-time.time()
    if remaining<=0:raise TimeoutError('Verification total deadline exceeded')
    return min(limit,remaining)


def check_deadline():
    remaining_timeout(float('inf'))
