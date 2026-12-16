"""Small local stage traces; never serialize requests, credentials or model history."""
from contextlib import contextmanager
from functools import wraps
import json
from pathlib import Path
import time

from .storage import locked


@contextmanager
def stage(folder, name, **fields):
    started=time.time();clock=time.monotonic();outcome='completed';error_type=None
    try:
        yield
    except BaseException as exc:
        outcome='raised';error_type=type(exc).__name__
        raise
    finally:
        row={'stage':name,'started_epoch':started,'ended_epoch':time.time(),
             'seconds':time.monotonic()-clock,'outcome':outcome,'error_type':error_type,**fields}
        try:
            folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
            with locked(folder/'timings.lock',timeout=2):
                with (folder/'stage_timings.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(row,ensure_ascii=False)+'\n')
        except OSError:
            # A timing receipt cannot invalidate an otherwise retained asset.
            pass


def timed_job_stage(name):
    def decorate(fn):
        @wraps(fn)
        def run(self,job,*args,**kwargs):
            # Keep the callable's validation contract usable without an
            # initialized workspace (e.g. empty/stale completion checks).
            if not callable(getattr(self,'generator_dir',None)) or not getattr(job,'job_id',None):
                return fn(self,job,*args,**kwargs)
            try:
                folder=self.generator_dir(job.job_id)
            except AttributeError:
                return fn(self,job,*args,**kwargs)
            with stage(folder,name,job_id=job.job_id):
                return fn(self,job,*args,**kwargs)
        return run
    return decorate
