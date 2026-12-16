"""Owned persistent inference process with bounded IPC and durable exact-job reuse."""
from __future__ import annotations
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path


class WorkerError(RuntimeError):pass


class BricksWorker:
    def __init__(self,image,out,timeout=90,startup_timeout=60,command=None):
        self.image=Path(image).resolve();self.out=Path(out).resolve();self.out.mkdir(parents=True,exist_ok=True)
        self.timeout=timeout;self.startup_timeout=startup_timeout
        root=Path(__file__).resolve().parents[1]
        self.command=command or [sys.executable,str(root/'scripts/perception_bricks_worker.py'),
                                '--image',str(self.image),'--out',str(self.out)]
        sources=sorted((root/'pipeline').glob('*.py'))+[
            root/'scripts/perception_bricks_worker.py',root/'scripts/perception_bricks_mcp.py',
            root/'scripts/audit_reference_bricks.py']
        self.version=hashlib.sha256(self.image.read_bytes()+b'bricks-worker-v2'+b''.join(
            p.name.encode()+p.read_bytes() for p in sources)).hexdigest()
        self.proc=None;self.messages=None;self.ready=None;self.active=None
        self.cancelled=set()
        self.serial=threading.Lock();self.state=threading.Lock();self.starts=0
        (self.out/'jobs').mkdir(exist_ok=True)

    def job_id(self,requests):
        return hashlib.sha256((self.version+json.dumps(requests,sort_keys=True)).encode()).hexdigest()[:24]

    def start(self,operation_id=None):
        if self.proc is not None and self.proc.poll() is None:return self.ready
        start=time.time();self.starts+=1
        env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1')
        log=(self.out/'worker_stderr.log').open('a',encoding='utf-8')
        try:
            proc=subprocess.Popen(self.command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,
                text=True,encoding='utf-8',env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        finally:log.close()
        messages=queue.Queue();self.proc=proc;self.messages=messages
        if operation_id is not None:
            with self.state:
                cancelled=operation_id in self.cancelled
                if not cancelled:self.active=(operation_id,proc)
            if cancelled:
                self._kill(proc);raise WorkerError('Request cancelled during worker startup')
        def reader():
            try:
                for line in proc.stdout:
                    try:messages.put(json.loads(line))
                    except ValueError:messages.put({'error':'Non-JSON worker stdout','detail':line[:300]})
            finally:messages.put({'error':'Inference worker exited'})
        threading.Thread(target=reader,daemon=True).start()
        try:
            ready=messages.get(timeout=self.startup_timeout)
            if ready.get('type')!='ready':raise WorkerError(str(ready))
        except (queue.Empty,WorkerError) as exc:
            self._kill(proc)
            with self.state:
                if self.active and self.active[1] is proc:self.active=None
                self.cancelled.discard(operation_id)
            raise WorkerError('Inference startup failed or timed out; owned worker stopped') from exc
        self.ready={**ready,'host_startup_seconds':time.time()-start,'pid':proc.pid,'starts':self.starts}
        (self.out/'worker_ready.json').write_text(json.dumps(self.ready,indent=2),encoding='utf-8')
        return self.ready

    def run(self,requests,operation_id=None):
        job=self.job_id(requests);cache=self.out/'jobs'/f'{job}.json';queued=time.time()
        operation_id=operation_id or job
        with self.serial:
            with self.state:
                if operation_id in self.cancelled:
                    self.cancelled.discard(operation_id);raise WorkerError('Request cancelled before inference started')
            wait=time.time()-queued
            if cache.is_file():
                value=json.loads(cache.read_text('utf-8'));value['transport']={'cache_hit':True,'job_id':job,'queue_seconds':wait}
                return value
            self.start(operation_id);proc=self.proc;messages=self.messages;started=time.time()
            with self.state:
                cancelled=operation_id in self.cancelled
                if not cancelled:self.active=(operation_id,proc)
            if cancelled:raise WorkerError('Request cancelled before inference')
            try:
                proc.stdin.write(json.dumps({'id':job,'requests':requests})+'\n');proc.stdin.flush()
                try:value=messages.get(timeout=self.timeout)
                except queue.Empty:
                    self.cancel(operation_id);raise WorkerError(f'Backend exceeded {self.timeout}s; worker process tree terminated; no background inference remains')
                if value.get('id')!=job or value.get('error'):
                    raise WorkerError(str(value.get('error') or 'Worker response ID mismatch'))
                value=value['value'];value['transport']={'cache_hit':False,'job_id':job,'queue_seconds':wait,
                    'worker_roundtrip_seconds':time.time()-started}
                results=value.get('packet',{}).get('results',[])
                if results and all(r.get('status')=='completed' for r in results):
                    temp=cache.with_suffix('.partial');temp.write_text(json.dumps(value,ensure_ascii=False),encoding='utf-8');temp.replace(cache)
                return value
            except (BrokenPipeError,OSError) as exc:raise WorkerError('Inference worker connection closed') from exc
            finally:
                with self.state:
                    if self.active and self.active[0]==operation_id:self.active=None
                    self.cancelled.discard(operation_id)

    def release_models(self, lease_id=None):
        """Release CUDA contexts before yielding GPU admission; keep CPU cache.

        An unacknowledged release stops this owned process instead of yielding
        the shared GPU lock with potentially live weights. Never replays work.
        """
        with self.serial:
            proc = self.proc
            if proc is None or proc.poll() is not None:
                return
            try:
                token = 'release_models' if lease_id is None else 'release:'+str(lease_id)
                proc.stdin.write(json.dumps({'id':token,'release_models':True})+'\n');proc.stdin.flush()
                result = self.messages.get(timeout=10)
                if result != {'id':token,'released':True}:
                    raise WorkerError('Invalid model-release acknowledgement')
                return {'released':True,'lease_id':lease_id,'pid':proc.pid}
            except (OSError, queue.Empty, WorkerError):
                self._kill(proc)
                raise WorkerError('Model release failed; owned worker stopped, no inference replay') from None

    def cancel(self,operation_id):
        with self.state:
            self.cancelled.add(operation_id);active=self.active
        if active and active[0]==operation_id:self._kill(active[1])

    @staticmethod
    def _kill(proc):
        if proc is None or proc.poll() is not None:return
        if os.name=='nt':
            try:
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=8,check=True)
            except (OSError,subprocess.SubprocessError):
                # Fallback still targets this owned process; never scan/kill user workloads.
                import psutil
                try:
                    parent=psutil.Process(proc.pid)
                    for child in parent.children(recursive=True):
                        try:child.kill()
                        except psutil.NoSuchProcess:pass
                    parent.kill()
                except psutil.NoSuchProcess:pass
        else:proc.kill()
        try:proc.wait(timeout=3)
        except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=3)

    def close(self):
        proc=self.proc
        if proc is None or proc.poll() is not None:return
        with self.state:busy=self.active is not None
        if not busy:
            try:proc.stdin.write('{"shutdown":true}\n');proc.stdin.flush();proc.wait(timeout=2);return
            except (OSError,subprocess.TimeoutExpired):pass
        self._kill(proc)
