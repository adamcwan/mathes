"""One owned background Perception job; staged collection never replays work.

The supervisor owns the child and its fixed deadline, even after a short-lived
CLI returns inventory. No model calls, credentials or inference restart here.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

from native3d.creator.local import process_identity, process_running
from native3d.runtime.inference import detach
from native3d.creator.generation.local_mesh import stop_owned_child
from native3d.runtime.storage import digest, locked, read, write

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = 'staged_perception_task_v1'


def control_path(folder):
    folder = Path(folder)
    return folder.with_name(folder.name + '.task')


def start(folder, image, options, deadline=900, *, command=None):
    folder, image = Path(folder).resolve(), Path(image).resolve()
    if not image.is_file():
        raise FileNotFoundError(image)
    if not 0 < deadline <= 86400:
        raise ValueError('Perception deadline must be positive and at most one day')
    identity = {'image_sha256':digest(image), 'options':options}
    if options.get('config'):identity['config_sha256']=digest(Path(options['config']))
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    control = control_path(folder)
    control.mkdir(parents=True, exist_ok=True)
    with locked(control / 'start.lock', timeout=10):
        spec = read(control / 'spec.json', {})
        if spec:
            if spec['signature'] != signature:
                raise ValueError('Existing Perception uses different inputs/providers; use a fresh name')
            return spec  # Never restart dead, failed, pending or completed jobs.
        if folder.exists():
            raise RuntimeError('Existing legacy Perception folder has no staged task owner; do not replay it')
        cmd = command or [sys.executable, '-m', 'native3d.perception.inventory',
                          '--image',str(image),'--folder',str(folder)]
        if command is None:
            for flag, value in options.items():
                if value is True:
                    cmd += ['--'+flag]
                elif value is not None and value is not False:
                    cmd += ['--'+flag, str(value)]
        spec = {'protocol':PROTOCOL, 'signature':signature, **identity,
                'folder':str(folder), 'command':cmd, 'cwd':str(ROOT),
                'created_epoch':time.time(), 'deadline_seconds':deadline}
        write(control / 'spec.json', spec)
        write(control / 'state.json', {'status':'launching','epoch':time.time()})
        try:
            pid, mode = detach([sys.executable, str(ROOT/'scripts/run_bricks_perception.py'),
                                '--supervise',str(control/'spec.json')],control)
            write(control / 'launch.json', {'pid':pid,'birth':process_identity(pid),
                                           'mode':mode,'epoch':time.time()})
        except BaseException as exc:
            write(control / 'state.json', {'status':'failed','error_code':'E_PERCEPTION_LAUNCH',
                                          'error_type':type(exc).__name__,'epoch':time.time()})
            raise
        return spec


def supervise(spec_path):
    spec_path = Path(spec_path).resolve()
    control, spec = spec_path.parent, read(spec_path)
    if spec.get('protocol') != PROTOCOL:
        raise ValueError('Invalid Perception task spec')
    folder = Path(spec['folder'])
    base = {'pid':os.getpid(),'birth':process_identity(os.getpid())}
    with locked(control/'owner.lock',timeout=0):
        child = None
        try:
            write(control/'state.json',{'status':'starting','owner':base,'epoch':time.time()})
            seconds = spec['created_epoch']+spec['deadline_seconds']-time.time()
            if seconds <= 0:
                raise subprocess.TimeoutExpired(spec['command'],spec['deadline_seconds'])
            opts = {'creationflags':getattr(subprocess,'CREATE_NO_WINDOW',0)} if os.name=='nt' else {'start_new_session':True}
            with (control/'pipeline.log').open('a',encoding='utf-8') as log:
                child = subprocess.Popen(spec['command'],cwd=spec['cwd'],stdin=subprocess.DEVNULL,
                    stdout=log,stderr=log,env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'},**opts)
                write(control/'state.json',{'status':'running','owner':base,
                    'child':{'pid':child.pid,'birth':process_identity(child.pid)},'epoch':time.time()})
                code = child.wait(timeout=max(.001,spec['created_epoch']+spec['deadline_seconds']-time.time()))
            if code or not (folder/'receipt.json').is_file():
                raise RuntimeError('Pipeline exited without a successful receipt; exit='+str(code))
            write(control/'state.json',{'status':'completed','owner':base,'exit_code':code,'epoch':time.time()})
        except BaseException as exc:
            if child and child.poll() is None:
                stop_owned_child(child)
            code = 'E_PERCEPTION_DEADLINE' if isinstance(exc,subprocess.TimeoutExpired) else 'E_PERCEPTION_FAILED'
            failure = {**read(folder/'failure.json',{}),'status':'failed','error_code':code,
                       'error_type':type(exc).__name__, 'epoch':time.time(),
                       'stage':read(folder/'progress.json',{}).get('stage')}
            write(folder/'failure.json',failure)
            write(control/'state.json',{**failure,'owner':base})


def collect(folder, wait_for='complete', wait_seconds=60):
    """Return a retained milestone/pending/failure; waiting never extends job TTL."""
    folder = Path(folder).resolve()
    control = control_path(folder)
    if wait_for not in {'inventory','core','complete'} or wait_seconds < 0:
        raise ValueError('Invalid milestone/wait duration')
    until = time.monotonic()+wait_seconds
    while True:
        failure = read(folder/'failure.json',{})
        state = read(control/'state.json',{})
        if failure or state.get('status')=='failed':
            return {**(failure or state), 'task_ref':str(control/'spec.json')}
        receipt = read(folder/'receipt.json',{})
        if receipt:
            return {**receipt,'task_ref':str(control/'spec.json')}
        packet = read(folder/'inventory_ready.json',{})
        if wait_for=='inventory' and packet:
            return {**packet,'task_ref':str(control/'spec.json')}
        core=read(folder/'core_ready.json',{})
        if wait_for=='core' and core:
            return {**core,'status':'core_ready','report_path':str(folder/'perception.json'),
                    'full_result_status':'running','task_ref':str(control/'spec.json')}
        owner = state.get('owner') or read(control/'launch.json',{})
        if owner and process_running(owner) is False:
            # No replay: even an unexpectedly killed owner may have a live child.
            return {'status':'failed','error_code':'E_PERCEPTION_OWNER_LOST',
                    'task_ref':str(control/'spec.json'),'retained_child':state.get('child')}
        if time.monotonic() >= until:
            return {'status':'running','wait_for':wait_for,'task_ref':str(control/'spec.json'),
                    'inventory_ref':str(folder/'inventory_ready.json') if packet else None,
                    'stage':read(folder/'progress.json',{}).get('stage',state.get('status'))}
        time.sleep(min(.2, max(0,until-time.monotonic())))
