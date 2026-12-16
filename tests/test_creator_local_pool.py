"""Real local processes only; no model or generation provider requests."""
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from native3d.creator_local import LocalComputePool, managed_run, process_identity, with_scheduler_local_pool
from native3d.storage import read, write
from native3d.specialists import legacy_imports

legacy_imports()
from assets.scheduler import AssetScheduler, SchedulerConfig

REAL_PYTHON = getattr(sys, '_base_executable', sys.executable)


def test_independent_schedulers_share_one_machine_limit(tmp_path):
    schedulers = [AssetScheduler(SchedulerConfig(max_blender_processes=2)) for _ in range(2)]
    for scheduler in schedulers:
        scheduler.local_compute_pool = LocalComputePool(tmp_path, 2)
    barrier = threading.Barrier(4)
    lock = threading.Lock()
    active = peak = 0
    def work(i):
        nonlocal active, peak
        barrier.wait(4)
        scheduler = schedulers[i % 2]
        with scheduler.blender_slot(timeout_seconds=5):
            with lock:
                active += 1
                peak = max(peak, active)
            result = managed_run([sys.executable, '-c', 'import time; time.sleep(.1); print("ok")'],
                                 capture_output=True, text=True, timeout=3)
            assert result.stdout.strip() == 'ok'
            with lock:
                active -= 1
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(work, range(4)))
    assert peak == 2
    assert read(tmp_path / 'local.json')['leases'] == {}
    assert all(s._counters.blender == 0 for s in schedulers)


def test_timeout_kills_child_and_releases_local_capacity(tmp_path):
    pool = LocalComputePool(tmp_path, 1)
    with pytest.raises(subprocess.TimeoutExpired):
        with pool.slot():
            managed_run([sys.executable, '-c', 'import time; time.sleep(20)'],
                        capture_output=True, timeout=.1)
    assert read(pool.path)['leases'] == {}
    with pool.slot(timeout=0):
        result = managed_run([sys.executable, '-c', 'raise SystemExit(7)'], capture_output=True)
        assert result.returncode == 7


def test_dead_owner_does_not_reclaim_a_still_running_child(tmp_path):
    marker = tmp_path / 'child.txt'
    child_code = 'from pathlib import Path; import time; Path('+repr(str(marker))+').write_text("started"); time.sleep(2)'
    worker_code = (
        'from native3d.creator_local import LocalComputePool,managed_run; import sys\n'
        'with LocalComputePool('+repr(str(tmp_path))+',1).slot():\n'
        ' managed_run([sys.executable,"-c",'+repr(child_code)+'],capture_output=True)\n')
    worker = subprocess.Popen([REAL_PYTHON, '-c', worker_code], cwd=Path(__file__).resolve().parents[1],
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    child = None
    try:
        until = time.monotonic() + 5
        while time.monotonic() < until:
            state = read(tmp_path / 'local.json', {'leases': {}})
            rows = list(state['leases'].values())
            if marker.exists() and rows and rows[0]['children']:
                child = rows[0]['children'][0]
                break
            assert worker.poll() is None, 'Local fixture stopped before spawning'
            time.sleep(.02)
        assert child and process_identity(child['pid']) == child['birth']
        worker.kill()
        worker.wait(timeout=3)
        pool = LocalComputePool(tmp_path, 1)
        with pytest.raises(TimeoutError):
            with pool.slot(timeout=.1):
                pytest.fail('An orphan still occupies the actual machine resource')
        # Wait for the same confirmed child, never restart the fixture.
        until = time.monotonic() + 5
        while process_identity(child['pid']) == child['birth'] and time.monotonic() < until:
            time.sleep(.05)
        assert process_identity(child['pid']) is False
        with pool.slot(timeout=.2):
            pass
        assert read(pool.path)['leases'] == {}
    finally:
        if worker.poll() is None:
            worker.kill()
        worker.wait(timeout=3)
        if child and process_identity(child['pid']) == child['birth']:
            os.kill(child['pid'], 15)


def test_uncertain_spawn_never_expires_or_uses_pid_only(tmp_path):
    pool = LocalComputePool(tmp_path, 1)
    row = {'owner': {'pid': 999999999, 'birth': 'old'}, 'children': [],
           'spawn_pending': True, 'acquired_at': 0}
    write(pool.path, {'capacity': 1, 'leases': {'uncertain': row}})
    with pytest.raises(TimeoutError):
        with pool.slot(timeout=0):
            pass
    # A reused PID with another birth identity does not refer to the old owner.
    row.update(owner={'pid': os.getpid(), 'birth': 'a-different-birth'}, spawn_pending=False)
    write(pool.path, {'capacity': 1, 'leases': {'dead-owner': row}})
    with pool.slot(timeout=0):
        pass


def test_pool_configuration_disagreement_is_explicit(tmp_path):
    with LocalComputePool(tmp_path, 1).slot():
        pass
    with pytest.raises(ValueError, match='shared local capacity differs'):
        with LocalComputePool(tmp_path, 3).slot(timeout=0):
            pass


def test_shared_wait_failure_restores_run_counter(tmp_path):
    scheduler = AssetScheduler(SchedulerConfig(max_blender_processes=1))
    scheduler.local_compute_pool = LocalComputePool(tmp_path, 1)
    # Hold the slot in a different thread: nested local work is forbidden.
    acquired = threading.Event()
    release = threading.Event()
    def hold():
        with LocalComputePool(tmp_path, 1).slot():
            acquired.set()
            assert release.wait(3)
    worker = threading.Thread(target=hold)
    worker.start()
    try:
        assert acquired.wait(2)
        with pytest.raises(TimeoutError):
            scheduler.acquire_blender(timeout_seconds=.1)
        assert scheduler._counters.blender == 0
    finally:
        release.set()
        worker.join(timeout=4)


def test_inspection_outside_explicit_scheduler_guard_still_uses_machine_pool(tmp_path):
    from types import SimpleNamespace
    owner=SimpleNamespace(scheduler=SimpleNamespace(local_compute_pool=LocalComputePool(tmp_path,1)))
    code='import sys; print("inspection")'
    @with_scheduler_local_pool
    def inspect(self):
        return managed_run([sys.executable,'-c',code],capture_output=True,text=True,timeout=3)
    assert inspect(owner).stdout.strip()=='inspection'
    assert read(tmp_path/'local.json')['leases']=={}


def test_actual_independent_processes_share_two_slots(tmp_path):
    code=(
        'import sys,time\nfrom pathlib import Path\n'
        'from native3d.creator_local import LocalComputePool,managed_run\n'
        'from native3d.storage import write\n'
        'root=Path(sys.argv[1]); index=sys.argv[2]\n'
        'while not (root/"go").exists(): time.sleep(.01)\n'
        'with LocalComputePool(root/"shared",2).slot(timeout=10):\n'
        ' start=time.time()\n'
        ' managed_run([sys.executable,"-c","import time; time.sleep(.2)"],timeout=3)\n'
        ' write(root/(index+".json"),{"start":start,"end":time.time()})\n')
    workers=[subprocess.Popen([REAL_PYTHON,'-c',code,str(tmp_path),str(i)],
        cwd=Path(__file__).resolve().parents[1],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) for i in range(4)]
    try:
        (tmp_path/'go').write_text('go')
        assert all(p.wait(timeout=15)==0 for p in workers)
        rows=[read(tmp_path/(str(i)+'.json')) for i in range(4)]
        points=sorted([(r['start'],1) for r in rows]+[(r['end'],-1) for r in rows])
        active=peak=0
        for _,delta in points:
            active+=delta;peak=max(peak,active)
        assert peak==2 and read(tmp_path/'shared/local.json')['leases']=={}
    finally:
        for p in workers:
            if p.poll() is None:p.kill()
            p.wait(timeout=3)


def test_saturated_local_wait_does_not_rewrite_unchanged_ledger(tmp_path,monkeypatch):
    import native3d.creator_local as local
    # A recorded live owner is enough to keep a slot unavailable.
    write(tmp_path/'local.json',{'capacity':1,'leases':{'held':{
        'owner':{'pid':os.getpid(),'birth':process_identity(os.getpid())},
        'children':[],'spawn_pending':False}}})
    def unexpected_write(*a,**kw):raise AssertionError('Waiting is read-only until capacity changes')
    monkeypatch.setattr(local,'write',unexpected_write)
    with pytest.raises(TimeoutError):
        with LocalComputePool(tmp_path,1).slot(timeout=.1):
            pass


def test_twelve_pipelines_do_not_spin_concurrently_on_one_os_metadata_lock(tmp_path,monkeypatch):
    from contextlib import contextmanager
    import native3d.creator_local as local
    original=local.locked;counter=threading.Lock();active=peak=0
    @contextmanager
    def observed(path,*args,**kwargs):
        nonlocal active,peak
        with counter:active+=1;peak=max(peak,active)
        try:
            with original(path,*args,**kwargs):yield
        finally:
            with counter:active-=1
    monkeypatch.setattr(local,'locked',observed)
    barrier=threading.Barrier(12)
    def work(i):
        # Separate pool objects must still share the same in-process guard.
        pool=LocalComputePool(tmp_path,3);barrier.wait(5)
        for _ in range(2):
            with pool.slot(timeout=15):
                result=managed_run([REAL_PYTHON,'-c','import time; time.sleep(.02); print("ok")'],
                                   capture_output=True,text=True,timeout=5)
                assert result.stdout.strip()=='ok'
    with ThreadPoolExecutor(max_workers=12) as executor:list(executor.map(work,range(12)))
    assert peak==1 and read(tmp_path/'local.json')['leases']=={}


def test_short_metadata_observation_timeout_does_not_end_resource_wait(tmp_path,monkeypatch):
    from contextlib import contextmanager
    from native3d.creator_local import LocalMetadataBusy
    pool=LocalComputePool(tmp_path,1);original=pool.metadata;calls=[];entered=[]
    @contextmanager
    def busy_once(*args,**kwargs):
        calls.append(1)
        if len(calls)==1:raise LocalMetadataBusy('Controlled lock contention')
        with original(*args,**kwargs):yield
    monkeypatch.setattr(pool,'metadata',busy_once)
    with pool.slot(timeout=2):entered.append(1)
    assert entered==[1] and len(calls)>=3 and read(pool.path)['leases']=={}


def test_body_io_timeout_is_not_replayed_as_lock_acquisition(tmp_path,monkeypatch):
    pool=LocalComputePool(tmp_path,1);calls=[]
    def fail():calls.append(1);raise TimeoutError('Controlled metadata IO outcome unknown')
    monkeypatch.setattr(pool,'_state',fail)
    with pytest.raises(TimeoutError,match='IO outcome unknown'):
        with pool.slot(timeout=1):pass
    assert calls==[1]
