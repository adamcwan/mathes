from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import time
from native3d.storage import locked


def test_new_empty_lock_serializes_concurrent_threads(tmp_path):
    lock=tmp_path/'new.lock';counter=tmp_path/'counter';counter.write_text('0')
    def increment(_):
        for _ in range(3):
            with locked(lock,timeout=10):
                old=int(counter.read_text());time.sleep(.001);counter.write_text(str(old+1))
    with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(increment,range(8)))
    assert counter.read_text()=='24'


def test_empty_lock_is_exclusive_across_processes(tmp_path):
    lock=tmp_path/'process.lock'
    script="from pathlib import Path;from native3d.storage import locked;\ntry:\n with locked(Path(__import__('sys').argv[1]),timeout=.1):print('unexpected')\nexcept TimeoutError:print('blocked')"
    with locked(lock):
        result=subprocess.run([sys.executable,'-c',script,str(lock)],capture_output=True,text=True,timeout=10)
        assert result.returncode==0 and result.stdout.strip()=='blocked',result.stderr
    with locked(lock,timeout=1):pass
