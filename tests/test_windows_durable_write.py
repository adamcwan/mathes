from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import pytest
from native3d import storage


def test_native_flush_and_utf8_roundtrip(tmp_path):
    p=tmp_path/'state.json'
    storage.write(p,{'message':'相机与灯光','version':1})
    assert storage.read(p)=={'message':'相机与灯光','version':1}


def test_failed_flush_never_publishes_or_leaves_tmp(tmp_path,monkeypatch):
    p=tmp_path/'state.json';storage.write(p,{'version':1})
    def fail(stream):raise OSError(9,'simulated flush failure')
    monkeypatch.setattr(storage,'_durable_flush',fail)
    with pytest.raises(OSError):storage.write(p,{'version':2})
    assert storage.read(p)=={'version':1} and not list(tmp_path.glob('.*.tmp'))


def test_closed_descriptor_not_ignored(tmp_path):
    f=(tmp_path/'test').open('w');f.close()
    with pytest.raises((ValueError,OSError)):storage._durable_flush(f)


def test_concurrent_atomic_writers(tmp_path):
    p=tmp_path/'state.json'
    def writer(n):
        for i in range(15):storage.write(p,{'worker':n,'iteration':i,'text':'完整状态'},compact=True)
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(writer,range(6)))
    out=json.loads(p.read_text(encoding='utf-8'))
    assert out['iteration']==14 and out['text']=='完整状态'
    assert not list(tmp_path.glob('.*.tmp'))
