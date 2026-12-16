import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from native3d.storage import read,write
from native3d.inference import complete


def client(folder,fn,slots=4):
    return SimpleNamespace(base_url='http://127.0.0.1:8789/v1',_native3d_gateway_slots=slots,
        _native3d_gateway_state=str(folder),chat=SimpleNamespace(completions=SimpleNamespace(create=fn)))


def test_four_actual_inference_lanes_overlap_with_independent_journals(tmp_path):
    barrier=threading.Barrier(4);calls=[];guard=threading.Lock()
    def create(**kw):
        with guard:calls.append(kw['model'])
        barrier.wait(5)
        return SimpleNamespace(model=kw['model'],usage=None)
    c=client(tmp_path,create)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(lambda i:complete(c,{'messages':[],'model':str(i)}),range(4)))
    assert len(rows)==4 and set(calls)=={'0','1','2','3'}
    assert not list(tmp_path.rglob('pending.json'))
    assert len(list((tmp_path/'lanes').glob('*/inference.lock')))==4


def test_unknown_lane_quarantines_original_but_other_independent_task_can_finish(tmp_path):
    class APITimeoutError(Exception):pass
    calls=[]
    def create(**kw):
        calls.append(kw['model'])
        if kw['model']=='unknown':raise APITimeoutError('original may be running')
        return SimpleNamespace(model=kw['model'],usage=None)
    c=client(tmp_path,create,slots=2)
    with pytest.raises(APITimeoutError):complete(c,{'messages':[],'model':'unknown'})
    result=complete(c,{'messages':[],'model':'independent'})
    assert result.model=='independent' and calls==['unknown','independent']
    pending=list(tmp_path.rglob('pending.json'))
    assert len(pending)==1 and pending[0].parent.name=='0'


def test_live_budget_is_atomic_across_lanes(tmp_path,monkeypatch):
    budget=tmp_path/'budget.json';write(budget,{'remaining':3})
    monkeypatch.setenv('NATIVE3D_LIVE_BUDGET_FILE',str(budget))
    barrier=threading.Barrier(3);calls=[];guard=threading.Lock()
    def create(**kw):
        with guard:calls.append(kw['model'])
        barrier.wait(5)
        return SimpleNamespace(model=kw['model'],usage=None)
    c=client(tmp_path/'gateway',create)
    def run(i):
        try:return complete(c,{'messages':[],'model':str(i)})
        except RuntimeError as e:return e
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(run,range(4)))
    assert len(calls)==3 and read(budget)['remaining']==0
    assert sum(isinstance(x,RuntimeError) for x in rows)==1
