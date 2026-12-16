from copy import deepcopy
from contextlib import contextmanager
import time
import pytest
from test_shared_asset_cache import library
from native3d.asset_cache_identity import intent
from native3d.asset_cache_prepare import front_choice
from native3d.storage import write

def test_queue_does_not_spend_judge_budget(library,monkeypatch):
    x=library;x.cache.cfg.update(judge_timeout_seconds=.1,judge_queue_timeout_seconds=1)
    @contextmanager
    def queue(*args):
        time.sleep(.15);yield None
    monkeypatch.setattr('native3d.inference.inference_slot',queue)
    budgets=[]
    def judge(images,api,seconds):
        budgets.append(seconds);return {'valid':True,'result':'ok'}
    x.cache.judge=judge
    assert x.cache.lookup(intent(x.spec,x.context),'wait','j')
    assert budgets[0]>.09

def test_long_bundle_cannot_outweigh_exact_single_asset(library):
    x=library
    request=intent({**x.spec,'description':'A fern plant in a white ribbed pot','required_parts':['fern','white pot']},x.context)
    correct=x.cache.admit(x.source,x.job,request['spec'],x.package,x.context)
    bundle=x.cache.admit(x.source,x.job,{**request['spec'],'description':request['spec']['description']+' with shelf table cabinet tree cactus and other plants plus lamp box bucket', 'size_wdh':[2,2,2]},x.package,x.context)
    ranked=x.cache.candidates(request)
    assert ranked[0]['id']==correct['id'] and ranked[0]['id']!=bundle['id']

def test_presentation_direction_is_not_semantic_front():
    assert front_choice({'valid':True,'result':'S'})['kind']=='presentation_convention'
    assert front_choice({'valid':True,'result':'B'})=={'choice':'B','view':'B','yaw_deg':90.,'kind':'semantic_front'}
    for value in ('U','',None,'ok'):
        with pytest.raises(ValueError):front_choice({'valid':True,'result':value})
    with pytest.raises(ValueError):front_choice({'valid':False,'result':'A'})
