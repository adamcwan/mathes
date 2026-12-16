from types import SimpleNamespace

from PIL import Image
import pytest

from native3d.creator_review_cache import cached_anchor_gate
from native3d.storage import read,write


class Reviewer:
    def __init__(self):
        self.config={'confidence_min':.55}
        self.backend=SimpleNamespace(model='test-high',base_url='http://localhost/v1',
            reasoning_effort='high',temperature=0,max_completion_tokens=2048)


def setup(tmp_path):
    ref=tmp_path/'reference.png';candidate=tmp_path/'anchor.png'
    Image.new('RGB',(16,16),'red').save(ref);Image.new('RGB',(16,16),'blue').save(candidate)
    calls=[]
    def gate(**kw):
        calls.append(kw)
        return {'classification':'pass','raw':{'verdict':'pass'},'score_total':18,
                'usage':{'total_tokens':1234}}
    reviewer=Reviewer();request={'reference_image_uri':str(ref),'asset_id':'a','target_description':'cabinet'}
    kwargs={'candidate_path':str(candidate),'anchor_view':'left_front','attempt_index':1,'prompt':'cabinet'}
    wrapped=cached_anchor_gate(gate,reviewer=reviewer,folder=tmp_path/'cache',request=request)
    return wrapped,reviewer,calls,kwargs,request


def test_identical_review_reuses_actual_report_without_new_usage(tmp_path):
    gate,reviewer,calls,kw,_=setup(tmp_path)
    first=gate(**kw);second=gate(**kw)
    assert first['score_total']==second['score_total']==18
    assert len(calls)==1 and second['usage']=={'cached':True,'total_tokens':0}
    assert second['review_cache']['hit']


@pytest.mark.parametrize('change',['candidate','reference','model','effort','threshold','prompt'])
def test_changed_evidence_or_review_contract_invalidates_cache(tmp_path,change):
    gate,reviewer,calls,kw,request=setup(tmp_path);gate(**kw)
    if change=='candidate':Image.new('RGB',(16,16),'yellow').save(kw['candidate_path'])
    elif change=='reference':Image.new('RGB',(16,16),'yellow').save(request['reference_image_uri'])
    elif change=='model':reviewer.backend.model='other-model'
    elif change=='effort':reviewer.backend.reasoning_effort='medium'
    elif change=='threshold':reviewer.config['confidence_min']=.8
    else:kw['prompt']='different assembly'
    gate(**kw)
    assert len(calls)==2


def test_corrupt_report_never_turns_into_reused_pass(tmp_path):
    gate,_,calls,kw,_=setup(tmp_path);gate(**kw)
    path=next((tmp_path/'cache').glob('*.json'));record=read(path)
    record['report']['score_total']=999;write(path,record)
    result=gate(**kw)
    assert len(calls)==2 and result['score_total']==18


def test_unavailable_assessment_is_not_cached(tmp_path):
    _,reviewer,_,kw,request=setup(tmp_path);calls=[]
    def unavailable(**kw):calls.append(kw);return {'classification':'unavailable','error':'no response'}
    gate=cached_anchor_gate(unavailable,reviewer=reviewer,folder=tmp_path/'cache',request=request)
    gate(**kw);gate(**kw)
    assert len(calls)==2 and not list((tmp_path/'cache').glob('*.json'))
