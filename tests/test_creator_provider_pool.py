import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from PIL import Image

from native3d.creator_provider_pool import PooledGenerationProvider, PooledImageClient
from native3d.specialists import legacy_imports
from native3d.storage import read, write

legacy_imports()
from providers.contracts import GenerationRequest
from providers.hunyuan3d import Hunyuan3DGenerationProvider
from providers.tokenhub_v1 import TokenHub3DClient, TokenHubRequestError


def config(tmp_path, monkeypatch, count=4):
    accounts = []
    for i in range(count):
        monkeypatch.setenv('C_POOL_KEY_'+str(i), 'private-'+str(i))
        accounts.append({'id': 'a'+str(i), 'key_env': 'C_POOL_KEY_'+str(i),
                         'quota_group': 'q'+str(i)})
    return {'creator_resources': {'enabled': True, 'state_root': str(tmp_path/'quota'), 'accounts': accounts}}


def request(tmp_path, asset='a'):
    image=tmp_path/'ref.png'
    if not image.exists():Image.new('RGB',(16,16)).save(image)
    return GenerationRequest(asset_id=asset,display_name=asset,description='cabinet',
                             reference_type='image',reference_image_uri=str(image))


def test_real_provider_twelve_jobs_use_four_keys_and_separate_account_limits(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch)
    barrier=threading.Barrier(12);guard=threading.Lock();active={};peak={};submits=[]
    class Client:
        def __init__(self,key):self.key=key
        def submit_image(self,*a,**kw):
            with guard:
                active[self.key]=active.get(self.key,0)+1
                peak[self.key]=max(peak.get(self.key,0),active[self.key]);submits.append(self.key)
            barrier.wait(6)
            return 'j'+str(threading.get_ident())
        def poll(self,jid,**kw):
            time.sleep(.03)
            with guard:active[self.key]-=1
            return {'status':'completed','id':jid}
        def download_outputs(self,data,folder):
            p=Path(folder)/'result.glb';p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture'+b'x'*80)
            return {'result.glb':str(p)}
    monkeypatch.setattr(Hunyuan3DGenerationProvider,'_client',lambda self:Client(self.api_key))
    base=Hunyuan3DGenerationProvider(api_key='unused',output_dir=tmp_path/'assets')
    provider=PooledGenerationProvider(base,cfg)
    reqs=[request(tmp_path,'a'+str(i)) for i in range(12)]
    with ThreadPoolExecutor(max_workers=12) as workers:
        results=list(workers.map(provider.generate,reqs))
    assert len(submits)==12 and len(set(submits))==4
    assert all(v==3 for v in peak.values())
    assert {x.metadata['provider_account_id'] for x in results}=={'a0','a1','a2','a3'}
    assert all(x['used']['mesh']==0 for x in provider.pool.snapshot()['groups'])
    assert provider.generate(reqs[0]).metadata['reused']
    assert len(submits)==12


def test_http_200_quota_error_is_known_rejection_and_releases_reservation(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch,1)
    response=SimpleNamespace(status_code=200,json=lambda:{'id':'','status':'failed',
        'error':{'code':'RequestLimitExceeded.JobNumExceed','message':'limit three'}})
    calls=[]
    monkeypatch.setattr(requests,'post',lambda *a,**k:(calls.append(a[0]) or response))
    provider=PooledGenerationProvider(Hunyuan3DGenerationProvider(api_key='unused',output_dir=tmp_path/'assets'),cfg)
    with pytest.raises(TokenHubRequestError) as caught:provider.generate(request(tmp_path))
    assert caught.value.submission_rejected and caught.value.quota_exceeded
    assert provider._load_pending_task('a')['status']=='rejected'
    assert provider.pool.snapshot()['groups'][0]['used']['mesh']==0
    assert len(calls)==1


def test_unknown_submit_remains_reserved_and_cannot_resubmit_on_restart(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch,1);calls=[]
    def post(*a,**kw):calls.append(a[0]);raise requests.Timeout('fixture unknown')
    monkeypatch.setattr(requests,'post',post)
    base=Hunyuan3DGenerationProvider(api_key='unused',output_dir=tmp_path/'assets')
    provider=PooledGenerationProvider(base,cfg);req=request(tmp_path)
    with pytest.raises(requests.Timeout):provider.generate(req)
    assert provider.pool.snapshot()['groups'][0]['used']['mesh']==1
    restarted=PooledGenerationProvider(base,cfg)
    with pytest.raises(RuntimeError,match='OUTCOME_UNKNOWN'):restarted.generate(req)
    assert len(calls)==1 and restarted.pool.snapshot()['groups'][0]['used']['mesh']==1


def test_http_500_error_body_is_not_a_definitive_rejection(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch,1)
    response=SimpleNamespace(status_code=500,json=lambda:{'id':'','status':'failed',
        'error':{'code':'InternalError','message':'result uncertain'}})
    monkeypatch.setattr(requests,'post',lambda *a,**kw:response)
    provider=PooledGenerationProvider(Hunyuan3DGenerationProvider(api_key='unused',output_dir=tmp_path/'assets'),cfg)
    with pytest.raises(TokenHubRequestError) as caught:provider.generate(request(tmp_path))
    assert not caught.value.submission_rejected
    assert provider._load_pending_task('a')['status']=='unknown'
    assert provider.pool.snapshot()['groups'][0]['used']['mesh']==1


def test_pool_images_six_overlap_and_others_wait(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch,1);guard=threading.Lock();active=[0];peak=[0]
    barrier=threading.Barrier(6)
    class Client:
        api_key='unused'
        def generate(self,**kw):
            with guard:active[0]+=1;peak[0]=max(peak[0],active[0])
            barrier.wait(10)
            path=Path(kw['output_path']);write(path.with_suffix('.png.metadata.json'),{'status':'completed'})
            with guard:active[0]-=1
            return str(path)
    client=PooledImageClient(Client(),cfg)
    with ThreadPoolExecutor(max_workers=12) as workers:
        result=list(workers.map(lambda i:client.generate(output_path=tmp_path/f'{i}.png',prompt='x'),range(12)))
    assert len(result)==12 and peak[0]==6
    assert client.pool.snapshot()['groups'][0]['used']['image']==0


def test_known_image_download_does_not_need_another_generation_slot(tmp_path,monkeypatch):
    cfg=config(tmp_path,monkeypatch,1);calls=[]
    class Client:
        api_key='unused'
        def generate(self,**kw):calls.append(kw);return str(kw['output_path'])
    client=PooledImageClient(Client(),cfg)
    for i in range(6):client.pool.reserve('image',str(i),timeout=0)
    path=tmp_path/'restore.png';write(path.with_suffix('.png.metadata.json'),{'status':'download_pending'})
    assert client.generate(output_path=path,prompt='saved')==str(path)
    assert len(calls)==1 and client.pool.snapshot()['groups'][0]['used']['image']==6
