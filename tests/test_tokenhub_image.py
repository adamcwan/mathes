import io
import json
from types import SimpleNamespace
import pytest
import requests
from PIL import Image
from native3d.specialists import legacy_imports
legacy_imports()
from providers.tokenhub_image import TokenHubImageClient,ImageOutcomeUnknown
from providers.openrouter_image import build_image_client
from agents.asset_llm_wiring import _image_api_key

def png(size=(2048,2048)):
    out=io.BytesIO();Image.new('RGB',size,'white').save(out,format='PNG');return out.getvalue()

def test_request_refs_download_and_provider_metadata(tmp_path,monkeypatch):
    ref=tmp_path/'ref.png';ref.write_bytes(png((32,32)));calls=[]
    def post(url,**kwargs):
        calls.append(kwargs);return SimpleNamespace(status_code=200,headers={'x-request-id':'request'},json=lambda:{'model':'internal-version',
            'choices':[{'delta':{'image':{'url':'https://example.test/image','width':2048,'height':2048}}}], 'tokenhub_usage':{'total_tokens':15000}})
    monkeypatch.setattr(requests,'post',post)
    monkeypatch.setattr(requests,'get',lambda *a,**k:SimpleNamespace(content=png(),raise_for_status=lambda:None))
    client=build_image_client({'image':{'provider':'tokenhub_hy_image'}},api_key='not-a-real-key')
    path=tmp_path/'out.png'
    assert client.generate(prompt='deer',output_path=path,reference_image_uris=[str(ref)])==str(path)
    assert calls[0]['json']['size']=='2048x2048' and calls[0]['json']['model']=='hy-image-v3.5-preview'
    assert calls[0]['json']['messages'][0]['content'][1]['image_url']['url'].startswith('data:image/png;base64,')
    assert len(calls)==1
    client.generate(prompt='deer',output_path=path,reference_image_uris=[str(ref)])
    assert len(calls)==1
    meta=json.loads(path.with_suffix('.png.metadata.json').read_text())
    assert meta['status']=='completed' and meta['tokenhub_usage']['total_tokens']==15000 and 'image_url' not in meta

def test_timeout_unknown_never_reposts(tmp_path,monkeypatch):
    count=[]
    def timeout(*a,**k):count.append(1);raise requests.Timeout()
    monkeypatch.setattr(requests,'post',timeout)
    client=TokenHubImageClient('key');path=tmp_path/'out.png'
    for _ in range(2):
        with pytest.raises(ImageOutcomeUnknown):client.generate(prompt='x',output_path=path)
    assert len(count)==1

def test_download_recovery_reuses_url_not_post(tmp_path,monkeypatch):
    counts=[]
    monkeypatch.setattr(requests,'post',lambda *a,**k:(counts.append(1) or SimpleNamespace(status_code=200,headers={},json=lambda:{'choices':[{'delta':{'image':{'url':'https://example.test/image'}}}]})))
    monkeypatch.setattr(requests,'get',lambda *a,**k:(_ for _ in ()).throw(requests.Timeout()))
    client=TokenHubImageClient('key');path=tmp_path/'out.png'
    with pytest.raises(RuntimeError,match='E_IMAGE_DOWNLOAD_PENDING'):client.generate(prompt='x',output_path=path)
    monkeypatch.setattr(requests,'get',lambda *a,**k:SimpleNamespace(content=png(),raise_for_status=lambda:None))
    client.generate(prompt='x',output_path=path)
    assert len(counts)==1

def test_key_resolution_does_not_reuse_openrouter(monkeypatch,tmp_path):
    monkeypatch.setenv('NATIVE3D_IMAGE_API_KEY','wrong-old-openrouter-key')
    monkeypatch.setenv('HUNYUAN3D_API_KEY','hy-key')
    monkeypatch.delenv('NATIVE3D_HY_IMAGE_API_KEY',raising=False)
    cfg={'generation':{'image':{'provider':'tokenhub_hy_image','enabled':True}}}
    assert _image_api_key(cfg,project_root=tmp_path,fallback='')=='hy-key'
    assert TokenHubImageClient.size('2K','2:1')=='2048x1024'
    with pytest.raises(ValueError):TokenHubImageClient.size('8192x8192','1:1')


def test_completed_missing_image_never_regenerates(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(requests,'post',lambda *a,**k:(calls.append(1) or SimpleNamespace(status_code=200,headers={},json=lambda:{'choices':[{'delta':{'image':{'url':'https://example.test/image'}}}]})))
    monkeypatch.setattr(requests,'get',lambda *a,**k:SimpleNamespace(content=png(),raise_for_status=lambda:None))
    client=TokenHubImageClient('key');path=tmp_path/'out.png'
    client.generate(prompt='x',output_path=path);path.unlink()
    with pytest.raises(ImageOutcomeUnknown):client.generate(prompt='x',output_path=path)
    assert len(calls)==1


def test_provider_grid_rounding_is_not_a_failed_download(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(requests,'post',lambda *a,**k:(calls.append(1) or SimpleNamespace(status_code=200,headers={},json=lambda:{'choices':[{'delta':{'image':{'url':'https://example.test/image'}}}]})))
    monkeypatch.setattr(requests,'get',lambda *a,**k:SimpleNamespace(content=png((1360,2048)),raise_for_status=lambda:None))
    path=tmp_path/'out.png';client=TokenHubImageClient('key')
    client.generate(prompt='statue',output_path=path,aspect_ratio='2:3')
    client.generate(prompt='statue',output_path=path,aspect_ratio='2:3')
    meta=json.loads(path.with_suffix('.png.metadata.json').read_text())
    assert meta['size']=='1365x2048' and meta['actual_size']==[1360,2048]
    assert Image.open(path).size==(1360,2048) and len(calls)==1
    private=json.loads(path.with_suffix('.png.remote.json').read_text())
    assert private['local_sha256']==meta['sha256']


def test_wrong_size_remains_pending_without_reposting(tmp_path,monkeypatch):
    from providers.tokenhub_image import ImageDownloadPending
    calls=[]
    monkeypatch.setattr(requests,'post',lambda *a,**k:(calls.append(1) or SimpleNamespace(status_code=200,headers={},json=lambda:{'choices':[{'delta':{'image':{'url':'https://example.test/image'}}}]})))
    monkeypatch.setattr(requests,'get',lambda *a,**k:SimpleNamespace(content=png((512,512)),raise_for_status=lambda:None))
    monkeypatch.setattr('providers.tokenhub_image.time.sleep',lambda _:None)
    path=tmp_path/'out.png';client=TokenHubImageClient('key')
    for _ in range(2):
        with pytest.raises(ImageDownloadPending):client.generate(prompt='x',output_path=path)
    meta=json.loads(path.with_suffix('.png.metadata.json').read_text())
    assert len(calls)==1 and meta['status']=='download_pending'
    assert meta['last_download_error']['actual_size']==[512,512]


def test_long_final_path_does_not_create_overlong_png_temp(tmp_path,monkeypatch):
    final_name='anchor_attempt_01.png'
    padding=230-len(str(tmp_path.resolve()))-len(final_name)-2
    if padding<1:pytest.skip('Unusually long pytest root')
    path=tmp_path/('d'*padding)/final_name
    assert len(str(path.resolve()))==230
    assert len(str(path.with_name(path.stem+'.'+'a'*32+'.tmp')))>260
    payload=png();posts=[];saved=[];original=Image.Image.save
    def windows_save(image,fp,*a,**kw):
        if isinstance(fp,(str,bytes)) or hasattr(fp,'__fspath__'):
            saved.append(str(fp))
            if len(str(fp))>260:raise FileNotFoundError('simulated Windows MAX_PATH')
        return original(image,fp,*a,**kw)
    monkeypatch.setattr(Image.Image,'save',windows_save)
    monkeypatch.setattr(requests,'post',lambda *a,**k:(posts.append(1) or SimpleNamespace(status_code=200,headers={},json=lambda:{'choices':[{'delta':{'image':{'url':'https://example.test/image'}}}]})))
    monkeypatch.setattr(requests,'get',lambda *a,**k:SimpleNamespace(content=payload,raise_for_status=lambda:None))
    client=TokenHubImageClient('offline');client.generate(prompt='group',output_path=path)
    client.generate(prompt='group',output_path=path)
    assert path.is_file() and len(posts)==1 and saved
    assert all(len(p)<=260 for p in saved)
