import json,hashlib,time
from types import SimpleNamespace
from unittest.mock import Mock
import pytest,requests
from native3d.specialists import legacy_imports
legacy_imports()
from providers.hunyuan36 import Hunyuan36Client,Hunyuan36GenerationProvider,remote_image,MODEL


def test_36_submit_protocol_and_saved_id(tmp_path,monkeypatch):
    posts=[]
    def post(url,**kwargs):
        posts.append((url,kwargs['json']))
        return SimpleNamespace(status_code=200,json=lambda:{'id':'request','task_id':'task'})
    monkeypatch.setattr(requests,'post',post)
    c=Hunyuan36Client('key',submission_dir=tmp_path)
    for _ in range(2):assert c.submit_image('https://example.test/image')=='task'
    assert len(posts)==1
    url,body=posts[0]
    assert url.endswith('/openapi/v1/3d/base_gen/generations/submission')
    assert body['model']==MODEL and body['face_count']==500000 and body['tex_res']=='4k'
    assert 'image_base64' not in body and 'multi_view_images' not in body
    assert 'https://' not in next(tmp_path.glob('*.json')).read_text()


def test_unknown_post_blocks_duplicate_submission(tmp_path,monkeypatch):
    calls=[]
    def timeout(*a,**k):calls.append(1);raise requests.Timeout()
    monkeypatch.setattr(requests,'post',timeout)
    c=Hunyuan36Client('key',submission_dir=tmp_path)
    with pytest.raises(requests.Timeout):c.submit_image('https://example.test/image')
    with pytest.raises(RuntimeError,match='E_3D_SUBMISSION_UNKNOWN'):c.submit_image('https://example.test/image')
    assert len(calls)==1


def test_local_remote_association_and_expiry(tmp_path):
    image=tmp_path/'image.png';image.write_bytes(b'pixels')
    side=image.with_suffix('.png.remote.json')
    record={'image_url':'https://example.test/image','saved_at':time.time(),'local_sha256':hashlib.sha256(b'pixels').hexdigest()}
    side.write_text(json.dumps(record))
    assert remote_image(image)=='https://example.test/image'
    image.write_bytes(b'changed')
    with pytest.raises(ValueError,match='no longer matches'):remote_image(image)
    image.write_bytes(b'pixels');record['saved_at']=0;side.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='expired'):remote_image(image)


def test_36_poll_and_download_normalization(tmp_path,monkeypatch):
    c=Hunyuan36Client('key',poll_interval_s=0)
    c.query=Mock(side_effect=[{'status':'queued'},{'status':'running'},{'status':'succeeded','data':[]}])
    assert c.poll('task')['status']=='succeeded'
    c.query.assert_called_with('task',model=MODEL)
    monkeypatch.setattr('providers.tokenhub_v1.TokenHub3DClient.download_outputs',lambda self,task,out:task)
    result=c.download_outputs({'data':[{'glb_url':'mesh','image_url':'preview'}]},tmp_path)
    assert result['data'][0]['url']=='mesh'


def test_36_capabilities_are_image_only(tmp_path):
    p=Hunyuan36GenerationProvider(api_key='key',output_dir=tmp_path)
    assert [x.name for x in p.capabilities()]==['image_to_3d']
    with pytest.raises(ValueError,match='no silent 3.1 fallback'):
        p.generate(SimpleNamespace(reference_type='text'))


def test_clean_crop_preserves_exact_generated_pixels_and_url(tmp_path):
    from PIL import Image
    src=tmp_path/'anchor_attempt_01.png';Image.new('RGB',(8,8),'red').save(src)
    Image.open(src).convert('RGB').save(tmp_path/'crop.png')
    record={'image_url':'https://example.test/generated','saved_at':time.time(),'local_sha256':hashlib.sha256(src.read_bytes()).hexdigest()}
    src.with_suffix('.png.remote.json').write_text(json.dumps(record))
    (tmp_path/'multiview_manifest.json').write_text(json.dumps({'view_paths':{'front':str(tmp_path/'front.png')},'anchor_gate':{'selected_attempt':1,'attempts':[{'attempt_index':1,'path':str(src)}]}}))
    assert remote_image(tmp_path/'crop.png')=='https://example.test/generated'
    (tmp_path/'crop.png.remote.json').unlink()
    Image.new('RGB',(8,8),'blue').save(tmp_path/'crop.png')
    with pytest.raises(ValueError,match='E_REMOTE_IMAGE_REQUIRED'):remote_image(tmp_path/'crop.png')
