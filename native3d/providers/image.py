"""Image API adapter. A retained ambiguous submission is never automatically replayed."""
import base64
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
import mimetypes
from pathlib import Path

from PIL import Image
import requests

from native3d.runtime.execution import remaining_timeout
from native3d.runtime.storage import read, write


class ImageAPI:
    provider='openai_image'

    def __init__(self,api_key,cfg):
        self.api_key=api_key
        self.endpoint=cfg['base_url'].rstrip('/')
        self.model=cfg['model']
        self.size=cfg.get('size','1024x1024')
        self.timeout=cfg.get('timeout_s',600)

    def generate(self,*,prompt,output_path,reference_image_uris=None,aspect_ratio='1:1',resolution='1K'):
        path=Path(output_path)
        path.parent.mkdir(exist_ok=True,parents=True)
        receipt=path.with_suffix(path.suffix+'.metadata.json')
        data=dict(model=self.model,prompt=prompt,size=self.size)
        refs=[Path(p) for p in reference_image_uris or []]
        hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in refs]
        fingerprint=hashlib.sha256(json.dumps([self.endpoint,data,hashes]).encode()).hexdigest()
        previous=read(receipt,{})
        if previous and previous.get('status')!='rejected':
            if (previous.get('status')=='completed' and path.is_file()
                    and fingerprint==previous.get('signature')
                    and previous.get('sha256')==hashlib.sha256(path.read_bytes()).hexdigest()):
                return str(path.resolve())
            raise RuntimeError('E_IMAGE_OUTCOME_UNKNOWN: inspect the existing image receipt')
        rec=dict(provider=self.provider,signature=fingerprint,status='submitting')
        with ExitStack() as stack:
            files=[('image[]',(p.name,stack.enter_context(p.open('rb')),mimetypes.guess_type(p.name)[0] or 'image/png')) for p in refs]
            url=self.endpoint+('/images/edits' if files else '/images/generations')
            kwargs=dict(files=files,data=data) if files else dict(json=data)
            timeout=remaining_timeout(self.timeout)
            write(receipt,rec)
            response=requests.post(url,headers={'Authorization':'Bearer '+self.api_key},timeout=timeout,**kwargs)
        if not 200<=response.status_code<300:
            rec.update(status='rejected' if 400<=response.status_code<500 and response.status_code!=408 else 'unknown',
                       http_status=response.status_code)
            write(receipt,rec)
            raise RuntimeError('Image request failed with HTTP '+str(response.status_code))
        raw=base64.b64decode(response.json()['data'][0]['b64_json'],validate=True)
        with Image.open(BytesIO(raw)) as im:
            im.verify()
        path.write_bytes(raw)
        write(receipt,dict(rec,status='completed',sha256=hashlib.sha256(raw).hexdigest()))
        return str(path.resolve())
