"""Hy Image 3.5 through TokenHub; one POST, durable outcome/download recovery."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import time
import uuid
import requests
from PIL import Image
from .openrouter_image import ImageGenerationClient

ENDPOINT='https://tokenhub.tencentmaas.com/v1/wand/hunyuan-image/v35-generation'
MODEL='hy-image-v3.5-preview'

class ImageOutcomeUnknown(RuntimeError):
    pass

class ImageDownloadPending(ImageOutcomeUnknown):
    """An accepted image exists; resume its download, never submit another image."""
    pass

class TokenHubImageClient(ImageGenerationClient):
    provider='tokenhub_hy_image'
    def __init__(self,api_key,*,endpoint=ENDPOINT,model=MODEL,timeout_s=600,resolution='2K',seed=None):
        self.api_key=api_key;self.endpoint=endpoint;self.model=model
        self.timeout_s=timeout_s;self.resolution=resolution;self.seed=seed

    @staticmethod
    def size(resolution,aspect_ratio):
        if 'x' in str(resolution).lower():
            w,h=map(int,str(resolution).lower().split('x'))
        else:
            edge={'1K':1024,'1.5K':1536,'2K':2048,'4K':4096}.get(str(resolution).upper())
            if edge is None:raise ValueError('Unsupported Hy Image resolution')
            a,b=map(float,aspect_ratio.split(':'))
            if a<=0 or b<=0:raise ValueError('Invalid aspect ratio')
            w,h=(edge,round(edge*b/a)) if a>=b else (round(edge*a/b),edge)
        if min(w,h)<256 or max(w,h)>8192 or w*h>16777216:raise ValueError('Hy Image dimensions outside limits')
        return f'{w}x{h}'

    @staticmethod
    def _reference(uri):
        path=Path(uri)
        if path.is_file():
            data=path.read_bytes()
            if len(data)>20*1024*1024:raise ValueError('Reference exceeds 20 MB')
            mime=Image.MIME.get(Image.open(io.BytesIO(data)).format,'image/png')
            return 'data:'+mime+';base64,'+base64.b64encode(data).decode()
        if str(uri).startswith('data:'):
            data=base64.b64decode(str(uri).split(',',1)[1],validate=True)
            if len(data)>20*1024*1024:raise ValueError('Reference exceeds 20 MB')
        elif not str(uri).startswith(('https://','http://')):raise ValueError('Reference must be an image file, data URL or HTTP URL')
        return str(uri)

    @staticmethod
    def _write(path,value):
        temp=path.with_name('.'+uuid.uuid4().hex[:12]+'.tmp')
        try:
            temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(temp,path)
        finally:temp.unlink(missing_ok=True)

    def generate(self,*,prompt,output_path,reference_image_uris=None,aspect_ratio='1:1',resolution='1K'):
        from native3d.runtime.storage import locked
        path=Path(output_path).resolve();path.parent.mkdir(parents=True,exist_ok=True)
        with locked(path.with_suffix(path.suffix+'.lock'),timeout=self.timeout_s+900):
            return self._generate(prompt=prompt,output_path=path,reference_image_uris=reference_image_uris,
                                  aspect_ratio=aspect_ratio,resolution=resolution)

    def _generate(self,*,prompt,output_path,reference_image_uris=None,aspect_ratio='1:1',resolution='1K'):
        path=Path(output_path).resolve();path.parent.mkdir(parents=True,exist_ok=True)
        metadata=path.with_suffix(path.suffix+'.metadata.json')
        # The existing caller passes its configured resolution. Constructor default
        # preserves the 2K profile for callers using the abstract method default.
        size=self.size(self.resolution if resolution=='1K' else resolution,aspect_ratio)
        refs=list(reference_image_uris or [])
        if len(refs)>20:raise ValueError('At most 20 reference images')
        parts=[{'type':'text','text':prompt}]+[{'type':'image_url','image_url':{'url':self._reference(u)}} for u in refs]
        seed=self.seed if self.seed is not None else int(hashlib.sha256(prompt.encode()).hexdigest()[:8],16)
        body={'model':self.model,'size':size,'seed':seed,'messages':[{'role':'user','content':parts}]}
        signature=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
        old=json.loads(metadata.read_text(encoding='utf-8')) if metadata.exists() else None
        if old and old.get('signature')!=signature:raise ValueError('Image output path already belongs to a different request')
        if old and old.get('status')=='completed':
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==old.get('sha256'):return str(path)
            raise ImageOutcomeUnknown('E_IMAGE_OUTCOME_UNKNOWN: completed image is missing or changed; restore it without regenerating')
        if old and old.get('status') in ('submitting','unknown'):
            raise ImageOutcomeUnknown('E_IMAGE_OUTCOME_UNKNOWN: inspect '+str(metadata)+' before any new request')
        record=old or {'provider':self.provider,'requested_model':self.model,'size':size,'seed':seed,'signature':signature}
        started=time.monotonic()
        if not record.get('image_url'):
            from native3d.runtime.execution import remaining_timeout
            timeout=remaining_timeout(self.timeout_s)
            record['status']='submitting';self._write(metadata,record)
            try:
                response=requests.post(self.endpoint,headers={'Authorization':'Bearer '+self.api_key,'Content-Type':'application/json'},json=body,timeout=timeout)
            except requests.RequestException:
                record.update(status='unknown',elapsed_seconds=time.monotonic()-started);self._write(metadata,record)
                raise ImageOutcomeUnknown('E_IMAGE_OUTCOME_UNKNOWN: request may have been accepted; inspect '+str(metadata)) from None
            if response.status_code>=400:
                record.update(status='unknown' if response.status_code>=500 else 'rejected',http_status=response.status_code,
                              request_id=response.headers.get('x-request-id'));self._write(metadata,record)
                if response.status_code>=500:raise ImageOutcomeUnknown('E_IMAGE_OUTCOME_UNKNOWN: TokenHub server error; inspect '+str(metadata))
                raise RuntimeError('Hy Image rejected request: HTTP '+str(response.status_code))
            try:
                data=response.json()
                if not isinstance(data,dict):raise ValueError('Expected image response object')
            except (ValueError,TypeError):
                record.update(status='unknown');self._write(metadata,record)
                raise ImageOutcomeUnknown('E_IMAGE_OUTCOME_UNKNOWN: malformed success response; inspect '+str(metadata)) from None
            error=data.get('error') or {}
            code=error.get('code') if isinstance(error,dict) else data.get('code')
            if code=='RequestLimitExceeded.JobNumExceed':
                record.update(status='rejected',error_code=code);self._write(metadata,record)
                raise RuntimeError('Hy Image provider admission quota exceeded: '+str(error.get('message') or code))
            try:
                image=data['choices'][0]['delta']['image']
                if not isinstance(image.get('url'),str) or not image['url'].startswith(('https://','http://')):raise ValueError('Invalid image URL')
            except (ValueError,KeyError,IndexError,TypeError):
                record.update(status='unknown');self._write(metadata,record)
                raise ImageOutcomeUnknown('E_IMAGE_OUTCOME_UNKNOWN: malformed success response; inspect '+str(metadata)) from None
            record.update(status='download_pending',image_url=image['url'],response_model=data.get('model'),
                          request_id=data.get('request_id') or data.get('id') or response.headers.get('x-request-id'),
                          tokenhub_usage=data.get('tokenhub_usage'),width=image.get('width'),height=image.get('height'))
            self._write(metadata,record)
        callback=getattr(self,'_native3d_cloud_complete',None)
        if callback:callback()
        # This record contains a temporary signed URL. Never include its contents in
        # model prompts or public logs. Retrying only this download cannot regenerate.
        error=None
        actual_size=None
        for attempt in range(3):
            try:
                response=requests.get(record['image_url'],timeout=300);response.raise_for_status()
                image=Image.open(io.BytesIO(response.content));image.load();actual_size=list(image.size)
                expected=list(map(int,size.split('x')))
                # The provider rounds portrait dimensions to its image grid. Preserve
                # those pixels rather than declaring a valid image undownloadable.
                if actual_size!=expected and not (max(abs(a-b) for a,b in zip(actual_size,expected))<=16
                        and abs(actual_size[0]/actual_size[1]-expected[0]/expected[1])<=.02):
                    raise ValueError('Generated dimensions do not match requested size')
                # The final path may fit Windows while a name derived from its
                # stem plus a UUID does not. Keep an atomic sibling short.
                temp=path.with_name('.'+uuid.uuid4().hex[:12]+'.tmp')
                try:image.save(temp,format='PNG');os.replace(temp,path)
                finally:temp.unlink(missing_ok=True)
                error=None;break
            except (requests.RequestException,ValueError,OSError) as exc:
                error=exc
                if attempt<2:time.sleep(.2*(attempt+1))
        if error:
            record.update(last_download_error={'type':type(error).__name__,
                'http_status':getattr(getattr(error,'response',None),'status_code',None),
                'actual_size':actual_size,'expected_size':list(map(int,size.split('x')))})
            self._write(metadata,record)
            raise ImageDownloadPending('E_IMAGE_DOWNLOAD_PENDING: resume the same saved image download; do not regenerate') from None
        record.update(status='completed',elapsed_seconds=time.monotonic()-started,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),actual_size=actual_size)
        # Private provider-to-provider reference; never include signed URLs in cards.
        self._write(path.with_suffix(path.suffix+'.remote.json'),{'image_url':record['image_url'],
            'local_sha256':record['sha256'],'provider':self.provider,'saved_at':time.time()})
        record.pop('image_url',None);self._write(metadata,record)
        return str(path)
