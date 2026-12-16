"""Small image-to-GLB HTTP protocol with durable submit, poll and download states."""
import hashlib
import json
from pathlib import Path
import re
import time
import requests

from native3d.runtime.execution import remaining_timeout
from native3d.runtime.storage import read,write
from native3d.runtime.execution import pause


class HttpMesh:
    name='http_mesh'

    def __init__(self,root,settings):
        self.output_dir=Path(root)
        self.api_key=settings.get('api_key')
        self.base=settings['base_url'].rstrip('/')
        self.model=settings.get('model','default')
        self.interval=float(settings.get('poll_interval_s',5))
        self.timeout=float(settings.get('poll_timeout_s',1500))
        if self.interval<=0 or self.timeout<=0:raise ValueError('Expected positive HTTP mesh timing limits')

    def capabilities(self):
        from providers.contracts import CapabilityStatus
        return [CapabilityStatus(name='image_to_3d',provider=self.name,available=bool(self.api_key))]

    def _asset_dir(self,asset):
        return self.output_dir/hashlib.sha256(asset.encode()).hexdigest()[:24]

    def request_fingerprint(self,request):
        if request.reference_type!='image' or not request.reference_image_uri or request.reference_views:
            raise ValueError('http_mesh requires one conditioning image')
        sha=hashlib.sha256(Path(request.reference_image_uri).read_bytes()).hexdigest()
        return hashlib.sha256(json.dumps([self.base,self.model,sha,request.description]).encode()).hexdigest()

    def _load_pending_task(self,asset):
        return read(self._asset_dir(asset)/'pending.json',{})

    def _save_success(self,asset):
        write(self._asset_dir(asset.asset_id)/'asset.json',asset.model_dump(mode='json'))

    def load_cached(self,asset_id,request_fingerprint=None):
        from providers.contracts import GeneratedAsset
        old=read(self._asset_dir(asset_id)/'asset.json',{})
        if not old or not Path(old['glb_path']).is_file():return None
        if request_fingerprint and old['metadata']['request_fingerprint']!=request_fingerprint:return None
        if hashlib.sha256(Path(old['glb_path']).read_bytes()).hexdigest()!=old['metadata']['sha256']:return None
        old['metadata']['reused']=True
        return GeneratedAsset.model_validate(old)

    def generate(self,request):
        from providers.contracts import GeneratedAsset
        asset=request.asset_id
        folder=self._asset_dir(asset)
        signature=self.request_fingerprint(request)
        old=self.load_cached(asset,signature)
        if old:return old
        headers={'Authorization':'Bearer '+self.api_key}
        stop=time.monotonic()+self.timeout
        def timeout():
            left=stop-time.monotonic()
            if left<=0:raise TimeoutError('Mesh deadline expired')
            return remaining_timeout(left)
        path=folder/'pending.json'
        state=self._load_pending_task(asset)
        if state.get('status')=='completed' and state['signature']==signature:
            state['status']='cloud_completed'
        if state and state['status'] not in ('failed','completed','rejected'):
            if state['signature']!=signature or not state.get('task_id'):
                raise RuntimeError('E_PROVIDER_OUTCOME_UNKNOWN: inspect the retained mesh request')
        else:
            state=dict(signature=signature,status='submitting')
            with Path(request.reference_image_uri).open('rb') as f:
                wait=timeout()
                write(path,state)
                response=requests.post(self.base+'/jobs',files={'image':f},
                    data=dict(prompt=request.description,model=self.model),headers=headers,timeout=wait)
            if 400<=response.status_code<500 and response.status_code!=408:
                write(path,dict(state,status='rejected',http_status=response.status_code,
                    error_code='RequestLimitExceeded.JobNumExceed' if response.status_code==429 else 'rejected'))
                raise RuntimeError('Mesh request rejected: '+str(response.status_code))
            response.raise_for_status()
            job=response.json()['task_id']
            if not isinstance(job,str) or not re.fullmatch('[A-Za-z0-9_-]{1,256}',job):
                raise ValueError('Unsupported task ID')
            state.update(task_id=job,status='polling')
            write(path,state)
        url=self.base+'/jobs/'+state['task_id']
        while state['status']!='cloud_completed':
            response=requests.get(url,headers=headers,timeout=timeout())
            response.raise_for_status()
            status=response.json()['status']
            if status=='failed':
                write(path,dict(state,status='failed'))
                raise RuntimeError('Confirmed mesh failure')
            if status=='completed':
                state['status']='cloud_completed'
                write(path,state)
                if hasattr(self,'_native3d_cloud_complete'):self._native3d_cloud_complete()
                break
            if status not in ('queued','running'):raise ValueError('Unknown remote mesh state')
            pause(min(self.interval,timeout()))
        response=requests.get(url+'/mesh',headers=headers,timeout=timeout())
        response.raise_for_status()
        data=response.content
        if len(data)<20 or data[:8]!=b'glTF\x02\x00\x00\x00' or int.from_bytes(data[8:12],'little')!=len(data):
            raise ValueError('Invalid GLB payload')
        p=folder/(signature[:24]+'.glb')
        p.write_bytes(data)
        result=GeneratedAsset(asset_id=asset,provider=self.name,glb_path=str(p.resolve()),
            metadata=dict(task_id=state['task_id'],request_fingerprint=signature,sha256=hashlib.sha256(data).hexdigest()))
        self._save_success(result)
        write(path,dict(state,status='completed'))
        return result
