"""Hunyuan website 3.6 single-image protocol; no TokenHub protocol guessing."""
from pathlib import Path
import hashlib,json,time
import requests
from state.atomic_io import atomic_write_json
from .hunyuan3d import Hunyuan3DGenerationProvider
from .tokenhub_v1 import TokenHub3DClient
from .contracts import CapabilityStatus

MODEL='hy-3d-v3.6-image2gen-wf'
BASE='https://openapi.hunyuanglobal.com'

def bind_generated_crop(path):
    """Preserve provider provenance when clean-view packaging re-encodes pixels."""
    from PIL import Image
    p=Path(path);side=p.with_suffix(p.suffix+'.remote.json')
    if side.is_file() or p.name!='crop.png':return
    manifest=p.parent/'multiview_manifest.json'
    if not manifest.is_file():return
    data=json.loads(manifest.read_text(encoding='utf-8'))
    candidates=[data.get('view_paths',{}).get('front')]
    gate=data.get('anchor_gate') or {}
    candidates += [a.get('path') for a in gate.get('attempts',[]) if a.get('attempt_index')==gate.get('selected_attempt')]
    with Image.open(p) as image:target=image.convert('RGB');target_pixels=target.tobytes();target_size=target.size
    for raw in candidates:
        if not raw:continue
        src=Path(raw);source_side=src.with_suffix(src.suffix+'.remote.json')
        if not src.is_file() or not source_side.is_file():continue
        record=json.loads(source_side.read_text(encoding='utf-8'))
        if hashlib.sha256(src.read_bytes()).hexdigest()!=record.get('local_sha256'):continue
        with Image.open(src) as image:
            source=image.convert('RGB')
            if source.size!=target_size or source.tobytes()!=target_pixels:continue
        atomic_write_json(side,{**record,'local_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'alias_source':str(src)})
        return

def remote_image(path):
    if str(path).startswith(('https://','http://')):return str(path)
    p=Path(path);bind_generated_crop(p);record=p.with_suffix(p.suffix+'.remote.json')
    if not p.is_file() or not record.is_file():raise ValueError('E_REMOTE_IMAGE_REQUIRED: use a generated image with a saved provider URL or configure image upload')
    data=json.loads(record.read_text(encoding='utf-8'))
    if hashlib.sha256(p.read_bytes()).hexdigest()!=data.get('local_sha256'):raise ValueError('Remote image no longer matches selected local evidence')
    if time.time()-data.get('saved_at',0)>23*3600:raise ValueError('Remote image URL may have expired; do not regenerate implicitly')
    return data['image_url']

class Hunyuan36Client(TokenHub3DClient):
    def __init__(self,api_key,*,base_url=BASE,tex_res='4k',submission_dir=None,**kwargs):
        super().__init__(api_key,submit_url=base_url.rstrip('/')+'/openapi/v1/3d/base_gen/generations/submission',
            query_url=base_url.rstrip('/')+'/openapi/v1/3d/base_gen/generations/task',**kwargs)
        self.tex_res=tex_res
        self.submission_dir=Path(submission_dir) if submission_dir else None

    def _post(self,url,payload):
        response=requests.post(url,headers=self._headers(),json=payload,timeout=self.timeout_s)
        try:data=response.json()
        except Exception:raise RuntimeError('Hunyuan3.6 returned a non-JSON response; inspect saved submission') from None
        if response.status_code>=400 or data.get('error'):
            raise RuntimeError(f'Hunyuan3.6 HTTP {response.status_code}; request rejected or failed (response body withheld)')
        return data

    def submit_image(self,image_path,*,model=MODEL,face_count=500000,enable_pbr=True,**kwargs):
        payload={'model':model,'image_url':remote_image(image_path),
            'face_count':int(face_count),'enable_pbr':bool(enable_pbr),'strict_mode':False,
            'tex_res':self.tex_res,'tex_fmt':'png','seam_less':False}
        # No signed URLs or credentials in the durable ledger. Exclusive creation
        # blocks a second paid POST even after a crash before task_id persistence.
        digest=hashlib.sha256(json.dumps([self.submit_url,str(image_path),payload],sort_keys=True).encode()).hexdigest()
        ledger=None
        if self.submission_dir:
            self.submission_dir.mkdir(parents=True,exist_ok=True);ledger=self.submission_dir/(digest+'.json')
            record={'status':'submitting','model':model,'started_at':time.time(),'face_count':face_count,'tex_res':self.tex_res}
            try:
                with ledger.open('x',encoding='utf-8') as stream:json.dump(record,stream)
            except FileExistsError:
                previous=json.loads(ledger.read_text(encoding='utf-8'))
                if previous.get('task_id'):return str(previous['task_id'])
                raise RuntimeError('E_3D_SUBMISSION_UNKNOWN: saved submission has no task_id; inspect before any new POST') from None
        try:
            data=self._post(self.submit_url,payload)
            if not data.get('task_id'):raise RuntimeError('3.6 submit returned no task_id; submission outcome unknown, inspect before retry')
        except Exception:
            if ledger:atomic_write_json(ledger,{**record,'status':'unknown'})
            raise
        if ledger:atomic_write_json(ledger,{**record,'status':'submitted','task_id':str(data['task_id']),'request_id':data.get('id')})
        return str(data['task_id'])

    def query(self,job_id,*,model=MODEL):return self._post(self.query_url,{'model':model,'task_id':job_id})

    def poll(self,job_id,*,model=MODEL):
        end=time.monotonic()+self.poll_timeout_s
        while time.monotonic()<end:
            data=self.query(job_id,model=model);status=data.get('status')
            if status=='succeeded':return data
            if status in ('failed','cancelled'):raise RuntimeError('TokenHub job failed: Hunyuan3.6 '+status)
            if status not in ('queued','running','unknown'):raise RuntimeError('Unexpected Hunyuan3.6 task state; inspect saved task')
            time.sleep(self.poll_interval_s)
        raise TimeoutError('Hunyuan3.6 task remains pending; resume the saved task_id')

    def download_outputs(self,task,out_dir):
        normalized={'data':[{'type':'glb','url':x.get('glb_url'),'preview_image_url':x.get('image_url')}
            for x in task.get('data',[]) if x.get('glb_url')]}
        return super().download_outputs(normalized,out_dir)

class Hunyuan36GenerationProvider(Hunyuan3DGenerationProvider):
    def __init__(self,*,api_key,output_dir,base_url=BASE,face_count=500000,tex_res='4k',model=MODEL,**kwargs):
        super().__init__(api_key=api_key,output_dir=output_dir,model=model,image_face_count=face_count,**kwargs)
        if not 1000<=face_count<=2000000:raise ValueError('3.6 face_count must be in [1000,2000000]')
        if tex_res not in ('2k','4k','8k'):raise ValueError('Invalid 3.6 texture resolution')
        self.base_url=base_url;self.tex_res=tex_res

    def capabilities(self):return [CapabilityStatus(name='image_to_3d',available=bool(self.api_key),provider='hunyuan3d',reason=None if self.api_key else 'Set NATIVE3D_HUNYUAN36_API_KEY')]

    def _client(self):
        if not self.api_key:raise ValueError('Set NATIVE3D_HUNYUAN36_API_KEY; TokenHub credentials are not assumed compatible')
        return Hunyuan36Client(self.api_key,base_url=self.base_url,tex_res=self.tex_res,
            submission_dir=self.output_dir/'_submissions',timeout_s=60,poll_interval_s=self.poll_interval_s,poll_timeout_s=self.poll_timeout_s)

    def request_fingerprint(self,request):
        effective=request.model_copy(update={'reference_views':[]})
        return hashlib.sha256((super().request_fingerprint(effective)+self.base_url+self.tex_res).encode()).hexdigest()

    def generate(self,request):
        if request.reference_type!='image':raise ValueError('3.6 supplied protocol supports image_to_3d only; no silent 3.1 fallback')
        effective=request.model_copy(update={'reference_views':[]})
        result=super().generate(effective)
        result.metadata.update(api_protocol='hunyuan36_direct',reference_views=[],
            requested_supplemental_views=[v.model_dump() for v in request.reference_views],
            supplemental_views_used_for_generation=False,texture_resolution=self.tex_res)
        self._save_success(result)
        return result
