"""One image -> one local GLB. Explicit provider, no fallback or scheduling LLM."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from providers.contracts import CapabilityStatus,GeneratedAsset,GenerationProvider


class LocalImageMeshProvider(GenerationProvider):
    def __init__(self,name,output_dir,config):
        self.name=name;self.output_dir=Path(output_dir);self.config=dict(config)
        self.root=Path(__file__).resolve().parents[2]
        self.python=str(config.get('python') or sys.executable)

    def capabilities(self):
        cpp=self.name=='trellis' and self.config.get('backend')=='cpp'
        directories=('model_dir',) if cpp else ('source_dir','model_dir')
        missing=[k for k in directories if not self.config.get(k) or not Path(self.config[k]).is_dir()]
        if not Path(self.python).is_file():missing.append('python')
        if cpp and not Path(self.config.get('executable','')).is_file():missing.append('executable')
        if not missing:
            files=(('ss_flow.gguf','shape_flow_512.gguf','tex_flow_512.gguf','dinov3.gguf',
                    'ss_dec.gguf','shape_dec.gguf','tex_dec.gguf') if cpp else
                   ('config.yaml','model.ckpt') if self.name=='triposr' else ('pipeline.json',))
            if cpp and int(self.config.get('resolution',512))>512:
                files+=('shape_flow_1024.gguf','tex_flow_1024.gguf')
            missing.extend(f for f in files if not (Path(self.config['model_dir'])/f).is_file())
        return [CapabilityStatus(name='image_to_3d',provider=self.name,available=not missing,
            reason='Missing local '+', '.join(missing) if missing else None)]

    def request_fingerprint(self,request):
        image=Path(request.reference_image_uri).resolve()
        executable=Path(self.config.get('executable',''))
        return hashlib.sha256(image.read_bytes()+json.dumps(self.config,sort_keys=True).encode()+
            (self.root/'scripts/creator_mesh_runner.py').read_bytes()+
            (executable.read_bytes() if self.config.get('backend')=='cpp' and executable.is_file() else b'')).hexdigest()

    def _folder(self,asset_id,signature):
        return self.output_dir/hashlib.sha256(asset_id.encode()).hexdigest()[:16]/signature[:16]

    def load_cached(self,asset_id,request_fingerprint=None):
        if not request_fingerprint:return None
        folder=self._folder(asset_id,request_fingerprint);target=folder/'mesh.glb';result=folder/'result.json'
        if target.is_file() and result.is_file():
            meta=json.loads(result.read_text('utf-8'))
            if meta.get('host_status')!='completed' and 'host_total_seconds' not in meta:
                return None  # A child result alone is not a completed host operation.
            return GeneratedAsset(asset_id=asset_id,provider=self.name,
                glb_path=str(target),metadata={**meta,'cache_hit':True,'reused':True,'request_fingerprint':request_fingerprint})
        return None

    def _worker_command(self,spec):
        return [self.python,str(self.root/'scripts/creator_mesh_runner.py'),'--request',str(spec)]

    def generate(self,request):
        from native3d.creator.generation.local_mesh import (MeshDeadline,LocalGPUQueue,LocalMeshFailure,
                                                wait_owned_child)
        from native3d.runtime.storage import write
        deadline=MeshDeadline(self.config.get('timeout_seconds',180))
        if request.reference_type!='image' or not request.reference_image_uri:
            raise ValueError(self.name+' supports image-to-mesh only; generate one image first')
        if request.reference_views:raise ValueError(self.name+' single-image route does not accept extra views')
        image=Path(request.reference_image_uri).resolve()
        if not image.is_file():raise ValueError('Local mesh input must be a readable image file')
        cap=self.capabilities()[0]
        if not cap.available:raise RuntimeError(self.name+': '+cap.reason)
        signature=self.request_fingerprint(request)
        folder=self._folder(request.asset_id,signature)
        folder.mkdir(parents=True,exist_ok=True);target=folder/'mesh.glb';result=folder/'result.json'
        cached=self.load_cached(request.asset_id,request_fingerprint=signature)
        if cached:return cached
        job={'provider':self.name,'image':str(image),'output':str(target),'settings':self.config}
        spec=folder/'request.json';spec.write_text(json.dumps(job),encoding='utf-8')
        command=self._worker_command(spec)
        env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        lock_path=Path(self.config.get('gpu_lock_path') or self.root.parents[2]/'model/creator/runtime/gpu.lock')
        runtime=folder/'host_runtime.json'
        status={'status':'queued','asset_id':request.asset_id,'queued_epoch':time.time(),
                'timeout_seconds':float(self.config.get('timeout_seconds',180))}
        write(runtime,status)
        try:
            with LocalGPUQueue(lock_path).slot(deadline,request.asset_id) as lease:
                queue_seconds=deadline.elapsed
                cached=self.load_cached(request.asset_id,request_fingerprint=signature)
                if cached:
                    write(runtime,{**status,'status':'completed','cache_hit':True,'host_total_seconds':deadline.elapsed})
                    return cached
                deadline.remaining('startup')
                # Remove unfinished child-only results before retrying this retained image.
                result.unlink(missing_ok=True)
                status.update(status='starting',gpu_queue_seconds=queue_seconds)
                write(runtime,status)
                with (folder/'stdout.log').open('w',encoding='utf-8') as stdout,(folder/'stderr.log').open('w',encoding='utf-8') as stderr:
                    spawned=time.time()
                    child=lease.spawn(command,stdout=stdout,stderr=stderr,env=env,
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                        **({'start_new_session':True} if os.name!='nt' else {}))
                    status.update(status='running',pid=child.pid,spawned_epoch=spawned)
                    write(runtime,status)
                    wait_owned_child(child,deadline)
                if child.returncode or not target.is_file() or not result.is_file():
                    raise LocalMeshFailure('E_LOCAL_MESH_FAILED',
                        f'{self.name} exited {child.returncode}; inspect {folder / "stderr.log"}', 'execution')
                try:meta=json.loads(result.read_text('utf-8'))
                except (ValueError,OSError) as exc:
                    raise LocalMeshFailure('E_LOCAL_MESH_FAILED','Invalid retained worker result: '+str(exc),'result') from exc
                deadline.remaining('result')
                meta.update(host_status='completed',host_total_seconds=deadline.elapsed,gpu_queue_seconds=queue_seconds)
                if meta.get('worker_started_epoch'):
                    meta['worker_startup_seconds']=max(0,meta['worker_started_epoch']-spawned)
                write(result,meta)
                write(runtime,{**status,'status':'completed','host_total_seconds':deadline.elapsed})
        except Exception as exc:
            code=getattr(exc,'native3d_error_code',None) or 'E_LOCAL_MESH_FAILED'
            write(runtime,{**status,'status':'failed','error_code':code,'error':str(exc)[:800],
                           'stage':getattr(exc,'stage','startup'),'host_total_seconds':deadline.elapsed,
                           'failure_detected_seconds':getattr(exc,'elapsed_at_failure',deadline.elapsed)})
            if not getattr(exc,'native3d_error_code',None):
                raise LocalMeshFailure(code,str(exc),'startup') from exc
            raise
        return GeneratedAsset(asset_id=request.asset_id,provider=self.name,glb_path=str(target),
            metadata={**meta,'cache_hit':False,'request_fingerprint':signature})
