"""Read-only model dependencies; caches are owned by the current run."""
from __future__ import annotations
import hashlib,json,os,subprocess,time
from pathlib import Path
from native3d.runtime.storage import read,write,locked,digest
from native3d.runtime.execution import remaining_timeout

ROOT=Path(__file__).resolve().parents[2]
from native3d.dependencies import BACKEND
import sys


def defaults():
    return {'vision_python':sys.executable,'vggt_python':sys.executable,
            'layout_stack':str(BACKEND),
            'harmony_root':os.getenv('MATHES_HARMONY',str(ROOT/'.runtime/models/harmony'))}


def run_model(mode,request,config):
    cfg={**defaults(),**config.get('local_models',{})};out=Path(request['out']);out.mkdir(parents=True,exist_ok=True)
    req={**cfg,**request};write(out/'request.json',req)
    python=cfg['vggt_python' if mode=='vggt' else 'vision_python']
    if not Path(python).is_file():raise FileNotFoundError(python)
    env=os.environ.copy();env.update(PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    with locked(Path(os.environ['NATIVE3D_RUNS_ROOT'])/'_gpu.lock',timeout=remaining_timeout(600)):
        p=subprocess.run([python,'-m','native3d.model_worker',mode,str(out/'request.json')],cwd=ROOT,env=env,
            stdin=subprocess.DEVNULL,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=remaining_timeout(600),
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    (out/'worker.log').write_text(p.stdout+'\n'+p.stderr,encoding='utf-8')
    result=read(out/'result.json',{'status':'failed','error':p.stderr[-3000:]})
    if result['status']!='completed':raise RuntimeError(result.get('error','Local model failed'))
    return result


def prepare_reference(run_root,image,graph,config):
    labels=sorted({x.get('category') or x.get('label') for x in graph.get('inventory',[])})
    prompt=' . '.join(labels+['floor','wall','ceiling'])
    from PIL import Image
    W,H=Image.open(image).size
    boxes=[{'instance_id':x['instance_id'],'label':x.get('category','')+' '+x.get('label',''),
            'bbox_xyxy':[v*s for v,s in zip(x['reference_bbox_xyxy'],[W,H,W,H])]} for x in graph.get('inventory',[]) if x.get('reference_bbox_xyxy')]
    sig=hashlib.sha256(json.dumps([digest(Path(image)),prompt,boxes,'vggt1b-sam2.1tiny-dino-v1']).encode()).hexdigest()[:18]
    folder=Path(run_root)/'perception/reference_cache'/sig;folder.mkdir(parents=True,exist_ok=True)
    result={'cache_id':sig,'reference_sha256':digest(Path(image)),'prompt':prompt}
    from .evidence_cache import reference_model
    for mode,sub in [('detect','segments'),('vggt','vggt')]:
        target=folder/sub
        request={'image':image,'out':str(target)}
        if mode=='detect':request.update(prompt=prompt,reference_boxes=boxes)
        try:result[mode]=reference_model(mode,request,config,Path(run_root)/'perception/atomic_reference_cache')
        except Exception as exc:result[mode]={'status':'failed','error':str(exc)}
    write(folder/'bundle.json',result);result['bundle_path']=str(folder/'bundle.json')
    return result


def prewarm_reference(run_root,image,config,graph=None):
    """Read-only evidence in parallel with building; no semantic judgment."""
    import threading
    def work():
        from native3d.runtime.execution import local_deadline
        from .evidence_cache import reference_model
        token=local_deadline.set(time.time()+120);start=time.monotonic()
        try:
            if graph is None:
                result=reference_model('vggt',{'image':image,'out':str(Path(run_root)/'perception/prewarm_depth')},
                    config,Path(run_root)/'perception/atomic_reference_cache')
                receipt={'status':result.get('status'),'cache_hit':result.get('cache',{}).get('hit')}
            else:
                result=prepare_reference(run_root,image,graph,config)
                receipt={'status':'completed' if all(result.get(k,{}).get('status')=='completed' for k in ('detect','vggt')) else 'unavailable',
                         'bundle_path':result.get('bundle_path')}
        except Exception as exc:receipt={'status':'unavailable','reason':str(exc)[:240]}
        finally:local_deadline.reset(token)
        receipt['elapsed_seconds']=time.monotonic()-start
        write(Path(run_root)/'perception'/('prewarm_receipt.json' if graph is None else 'prewarm_bundle_receipt.json'),receipt)
    thread=threading.Thread(target=work,daemon=True,name='native3d-reference-depth');thread.start()
    return thread


def prewarm_latest_graph(service,run_id):
    """Called by existing batch submission/pickup, never a new model handoff."""
    from native3d.modeling.blender import BlenderEngine
    config=getattr(service.specialists,'config',{})
    if not config.get('verification',{}).get('reference_prewarm') or not isinstance(service.engine,BlenderEngine):return
    p=service.paths(run_id)
    try:
        state=read(p.state,{});reports=state.get('perception_reports',[])
        if not reports or not state.get('reference_image'):return
        report=read(Path(reports[-1]['path']),{})
        if report.get('stale') or report.get('reference_sha256')!=digest(Path(state['reference_image'])):return
        signature=hashlib.sha256(json.dumps([report.get('inventory'),report.get('reference_sha256')],sort_keys=True).encode()).hexdigest()
        marker=p.root/'state/reference_prewarm_started.json'
        with locked(marker.with_suffix('.lock')):
            if read(marker,{}).get('signature')==signature:return
            write(marker,{'signature':signature,'started_epoch':time.time()})
        return prewarm_reference(p.root,state['reference_image'],config,report)
    except Exception:
        # Optional scheduling cannot block a valid asset submission or pickup.
        return None
