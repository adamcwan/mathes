"""Content-addressed reference evidence, copied into each immutable task.

Caching computes evidence, never a model judgment. Paths are rebased so receipt
images always belong to the current task rather than an earlier specialist.
"""
import hashlib
import json
import shutil
from pathlib import Path
from native3d.runtime.storage import digest, read, write, locked


def rebase(value, source, target):
    if isinstance(value, str): return value.replace(str(source), str(target))
    if isinstance(value, list): return [rebase(x,source,target) for x in value]
    if isinstance(value, dict): return {k:rebase(v,source,target) for k,v in value.items()}
    return value


def reference_model(mode, request, config, cache_root):
    if mode=='segment': return segmented_reference(request,config,cache_root)
    from .reference import run_model, defaults
    effective={**defaults(), **config.get('local_models',{})}
    worker=Path(__file__).resolve().parents[1] / 'model_worker.py'
    signature={'mode':mode,'reference_sha256':digest(Path(request['image'])),
               'args':{k:v for k,v in request.items() if k not in ('out','image')},
               'models':effective,'worker_sha256':digest(worker)}
    key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    folder=Path(cache_root)/key; data=folder/'data'; dest=Path(request['out'])
    with locked(folder/'cache.lock'):
        receipt=read(folder/'receipt.json');valid=bool(receipt)
        if valid:
            valid=all((data/x['path']).is_file() and digest(data/x['path'])==x['sha256'] for x in receipt['files'])
        hit=valid
        if not valid:
            # Failed/incomplete computation has no receipt and is never reused.
            data.mkdir(parents=True,exist_ok=True)
            result=run_model(mode,{**request,'out':str(data)},config)
            write(data/'result.json',result)
            files=[{'path':p.relative_to(data).as_posix(),'sha256':digest(p)} for p in data.rglob('*') if p.is_file()]
            receipt={'signature':signature,'files':files};write(folder/'receipt.json',receipt)
        dest.mkdir(parents=True,exist_ok=True);shutil.copytree(data,dest,dirs_exist_ok=True)
        result=rebase(read(data/'result.json'),data,dest)
        result['cache']={'cache_id':key,'hit':hit,'reference_sha256':signature['reference_sha256'],
                         'note':'Raw reference evidence reused; current snapshot judgment is independent.'}
        write(dest/'result.json',result)
        return result


def segmented_reference(request,config,cache_root):
    """Reuse unchanged individual masks; infer all missing boxes in ONE batch."""
    from .reference import run_model,defaults
    from PIL import Image,ImageDraw
    out=Path(request['out']);out.mkdir(parents=True,exist_ok=True)
    root=Path(cache_root)/'masks';ref_hash=digest(Path(request['image']))
    source=[ref_hash,{**defaults(),**config.get('local_models',{})},digest(Path(__file__).resolve().parents[1] / 'model_worker.py')]
    boxes=request.get('boxes',[]);saved={};missing=[];keys=[]
    with locked(root/'index.lock'):
        for index,box in enumerate(boxes):
            key=hashlib.sha256(json.dumps([source,box],sort_keys=True).encode()).hexdigest();keys.append(key)
            entry=read(root/key/'entry.json');mask=root/key/'mask.png'
            if entry and mask.is_file() and digest(mask)==entry.get('mask_sha256'):saved[index]=entry['row']
            else:missing.append(index)
        if missing:
            raw=run_model('segment',{**request,'boxes':[boxes[i] for i in missing],'out':str(out/'uncached')},config)
            rows=raw.get('detections',[])
            if len(rows) not in (0,len(missing)):raise ValueError('SAM2 result count does not align with submitted boxes')
            for index,row in zip(missing,rows):
                path=Path(row.get('mask_path',''))
                if not path.is_file():raise ValueError('SAM2 returned no mask artifact')
                folder=root/keys[index];folder.mkdir(parents=True,exist_ok=True);shutil.copy2(path,folder/'mask.png')
                clean={k:v for k,v in row.items() if k!='mask_path'}
                write(folder/'entry.json',{'row':clean,'mask_sha256':digest(folder/'mask.png')});saved[index]=clean
        results=[]
        preview=Image.open(request['image']).convert('RGB');draw=ImageDraw.Draw(preview)
        for index,box in enumerate(boxes):
            if index not in saved:continue
            mask=out/('mask_'+str(index).zfill(3)+'.png');shutil.copy2(root/keys[index]/'mask.png',mask)
            row={**saved[index],'mask_path':str(mask)};results.append(row)
            draw.rectangle(box['bbox_xyxy'],outline='yellow',width=2)
            draw.text(tuple(box['bbox_xyxy'][:2]),str(box.get('instance_id',index)),fill='yellow')
        preview.save(out/'detections.png')
        result={'status':'completed','detections':results,'cache':{'hit':not missing,'reused_masks':len(boxes)-len(missing),
                'computed_masks':len(missing),'reference_sha256':ref_hash,'scope':'independent reference boxes, not semantic truth'}}
        write(out/'result.json',result);return result


def mesh_probe(engine, source, folder, bindings, graph, manifest, cache_root,contact_metrics=None,mesh_cache=None,snapshot_task=None,facts=None):
    from native3d.verifier.geometry.scene_probe import probe, PROBE
    objects={name:{k:o.get(k) for k in ('type','matrix_world','bbox_min','bbox_max','geometry_sha256','visible')}
             for name,o in manifest.get('objects',{}).items() if o.get('type') not in ('LIGHT','CAMERA')}
    # Raw-mesh hashes do not describe every modifier/instance dependency.
    # The immutable source hash is a conservative correctness guard.
    from native3d.modeling.shared_snapshots import scene_digest
    if snapshot_task is not None and Path(snapshot_task['target']).resolve()!=Path(source).resolve():
        raise ValueError('E_SNAPSHOT_PROBE_SOURCE_MISMATCH')
    fallback=scene_digest(snapshot_task) if snapshot_task is not None else digest(Path(source))
    payload=[objects,bindings,graph.get('relations',[]),graph.get('inventory',[]),PROBE,fallback,contact_metrics,
             digest(Path(__file__).resolve().parents[1] / 'verifier/geometry/contact_metrics.py'),digest(Path(__file__).resolve().parents[1] / 'verifier/geometry/contact_metrics.py')]
    if facts is not None:payload.append({'facts':facts})
    if mesh_cache and mesh_cache.get('enabled'):
        payload += [mesh_cache, digest(Path(__file__).resolve().parents[1] / 'verifier/geometry/mesh_preprocess_cache.py'), digest(Path(__file__).resolve().parents[1] / 'verifier/geometry/scene_probe.py')]
        if mesh_cache.get('parallel'):payload.append(digest(Path(__file__).resolve().parents[1] / 'verifier/geometry/parallel_mesh.py'))
    key=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    path=Path(cache_root)/(key+'.json')
    with locked(path.with_suffix('.lock')):
        receipt=read(path.with_suffix('.receipt.json'))
        valid=bool(receipt and path.is_file() and digest(path)==receipt.get('sha256'))
        result=read(path) if valid else None;hit=bool(result and result.get('status')=='completed')
        if not hit:
            options={}
            if contact_metrics:options['contact_metrics']=contact_metrics
            if mesh_cache and mesh_cache.get('enabled'):options['mesh_cache']=mesh_cache
            if facts is not None:options['facts']=facts
            result=probe(engine,source,folder,bindings,graph,**options)
            if result.get('status')=='completed':
                write(path,result);write(path.with_suffix('.receipt.json'),{'sha256':digest(path),'dependency_sha256':key})
        return {**result,'cache':{'cache_id':key,'hit':hit,'scope':'evaluated geometry/transforms/bindings/relations; no visual judgment'}}


def numeric_result(branch, inputs, cache_root, compute):
    """Exact-input reuse of deterministic physics/semantic facts, never verdicts.

    Camera/graph dependencies are supplied for semantic checks. Physics depends
    on the complete mesh probe, including contacts with unchanged neighbours.
    Partial/failed calculations and modified cache files are not reusable.
    """
    if branch not in ('physics', 'semantic'):
        raise ValueError('Only deterministic physics/semantic results are reusable here')
    from native3d.runtime.execution import remaining_timeout
    code = {
        'geometry.py': digest(Path(__file__).resolve().parents[1] / 'verifier/geometry/measurements.py'),
        'scene_contract.py': digest(Path(__file__).resolve().parents[1] / 'modeling/scene_contract.py'),
        'issue_protocol.py': digest(Path(__file__).resolve().parents[1] / 'verifier/reporting/issue_protocol.py'),
        'evidence_cache.py': digest(Path(__file__).with_name('evidence_cache.py')),
    }
    signature = {'branch': branch, 'inputs': inputs, 'code': code, 'schema': 'numeric_evidence.v1'}
    key = hashlib.sha256(json.dumps(signature, sort_keys=True, allow_nan=False).encode()).hexdigest()
    folder = Path(cache_root) / key
    with locked(folder / 'cache.lock', timeout=remaining_timeout(600)):
        path = folder / 'result.json'; receipt = read(folder / 'receipt.json')
        hit = bool(receipt and path.is_file() and digest(path) == receipt.get('sha256'))
        if hit:
            result = read(path)
        else:
            result = compute()
            if result.get('status') == 'completed':
                write(path, result)
                write(folder / 'receipt.json', {'sha256': digest(path), 'branch': branch,
                                               'dependency_sha256': key, 'code': code})
        return {**result, 'cache': {'hit': hit, 'cache_id': key, 'branch': branch,
                 'scope': 'Identical deterministic inputs only; independent current expert judgement required',
                 'dependency_sha256': key}}
