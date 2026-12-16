"""Bounded isolated get_layout batch with content-addressed successful results."""
import hashlib
import json
import os
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path
from .evidence_paths import evidence_directory


def layout_destination(out, key):
    return evidence_directory(Path(out)/'sam3d_layout'/key, 'sam3d_layout', key)


def run_layout(image, targets, geometry_path, frame, out, timeout=240, gpu_lock_path=None):
    root=Path(__file__).resolve().parents[1];perception=root.parent
    from pipeline import paths
    import os
    python=Path(os.environ['MATHES_SAM3D_PYTHON'])
    if not python.exists():raise RuntimeError('SAM3D isolated environment is unavailable')
    if not targets:raise ValueError('Select explicit large node instances')
    # One process/model load for the scene's major nodes; inference is sequential.
    if any(not r.get('instance_id') or not r.get('mask_path') for r in targets):
        raise ValueError('Each get_layout target needs instance_id and mask_path')
    if not frame.get('id') or frame.get('units') not in ('relative','metres') or 'camera_to_relative' not in frame:
        raise ValueError('Declare the shared frame, units and camera_to_relative')
    request={'jobs':[{'image':str(Path(image).resolve()),'geometry_path':str(Path(geometry_path).resolve()),
                     'frame':frame,'nodes':targets}],'steps':12,'seed':42}
    digest=hashlib.sha256(json.dumps(request,sort_keys=True).encode())
    inputs=[Path(image),Path(geometry_path),*[Path(r['mask_path']) for r in targets],
            root/'scripts/run_sam3d_layout.py',root/'pipeline/sam3d_stage1_runtime.py',
            paths.THIRD_PARTY/'sam3d-stage1/preparation.json',
            paths.WEIGHTS/'sam3d_stage1/acquisition.json',
            root.parents[1]/'native3d/verifier/geometry/evidence.py']
    for path in inputs:
        if not path.is_file():raise FileNotFoundError(path)
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    dest=layout_destination(out,digest.hexdigest()[:24]);dest.mkdir(parents=True,exist_ok=True)
    result_path=dest/'results.json';start=time.perf_counter();cached=result_path.exists()
    if not cached:
        request_path=dest/'request.json';request_path.write_text(json.dumps(request),encoding='utf-8')
        env=os.environ.copy();env.update(PYTHONUTF8='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        command=[str(python),str(root/'scripts/run_sam3d_layout.py'),'--requests',str(request_path),'--out',str(dest)]
        admission = nullcontext()
        deadline = None
        if gpu_lock_path:
            from native3d.creator.generation.local_mesh import LocalGPUQueue, MeshDeadline, wait_owned_child
            deadline = MeshDeadline(timeout)
            admission = LocalGPUQueue(gpu_lock_path).slot(deadline, 'sam3d:'+str(dest))
        with admission as lease:
            queue_seconds = time.perf_counter()-start
            with (dest/'runtime.log').open('w',encoding='utf-8') as log:
                options = dict(stdout=log,stderr=log,env=env,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                    **({'start_new_session':True} if os.name!='nt' else {}))
                proc=lease.spawn(command,**options) if lease else subprocess.Popen(command,stdin=subprocess.DEVNULL,**options)
                try:
                    if deadline:wait_owned_child(proc,deadline)
                    else:proc.wait(timeout=timeout)
                except BaseException:
                    from pipeline.bricks_worker import BricksWorker
                    BricksWorker._kill(proc)
                    raise
            (dest/'admission.json').write_text(json.dumps({'gpu_queue_seconds':queue_seconds,
                'wall_seconds':time.perf_counter()-start}),encoding='utf-8')
        if proc.returncode:raise RuntimeError(f'SAM3D failed; inspect {dest / "runtime.log"}')
    data=json.loads(result_path.read_text('utf-8'))
    # Matrices/raw arrays stay in the sidecar, rather than the LLM tool response.
    fields=('instance_id','anchor_xyz','yaw_deg','front_status','axis_yaws_deg','overlay_path','raw_pose_ref')
    return {'nodes':[{k:n[k] for k in fields if k in n} for n in data['jobs'][0]['nodes']],
            'frame_id':frame['id'],'units':frame['units'],'evidence_path':str(result_path),
            'cache_hit':cached,'delivery_seconds':time.perf_counter()-start,
            'limitations':['Bottom anchor is estimated from coarse geometry.',
                           'Canonical axes need semantic-front interpretation; unknown front has null yaw.']}
