"""Native mesh-only runners. No agent, video rendering, quality gate or download."""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def run_cpp(request,entry):
    """Windows-native TRELLIS.2 port. No Torch imports or Python CUDA extensions."""
    import subprocess
    cfg=request['settings'];output=Path(request['output']);output.parent.mkdir(parents=True,exist_ok=True)
    command=[str(Path(cfg['executable']).resolve()),str(Path(request['image']).resolve()),str(output.resolve()),
        '--models',str(Path(cfg['model_dir']).resolve()),'--res',str(cfg.get('resolution',512)),
        '--seed',str(cfg.get('seed',42)),'--steps',str(cfg.get('steps',12)),
        '--atlas',str(cfg.get('texture_size',1024)),
        '--threads',str(cfg.get('threads',8)),'--webp','off','--require-gpu','--dump-bg']
    if cfg.get('background_removal'):command+=['--bg-removal',cfg['background_removal']]
    start=time.perf_counter();subprocess.run(command,check=True,stdin=subprocess.DEVNULL)
    inference=time.perf_counter()-start
    import struct
    with output.open('rb') as stream:
        magic,version,length=struct.unpack('<III',stream.read(12))
        if magic!=0x46546C67 or version!=2:raise ValueError('TRELLIS did not export a glTF 2 GLB')
        count,kind=struct.unpack('<II',stream.read(8));document=json.loads(stream.read(count))
    positions=[];faces=0
    for mesh in document.get('meshes',[]):
        for primitive in mesh.get('primitives',[]):
            positions.append(document['accessors'][primitive['attributes']['POSITION']])
            if 'indices' in primitive:faces+=document['accessors'][primitive['indices']]['count']//3
    record={'provider':'trellis','model':'TRELLIS.2-4B','backend':'trellis.cpp',
        'runtime_version':cfg.get('runtime_version'),'quantization':cfg.get('quantization','Q8'),
        'timings':{'native_pipeline_seconds':inference},'worker_total_seconds':time.perf_counter()-entry,
        'worker_started_epoch':request.get('_worker_started_epoch',time.time()),
        'vertices':sum(a['count'] for a in positions),'faces':faces,'glb_bytes':length,
        'color_mode':'PBR_texture','mesh_up_axis':'Y','semantic_front':'unknown',
        'scale_status':'unitless_model_space','material_count':len(document.get('materials',[])),
        'texture_count':len(document.get('textures',[]))}
    (output.parent/'result.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--request',required=True);a=ap.parse_args()
    entry=time.perf_counter();started_epoch=time.time()
    request=json.loads(Path(a.request).read_text('utf-8'));cfg=request['settings']
    request['_worker_started_epoch']=started_epoch
    (Path(request['output']).parent/'worker_ready.json').write_text(json.dumps(
        {'pid':os.getpid(),'started_epoch':started_epoch}),encoding='utf-8')
    if request['provider']=='trellis' and cfg.get('backend')=='cpp':
        run_cpp(request,entry);return
    sys.path.insert(0,str(Path(cfg['source_dir']).resolve()))
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    from PIL import Image
    import torch
    import numpy as np
    image=Image.open(request['image']).convert('RGBA')
    if image.getextrema()[3]!=(255,255):
        background=Image.new('RGBA',image.size,(255,255,255,255));background.alpha_composite(image);image=background
    image=image.convert('RGB');timings={};load=time.perf_counter()
    if request['provider']=='triposr':
        # Official torchmcubes uses z,y,x output order. CPU skimage is an explicit
        # Windows-compatible isosurface backend, not a substitute mesh/model.
        import types
        from skimage.measure import marching_cubes
        module=types.ModuleType('torchmcubes')
        def cpu_mc(volume,threshold):
            vertices,faces,_,_=marching_cubes(volume.detach().cpu().numpy(),level=threshold)
            return torch.from_numpy(vertices[:,[2,1,0]].copy()),torch.from_numpy(faces.copy().astype(np.int64))
        module.marching_cubes=cpu_mc;sys.modules['torchmcubes']=module
        # TSR.utils eagerly imports rembg, whose unused alpha-matting path JITs
        # many Numba kernels. This brick consumes already isolated/alpha images.
        background=types.ModuleType('rembg')
        def disabled_background_removal(*args,**kwargs):
            raise RuntimeError('Supply an isolated white-background or alpha image; this brick does not remove backgrounds')
        background.remove=disabled_background_removal;sys.modules['rembg']=background
        from tsr.system import TSR
        from tsr.utils import resize_foreground
        import cv2
        rgb=np.asarray(image);white=np.all(rgb>245,axis=-1).astype(np.uint8)
        _,labels=cv2.connectedComponents(white,connectivity=8)
        border=np.unique(np.concatenate([labels[0],labels[-1],labels[:,0],labels[:,-1]]))
        background_ids=border[border!=0]
        alpha=(~np.isin(labels,background_ids)).astype(np.uint8)*255
        # Match TSR's foreground padding and neutral training background. Only
        # border-connected near-white backdrop is removed; no segmentation model.
        rgba=Image.fromarray(np.dstack([rgb,alpha]),'RGBA')
        rgba=resize_foreground(rgba,float(cfg.get('foreground_ratio',.85)))
        arr=np.asarray(rgba).astype(np.float32)/255
        image=Image.fromarray(((arr[:,:,:3]*arr[:,:,3:4]+.5*(1-arr[:,:,3:4]))*255).astype(np.uint8))
        model=TSR.from_pretrained(cfg['model_dir'],config_name='config.yaml',weight_name='model.ckpt').to('cuda').eval()
        model.renderer.set_chunk_size(int(cfg.get('chunk_size',8192)));torch.cuda.synchronize()
        timings['load_seconds']=time.perf_counter()-load;start=time.perf_counter()
        with torch.inference_mode():codes=model([image],device='cuda')
        torch.cuda.synchronize();timings['forward_seconds']=time.perf_counter()-start;start=time.perf_counter()
        mesh=model.extract_mesh(codes,has_vertex_color=True,resolution=int(cfg.get('resolution',128)))[0]
        torch.cuda.synchronize();timings['extract_seconds']=time.perf_counter()-start
        import trimesh
        # TripoSR's native axes are Z-up; GLB consumers use glTF's Y-up basis.
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
        metadata={'color_mode':'vertex_colors','isosurface_backend':'skimage_cpu','source_up_axis':'Z','mesh_up_axis':'Y',
                  'semantic_front':'unknown','scale_status':'unitless_model_space',
                  'preprocessing':'border_connected_white_to_alpha_then_padding_and_gray'}
    elif request['provider']=='trellis':
        from trellis.pipelines import TrellisImageTo3DPipeline
        from trellis.utils import postprocessing_utils
        model=TrellisImageTo3DPipeline.from_pretrained(cfg['model_dir']);model.cuda();torch.cuda.synchronize()
        timings['load_seconds']=time.perf_counter()-load;start=time.perf_counter()
        result=model.run(image,seed=int(cfg.get('seed',1)))
        torch.cuda.synchronize();timings['forward_seconds']=time.perf_counter()-start;start=time.perf_counter()
        mesh=postprocessing_utils.to_glb(result['gaussian'][0],result['mesh'][0],
            simplify=float(cfg.get('simplify',.95)),texture_size=int(cfg.get('texture_size',1024)))
        timings['extract_seconds']=time.perf_counter()-start
        metadata={'color_mode':'baked_texture','mesh_up_axis':'unknown','semantic_front':'unknown',
                  'scale_status':'unitless_model_space'}
    else:raise ValueError('Unknown local mesh provider')
    start=time.perf_counter();output=Path(request['output']);output.parent.mkdir(parents=True,exist_ok=True)
    mesh.export(str(output));timings['export_seconds']=time.perf_counter()-start
    record={'provider':request['provider'],'timings':timings,'worker_total_seconds':time.perf_counter()-entry,
        'worker_started_epoch':started_epoch,
        'vertices':len(mesh.vertices),'faces':len(mesh.faces),'bounds':mesh.bounds.tolist(),**metadata}
    (output.parent/'result.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
