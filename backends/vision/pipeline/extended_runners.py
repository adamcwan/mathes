"""Optional providers. Explicit local weights, no inference-time downloads."""
from __future__ import annotations
import re
import time
import numpy as np
from PIL import Image
from pipeline import paths


def classes_from_prompt(prompt):
    classes = list(dict.fromkeys(s.strip() for s in re.split(r'[.,;]',prompt) if s.strip()))
    if not classes:
        raise ValueError('provide at least one category')
    return classes


def _timing(start, stages):
    import torch
    torch.cuda.synchronize()
    return {'elapsed_ms':(time.perf_counter()-start)*1000, 'stage_timings':stages,
            'peak_vram_mib':float(torch.cuda.max_memory_allocated()/1024**2)}


def run_yolo_world(image, prompt):
    import torch
    from ultralytics import YOLOWorld
    import ultralytics.nn.text_model as text_model
    checkpoint=paths.WEIGHTS/'yolo_world/yolov8s-worldv2.pt'
    clip_checkpoint=paths.WEIGHTS/'clip/ViT-B-32.pt'
    if not checkpoint.is_file() or not clip_checkpoint.is_file():
        raise FileNotFoundError('Install yolo_world first (YOLO-World and CLIP weights)')
    text_model.WEIGHTS_DIR=paths.WEIGHTS
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats();stages={}
    model=YOLOWorld(str(checkpoint)).to('cuda')
    torch.cuda.synchronize();stages['load_seconds']=time.perf_counter()-start
    stamp=time.perf_counter();classes=classes_from_prompt(prompt)
    model.set_classes(classes)
    torch.cuda.synchronize();stages['text_encode_seconds']=time.perf_counter()-stamp
    stamp=time.perf_counter()
    result=model.predict(str(image),imgsz=640,conf=.25,verbose=False,device=0)[0]
    torch.cuda.synchronize();stages['inference_seconds']=time.perf_counter()-stamp
    rows=[]
    for index, box in enumerate(result.boxes):
        label=classes[int(box.cls.item())]
        rows.append({'instance_id':f'yw_{index}', 'label':label,
                     'score':float(box.conf.item()), 'bbox_xyxy':box.xyxy[0].float().cpu().tolist()})
    stats=_timing(start,stages)
    del result,model
    torch.cuda.empty_cache()
    return rows,stats


def normalize_da3(depth, K, confidence=None):
    depth=np.asarray(depth,dtype=np.float32)
    K=np.asarray(K,dtype=np.float32)
    yy,xx=np.indices(depth.shape,dtype=np.float32)
    rays=np.stack([xx,yy,np.ones_like(xx)],axis=-1)@np.linalg.inv(K).T
    points=rays*depth[...,None]
    valid=np.isfinite(depth)&(depth>0)&np.isfinite(points).all(-1)
    result={'depth':depth,'K':K,'points_camera':points,'valid_mask':valid}
    if confidence is not None:
        confidence=np.asarray(confidence,dtype=np.float32)
        result['confidence']=confidence
        result['valid_mask'] &= np.isfinite(confidence)&(confidence>0)
    return result


def run_da3(image):
    import torch
    from depth_anything_3.api import DepthAnything3
    checkpoint=paths.WEIGHTS/'da3_small'
    if not (checkpoint/'model.safetensors').is_file():
        raise FileNotFoundError('Install yolo_world first (DA3-SMALL)')
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats();stages={}
    model=DepthAnything3.from_pretrained(str(checkpoint),local_files_only=True).to('cuda').eval()
    torch.cuda.synchronize();stages['load_seconds']=time.perf_counter()-start
    stamp=time.perf_counter()
    prediction=model.inference([str(image)],process_res=504,process_res_method='upper_bound_resize')
    torch.cuda.synchronize();stages['inference_seconds']=time.perf_counter()-stamp
    if prediction.intrinsics is None:
        raise ValueError('DA3-SMALL did not return intrinsics; cannot construct geometry')
    conf=None if prediction.conf is None else prediction.conf[0]
    result=normalize_da3(prediction.depth[0],prediction.intrinsics[0],conf)
    if prediction.extrinsics is not None:
        result['extrinsic']=prediction.extrinsics[0]
    stats=_timing(start,stages)
    del prediction,model
    torch.cuda.empty_cache()
    return result,stats


def run_sam3(image, prompt, context=None):
    import torch
    from transformers import Sam3Model,Sam3Processor
    checkpoint=paths.WEIGHTS/'sam3'
    if not (checkpoint/'model.safetensors').is_file():
        raise FileNotFoundError('SAM3 unavailable: authorize facebook/sam3 on Hugging Face, log in locally, then install the sam3 checkpoint directory')
    owned=context is None
    context={} if context is None else context
    image_key=str(image)
    if context.get('image_key',image_key)!=image_key:
        raise ValueError('SAM3 context belongs to another reference image')
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats();stages={}
    stages['model_cache_hit']='model' in context
    if 'model' not in context:
        context['model']=Sam3Model.from_pretrained(str(checkpoint),local_files_only=True,dtype=torch.float16).to('cuda').eval()
        context['processor']=Sam3Processor.from_pretrained(str(checkpoint),local_files_only=True)
    model,processor=context['model'],context['processor']
    torch.cuda.synchronize();stages['load_seconds']=time.perf_counter()-start
    stamp=time.perf_counter()
    stages['image_embedding_cache_hit']='vision' in context
    if 'vision' not in context:
        with Image.open(image) as original:pil=original.convert('RGB')
        inputs=processor(images=pil,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            context['vision']=model.get_vision_features(pixel_values=inputs.pixel_values.to(torch.float16))
        context['original_sizes']=inputs.original_sizes.tolist()
        context['image_key']=image_key
    vision=context['vision']
    torch.cuda.synchronize();stages['image_encode_seconds']=time.perf_counter()-stamp
    stamp=time.perf_counter();rows=[]
    # Each category is an independent concept. Encode the image only once.
    for label in classes_from_prompt(prompt):
        text=processor(text=label,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            output=model(vision_embeds=vision,**text)
        result=processor.post_process_instance_segmentation(output,threshold=.5,mask_threshold=.5,
                    target_sizes=context['original_sizes'])[0]
        for box,mask,score in zip(result['boxes'],result['masks'],result['scores']):
            rows.append({'instance_id':f'sam3_{len(rows)}','label':label,'score':float(score.item()),
                         'mask_score':float(score.item()),'bbox_xyxy':box.float().cpu().tolist(),
                         'mask':mask.cpu().numpy().astype(bool)})
    torch.cuda.synchronize();stages['prompt_inference_seconds']=time.perf_counter()-stamp
    stats=_timing(start,stages)
    if owned:
        context.clear()
        del vision,model
        torch.cuda.empty_cache()
    return rows,stats
