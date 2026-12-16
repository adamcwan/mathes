"""Isolated local GPU jobs. No VLM, no generation, no network fallback."""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['detect','detect_only','segment','vggt']);ap.add_argument('request');args=ap.parse_args()
    req=json.loads(Path(args.request).read_text(encoding='utf-8'));out=Path(req['out']);out.mkdir(parents=True,exist_ok=True)
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    started=time.monotonic();result={'status':'failed','mode':args.mode}
    try:
        if args.mode in ('detect','detect_only','segment'):
            sys.path.insert(0,req['layout_stack'])
            from pipeline.runners import run_grounding_dino,run_sam2_boxes
            if args.mode=='segment':det=req['boxes'];timing={'source':'explicit_boxes','seconds':0}
            else:det,timing=run_grounding_dino(Path(req['image']),req['prompt'],prefer_hf=True)
            # Explicit reference-localization supplied by the host is distinct from detector output.
            det += [{'instance_id':x['instance_id'],'target_instance_id':x['instance_id'],'label':x.get('label',x['instance_id']),
                     'bbox_xyxy':x['bbox_xyxy'],'score':.7,'localization_source':'host_reviewed_reference_bbox'} for x in req.get('reference_boxes',[])]
            # Existing runner controls load/infer/unload; SAM never sees a GT mask.
            if args.mode=='detect_only':masks=det;stime={'not_requested':True}
            else:masks,stime=run_sam2_boxes(Path(req['image']),det)
            from PIL import Image,ImageDraw
            preview=Image.open(req['image']).convert('RGB');draw=ImageDraw.Draw(preview)
            for i,row in enumerate(masks):
                if args.mode!='detect_only':
                    path=out/f'mask_{i:03d}.png';Image.fromarray(row.pop('mask').astype('uint8')*255).save(path)
                    row['mask_path']=str(path)
                draw.rectangle(row['bbox_xyxy'],outline='yellow',width=2)
                draw.text(tuple(row['bbox_xyxy'][:2]),f'{i}: '+row['label'],fill='yellow')
            preview.save(out/'detections.png')
            result={'status':'completed','detections':masks,'detection_timing':timing,'sam_timing':stime}
        else:
            import torch
            from PIL import Image
            sys.path.insert(0,req['harmony_root']);sys.path.insert(0,str(Path(req['harmony_root'])/'vggt'))
            from vggt.models.vggt import VGGT
            from vggt.utils.load_fn import load_and_preprocess_images
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri
            from floorplan.vggt_estimates.inference import _preprocess_info,_upsample_to_orig
            device='cuda';model=VGGT.from_pretrained(os.getenv('MATHES_VGGT_CHECKPOINT','facebook/VGGT-1B'),local_files_only=True).to(device).eval()
            images=load_and_preprocess_images([req['image']]).to(device)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):pred=model(images)
            ext,K=pose_encoding_to_extri_intri(pred['pose_enc'],images.shape[-2:])
            ext=ext[0,0].float().cpu().numpy();K=K[0,0].float().cpu().numpy()
            depth=pred['depth'][0,0,:,:,0].float().cpu().numpy();conf=pred['depth_conf'][0,0].float().cpu().numpy()
            info=_preprocess_info([req['image']])[0];W,H=Image.open(req['image']).size
            kw=dict(H_proc=depth.shape[0],new_h=info['new_h'],new_w=depth.shape[1],crop_y=info['crop_y'],H_o=H,W_o=W)
            depth=_upsample_to_orig(depth,**kw,is_depth=True);conf=_upsample_to_orig(conf,**kw,is_depth=True)
            rows=np.arange(H)*info['scale'];conf[(rows<info['crop_y'])|(rows>=info['crop_y']+kw['H_proc']),:]=0
            # Camera principal point must be restored through the same crop/resize.
            scale=info['scale'];K[0,:]/=scale;K[1,2]+=info['crop_y'];K[1,:]/=scale
            yy,xx=np.mgrid[:H,:W];points=np.stack([(xx-K[0,2])*depth/K[0,0],(yy-K[1,2])*depth/K[1,1],depth],axis=-1)
            np.savez_compressed(out/'geometry.npz',depth=depth,confidence=conf,points_camera=points.astype('float32'),K=K,extrinsic=ext)
            valid=np.isfinite(depth)&(depth>0);lo,hi=np.percentile(depth[valid],[2,98]);im=np.clip((depth-lo)/max(hi-lo,1e-6),0,1)
            Image.fromarray((im*255).astype('uint8')).save(out/'depth.png')
            result={'status':'completed','geometry_path':str(out/'geometry.npz'),'depth_image':str(out/'depth.png'),
                    'coordinate_frame':'opencv_camera','scale_status':'unknown_single_view','shape':[H,W],
                    'note':'Raw prediction; no Manhattan shell, height prior, per-axis scaling or builder room clamp.'}
    except Exception as exc:
        import traceback
        result.update(error=str(exc),traceback=traceback.format_exc())
    result['elapsed_seconds']=time.monotonic()-started
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('detections','traceback')},ensure_ascii=True))
    return 0 if result['status']=='completed' else 1


if __name__=='__main__':raise SystemExit(main())
