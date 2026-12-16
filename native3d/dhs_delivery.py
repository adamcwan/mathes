"""Bind delivery to a specific frozen file, camera and verification image."""
import hashlib,json,shutil
from pathlib import Path
from .storage import digest,write

def snapshot_receipt(paths,state,report,export):
    camera=state.get('manifest',{}).get('cameras',{}).get(state.get('manifest',{}).get('active_camera'))
    camera_hash=hashlib.sha256(json.dumps(camera,sort_keys=True).encode()).hexdigest() if camera else None
    external=state.get('external_scene',{})
    receipt={'protocol':'dhs_delivery_snapshot.v2','version':state['version'],
        'scene_path':str(export),'scene_sha256':digest(export),
        'submitted_scene_path':external.get('path'),'submitted_scene_sha256':external.get('sha256'),
        'reference_sha256':digest(Path(state['reference_image'])),'camera_sha256':camera_hash,
        'verification_id':None,'verification_status':'not_current','image_path':None,
        'image_sha256':None,'image_is_current_verified_snapshot':False}
    current=(report.get('verified_version')==state['version'] and not report.get('stale') and
             report.get('external_scene_sha256')==external.get('sha256') and bool(external.get('sha256')))
    if report:
        receipt['last_review'] = {
            'verification_id': report.get('verification_id'),
            'version': report.get('verified_version'),
            'scene_sha256': report.get('external_scene_sha256'),
            'status': report.get('status'),
            'applies_to_export': current,
        }
    else:
        receipt['verification_status'] = 'not_run'
    if current:
        receipt.update(verification_id=report.get('verification_id'),verification_status=report.get('status','unknown'))
        images=[e for e in report.get('evidence',[]) if e.get('evidence_id')=='visual_current' and e.get('path')]
        if images and Path(images[0]['path']).is_file():
            source=Path(images[0]['path']);dest=paths.root/'exports'/('verified_render_v'+str(state['version'])+source.suffix)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,dest)
            receipt.update(image_path=str(dest),image_sha256=digest(dest),image_is_current_verified_snapshot=True)
    if not receipt['image_path']:receipt['limitation']='No current verification image. Do not substitute an older render by filename.'
    path=paths.root/'exports/delivery_snapshot.json';write(path,receipt)
    return {**receipt,'receipt_path':str(path)}
