"""Bound MCP display payloads; original evidence and operation outcomes stay intact.

DSH's deployed MCP reader rejects a JSON message above 10 MiB. Budget the
serialized result (including base64) below that bound, rather than extending a
timeout or dropping verification judgments. This module never runs inference.
"""
from __future__ import annotations
import base64
from copy import deepcopy
import io,json,mimetypes
from pathlib import Path
from mcp.types import ImageContent,TextContent

WIRE_LIMIT=6*1024*1024
MAX_IMAGES=4
IMAGE_BYTES=1024*1024

def wire_size(blocks):
    return len(json.dumps({'content':[b.model_dump(exclude_none=True) for b in blocks]},ensure_ascii=False).encode('utf-8'))+1024

def _image_rank(a,operation):
    if operation!='verify_scene':return 0
    name=Path(a.get('path','')).name
    if name=='current.png' and 'diagnostic' not in a.get('path',''):return 0
    if name=='reference.png':return 1
    if name.startswith('contact_review_'):return 2
    if 'requested diagnostic' in a.get('description',''):return 3
    return 4

def display_bytes(path):
    raw=path.read_bytes();mime=mimetypes.guess_type(path.name)[0] or 'image/png'
    if len(raw)<=IMAGE_BYTES:return raw,mime,False
    from PIL import Image,ImageOps
    with Image.open(io.BytesIO(raw)) as original:
        image=ImageOps.exif_transpose(original)
        alpha='A' in image.getbands() or 'transparency' in image.info
        for edge in (1536,1280,1024,768,512,320):
            preview=ImageOps.contain(image,(edge,edge),Image.Resampling.LANCZOS)
            buf=io.BytesIO()
            if alpha:
                preview.convert('RGBA').save(buf,format='PNG',optimize=True);codec='image/png'
            else:
                preview.convert('RGB').save(buf,format='JPEG',quality=90,optimize=True);codec='image/jpeg'
            value=buf.getvalue()
            if len(value)<=IMAGE_BYTES:return value,codec,True
    raise ValueError('Display preview exceeds image budget; original remains available')

def _oversize_card(card,operation):
    # The operation already completed: retrieval is the recovery, never replay.
    out={k:deepcopy(card[k]) for k in ('run_id','run_root','version','current_version','release_id',
         'implementation_revision','full_receipt_path','full_receipt_artifact_id','artifact_index') if k in card}
    report=card.get('report',{})
    out.update(ok=card.get('ok',True),operation=operation,operation_completed=True,
               delivery_status='targeted_retrieval_required',do_not_repeat_operation=True,
               verification_id=report.get('verification_id',card.get('verification_id')),
               recovery='Read the existing receipt with read_artifact using a JSON pointer/page. Do not rerun verification or generation to retrieve it.')
    return out

def transport_content(result,*,operation=None,include_images=True,session=None,force_images=False):
    card=deepcopy(result);gallery=[];seen=set()
    for a in card.get('artifacts',[]):
        if a.get('kind') not in ('image','reference_image'):continue
        key=a.get('sha256') or a.get('path')
        if key in seen:continue
        seen.add(key);gallery.append(a)
    gallery.sort(key=lambda a:_image_rank(a,operation))
    images=[];display=[];deferred=[]
    for a in gallery:
        if not include_images:continue
        if len(images)>=MAX_IMAGES:
            deferred.append({'artifact_id':a.get('artifact_id'),'path':a.get('path'),'reason':'additional_evidence_on_demand'});continue
        p=Path(a['path'])
        if not p.is_file():
            deferred.append({'artifact_id':a.get('artifact_id'),'path':str(p),'reason':'file_unavailable'});continue
        try:raw,mime,preview=display_bytes(p)
        except Exception:
            deferred.append({'artifact_id':a.get('artifact_id'),'path':str(p),'reason':'display_unavailable_original_retained'});continue
        if session is not None and not session.allow(a,force=force_images):
            card.setdefault('unchanged_images',[]).append(a.get('artifact_id',str(p)));continue
        images.append(ImageContent(type='image',data=base64.b64encode(raw).decode('ascii'),mimeType=mime))
        display.append({'artifact_id':a.get('artifact_id'),'original_path':str(p),'display_preview':preview})
    def blocks():
        if gallery:
            card['image_delivery']={'included':len(images),'available':len(gallery),'displayed':display,
                  'deferred':deferred,'original_evidence_unchanged':True,
                  'recovery':'Additional originals are available by artifact ID/path; no new verification is needed.'}
        return [TextContent(type='text',text=json.dumps(card,ensure_ascii=False)),*images]
    output=blocks()
    while images and wire_size(output)>WIRE_LIMIT:
        last=display.pop();images.pop();deferred.append({'artifact_id':last['artifact_id'],'path':last['original_path'],'reason':'wire_budget'})
        output=blocks()
    if wire_size(output)>WIRE_LIMIT:
        output=[TextContent(type='text',text=json.dumps(_oversize_card(card,operation),ensure_ascii=False))]
    return output
