"""MCP payload limits, progress notifications and invocation records."""
from __future__ import annotations

import base64
import io
import json
import mimetypes
import asyncio
import time
import uuid
from copy import deepcopy
from pathlib import Path

from mcp.types import ImageContent, TextContent

from native3d.runtime.storage import locked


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


async def run_with_progress(fn,args,kwargs,context,invocation,interval=20):
    task=asyncio.create_task(asyncio.to_thread(fn,*args,**kwargs));start=time.monotonic()
    try:
        meta=context.request_context.meta if context is not None else None
        token=getattr(meta,'progressToken',None)
    except (ValueError,AttributeError):token=None
    invocation.update(client_progress_token=token is not None,progress_notifications_sent=0)
    try:
        while True:
            done,_=await asyncio.wait({task},timeout=interval)
            if done:return task.result()
            if token is not None:
                try:
                    await context.report_progress(time.monotonic()-start,message='Progress notification only; it does not restart this operation or submit extra inference.')
                    invocation['progress_notifications_sent']+=1
                except Exception:
                    invocation['progress_notification_failed']=True;token=None
    except asyncio.CancelledError:
        task.cancel();raise


class ToolJournal:
    def __init__(self,runs_root):self.folder=runs_root/'_runtime'

    def start(self,name,kwargs):
        event={'call_id':uuid.uuid4().hex,'tool':name,'started_at':time.time()}
        for key in ('run_id','task_id','batch_id','observation_id'):
            value=kwargs.get(key)
            if isinstance(value,str) and len(value)<=80:event[key]=value
        if isinstance(kwargs.get('timeout_seconds'),(int,float)):event['timeout_seconds']=kwargs['timeout_seconds']
        return event

    def finish(self,event,status):
        event={**event,'finished_at':time.time(),'status':status}
        self.folder.mkdir(parents=True,exist_ok=True)
        with locked(self.folder/'tool_calls.lock'):
            with (self.folder/'tool_calls.jsonl').open('a',encoding='utf-8') as out:
                out.write(json.dumps(event,ensure_ascii=False)+'\n')
