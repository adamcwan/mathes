"""Stateless CLI gateway adapter with isolated, bounded inference lanes."""
from __future__ import annotations
import copy
import json
import os
import time
import threading
import uuid
from contextvars import ContextVar
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse
from .storage import locked, read, write

ROOT=Path(__file__).resolve().parents[1]
request_deadline=ContextVar('native3d_request_deadline',default=None)


def last_request_receipt(client):
    local=getattr(client,'_native3d_request_receipts',None)
    return getattr(local,'receipt',None)


def uses_local_journal(client):
    # Never change request semantics based on the provider's port.
    url=urlparse(str(client.base_url))
    return (url.hostname in ('127.0.0.1', 'localhost') and
            bool(getattr(client, '_native3d_gateway_state', None) or os.environ.get('NATIVE3D_GATEWAY_STATE')))


def task_messages(messages):
    """Gateway flattens role/content; carry tool metadata explicitly in content too."""
    out=copy.deepcopy(messages)
    count=0;size=0
    for msg in out:
        parts=msg.get('content')
        if isinstance(parts,list):
            for part in parts:
                if part.get('type')=='image_url':
                    url=part.get('image_url',{}).get('url','')
                    if not url.startswith('data:image/'):raise ValueError('Local adapter requires inline image data')
                    n=len(url.split(',',1)[1])*3//4;count+=1;size+=n
                    if n>10*1024*1024:raise ValueError('Local adapter image exceeds 10 MiB')
        metadata={k:msg[k] for k in ('tool_calls','tool_call_id','name') if k in msg}
        if metadata:
            note='External harness action/observation metadata: '+json.dumps(metadata,ensure_ascii=False)
            if isinstance(parts,list):msg['content']=parts+[{'type':'text','text':note}]
            else:msg['content']=(parts or '')+'\n'+note
    if count>20 or size>30*1024*1024:raise ValueError('Local adapter request exceeds image count/size budget')
    return out


def inline_schema(node,root=None):
    """The local gateway validates a schema subset without resolving $ref."""
    if root is None:root=node
    if isinstance(node,list):return [inline_schema(x,root) for x in node]
    if not isinstance(node,dict):return node
    if '$ref' in node:
        ref=node['$ref']
        if not ref.startswith('#/'):raise ValueError('Only local schema references are supported')
        target=root
        for key in ref[2:].split('/'):target=target[key.replace('~1','/').replace('~0','~')]
        return inline_schema({**target,**{k:v for k,v in node.items() if k!='$ref'}},root)
    return {k:inline_schema(v,root) for k,v in node.items() if k!='$defs'}


@contextmanager
def inference_slot(folder, count, timeout):
    """Independent pending journals; parallelism requires confirmed host capacity."""
    if count is None:
        # No shared lane semaphore: only this request owns its private journal.
        lane=folder/'requests'/uuid.uuid4().hex
        lane.mkdir(parents=True,exist_ok=True)
        with locked(lane/'inference.lock',timeout=timeout):yield lane
        return
    if count == 1:
        with locked(folder/'inference.lock',timeout=timeout):
            pending=read(folder/'pending.json')
            if pending and pending.get('not_before',0)>time.time():
                raise RuntimeError('Previous gateway request may still be running. No automatic resubmission; inspect its configured upstream window.')
            yield folder
        return
    until=time.monotonic()+timeout
    while True:
        legacy=read(folder/'pending.json')
        if legacy and legacy.get('not_before',0)>time.time():
            raise RuntimeError('Previous gateway request from the serial profile may still be running; do not mix active serial/parallel profiles.')
        quarantined=0
        for index in range(count):
            lane=folder/'lanes'/str(index)
            try:
                guard=locked(lane/'inference.lock',timeout=0)
                guard.__enter__()
            except TimeoutError:
                continue
            try:
                pending=read(lane/'pending.json')
            except BaseException:
                guard.__exit__(None,None,None)
                raise
            if pending and pending.get('not_before',0)>time.time():
                quarantined+=1
                guard.__exit__(None,None,None)
                continue
            try:
                yield lane
            finally:
                guard.__exit__(None,None,None)
            return
        if quarantined == count:
            raise RuntimeError('Previous gateway requests may still be running in all inference slots; inspect original requests, do not resubmit.')
        if time.monotonic()>=until:
            raise TimeoutError('Creator inference slots are busy; retain original task')
        time.sleep(min(.1,max(0,until-time.monotonic())))


def complete(client,kwargs):
    from .azure_api import is_azure,complete as azure_complete
    cfg=vars(client).get('_mathes_transport',{})
    if cfg:
        from .providers.language import send_chat
        from .capacity import admission
        with admission(cfg,cfg.get('timeout_seconds',300)) as left:
            kind=cfg['transport']
            if cfg.get('request_limits'):kwargs={**kwargs,'timeout':left}
            if kind=='chat_completions':return send_chat(client,kwargs)
            return azure_complete(client,kwargs,kind=kind,key=client.api_key)
    if is_azure(client):return azure_complete(client,kwargs)
    if not uses_local_journal(client):return client.chat.completions.create(**kwargs)
    local=client.__dict__.setdefault('_native3d_request_receipts',threading.local())
    local.receipt=None
    ensure=getattr(client,'_native3d_gateway_ensure',None)
    if ensure is not None:
        try:ensure()
        except Exception as exc:
            local.receipt={'request_id':uuid.uuid4().hex,'status':'blocked','error_type':type(exc).__name__,
                           'request_delivery':'not_sent','unknown_outcome':False,'model_requests':0}
            raise
    args=dict(kwargs);args['messages']=task_messages(args['messages'])
    args['messages'].append({'role':'user','content':
        'Return exactly ONE next external function call. The external harness executes it AFTER this response. '
        'Do not simulate a sequence of tool executions or claim unobserved results. '
        'Only explicit successful tool observations in the supplied history prove an action occurred. '
        'If more work is needed, select the next working function, not a completion function.'})
    args['tools']=copy.deepcopy(args.get('tools',[]))
    for tool in args['tools']:
        tool['function']['parameters']=inline_schema(tool['function']['parameters'])
    # This adapter delegates reasoning settings to the endpoint.
    args.pop('extra_body',None)
    folder=Path(getattr(client,'_native3d_gateway_state',None) or os.environ.get('NATIVE3D_GATEWAY_STATE',str(ROOT/'.runtime/inference')))
    folder.mkdir(parents=True,exist_ok=True)
    slots=getattr(client,'_native3d_gateway_slots',1)
    unbounded=slots is None and getattr(client,'_native3d_inference_unbounded',False)
    if not unbounded and (isinstance(slots,bool) or not isinstance(slots,int) or not 1<=slots<=32):
        raise ValueError('Gateway inference slots must be between 1 and 32')
    deadline=request_deadline.get()
    queued=time.time()
    transport=float(getattr(client,'_native3d_gateway_transport_seconds',660))
    queue_limit=float(getattr(client,'_native3d_gateway_queue_seconds',900))
    if transport<=0 or queue_limit<0:raise ValueError('Invalid gateway timeout policy')
    wait=max(0,min(queue_limit,deadline-time.time()-transport)) if deadline else queue_limit
    with inference_slot(folder,slots,wait) as slot:
        if deadline and time.time()+transport>deadline:raise TimeoutError('Gateway queue consumed remaining verification time')
        rid=uuid.uuid4().hex;start=time.time()
        budget_file=os.environ.get('NATIVE3D_LIVE_BUDGET_FILE')
        if budget_file:
            with locked(Path(budget_file).with_suffix('.lock'),timeout=10):
                budget=read(Path(budget_file),{'remaining':0})
                if budget['remaining']<=0:raise RuntimeError('Live smoke request budget exhausted; no more inference is authorized')
                budget['remaining']-=1;write(Path(budget_file),budget)
        # Persist before sending; protects against caller death and uncertain outcomes.
        write(slot/'pending.json',{'request_id':rid,'started':start,'not_before':start+transport})
        try:
            response=client.chat.completions.create(**args)
        except Exception as exc:
            name=type(exc).__name__
            body=getattr(exc,'body',{}) or {}
            error=body.get('error',body) if isinstance(body,dict) else {}
            code=error.get('code') if isinstance(error,dict) else None
            terminal_timeout=getattr(exc,'status_code',None)==504 and code=='upstream_timeout'
            receipt={'request_id':rid,'status':'failed','error_type':name,'elapsed_seconds':time.time()-start,
                     'terminal_upstream_timeout':terminal_timeout,
                     'unknown_outcome':not terminal_timeout,
                     'queue_seconds':start-queued,'transport_timeout_seconds':transport}
            from .gateway_runtime import connection_evidence
            transport_evidence=connection_evidence(exc)
            receipt.update(transport_evidence)
            if terminal_timeout:receipt.update(unknown_outcome=False,request_delivery='accepted_terminal')
            local.receipt=receipt
            write(folder/(rid+'.json'),receipt)
            if name not in ('APITimeoutError','APIConnectionError') or receipt['request_delivery']=='not_sent':
                (slot/'pending.json').unlink(missing_ok=True)
            raise
        else:
            gateway=getattr(response,'gateway',None)
            usage=getattr(response,'usage',None)
            write(folder/(rid+'.json'),{'request_id':rid,'status':'completed','elapsed_seconds':time.time()-start,
                                       'queue_seconds':start-queued,'model':response.model,'gateway':gateway,
                                       'inference_slot':str(slot.relative_to(folder)),
                                       'usage':usage.model_dump() if hasattr(usage,'model_dump') else usage})
            (slot/'pending.json').unlink(missing_ok=True)
            local.receipt={'request_id':rid,'status':'completed','unknown_outcome':False}
            return response
