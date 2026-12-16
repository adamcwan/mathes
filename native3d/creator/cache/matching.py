"""One stateless, image-only reuse judgement with a hard wall-clock deadline."""
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from PIL import Image, ImageOps

PROMPT = ('Image A is the target image from the reference scene (either an asset crop or the full scene); '
          'Image B is a real render of a candidate asset. B may be a multi-view grid of one asset—repeated views are not multiple objects. '
          'Adjacent objects and occluding background in A are not part of the reuse target. '
          'Judge whether B can be reused as the matching asset or composite in A based on visible subject, silhouette, material, and attached composition; '
          'when A is a full scene, compare only the object corresponding to B without requiring B to contain the whole room. '
          'Ignore scene placement, scale, background, lighting, and camera angle differences, and do not compare text wording or member ID counts. '
          'Output false if clearly mismatched or unidentifiable; output ok if reusable. Output only ok or false.')
VERSION = 'binary_visual_match.v4'
FRONT_PROMPT = ('Images A/B/C/D show the same asset from +Y/+X/-Y/-X, already upright. '
    'Choose its functional front: drawer/door/open shelf face, chair seat approach, or label/display. '
    'Return A, B, C, or D. If it has no unique functional front (e.g. plant, plain pot, sack, '
    'plain symmetric table), return S; its existing +Y will be an explicitly conventional presentation front. '
    'If views are unreadable or an asymmetric front cannot be identified, return U. Output one letter only.')


def image_part(path, edge=512):
    with Image.open(path) as image:
        image = ImageOps.contain(image.convert('RGB'), (edge,edge), Image.Resampling.LANCZOS)
        buffer = io.BytesIO(); image.save(buffer, format='PNG')
    return {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode(),'detail':'auto'}}


def worker(payload):
    if payload['config'].get('request_limits'):
        from native3d.runtime.capacity import admission
        with admission(payload['config'],payload['timeout_seconds']) as left:
            return _worker({**payload,'timeout_seconds':left})
    return _worker(payload)


def _worker(payload):
    started=time.monotonic()
    from openai import OpenAI
    from native3d.runtime.azure_api import is_azure, credential, responses_request
    import os
    cfg=payload['config']; base=cfg['base_url']; azure=is_azure(base_url=base)
    from native3d.providers.language import key_for,response_headers
    kind=cfg.get('transport')
    key=key_for(cfg) if kind else (credential(cfg.get('api_key_file')) if azure else os.environ.get('NATIVE3D_ASSET_MATCH_API_KEY') or os.environ.get('NATIVE3D_API_KEY'))
    if not key:raise ValueError('Asset matching credential unavailable')
    client=OpenAI(api_key=key,base_url=base,max_retries=0,timeout=max(.1,float(payload['timeout_seconds'])))
    front=cfg.get('_task')=='canonical_front_v1'
    choices=tuple('ABCDSU') if front else ('ok','false')
    parts=[]
    if cfg.get('_correction_target'):
        parts.append({'type':'text','text':'Quality correction target (task data): '+json.dumps(cfg['_correction_target'],ensure_ascii=False)+'. Output ok only when the image confirms the candidate satisfies this correction target without repeating the defect.'})
    for label,path in zip('ABCD',payload['images']):
        parts.extend([{'type':'text','text':'Image '+label},image_part(path,int(cfg.get('image_long_edge',512)))])
    args={'model':cfg['model'],'messages':[{'role':'system','content':FRONT_PROMPT if front else PROMPT},
          {'role':'user','content':parts}],
          'max_completion_tokens':int(cfg.get('max_output_tokens',16)), 'reasoning_effort':cfg.get('reasoning_effort','none')}
    try:
        prepared=time.monotonic()
        if kind in ('openai_responses','azure_responses') or (not kind and azure):
            request=responses_request(args)
            if cfg.get('reasoning_effort') is None:request.pop('reasoning',None)
            response=client.responses.create(**request,**response_headers(kind or 'azure_responses',key))
            text=(response.output_text or '').strip();valid=text in choices and response.status=='completed'
            return {'result':text if valid else None,'valid':valid,'usage':response.usage.model_dump() if response.usage else {},
                    'model':response.model,'response_id':response.id,'finish_reason':response.status,
                    'timings':{'prepare_seconds':prepared-started,'api_seconds':time.monotonic()-prepared}}
        if cfg.get('reasoning_effort') is None:args.pop('reasoning_effort',None)
        response=client.chat.completions.create(**args)
        text=(response.choices[0].message.content or '').strip()
        return {'result':text if text in choices and response.choices[0].finish_reason=='stop' else None,
                'valid':text in choices and response.choices[0].finish_reason=='stop',
                'usage':response.usage.model_dump() if response.usage else {},'model':response.model,
                'response_id':response.id,'finish_reason':response.choices[0].finish_reason,
                'timings':{'prepare_seconds':prepared-started,'api_seconds':time.monotonic()-prepared}}
    finally:client.close()


def judge(images, config, timeout_seconds):
    """Kill only our own short-lived worker on timeout; never retry the POST."""
    start=time.monotonic()
    command=[sys.executable,'-m','native3d.creator.cache.matching','--worker']
    process=subprocess.Popen(command,cwd=Path(__file__).resolve().parents[3],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    data=json.dumps({'images':[str(p) for p in images],'config':config,'timeout_seconds':timeout_seconds}).encode()
    try:
        stdout,_=process.communicate(data,timeout=max(.01,timeout_seconds-(time.monotonic()-start)))
    except subprocess.TimeoutExpired:
        process.kill();process.communicate()
        return {'result':None,'valid':False,'error':'timeout','usage':{},'elapsed_seconds':time.monotonic()-start}
    try: result=json.loads(stdout) if process.returncode==0 else {'valid':False,'error':'worker_failed','usage':{}}
    except ValueError:result={'valid':False,'error':'invalid_worker_result','usage':{}}
    return {**result,'elapsed_seconds':time.monotonic()-start}


if __name__=='__main__':
    if sys.argv[1:]!=['--worker']:raise SystemExit('Use --worker')
    try:print(json.dumps(worker(json.loads(sys.stdin.buffer.read()))))
    except Exception as exc:
        # Credential-bearing transport exception strings never enter audit/output.
        body=getattr(exc,'body',{}) or {};body=body.get('error',body) if isinstance(body,dict) else {}
        print(json.dumps({'valid':False,'error':type(exc).__name__,'usage':{},
                          'status_code':getattr(exc,'status_code',None),'error_code':body.get('code'),'parameter':body.get('param')}))
