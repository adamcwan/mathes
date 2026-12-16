"""Per-client authentication. Secret values are never inserted into run settings."""
import os
from pathlib import Path
from types import SimpleNamespace

from native3d.runtime.credentials import read_credential


def role_api(defaults, binding):
    """Keep request defaults while isolating an independently bound service."""
    if binding.get('transport'):
        defaults = dict(defaults)
        for name in ('base_url', 'provider', 'provider_id', 'transport', 'api_protocol',
                     'api_key_env', 'api_key_file', 'max_concurrency', 'request_limits',
                     'model', 'plan_model'):
            defaults.pop(name, None)
    return {**defaults, **binding}


def key_for(cfg):
    env=cfg.get('api_key_env')
    value=os.environ.get(env,'').strip() if env else ''
    if not value and cfg.get('api_key_file'):
        path=Path(cfg['api_key_file'])
        if path.is_file():
            value=read_credential(path)
    if not value:
        raise ValueError('Missing credential for '+str(cfg.get('provider_id',cfg.get('provider','provider'))))
    return value


def response_headers(kind,key):
    return {'extra_headers':{'api-key':key}} if kind=='azure_responses' else {}


def send_chat(client,kwargs):
    request=dict(kwargs)
    if 'max_tokens' in request:
        request['max_completion_tokens']=request.pop('max_tokens')
    extra=dict(request.pop('extra_body',{}) or {})
    reasoning=extra.pop('reasoning',{})
    if reasoning.get('effort'):request.setdefault('reasoning_effort',reasoning['effort'])
    if extra:request['extra_body']=extra
    if request.get('reasoning_effort'):
        request.pop('temperature',None)
    return client.chat.completions.create(**request)


def stream_json(client,config,model,prompt,content,effort,budget,key):
    kind=config.get('transport','azure_responses')
    if kind=='chat_completions':
        parts=[]
        for p in content:
            if p['type']=='input_text':
                parts.append(dict(type='text',text=p['text']))
            else:
                image={k:p[k] for k in ('detail',) if k in p}
                parts.append(dict(type='image_url',image_url=dict(url=p['image_url'],**image)))
        result=send_chat(client,dict(model=model,reasoning_effort=effort,max_completion_tokens=budget,
            messages=[dict(role='system',content=prompt),dict(role='user',content=parts)],
            response_format={'type':'json_object'}))
        if result.choices[0].finish_reason!='stop':
            raise ValueError('Incomplete perception response')
        yield SimpleNamespace(type='response.output_text.delta',delta=result.choices[0].message.content)
        yield SimpleNamespace(type='response.completed',response=SimpleNamespace(
            id=result.id,status='completed',usage=result.usage))
        return
    events=client.responses.create(model=model, instructions=prompt,
        input=[{'role':'user','content':content}],reasoning={'effort':effort},
        text={'format':{'type':'json_object'}},max_output_tokens=budget,store=False,stream=True,
        **response_headers(kind,key))
    try:
        yield from iter(events)
    finally:
        events.close()
