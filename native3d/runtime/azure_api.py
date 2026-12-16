"""Azure Responses transport for existing harness chat/tool contracts.

Only public text, tool calls and numeric usage are converted/persisted. API keys
remain in headers; no request URL, config or telemetry contains the credential.
"""
import os
import time
from urllib.parse import urlparse

BASE='https://example.openai.azure.com/openai/v1/'
KEY_FILE='keys/llm.txt'


def is_azure(client=None,base_url=None):
    return (urlparse(str(base_url or getattr(client,'base_url',''))).hostname or '').endswith('.openai.azure.com')


def credential(path=None):
    from .credentials import read_credential
    return read_credential(path or os.environ.get('NATIVE3D_AZURE_KEY_FILE',KEY_FILE))


def responses_request(kwargs):
    items=[]
    for message in kwargs['messages']:
        role=message['role'];content=message.get('content')
        if role=='tool':
            items.append({'type':'function_call_output','call_id':message['tool_call_id'],
                          'output':content if isinstance(content,str) else str(content)})
            continue
        if content:
            parts=[]
            for part in content if isinstance(content,list) else [{'type':'text','text':content}]:
                if part['type']=='text':parts.append({'type':'output_text' if role=='assistant' else 'input_text','text':part['text']})
                elif part['type']=='image_url':
                    image=part['image_url'];parts.append({'type':'input_image','image_url':image['url'],
                                                         'detail':image.get('detail','auto')})
                else:raise ValueError('Unsupported Azure input part type')
            items.append({'role':role,'content':parts})
        for call in message.get('tool_calls') or []:
            f=call['function'];items.append({'type':'function_call','call_id':call['id'],
                'name':f['name'],'arguments':f['arguments']})
    effort=kwargs.get('reasoning_effort') or kwargs.get('extra_body',{}).get('reasoning',{}).get('effort','high')
    request={'model':kwargs['model'],'input':items,'reasoning':{'effort':effort},
             'max_output_tokens':int(kwargs.get('max_completion_tokens') or kwargs.get('max_tokens') or 12000),
             'store':False}
    if kwargs.get('timeout') is not None:request['timeout']=kwargs['timeout']
    if kwargs.get('tools'):
        request['tools']=[{'type':'function',**tool['function'],'strict':False} for tool in kwargs['tools']]
        choice=kwargs.get('tool_choice','auto')
        request['tool_choice']=({'type':'function','name':choice['function']['name']} if isinstance(choice,dict) else choice)
        request['parallel_tool_calls']=False
    return request


def complete(client,kwargs,*,kind='azure_responses',key=None):
    from openai.types.chat import ChatCompletion
    from native3d.providers.language import response_headers
    if kind=='azure_responses' and not key:key=credential()
    response=client.responses.create(**responses_request(kwargs),**response_headers(kind,key))
    calls=[];text=[]
    for item in response.output:
        if item.type=='function_call':
            calls.append({'id':item.call_id,'type':'function','function':{'name':item.name,'arguments':item.arguments}})
        elif item.type=='message':
            text.extend(p.text for p in item.content if p.type=='output_text')
    usage=response.usage
    u={'prompt_tokens':usage.input_tokens,'completion_tokens':usage.output_tokens,'total_tokens':usage.total_tokens,
       'prompt_tokens_details':{'cached_tokens':getattr(usage.input_tokens_details,'cached_tokens',0)},
       'completion_tokens_details':{'reasoning_tokens':getattr(usage.output_tokens_details,'reasoning_tokens',0)}} if usage else None
    result={'id':response.id,'object':'chat.completion','created':int(response.created_at or time.time()),
        'model':response.model,'choices':[{'index':0,'finish_reason':'length' if response.status=='incomplete' else 'tool_calls' if calls else 'stop',
        'message':{'role':'assistant','content':'\n'.join(text) or None,'tool_calls':calls or None}}],
        'usage':u,'provider':'azure_openai' if kind=='azure_responses' else 'openai','api_protocol':'responses','response_status':response.status}
    return ChatCompletion.model_validate(result)
