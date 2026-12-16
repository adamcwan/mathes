"""Single-response structured inference; no specialist tool loop or history replay.

Only an output schema is offered, not executable domain tools. Unknown outcomes
are recorded before sending and are never automatically resubmitted.
"""
from __future__ import annotations
import base64
import json
import os
import time
import uuid
from pathlib import Path
from .storage import write
from .public_json import load_assessment_json


def bound_summary(result,schema):
    """Bound display-only prose; never repair IDs, verdicts or evidence fields.

    The unmodified public response remains in response.json. A few extra summary
    characters must not discard otherwise valid independent observations.
    """
    from copy import deepcopy
    from native3d.runtime.public_json import normalize_fields
    result,notes=normalize_fields(result,schema)
    limit=schema.get('properties',{}).get('summary',{}).get('maxLength')
    text=result.get('summary') if isinstance(result,dict) else None
    if isinstance(text,str) and isinstance(limit,int) and len(text)>limit:
        result['summary']=text[:limit]
        notes.append({'field':'summary','original_chars':len(text),'display_chars':limit,
                      'raw_preserved':'response.json'})
    return result,notes


def validate_sections(result,schema,array_fields=(),soft_fields=()):
    """Keep independently valid rows; disclose missing/invalid sections explicitly.

    The complete strict schema is still sent upstream. This local recovery never
    invents a disposition or treats an incomplete workset as fully adjudicated.
    """
    from copy import deepcopy
    from collections import Counter
    import jsonschema
    if not isinstance(result,dict):raise ValueError('Assessment must be an object')
    result=deepcopy(result);core=deepcopy(schema);errors=[];soft=[]
    for field in array_fields:
        definition=core['properties'][field];value=result.get(field)
        valid=[]
        if not isinstance(value,list):errors.append({'field':field,'error':'missing_or_invalid_array'})
        else:
            # Identical repeated wire rows are one answer; differing verdicts
            # at one index remain conflicts and cannot be chosen arbitrarily.
            value=list({json.dumps(r,sort_keys=True,ensure_ascii=False):r for r in value}.values())
            indices=Counter(r[0] for r in value if isinstance(r,list) and r and type(r[0]) is int)
            for row in value:
                try:
                    jsonschema.validate(row,definition['items'])
                    if indices[row[0]]!=1:raise ValueError('duplicate_index')
                    if not 0<=row[0]<definition.get('minItems',len(value)):
                        raise ValueError('index_outside_workset')
                    valid.append(row)
                except (jsonschema.ValidationError,ValueError,IndexError,TypeError) as exc:
                    errors.append({'field':field,'error':str(getattr(exc,'message',exc))[:160]})
        if len(valid)!=definition.get('minItems',len(valid)):
            errors.append({'field':field,'error':'incomplete_workset','valid':len(valid),'expected':definition.get('minItems')})
        result[field]=valid;core['properties'][field]={**definition,'minItems':0}
    for field in soft_fields:
        if field not in core.get('properties',{}):continue
        if field in result:
            try:jsonschema.validate(result[field],core['properties'][field])
            except jsonschema.ValidationError as exc:
                soft.append({'field':field,'error':str(exc.message)[:240]})
                # The new packet contract retains independently valid taxonomy,
                # effect and advice rows. Legacy strict recovery is unchanged.
                definition=core['properties'][field]
                packet_schema='priority_assessments' in schema.get('properties',{})
                if packet_schema and field=='experience' and isinstance(result[field],dict):
                    clean={}
                    for key,sub in definition.get('properties',{}).items():
                        if sub.get('type')!='array':continue
                        clean[key]=[]
                        for row in result[field].get(key,[]) if isinstance(result[field].get(key,[]),list) else []:
                            try:jsonschema.validate(row,sub['items']);clean[key].append(row)
                            except jsonschema.ValidationError:pass
                    result[field]=clean
                elif packet_schema and definition.get('type')=='array' and isinstance(result[field],list):
                    clean=[]
                    for row in result[field]:
                        try:jsonschema.validate(row,definition['items']);clean.append(row)
                        except jsonschema.ValidationError:pass
                    result[field]=clean
                else:result.pop(field)
        core['properties'][field]={};core['required']=[x for x in core.get('required',[]) if x!=field]
    unknown=set(result)-set(core.get('properties',{}))
    if unknown and array_fields:
        errors.append({'field':'response','error':'unexpected_fields','fields':sorted(unknown)})
        for field in unknown:result.pop(field)
    jsonschema.validate(result,core)
    return result,errors,soft


def image_part(path):
    path=Path(path)
    mime='image/jpeg' if path.suffix.lower() in ('.jpg','.jpeg') else 'image/png'
    return {'type':'image_url','image_url':{'url':'data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode()}}


def structured_request(system, payload, schema, images, folder, config=None):
    if config and config.get('request_limits'):
        from .capacity import admission
        with admission(config,config.get('timeout_seconds',660)) as left:
            return _structured_request(system,payload,schema,images,folder,{**config,'timeout_seconds':left})
    return _structured_request(system,payload,schema,images,folder,config)


def _structured_request(system, payload, schema, images, folder, config=None):
    """One stateless POST. Queue + transport time are included in elapsed_seconds."""
    from openai import OpenAI
    from .inference import inline_schema
    cfg=config or {};folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    base_url=cfg.get('base_url') or os.environ.get('NATIVE3D_BASE_URL','http://127.0.0.1:8789/v1')
    from .azure_api import is_azure,credential,complete as azure_complete
    azure=is_azure(base_url=base_url)
    from native3d.providers.language import key_for,send_chat
    kind=cfg.get('transport')
    key=key_for(cfg) if kind else (credential(cfg.get('api_key_file')) if azure else os.environ.get('NATIVE3D_VERIFIER_API_KEY') or os.environ.get('NATIVE3D_API_KEY'))
    if not key:raise ValueError('Missing Verifier credential')
    name='submit_assessment';rid=uuid.uuid4().hex;start=time.monotonic();stage_times={}
    from native3d.config import profile_model
    request={'request_id':rid,'state':'sending','model':cfg.get('model') or profile_model('verifier'),
             'target_base_url':base_url,
             'started_epoch':time.time(),'image_paths':[str(Path(p).resolve()) for p in images],
             'payload':payload,'schema':schema,'system_prompt':system,'schema_transport':cfg.get('schema_transport','function'),
             'reasoning_effort':cfg.get('reasoning_effort'),'automatic_retries':0}
    request.update(independent_array_fields=cfg.get('independent_array_fields',[]),soft_validation_fields=cfg.get('soft_validation_fields',[]))
    from native3d.verifier.evidence import request_manifest
    request['image_manifest']=request_manifest(images,payload)
    write(folder/'request.json',request)
    transport=cfg.get('schema_transport','function')
    if transport not in ('function','prompt'):raise ValueError('Unknown schema transport')
    if transport=='prompt':
        system+=' Return only a JSON object, no Markdown or function call, matching this output schema: '+json.dumps(inline_schema(schema),ensure_ascii=False,separators=(',',':'))
    content=[{'type':'text','text':json.dumps(payload,ensure_ascii=False,separators=(',',':'))}]+[image_part(p) for p in images]
    stage_times['prepare_payload_images_seconds']=time.monotonic()-start
    client_started=time.monotonic()
    client=OpenAI(api_key=key,base_url=base_url,timeout=float(cfg.get('timeout_seconds',660)),max_retries=0,
                  default_headers={'X-Native3D-Request-ID':rid})
    stage_times['client_setup_seconds']=time.monotonic()-client_started
    submitted=False
    try:
        if cfg.get('managed_gateway'):
            from .deployment import check_verifier_endpoint
            check_verifier_endpoint({'verification':{'api':cfg}})
        messages=[]
        for turn in cfg.get('previous_turns',[]):
            messages.extend([{'role':'system','content':turn['system']},
                {'role':'user','content':[{'type':'text','text':json.dumps(turn['payload'],ensure_ascii=False,separators=(',',':'))}]
                    +[image_part(p) for p in turn.get('images',[])]},
                {'role':'assistant','content':json.dumps(turn['result'],ensure_ascii=False,separators=(',',':'))}])
        messages.extend([{'role':'system','content':system},{'role':'user','content':content}])
        if cfg.get('previous_turns'):
            request['continued_public_turns']=len(cfg['previous_turns'])
            request['continued_image_paths']=[str(p) for t in cfg['previous_turns'] for p in t.get('images',[])]
            write(folder/'request.json',request)
        kwargs=dict(model=request['model'],messages=messages,
                    max_tokens=int(cfg.get('max_output_tokens',6000)),temperature=0)
        if transport=='function':
            kwargs.update(tools=[{'type':'function','function':{'name':name,'description':'Return the final evidence assessment. This is an output schema, not a scene tool.',
                                                             'parameters':inline_schema(schema)}}],
                          tool_choice={'type':'function','function':{'name':name}})
        submitted=True
        send_started=time.monotonic()
        if kind:
            kwargs['reasoning_effort']=cfg.get('reasoning_effort','high')
            response=send_chat(client,kwargs) if kind=='chat_completions' else azure_complete(client,kwargs,kind=kind,key=key)
        elif azure:
            kwargs['reasoning_effort']=cfg.get('reasoning_effort','high')
            response=azure_complete(client,kwargs,key=key)
        else:response=client.chat.completions.create(**kwargs)
        stage_times['http_model_roundtrip_seconds']=time.monotonic()-send_started
        validation_started=time.monotonic()
        msg=response.choices[0].message
        # Preserve the final public response even when local validation fails.
        # Do not retain transport image data or hidden reasoning content.
        write(folder/'response.json',{'request_id':rid,'response_id':response.id,'model':response.model,
            'content':msg.content,'tool_calls':[{'name':c.function.name,'arguments':c.function.arguments} for c in (msg.tool_calls or [])],
            'usage':response.usage.model_dump() if response.usage else {},'finish_reason':getattr(response.choices[0],'finish_reason',None)})
        if msg.tool_calls:
            if len(msg.tool_calls)!=1 or msg.tool_calls[0].function.name!=name:raise ValueError('Exactly one structured assessment is required')
            result,syntax_recovery=load_assessment_json(msg.tool_calls[0].function.arguments,schema)
        else:
            text=(msg.content or '').strip()
            if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
            result,syntax_recovery=load_assessment_json(text,schema)
        result,display_recovery=bound_summary(result,schema)
        import jsonschema
        # Optional learning failure cannot discard otherwise valid core review.
        # The complete schema is still sent to the model; only explicitly
        # configured annotation fields receive isolated local validation.
        from copy import deepcopy
        core_schema=deepcopy(schema);soft_errors=[];section_errors=[]
        # A malformed optional classification/advice row cannot drop independent valid rows.
        for field in cfg.get('row_validation_fields',[]):
            definition=schema.get('properties',{}).get(field,{})
            valid=[]
            for index,row in enumerate(result.get(field,[]) if isinstance(result.get(field),list) else []):
                try:jsonschema.validate(row,definition.get('items',{}));valid.append(row)
                except jsonschema.ValidationError as exc:section_errors.append({'field':field,'index':index,'error':exc.message[:160]})
            if not isinstance(result.get(field),list):section_errors.append({'field':field,'error':'missing_or_invalid_array'})
            result[field]=valid
            core_schema['properties'][field]={**definition,'minItems':0}
        if cfg.get('independent_array_fields'):
            result,section_errors,soft_errors=validate_sections(result,schema,cfg['independent_array_fields'],cfg.get('soft_validation_fields',[]))
            core_schema=None
        for field in cfg.get('soft_validation_fields',[]):
            if core_schema is None:break
            if field not in core_schema.get('properties',{}):continue
            definition=core_schema['properties'][field]
            if field in result:
                try:jsonschema.validate(result[field],definition)
                except jsonschema.ValidationError as exc:
                    soft_errors.append({'field':field,'error':str(exc.message)[:240]});result.pop(field)
            core_schema['properties'][field]={}
            core_schema['required']=[x for x in core_schema.get('required',[]) if x!=field]
        if core_schema is not None:jsonschema.validate(result,core_schema)
        usage=response.usage.model_dump() if response.usage else {}
        stage_times['response_parse_validate_seconds']=time.monotonic()-validation_started
        record={'request_id':rid,'state':'partial' if section_errors else 'completed','response_id':response.id,'model':response.model,
                'elapsed_seconds':time.monotonic()-start,'usage':usage,'result':result,
                'gateway':getattr(response,'gateway',None),'model_requests':1,'automatic_retries':0,'schema_transport':transport,
                'timings':stage_times}
        if syntax_recovery:record['syntax_recovery']=syntax_recovery
        if display_recovery:record['display_recovery']=display_recovery
        if soft_errors:record['soft_validation_errors']=soft_errors
        if section_errors:record['section_validation_errors']=section_errors
        write(folder/'result.json',record)
        return record
    except Exception as exc:
        # Never convert a timeout into a successful or empty assessment.
        record={'request_id':rid,'state':'failed','elapsed_seconds':time.monotonic()-start,
                'error_type':type(exc).__name__,'error':str(exc)[:1000],
                'unknown_outcome':type(exc).__name__ in ('APITimeoutError','APIConnectionError'),
                'model_requests':int(submitted),'automatic_retries':0,'timings':stage_times}
        from native3d.runtime.inference import connection_evidence
        record.update(connection_evidence(exc))
        if not submitted:record.update(request_delivery='not_sent',unknown_outcome=False)
        if (folder/'response.json').exists():
            from .storage import read
            public=read(folder/'response.json',{})
            if public.get('request_id')==rid:
                record['usage']=public.get('usage',{})
                record.update(unknown_outcome=False,request_delivery='response_received',response_available=True)
        write(folder/'result.json',record)
        raise
    finally:client.close()


def recover_request(folder,config=None):
    """Authenticated GET only. Never resumes by sending another POST."""
    import urllib.request
    import jsonschema
    from .storage import read
    folder=Path(folder);cfg=config or {};request=read(folder/'request.json')
    if not request:raise ValueError('No saved request')
    key=os.environ.get('NATIVE3D_VERIFIER_API_KEY') or os.environ.get('NATIVE3D_API_KEY')
    if cfg.get('transport'):
        from native3d.providers.language import key_for
        key=key_for(cfg)
    if not key:raise ValueError('Missing Verifier credential')
    endpoint=cfg.get('base_url') or request.get('target_base_url')
    if not endpoint or request.get('target_base_url',endpoint)!=endpoint:
        raise ValueError('Request recovery requires the configured original endpoint')
    url=endpoint.rstrip('/')+'/native3d/requests/'+request['request_id']
    with urllib.request.urlopen(urllib.request.Request(url,headers={'Authorization':'Bearer '+key}),timeout=5) as response:
        saved=json.load(response)
    if saved.get('state')!='completed':return {'state':saved.get('state','unknown'),'request_id':request['request_id'],'model_requests':0}
    from copy import deepcopy
    schema=deepcopy(request['schema']);syntax_recovery=[]
    raw=saved['response'];msg=raw['choices'][0]['message'];calls=msg.get('tool_calls')
    if calls:
        if len(calls)!=1 or calls[0]['function']['name']!='submit_assessment':raise ValueError('Invalid recovered output')
        result,syntax_recovery=load_assessment_json(calls[0]['function']['arguments'],schema)
    else:
        text=(msg.get('content') or '').strip()
        if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
        result,syntax_recovery=load_assessment_json(text,schema)
    result,display_recovery=bound_summary(result,schema)
    from copy import deepcopy
    schema=deepcopy(request['schema'])
    independent=cfg.get('independent_array_fields',request.get('independent_array_fields',[]))
    if independent:
        result,errors,soft=validate_sections(result,schema,independent,cfg.get('soft_validation_fields',request.get('soft_validation_fields',[])))
        record={'state':'partial' if errors else 'completed','request_id':request['request_id'],'result':result,'usage':raw.get('usage',{}),
                'model_requests':0,'recovered_without_post':True,'original_model_requests':1,
                'section_validation_errors':errors,'soft_validation_errors':soft}
        if display_recovery:record['display_recovery']=display_recovery
        write(folder/'recovered_result.json',record)
        return record
    for field in cfg.get('soft_validation_fields',[]):
        if field in schema.get('properties',{}):
            if field in result:
                try:jsonschema.validate(result[field],schema['properties'][field])
                except jsonschema.ValidationError:result.pop(field)
            schema['properties'][field]={};schema['required']=[x for x in schema.get('required',[]) if x!=field]
    jsonschema.validate(result,schema)
    record={'state':'completed','request_id':request['request_id'],'result':result,'usage':raw.get('usage',{}),
            'model_requests':0,'recovered_without_post':True,'original_model_requests':1}
    if display_recovery:record['display_recovery']=display_recovery
    write(folder/'recovered_result.json',record)
    return record
