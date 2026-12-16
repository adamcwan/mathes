"""Experimental independent asset-quality + semantic-front assessment.

Accepts actual mesh renders, never generated clean views as a quality substitute.
The old numerical quality gates remain the authority after this one model call.
"""
from __future__ import annotations

import copy
import base64
from dataclasses import dataclass
import hashlib
import io
import math
import mimetypes
from pathlib import Path
from types import SimpleNamespace

from .creator_review_cache import digest,file_digest,review_key
from .execution_limits import remaining_timeout
from .storage import locked,read,write


@dataclass
class JointAssessment:
    quality: object
    front_choice: str
    front_reason: str
    raw: dict
    model_calls: int
    evidence: list[dict]
    cache_path: str | None = None


def joint_schema(verifier=None):
    from .creator_quick_review import enabled,schema
    if enabled(verifier):return schema()
    from agents.asset_tool_schemas import ASSET_VERIFIER_TOOL_SCHEMAS
    quality=(verifier.verdict_tool_schema()['function']['parameters'] if verifier is not None else
             next(x['function']['parameters'] for x in ASSET_VERIFIER_TOOL_SCHEMAS
                 if x['function']['name']=='submit_asset_verdict'))
    quality=copy.deepcopy(quality)
    quality['required']=list(dict.fromkeys([*quality.get('required',[]),'blocking_findings']))
    return {'type':'function','function':{'name':'submit_asset_and_front',
        'description':'Submit independent asset fidelity and front judgments from actual mesh renders.',
        'parameters':{'type':'object','properties':{'quality':quality,
            'front':{'type':'object','properties':{
                'choice':{'type':'string','enum':['A','B','C','D','none']},
                'reason':{'type':'string'}},'required':['choice','reason']}},
            'required':['quality','front']}}}


def validate_joint_arguments(arguments,verifier=None):
    if not isinstance(arguments,dict):raise ValueError('Missing joint assessment object')
    quality=arguments.get('quality');front=arguments.get('front')
    if not isinstance(quality,dict) or not isinstance(front,dict):raise ValueError('Both quality and front are required')
    schema=joint_schema(verifier)['function']['parameters']['properties']['quality']
    missing=[x for x in schema.get('required',[]) if x not in quality]
    if missing:raise ValueError('Incomplete quality fields: '+','.join(missing))
    if quality.get('verdict') not in {'pass','revise','fail'}:raise ValueError('Invalid quality verdict')
    for field in ['sofa_identity','part_completeness','proportion_and_layout','reference_similarity',
                  'material_and_style','multi_view_consistency','render_legibility','confidence']:
        v=quality.get(field)
        maximum=1 if field=='confidence' else 5
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=maximum:
            raise ValueError('Invalid assessment score: '+field)
    if not isinstance(quality.get('blocking_findings'),list) or not all(isinstance(x,str) for x in quality['blocking_findings']):
        raise ValueError('Invalid blocking findings')
    if not isinstance(quality.get('edit_suggestions'),str):raise ValueError('Invalid edit suggestions')
    if front.get('choice') not in {'A','B','C','D','none'} or not isinstance(front.get('reason'),str):
        raise ValueError('Invalid semantic front judgment')
    return quality,front


def assess_joint(verifier,job,*,quality_paths,front_paths,folder,round_index=0):
    from .creator_quick_review import enabled,assess
    if enabled(verifier):return assess(verifier,job,front_paths,folder)
    from agents.asset_verifier import VERIFIER_SYSTEM
    from assets import front_yaw_picker
    from PIL import Image
    if len(quality_paths)<4 or set(front_paths)!={'A','B','C','D'}:
        raise ValueError('Joint review requires all original quality views and four labeled front views')
    if not job.reference_images:raise ValueError('Original reference evidence is required')
    reference=job.reference_images[0].uri
    evidence=[]
    image_parts=[]
    for role,path in [('original_reference',reference),*[(f'quality_{i}',p) for i,p in enumerate(quality_paths)],
                      *[(f'front_{label}',front_paths[label]) for label in 'ABCD']]:
        path=Path(path)
        payload=path.read_bytes()
        with Image.open(io.BytesIO(payload)) as image:image.verify()
        mime=mimetypes.guess_type(str(path))[0] or 'image/png'
        part={'type':'image_url','image_url':{'url':'data:'+mime+';base64,'+base64.b64encode(payload).decode('ascii')}}
        evidence.append({'role':role,'path':str(path),'sha256':hashlib.sha256(payload).hexdigest()})
        image_parts.extend([{'type':'text','text':role},part])
    task={'asset_id':job.asset_id,'display_name':job.display_name,'description':job.description,
          'internal_plan':job.internal_plan.model_dump(mode='json') if job.internal_plan else {},
          'joint_policy':file_digest(__file__),'front_policy':file_digest(front_yaw_picker.__file__)}
    key=review_key(verifier,task,[x['path'] for x in evidence],image_sha256s=[x['sha256'] for x in evidence])
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    path=folder/((key or digest(evidence))[:12]+'.json')
    with locked(path.with_suffix('.lock'),timeout=remaining_timeout(900)):
        cached=read(path) if key else None
        if cached and cached.get('key')==key and cached.get('raw_digest')==digest(cached.get('raw')):
            raw=cached['raw'];model_calls=0
        else:
            system=verifier.system_prompt.replace('Call exactly one tool: submit_asset_verdict.',
                'Call exactly one tool: submit_asset_and_front.')
            system+='\nSemantic front task (separate from fidelity scores):\n'+front_yaw_picker.FRONT_PICK_SYSTEM.replace(
                'Call exactly one tool: submit_front_pick.','Return the front choice in the same submit_asset_and_front call.')
            system+='\nUnknown semantic front is allowed and does not itself imply poor asset fidelity. Do not infer pass from the fact that a mesh was generated.'
            messages=[{'role':'system','content':system},{'role':'user','content':[
                {'type':'text','text':'Asset task: '+str({k:v for k,v in task.items() if not k.endswith('_policy')})+
                 '\nquality_* and front_A/B/C/D are actual renders of this SAME mesh. '
                 'Use the original reference for identity, member counts, geometry and texture. '
                 'A is camera on +Y, B on +X, C on -Y, D on -X. Assess all supplied views.'},*image_parts]}]
            decision=verifier.backend.decide(messages=messages,tools=[joint_schema(verifier)])
            if decision.tool!='submit_asset_and_front':raise ValueError('Joint assessment did not submit the required result')
            raw=dict(decision.arguments);model_calls=1
            validate_joint_arguments(raw,verifier)
            if any(file_digest(x['path'])!=x['sha256'] for x in evidence):
                raise ValueError('E_JOINT_EVIDENCE_STALE: source images changed during assessment')
            complete_quality=True
            if verifier.config.delivery_policy=='binary_v1':
                from .creator_delivery import classify
                complete_quality=classify(raw['quality'],confidence_min=verifier.config.confidence_min,
                    reference_min=verifier.config.reject_reference_below,
                    identity_min=verifier.config.reject_identity_below)['assessment_status']=='complete'
            if key and complete_quality and not (cached and cached.get('key')!=key):
                write(path,{'key':key,'raw':raw,'raw_digest':digest(raw),'evidence':evidence})
        quality,front=validate_joint_arguments(raw,verifier)
        report=verifier.report_from_decision(job,SimpleNamespace(tool='submit_asset_verdict',arguments=quality),
                                              round_index=round_index)
        persisted=bool(key and report.assessment_status=='complete' and not (cached and cached.get('key')!=key))
        return JointAssessment(report,front['choice'],front['reason'],raw,model_calls,evidence,
                               str(path) if persisted else None)
