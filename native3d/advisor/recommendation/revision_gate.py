"""Opt-in candidate acceptance. Scene selection is separate from verification truth.

The verifier produces evidence; this host-side ledger selects the next scene and
display image. Rejected attempts and their reports remain immutable history.
No model calls, Blender edits, vote rewrites, or automatic partial-scene merges.
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import shutil
import uuid
import jsonschema
from native3d.runtime.storage import digest, read, write, locked

POLICY = '''
Candidate acceptance is independent of issue priority and four-branch completion.
Compare the labeled REFERENCE, ACCEPTED_BEFORE, and CANDIDATE images, not a prior
scene re-rendered under the candidate camera. Identify actual improvements AND
new/worsened defects outside the intended repair. Existing unresolved defects are
not regressions. Do not accept merely because one local issue improved. Do not
reject merely because the scene is imperfect or camera/lighting changed.
For a material regression state the object, exact before condition, candidate
condition, and impact. Consider camera/framing, furniture/architectural relations,
identity/counts, coherent assemblies, and large-area appearance. These are checks,
not a predefined error list. Conflicting observations or inadequate evidence must
be disclosed. Net effect is improved/unchanged/mixed/regressed/unknown.
Recommend reject for a confidently evidenced NEW major/critical regression even
if another local edit helped; hold if the net effect or a material conflict cannot
be decided. Accept only improved or unchanged with no material regression and
sufficient comparable evidence. Do not use metric scores or desired trial outcomes.
Do not delete findings or rewrite repair votes to justify acceptance. A rejection
selects the previously accepted scene; it does not claim the candidate was fixed.
'''

def gate_schema():
    text=lambda n: {'type':'string','minLength':1,'maxLength':n}
    return {'type':'object','additionalProperties':False,
        'properties':{
            'decision':{'enum':['accept','reject','hold']},
            'net_effect':{'enum':['improved','unchanged','mixed','regressed','unknown']},
            'comparison_sufficient':{'type':'boolean'},
            'unresolved_conflict':{'type':'boolean'},
            'reason':text(700),
            'improvements':{'type':'array','maxItems':8,'items':text(300)},
            'regressions':{'type':'array','maxItems':8,'items':{
                'type':'object','additionalProperties':False,
                'properties':{'subject':text(120),'before':text(350),'candidate':text(350),
                    'impact':text(350),'severity':{'enum':['minor','major','critical']},
                    'new_or_worse':{'type':'boolean'},'evidence_sufficient':{'type':'boolean'}},
                'required':['subject','before','candidate','impact','severity','new_or_worse','evidence_sufficient']}}},
        'required':['decision','net_effect','comparison_sufficient','unresolved_conflict','reason','improvements','regressions']}

def _key(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def validate_context(context):
    for role in ('reference','accepted','candidate'):
        row=context[role]
        for key in ('scene','image'):
            if key in row and digest(Path(row[key])) != row[key+'_sha256']:
                raise ValueError('E_GATE_CHANGED_INPUT: '+role+'/'+key)
    core={k:v for k,v in context.items() if k!='context_id'}
    if _key(core)!=context['context_id']:raise ValueError('E_GATE_CONTEXT_ID')

def add_review_gate(payload,schema,images,context):
    """Append exact comparison images to the existing unified call; no inference."""
    validate_context(context)
    payload=deepcopy(payload);schema=deepcopy(schema);images=list(images)
    labels=[]
    for role,row in [('REFERENCE',context['reference']),('ACCEPTED_BEFORE',context['accepted']),('CANDIDATE',context['candidate'])]:
        path=str(Path(row['image']).resolve())
        # Explicit indices avoid assuming all earlier historical images are the base.
        existing=[str(Path(p).resolve()) for p in images]
        if path not in existing:images.append(Path(path))
        labels.append({'role':role,'image_index': [str(Path(p).resolve()) for p in images].index(path),
                       'sha256':row['image_sha256']})
    payload['candidate_acceptance_context']={'image_roles':labels,
        'baseline_is_last_accepted':True,'instructions':POLICY}
    schema['properties']['candidate_acceptance']=gate_schema()
    schema['required']=list(schema.get('required',[]))+['candidate_acceptance']
    return payload,schema,images

def disposition(raw, *, stale=False):
    if isinstance(raw, dict) and raw.get('protocol') == 'compact_verifier_v1':
        from native3d.verifier.compact_policy import disposition as compact_disposition
        return compact_disposition(raw, stale=stale)
    if stale:return 'hold','Stale verification cannot promote or reject the current candidate.'
    try:jsonschema.validate(raw,gate_schema())
    except (jsonschema.ValidationError,TypeError):return 'hold','Missing or invalid candidate acceptance evidence.'
    if not raw['comparison_sufficient'] or raw['unresolved_conflict']:
        return 'hold','Comparison incomplete or unresolved evidence conflict; retain accepted scene.'
    material=[x for x in raw['regressions'] if x['severity'] in ('major','critical') and x['new_or_worse'] and x['evidence_sufficient']]
    if material:return 'reject',raw['reason']
    # Bare regressed/change labels never authorize rollback or promotion.
    if raw['decision']=='accept' and raw['net_effect'] in ('improved','unchanged'):
        if any(x['new_or_worse'] and x['severity'] in ('major','critical') for x in raw['regressions']):
            return 'hold','Potential material regression requires evidence.'
        return 'accept',raw['reason']
    return 'hold','No supported acceptance or material rejection: '+raw['reason']

class RevisionGate:
    """A separate accepted-state ledger. Working candidates must be saved copies.

    Scene bytes and official images are snapshotted. External unpacked resources
    must be preserved by the caller; this is not a Blender dependency packer.
    """
    def __init__(self,root):
        self.root=Path(root).resolve();self.state=self.root/'state.json';self.lock=self.root/'gate.lock'

    def _snapshot(self,folder,scene,image,report_ref=None):
        folder.mkdir(parents=True,exist_ok=False)
        result={'report_ref':report_ref}
        for name,src in [('scene',scene),('image',image)]:
            src=Path(src).resolve();before=digest(src);dst=folder/(name+src.suffix)
            shutil.copyfile(src,dst)
            if digest(dst)!=before or digest(src)!=before:raise ValueError('E_GATE_CHANGED_DURING_COPY')
            result[name]=str(dst);result[name+'_sha256']=before
        return result

    def initialize(self,scene,image,reference,report_ref=None):
        with locked(self.lock):
            s=read(self.state)
            if s:
                if (s['initial']['scene_sha256']!=digest(Path(scene)) or s['reference']['image_sha256']!=digest(Path(reference))
                    or s['initial']['image_sha256']!=digest(Path(image))):raise ValueError('E_GATE_ALREADY_INITIALIZED')
                return self._packet(s)
            snap=self._snapshot(self.root/('initial_'+uuid.uuid4().hex[:12]),scene,image,report_ref)
            ref=Path(reference);rp=self.root/('reference'+ref.suffix);h=digest(ref);shutil.copyfile(ref,rp)
            if digest(rp)!=h or digest(ref)!=h:raise ValueError('E_GATE_REFERENCE_CHANGED')
            s={'protocol':'revision_gate_v1','revision':0,'reference':{'image':str(rp),'image_sha256':h},
               'initial':snap,'accepted':snap,'events':[],'proposals':{}}
            write(self.state,s);return self._packet(s)

    def prepare(self,attempt_id,scene,image,report_ref=None):
        with locked(self.lock):
            s=read(self.state)
            if not s:raise ValueError('E_GATE_NOT_INITIALIZED')
            old=s['proposals'].get(attempt_id)
            if old:
                if old['candidate']['scene_sha256']!=digest(Path(scene)) or old['candidate']['image_sha256']!=digest(Path(image)):
                    raise ValueError('E_GATE_ATTEMPT_CONFLICT')
                validate_context(old);return old
            # Validate the base before accepting another proposed operation.
            for k in ('scene','image'):
                if digest(Path(s['accepted'][k]))!=s['accepted'][k+'_sha256']:raise ValueError('E_GATE_BASE_CORRUPT')
            snap=self._snapshot(self.root/('candidate_'+uuid.uuid4().hex[:12]),scene,image,report_ref)
            c={'attempt_id':attempt_id,'base_revision':s['revision'],'reference':s['reference'],
               'accepted':s['accepted'],'candidate':snap};c['context_id']=_key(c)
            s['proposals'][attempt_id]=c;write(self.state,s);return c

    def resolve(self,context,assessment,*,report_ref=None,stale=False):
        """Apply a result explicitly bound to this saved context, atomically once."""
        with locked(self.lock):
            s=read(self.state);validate_context(context)
            if s['proposals'].get(context['attempt_id'])!=context:raise ValueError('E_GATE_UNKNOWN_PROPOSAL')
            raw=assessment.get('candidate_acceptance')
            signature=_key({'context_id':context['context_id'],'assessment':assessment,'report_ref':report_ref,'stale':stale})
            prior=next((e for e in s['events'] if e['attempt_id']==context['attempt_id']),None)
            if prior:
                if prior['signature']!=signature:raise ValueError('E_GATE_DECISION_CONFLICT')
                return self._packet(s)
            bound=assessment.get('candidate_acceptance_context_id')==context['context_id']
            stale=stale or bool(assessment.get('stale')) or s['revision']!=context['base_revision']
            decision,reason=disposition(raw,stale=stale)
            if not bound:
                if isinstance(raw, dict) and raw.get('protocol') == 'compact_verifier_v1':
                    raise ValueError('E_COMPACT_UNBOUND_CONTEXT: preserve candidate for recovery, not a quality rollback')
                decision,reason='hold','Acceptance is not bound to this exact scene/image context.'
            before=s['accepted']
            if decision=='accept':s['accepted']={**context['candidate'],'report_ref':report_ref or context['candidate'].get('report_ref')}
            event={'attempt_id':context['attempt_id'],'signature':signature,'decision':decision,'reason':reason,
                'base_revision':context['base_revision'],'candidate':context['candidate'],'accepted_after':s['accepted'],
                'report_ref':report_ref,'assessment':assessment,'report_role':'candidate_evidence_not_active_scene_certification',
                'accepted_state_retained':decision!='accept','failed_attempt_history_preserved':True}
            s['events'].append(event);s['revision']+=1
            write(self.state,s)
            return self._packet(s)

    def packet(self):
        with locked(self.lock):return self._packet(read(self.state))

    def checkout(self,destination):
        """Create a writable copy for the next repair; never edit ledger snapshots."""
        with locked(self.lock):
            packet=self._packet(read(self.state));dst=Path(destination).resolve()
            if self.root==dst or self.root in dst.parents:
                raise ValueError('E_GATE_CHECKOUT_INSIDE_LEDGER')
            dst.parent.mkdir(parents=True,exist_ok=True)
            with dst.open('xb') as out, Path(packet['next_scene_path']).open('rb') as src:
                shutil.copyfileobj(src,out)
            if digest(dst)!=packet['accepted_scene_sha256']:raise ValueError('E_GATE_CHECKOUT_HASH')
            return {**packet,'working_scene_path':str(dst)}

    def _packet(self,s):
        a=s['accepted']
        for k in ('scene','image'):
            if digest(Path(a[k]))!=a[k+'_sha256']:raise ValueError('E_GATE_ACTIVE_SNAPSHOT_CORRUPT')
        last=s['events'][-1] if s['events'] else None
        return {'protocol':s['protocol'],'revision':s['revision'],
            'next_scene_path':a['scene'],'display_image_path':a['image'],
            'accepted_scene_sha256':a['scene_sha256'],'display_image_sha256':a['image_sha256'],
            'accepted_report_ref':a.get('report_ref'),'last_decision':last['decision'] if last else 'initial',
            'last_attempt':last['attempt_id'] if last else None,'reason':last['reason'] if last else 'Initial scene selected; no quality certification.',
            'candidate_image_path':last['candidate']['image'] if last else None,
            'candidate_report_ref':last['report_ref'] if last else None,
            'instructions':'Start from next_scene_path; never continue from a rejected/held candidate. Preserve failed attempts. Reapply useful independent edits in a new candidate; do not merge geometry automatically.',
            'validation_status':'Use accepted_report_ref for accepted scene coverage; candidate report and votes are historical evidence only.'}


def verify_candidate(gate,service,run_id,attempt_id,scene_path,image_path,**verify_options):
    """Host controller entry: one verification, then atomic scene/display selection.

    The host supplies its existing official render. The agent supplies neither
    comparison evidence IDs nor acceptance verdicts. Call checkout() before editing.
    Successful saved results resume locally; uncertain sends are never resubmitted.
    """
    if any(k in verify_options for k in ('revision_context','scene_path')):
        raise ValueError('E_GATE_RESERVED_OPTION')
    context=gate.prepare(attempt_id,scene_path,image_path)
    folder=gate.root/'checks'/context['context_id'];folder.mkdir(parents=True,exist_ok=True)
    result_path=folder/'verification.json';handoff_path=folder/'handoff.json'
    if handoff_path.exists():
        return {'handoff':gate.packet(),'attempt_handoff':read(handoff_path),
                'candidate_feedback':read(result_path),'replayed_locally':True}
    if result_path.exists():
        result=read(result_path)
    else:
        # Exclusive marker also prevents overlapping controller sends.
        with (folder/'started.json').open('x',encoding='utf-8') as handle:
            json.dump({'context_id':context['context_id'],'run_id':run_id,'automatic_retry':False},handle)
        try:
            result=service.verify_scene(run_id,scene_path=context['candidate']['scene'],
                revision_context=context,**verify_options)
            write(result_path,result)
        except Exception as exc:
            write(folder/'error.json',{'reason':str(exc)[:500],'automatic_retry':False,
                'display_retained':gate.packet(),'recovery':'Inspect original verification; never blindly repeat.'})
            raise
    report=result.get('report',{})
    # Explicitly label candidate feedback: it never certifies the selected old scene.
    handoff=gate.resolve(context,report,report_ref=report.get('full_report_path') or str(result_path))
    write(handoff_path,handoff)
    return {'handoff':handoff,'candidate_feedback':result,'replayed_locally':False,
            'feedback_role':'Candidate assessment and failed-method history; use handoff for active scene/display.'}
