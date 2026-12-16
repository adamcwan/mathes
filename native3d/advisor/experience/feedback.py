"""Proposal feasibility evidence, separate from executed scene-effect experience."""
from copy import deepcopy
from pathlib import Path
import json
from native3d.verifier.compact_policy import key

PROMPT='''strategy_feedback reports failure or inapplicability feedback on prior suggestions, not executed scene repair effects.
Judge using the proposal, failure reason, and retained trial evidence; never penalize merely because an agent claimed failure or skipped a suggestion.
Optionally return strategy_feedback rows [index, verdict, reason]: 0=insufficient evidence, 1=confirmed trial/premise failure still relevant under current conditions, 2=confirmed historical failure whose conditions have changed or are no longer relevant.
A single failed parameter point proves only that trial, never that the whole method is permanently invalid. Partial improvement is not failure. Attribute a failed strategy separately from a later alternative's success. Do not generate or alter physical effect_score.'''


def schema(count):
    return {'type':'array','maxItems':count,'items':{'type':'array','minItems':3,'maxItems':3,
        'prefixItems':[{'type':'integer','minimum':0,'maximum':max(0,count-1)},
            {'type':'integer','enum':[0,1,2]},{'type':'string','maxLength':260}],'items':False}}


def register(ledger,row,context):
    method=row.get('recommended_method',{})
    if not method.get('method'):return None
    # A display bundle's plan belongs only to its explicit representative.
    if row.get('advice_scope') and row['issue_id'] not in row['advice_scope'].get('issue_ids',[]):return None
    ref=method.get('proposal_ref') or 'SUG'+key([context,row['issue_id'],method])
    proposal=dict(proposal_ref=ref,issue_id=row['issue_id'],issue_instance_id=row.get('issue_instance_id',row['issue_id']),
        subtype=row.get('subtype'),issue=row.get('description',''),issue_objects=deepcopy(row.get('objects',[])),
        mechanism=method.get('mechanism'),action=method.get('method'),strategy_type_id=method.get('strategy_type_id'),
        source_context=deepcopy(context))
    ledger.setdefault('advice_proposals',{}).setdefault(ref,proposal)
    return ref


def _evidence(refs):
    out=[]
    for ref in (refs or [])[:8]:
        path,pointer=(ref.get('path'),ref.get('json_pointer','')) if isinstance(ref,dict) else (str(ref).partition('#')[0],str(ref).partition('#')[2])
        if not isinstance(path,str) or not path or not isinstance(pointer,str):
            out.append({'unavailable':'Invalid textual evidence reference'});continue
        p=Path(path)
        item={'path':str(p),'json_pointer':pointer}
        try:
            if p.suffix.lower() not in ('.json','.txt','.log'):raise ValueError('not a supported textual probe artifact')
            if p.stat().st_size>8_000_000:raise ValueError('artifact too large; supply a JSON pointer or smaller retained probe')
            value=p.read_text('utf8')
            if p.suffix.lower()=='.json':
                value=json.loads(value)
                if pointer:
                    for part in pointer.lstrip('/').split('/'):
                        part=part.replace('~1','/').replace('~0','~')
                        value=value[int(part)] if isinstance(value,list) else value[part]
            text=json.dumps(value,ensure_ascii=False) if not isinstance(value,str) else value
            item.update(content=text[:8000],truncated=len(text)>8000)
        except (OSError,ValueError,KeyError,IndexError,TypeError) as exc:item['unavailable']=str(exc)[:120]
        out.append(item)
    return out


def ingest(ledger,task):
    from native3d.verifier.reporting.report_groups import expand
    for row in expand(ledger.get('recommendations',[])):register(ledger,row,{'legacy':True})
    proposals=ledger.setdefault('advice_proposals',{});feedback=ledger.setdefault('strategy_feedback',{})
    actual=[]
    for record in task.get('compact_attempts',[]):
        if record.get('record_kind')!='strategy_feedback':actual.append(record);continue
        for iid in record.get('issue_ids',[]):
            ref=record.get('proposal_ref')
            candidates=[p for p in proposals.values() if iid in (p['issue_id'],p['issue_instance_id'])]
            if not ref and candidates:ref=candidates[-1]['proposal_ref']
            proposal=proposals.get(ref)
            refs=record.get('basis_refs') or record.get('source_refs') or []
            if not isinstance(refs,list):refs=[refs]
            reason=record.get('failure_reason','')
            fid='SF'+key([ref,iid,reason,refs])
            if fid in feedback:continue
            linked=proposal is not None and iid in (proposal['issue_id'],proposal['issue_instance_id'])
            feedback[fid]=dict(feedback_id=fid,proposal_ref=ref,issue_id=iid,reason=reason,
                evidence=_evidence(refs),observed_after=deepcopy(record.get('observed_after')),
                status='pending' if linked else 'unattributed',utility_score=None,
                execution_effect_score=None,counts_as_scene_edit=False,
                strategy_type_id=proposal.get('strategy_type_id') if linked else None)
    task['compact_attempts']=actual
    ledger['advice_scene_sha256']=task.get('snapshot',{}).get('scene_sha256')


def packet(ledger):
    proposals=ledger.get('advice_proposals',{});out=[]
    for f in ledger.get('strategy_feedback',{}).values():
        if f['status']=='unattributed' or f.get('evaluated_scene_sha256')==ledger.get('advice_scene_sha256'):continue
        p=proposals.get(f['proposal_ref'])
        if not p:continue
        out.append({'i':len(out),'feedback_id':f['feedback_id'],'proposal':deepcopy(p),
            'failure_reason':f['reason'],'evidence':deepcopy(f['evidence']),'observed_after':f.get('observed_after')})
    return out


def assess(ledger,items,result):
    verdicts={};duplicate=set()
    for row in result.get('strategy_feedback',[]):
        if not isinstance(row,list) or len(row)!=3:continue
        i,d,reason=row
        if type(i) is not int or not 0<=i<len(items) or d not in (0,1,2) or not isinstance(reason,str):continue
        if i in verdicts:duplicate.add(i)
        verdicts[i]=(d,reason)
    for i,item in enumerate(items):
        if i not in verdicts or i in duplicate:continue
        d,reason=verdicts[i];f=ledger['strategy_feedback'][item['feedback_id']]
        # Missing evidence cannot become a confirmed failure from a bare claim.
        if d and not any(e.get('content') and not e.get('truncated') for e in f['evidence']):d=0;reason='Retained evidence unavailable/incomplete; allegation alone is not a negative sample.'
        f.update(status='confirmed' if d else 'unconfirmed',utility_score=-1. if d else None,
            applies_current=d==1,evaluated_scene_sha256=ledger.get('advice_scene_sha256'),
            assessment_reason=reason,score_source='global_strategy_feasibility_review')


def for_advice(ledger,row):
    out=[]
    for f in ledger.get('strategy_feedback',{}).values():
        if f['issue_id'] not in (row['issue_id'],row.get('issue_instance_id')):continue
        item={k:deepcopy(f.get(k)) for k in ('feedback_id','proposal_ref','reason','status','utility_score','assessment_reason')}
        item['current_context_checked']=f.get('evaluated_scene_sha256')==ledger.get('advice_scene_sha256')
        item['applies_current']=bool(item['current_context_checked'] and f.get('applies_current'))
        item['proposal']=deepcopy(ledger.get('advice_proposals',{}).get(f.get('proposal_ref'),{}))
        out.append(item)
    return out[-6:]


def scores(ledger,row,sid,executed_cases):
    seen_proposals={c.get('proposal_ref') for c in executed_cases if c.get('proposal_ref')}
    return [f['utility_score'] for f in ledger.get('strategy_feedback',{}).values()
        if f.get('status')=='confirmed' and f.get('applies_current') and f.get('utility_score') is not None
        and f.get('evaluated_scene_sha256')==ledger.get('advice_scene_sha256')
        and f.get('strategy_type_id')==sid and f.get('issue_id') in (row['issue_id'],row.get('issue_instance_id'))
        and f.get('proposal_ref') not in seen_proposals]


def utility_values(ledger,row,sid,cases):
    relevant=[f for f in ledger.get('strategy_feedback',{}).values() if f.get('status')=='confirmed'
        and f.get('applies_current') and f.get('strategy_type_id')==sid
        and f.get('evaluated_scene_sha256')==ledger.get('advice_scene_sha256')
        and f['issue_id'] in (row['issue_id'],row.get('issue_instance_id'))]
    failed={f['proposal_ref'] for f in relevant}
    # One trial contributes once. Keep physical effect intact, including partial gains.
    values=[-1. if c.get('proposal_ref') in failed and c['effect_score']<=0 else c['effect_score'] for c in cases]
    return values+scores(ledger,row,sid,cases)
