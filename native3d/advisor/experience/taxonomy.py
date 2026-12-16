"""Incremental text-only B/R/A/G induction; no effects or suggestions are invented."""
from copy import deepcopy
from pathlib import Path
from native3d.runtime.storage import read,write
from native3d.verifier.compact_policy import key
from native3d.advisor.bank import bank,identify
from native3d.verifier.ranking.candidates import FAMILIES,family,obj_schema

VERSION='taxonomy_brag_v1'
CORE='''Induce problem families and executed repair strategies only—do not evaluate effects or suggest repairs.
Separate instances, coarse families, executed attempts, general strategies, and unexecuted suggestions. Families: collision, pose, orientation, appearance_geometry, missing, lighting, camera. Never merge instance identities.
Strategy identity compares B (basis), R (decision/constraint/feedback rule), A (control variable & intervention), and G (applicability conditions). Changing object, numeric value, reference surface, or equivalent measurement tool never creates a new strategy; changing basis, rule, or real intervention does. Pass/fail never changes identity.
Return only the ID for existing strategies. New cards summarize basis, rule, action, and conditions concisely in English without copying instance coordinates or vague prose. Do not infer motivation from an action alone. Keep inseparable joint methods joint without copying effects to sub-steps. Unexecuted suggestions and teaching examples are never sources.
Teaching examples (not real experience):
1 Direct visual yaw estimation (+20 deg vs -35 deg): Same.
2 Direct visual +30 deg vs. wall-tangent parallel constraint solving +30 deg: Different.
3 Real support-surface height anchoring across objects: Same.
4 Whole regeneration vs. local procedural leaf addition: Different.
5 Parallel alignment to wall tangent vs. table edge: Same.
6 Ray vs. mesh sampling of the same true support surface: Same (both differ from AABB top proxy).
Use BOUNDARY_UNRESOLVED, MISSING_BASIS, EXECUTION_UNCONFIRMED, NOT_EXECUTED, CATALOG_INCOMPLETE as appropriate. Output p, a, n, pending using packet-local Q/A IDs.'''

def schema():
    ref={'type':'string'};text={'type':'string','maxLength':360}
    pair={'type':'array','minItems':2,'maxItems':2,'items':{'type':'string'}}
    return obj_schema({'p':{'type':'array','items':pair},'a':{'type':'array','items':pair},
        'n':{'type':'array','items':obj_schema({'ref':ref,'problem':{'type':'string','enum':FAMILIES},
            'name':{'type':'string','maxLength':140},'basis':text,'rule':text,'action':text,'when':text,
            'op':{'type':'string','enum':['root_pose','uniform_scale','quality_replacement','geometry_edit','material_edit','camera','lighting','combined','unknown']}})},
        'pending':{'type':'array','items':pair}})

def prepare(ledger, current, batch, model_config):
    b=bank(ledger);questions={};attempts={};seen=set()
    for row in [*[i['issue'] for i in batch],*current]:
        if row['issue_id'] in seen:continue
        seen.add(row['issue_id']);questions['Q'+str(len(questions)+1)]=row
    for item in batch:
        a=item['attempt']
        if a.get('execution_status') in ('executed','completed','succeeded','partial'):
            # Shared operation classified once, but its issue effects retain distinct IDs.
            if not any(v['attempt_id']==a['attempt_id'] for v in attempts.values()):attempts['A'+str(len(attempts)+1)]=a
    relevant={family(q) for q in questions.values()}
    catalog={sid:{k:v.get(k) for k in ('label','problem_type_id','basis','rule','action','requires','operation_kind','mechanism')}
             for sid,v in b['strategy_types'].items() if v.get('problem_type_id') in ['P_'+f for f in relevant]}
    payload={'version':VERSION,'catalog_complete_for_problem_families':True,
        'q':[[ref,row.get('description',''),family(row)] for ref,row in questions.items()],
        'a':[{'ref':ref,'q':[qr for qr,q in questions.items() if q['issue_id'] in a.get('issue_ids',[])],
              **{k:a.get(k) for k in ('motivation','mechanism','actual_operation','steps','parameters','execution_status','execution_ref','preserve')}}
             for ref,a in attempts.items()], 'catalog':catalog}
    signature=key([VERSION,CORE,payload,{k:model_config.get(k) for k in ('base_url','model','reasoning_effort','max_output_tokens')}])
    return payload,questions,attempts,signature

def commit(ledger, result, questions, attempts):
    b=bank(ledger);b['mechanism_protocol']='mechanism_v2';notes=[];boundp=0;bounda=0;new=0
    for ref,f in result.get('p',[]):
        if ref not in questions or f not in FAMILIES:notes.append([ref,'INVALID_PROBLEM_BINDING']);continue
        row=questions[ref];iid=row.get('issue_instance_id') or b['aliases'].get(row['issue_id']) or identify(ledger,row)
        pid='P_'+f
        b['problem_types'].setdefault(pid,{'problem_type_id':pid,'label':f,'definition':f,'version':VERSION})
        b['instances'][iid].update(problem_type_id=pid,classification_status='classified')
        row['problem_type_id']=pid;boundp+=1
    cards={n['ref']:n for n in result.get('n',[])};created={};valid_sources={}
    # Only cards with real, sufficiently specified executed records can be installed.
    for ref,sid in result.get('a',[]):
        a=attempts.get(ref)
        if not a:notes.append([ref,'INVALID_ATTEMPT']);continue
        if not a.get('motivation') or not a.get('mechanism'):notes.append([ref,'MISSING_BASIS']);continue
        if not a.get('execution_ref'):notes.append([ref,'EXECUTION_UNCONFIRMED']);continue
        if sid in cards:
            card=cards[sid];pid='P_'+card['problem']
            realid='S'+key([VERSION,pid,card['basis'],card['rule'],card['action']])
            if realid not in b['strategy_types']:
                b['strategy_types'][realid]={'strategy_type_id':realid,'problem_type_id':pid,'label':card['name'],
                    'protocol':'mechanism_v2','version':VERSION,'operation_kind':card['op'],
                    'basis':card['basis'],'rule':card['rule'],'action':card['action'],
                    'boundary':card['when'],
                    'mechanism':card['basis']+'; '+card['rule']+'; '+card['action'],
                    'requires':[card['when']],'exclude':[],'steps_template':[card['action']],
                    'slots':{'instance_parameters':'remeasure_or_reestimate'},'preserve':a.get('preserve',[]),
                    'check':'Evaluate independently against reference and before/after evidence','source_attempt_ids':[],'invariants_status':'recorded'}
                new+=1
            created[sid]=realid;sid=realid
        definition=b['strategy_types'].get(sid)
        if not definition:notes.append([ref,'UNKNOWN_STRATEGY']);continue
        cases=[c for c in b['attempts'].values() if c['attempt_id']==a['attempt_id'] and c['executed']]
        valid=[c for c in cases if b['instances'][c['issue_instance_id']].get('problem_type_id')==definition['problem_type_id']]
        if not valid:notes.append([ref,'PROBLEM_TYPE_CONFLICT']);continue
        for case in valid:case.update(strategy_type_id=sid,classification_status='classified')
        definition['source_attempt_ids']=sorted(set(definition.get('source_attempt_ids',[])+[a['attempt_id']]))
        bounda+=1
    # Definitions without a committed real source never become experience.
    for sid in list(b['strategy_types']):
        if b['strategy_types'][sid].get('version')==VERSION and not b['strategy_types'][sid].get('source_attempt_ids'):
            del b['strategy_types'][sid];new-=1
    b['catalog_version']+=int(new>0)
    return {'problem_bindings':boundp,'attempt_bindings':bounda,'new_strategies':new,
            'pending':result.get('pending',[])+notes,'version':VERSION}

def run(ledger,current,batch,folder,request,api,policy='brag_v1',*,similarity=None):
    if policy == 'unified_v3':
        from native3d.advisor.strategy.taxonomy import run as unified_run
        return unified_run(ledger,current,batch,folder,request,api,similarity=similarity)
    if policy != 'brag_v1':
        raise ValueError('Unknown strategy policy: '+str(policy))
    payload,questions,attempts,signature=prepare(ledger,current,batch,api)
    cache=ledger.setdefault('taxonomy_cache',{});hit=signature in cache
    if not payload['q']:return {'status':'empty','cache_hit':False}
    if hit:result=deepcopy(cache[signature])
    else:
        record=request('taxonomy',CORE,payload,schema(),[],folder,'taxonomy',row_fields=['p','a','n','pending'])
        result=record['result']
        # Retain valid rows; incomplete classifications remain pending and are not cached as complete.
        if not record.get('section_validation_errors'):cache[signature]=deepcopy(result)
    report=commit(ledger,result,questions,attempts);report.update(cache_hit=hit,input_chars=len(str(payload)))
    write(Path(folder)/'learning.json',report);return report
