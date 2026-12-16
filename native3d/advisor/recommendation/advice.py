"""Global's second public turn: sample first, then short history-conditioned cards."""
from copy import deepcopy
from native3d.advisor.bank import bank,sample
from native3d.advisor.pipeline import constraints
from native3d.advisor.pipeline import KINDS as OPS
from native3d.verifier.ranking.candidates import obj_schema,compact_measurement
from native3d.verifier.semantic.candidates import compact_evidence

PROMPT='''This is the second stage of the same Global review. First-stage evidence judgments and issue identities remain valid.
The program has selected Top-K and sampled strategies. Emit one executable strategy card per item without re-scoring effects, inducing types, or changing severities.
Global issues (camera, lighting, native walls/floors) have no single-attempt cap and may continue iterating or roll back regressions based on current evidence. Historical wording like "already edited once / quota exhausted" does not govern current permission; follow allowed_operations without requiring extra approval tokens.
Read each item's same_issue_history and related_type_history (referencing the shared history table). Separate this issue's history from other-object experience; never fabricate empty history. Historical strategies transfer decision rules only—parameters must be re-measured or re-estimated on the current instance. On explore sampling, explore different evidence/feedback rules/interventions; changing only step magnitude is parameter_retry, not a new strategy. State concrete conditions when history is inapplicable; issue a bounded probe when evidence is missing; mark constraints_exhausted when tools are blocked.
Keep the six prose fields per card concise (~260–420 chars total in English): basis/motivation -> parameter decision rule -> intervention -> parameters to re-measure -> applicable constraints/preserve -> verification check. Do not repeat premises or copy the defect text. Never invent exact angles or distances; label 2D visual estimates explicitly. Whole regeneration, local procedural edit, wall-axis parallel rotation, and direct visual angle estimation are distinct mechanisms. Use only allowed_operations; do not regenerate once replacement allowance is exhausted. history_used cites only actually read H* refs; strategy IDs are restored by the program. Suggestions are not real experience—never output effect scores or new type definitions.
Output each cards row as a 10-column array: [i, kind_index, operation_index, history_used, basis, rule, action, parameters, conditions, check].
kind indices: [reuse,explore,parameter_retry,needs_probe,inapplicable,constraints_exhausted].
operation indices: [root_pose,uniform_scale,quality_replacement,geometry_edit,material_edit,camera,lighting,combined,unknown].'''
KINDS=['reuse','explore','parameter_retry','needs_probe','inapplicable','constraints_exhausted']

def schema(count, unified=False):
    text=lambda n:{'type':'string','maxLength':n}
    result = obj_schema({'cards':{'type':'array','maxItems':count,'items':{'type':'array','minItems':10,'maxItems':10,
        'prefixItems':[{'type':'integer','minimum':0,'maximum':max(0,count-1)},
            {'type':'integer','minimum':0,'maximum':len(KINDS)-1},
            {'type':'integer','minimum':0,'maximum':len(OPS)-1},
            {'type':'array','items':text(160)},text(220),text(240),text(220),text(200),text(220),text(200)],'items':False}}})
    if unified:
        result['properties']['identity'] = {'type':'array','maxItems':count,'items':{
            'type':'array','minItems':3,'maxItems':3,'prefixItems':[
                {'type':'integer','minimum':0,'maximum':max(0,count-1)},text(200),
                {'type':'string','enum':['same','parameters','variant','new','unknown']}], 'items':False}}
        result['required'].append('identity')
    return result

def allowed_for(ledger,row,task,probe,protected):
    b=bank(ledger)
    allowed,note=constraints(task,{'assets':probe.get('assets',{})},protected,row,ledger)
    same=[c for c in b['attempts'].values() if c['issue_instance_id']==row['issue_instance_id']]
    from native3d.advisor.quality_policy import enabled
    if not enabled(task) and any(c.get('parameters',{}).get('replacement_budget_used',0) for c in same):
        allowed=[op for op in allowed if op!='quality_replacement'];note+=' Replacement allowance already submitted/consumed, even if rejected.'
    from native3d.advisor.policy import enabled
    if row.get('execution_check') and not enabled(task) and not enabled(ledger):
        allowed=sorted(set(allowed)&set(row['execution_check']['allowed_operations']))
    return allowed,note


def _select_related_history(cases, top_good=2, recent_fail=1, limit=3):
    """Keep top-performing + latest failure/unchanged examples to cap advice prompt size."""
    if len(cases) <= limit:
        return list(cases)
    scored = [c for c in cases if isinstance(c.get('effect_score'), (int, float))]
    best = sorted(scored, key=lambda c: -float(c['effect_score']))[:top_good]
    picked = list(best)
    seen = {c['case_id'] for c in picked}
    fails = [c for c in reversed(cases) if c['case_id'] not in seen and
             (not isinstance(c.get('effect_score'), (int, float)) or float(c['effect_score']) <= 0)]
    for c in fails[:recent_fail]:
        picked.append(c); seen.add(c['case_id'])
    for c in reversed(cases):
        if len(picked) >= limit: break
        if c['case_id'] not in seen:
            picked.append(c); seen.add(c['case_id'])
    return picked[:limit]


def _compact_history_params(value):
    noisy = {'script', 'scripts', 'source_path', 'output_path', 'blend_path', 'receipt_path'}
    if isinstance(value, dict):
        return {k: _compact_history_params(v) for k, v in list(value.items())[:12] if k not in noisy}
    if isinstance(value, str) and len(value) > 160:
        return value[:157] + '...'
    return compact_measurement(value)


def prepare(ledger,rows,task,probe,protected,require_applicability=False,unified=False):
    b=bank(ledger);history={};packet=[]
    for i,row in enumerate(rows):
        allowed,note=allowed_for(ledger,row,task,probe,protected)
        same_all=[c for c in b['attempts'].values() if c['issue_instance_id']==row['issue_instance_id']]
        same=same_all[-3:]
        related_all=[c for c in b['attempts'].values() if c['issue_instance_id']!=row['issue_instance_id'] and
                 b['instances'].get(c['issue_instance_id'],{}).get('problem_type_id')==row.get('problem_type_id')]
        related=_select_related_history(related_all,top_good=2,recent_fail=1,limit=3)
        transferred_all=[c for c in b['attempts'].values() if unified and 'quality_replacement' in allowed and
            c.get('strategy_type_id')=='S_whole_asset_regeneration_v3' and c not in same_all+related_all]
        transferred=_select_related_history(transferred_all,top_good=2,recent_fail=1,limit=3)
        for case in same+related+transferred:
            entry={}
            for k in ('attempt_id','motivation','mechanism','actual_operation','parameters','execution_status','effect_score','strategy_type_id'):
                val=case.get(k)
                if k=='parameters':entry[k]=_compact_history_params(val)
                elif isinstance(val,str) and len(val)>220:entry[k]=val[:217]+'...'
                else:entry[k]=compact_measurement(val)
            history[case['case_id']]=entry
            if require_applicability:
                history[case['case_id']].update({k:case.get(k) for k in ('classification_status','classification_reason')})
            if ledger.get('problem_policy')=='hierarchical_v1':
                history[case['case_id']].update({k:case.get(k) for k in ('target_scope','effect_scope_status')})
        eligibility=row.get('strategy_applicability',{})
        draw=sample(ledger,row,task.get('snapshot',{}).get('scene_sha256') or task['version'],allowed,
            eligible_strategy_ids=eligibility.get('eligible_strategy_ids',[]) if require_applicability else None,
            selection_context=eligibility.get('cache_key','unavailable') if require_applicability else None)
        row['sampled_strategy']=draw;row['recent_repairs']=deepcopy(same_all)
        packet.append({'i':i,'issue':str(row['description'])[:240],'family':row['family'],'objects':row['objects'],
            'severity':row['severity_score'],'persistent_rounds':row['persistent_rounds'],
            'same_issue_history':[c['case_id'] for c in same],'related_type_history':[c['case_id'] for c in related],
            'sampled':draw['selected'],'allowed_operations':allowed,'constraints':note})
        packet[-1].update(compact_evidence(row))
        if require_applicability:
            packet[-1]['strategy_applicability']=eligibility.get('decisions',[])
        if unified:
            packet[-1]['related_strategy_history']=[c['case_id'] for c in transferred]
        if ledger.get('problem_policy')=='hierarchical_v1':
            packet[-1].update(selected_subtype=row.get('subtype'),member_ref=row.get('member_ref'),
                target_scope={'description':row['description'],'subtype':row.get('subtype')},execution_check=row.get('execution_check'))
    short={cid:'H'+str(i+1) for i,cid in enumerate(history)}
    for row in packet:
        for field in ('same_issue_history','related_type_history'):row[field]=[short[cid] for cid in row[field]]
        if unified:row['related_strategy_history']=[short[cid] for cid in row['related_strategy_history']]
    result = {'issues':packet,'history':{short[cid]:value for cid,value in history.items()},
            '_history_map':{ref:cid for cid,ref in short.items()},'all_related_history_included':True}
    from native3d.advisor.policy import enabled,VERSION
    if enabled(ledger) or enabled(task):
        result.update(advice_authority='reference_only',editable_scope='related_scene_objects_within_user_constraints')
        result['_advice_context']={k:task.get(k) for k in ('run_id','version','snapshot')}
        for entry in packet:entry.update(advice_authority='reference_only',issue_objects=entry['objects'],target_scope_role='problem_not_edit_permission')
        from native3d.advisor.experience.feedback import for_advice
        for entry,row in zip(packet,rows):entry['strategy_feedback']=for_advice(ledger,row)
    if unified:
        from native3d.advisor.strategy.identity import add_catalog
        add_catalog(result,ledger,rows)
        for entry,row in zip(packet,rows):
            entry['_eligible_strategy_ids']=row.get('strategy_applicability',{}).get('eligible_strategy_ids',[])
    return result

def install(rows,result,payload,ledger=None):
    errors=[];seen=set();history=payload['history']
    unified=bool(payload.get('_identity_policy'))
    identities={};duplicates=set()
    for identity in result.get('identity',[]):
        if len(identity)!=3:continue
        if identity[0] in identities:duplicates.add(identity[0])
        identities[identity[0]]=identity
    for card in result.get('cards',[]):
        if isinstance(card,list):
            i,kind,op,refs,*values=card
            card={'i':i,'kind':KINDS[kind],'operation_kind':OPS[op],'history_used':refs,
                  **dict(zip(('basis','rule','action','parameters','conditions','check'),values))}
        i=card['i']
        if i in seen or not 0<=i<len(rows):errors.append('invalid_or_duplicate_advice');continue
        seen.add(i);context=payload['issues'][i]
        allowed=context['allowed_operations'];used=card['history_used']
        autonomous=context.get('advice_authority')=='reference_only'
        if context.get('selected_subtype') and not autonomous:
            selected=context['sampled'];reason=None
            if card['kind']=='constraints_exhausted' and allowed:
                reason='MODEL_EXHAUSTION_CONTRADICTS_ALLOWED_OPERATIONS'
            elif not unified and card['kind'] in ('reuse','parameter_retry') and selected.get('kind')=='historical':
                permitted={selected.get('operation_kind')}
                permitted.update(v.get('operation_kind') for v in selected.get('template',{}).get('variants',[]))
                if card['operation_kind'] not in permitted:reason='OPERATION_OUTSIDE_SAMPLED_STRATEGY'
            if reason:
                original=deepcopy(card)
                card.update(kind='needs_probe',operation_kind='unknown',
                    basis='Proposal conflicts with current allowed operations or the sampled strategy; path is unresolved.',
                    rule='Verify this item permissions, allowance, and strategy prerequisites without inferring from other objects.',
                    action='Read this item ledger and relevant evidence before making any scene edit.',
                    parameters='Check allowed operations, allowance usage, and target subtype.',
                    conditions='Inspect only the current formal target; keep unselected sub-issues pending.',
                    check='Confirm verified findings match the ledger before choosing a legal intervention.',
                    validation={'status':'held_for_probe','reason':reason,'original_card':original})
        allowed_refs=set(context['same_issue_history']+context['related_type_history']+context.get('related_strategy_history',[]))
        extra_refs=[r for r in used if r not in allowed_refs]
        if extra_refs:
            # Fabricated refs not in the shared history packet remain hard errors;
            # real sibling-issue refs leaked from the shared packet are stripped cleanly without dropping the card.
            if any(r not in history for r in extra_refs):
                errors.append('invalid_history_ref:'+str(i));continue
            used=[r for r in used if r in allowed_refs]
            card['history_used']=used
            card['filtered_history_refs']=extra_refs
        if card['operation_kind'] not in allowed and card['kind'] not in ('needs_probe','inapplicable','constraints_exhausted'):
            errors.append('disallowed_operation:'+str(i));continue
        selected=context['sampled']
        if unified:
            from native3d.advisor.strategy.identity import reconcile
            reconcile(card,context,payload,identities.get(i) if i not in duplicates else None)
        if not unified and card['kind']=='reuse' and selected['kind']!='historical':
            errors.append('strategy_identity_mismatch:'+str(i));continue
        if not unified:
            card['strategy']=selected.get('strategy_type_id') if card['kind'] in ('reuse','parameter_retry') else None
        else:
            card.setdefault('strategy',None)
        used=[payload.get('_history_map',{}).get(ref,ref) for ref in used];card['history_used']=used
        method='; '.join(card[k] for k in ('basis','rule','action','parameters','conditions','check') if card[k])
        rows[i]['strategy_card']={**card,'status':'proposed','source':'global_second_turn'}
        rows[i]['recommended_method']={'status':'proposed','method':method,'motivation':card['basis'],
            'mechanism':card['rule'],'operation_kind':card['operation_kind'],'prerequisites':card['conditions'],
            'parameters_to_determine':card['parameters'],'targets':rows[i]['objects'],'history_used':used,
            'strategy_type_id':card['strategy'],'kind':card['kind']}
        if autonomous:
            from native3d.verifier.compact_policy import key
            ref='SUG'+key([payload.get('_advice_context'),rows[i]['issue_id'],card])
            rows[i]['strategy_card'].update(proposal_ref=ref,authority='reference_only')
            rows[i]['recommended_method'].update(proposal_ref=ref,authority='reference_only',
                issue_objects=rows[i]['objects'],target_role='issue_objects_not_edit_boundary',
                editable_scope='related_scene_objects_within_user_constraints')
            if ledger is not None:
                from native3d.advisor.experience.feedback import register
                register(ledger,rows[i],payload.get('_advice_context',{}))
        if unified:
            rows[i]['recommended_method'].update(identity_check=card.get('identity_check'),method_key=card.get('method_key'))
        if context.get('selected_subtype'):
            rows[i]['recommended_method']['target_scope']=context['target_scope']
    for i,row in enumerate(rows):
        if 'recommended_method' not in row:row['recommended_method']={'status':'unavailable','reason':'No independently valid Global second-turn card.'}
        row['recommendation_rank']=i+1
    return errors
