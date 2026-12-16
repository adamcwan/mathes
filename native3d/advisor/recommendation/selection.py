"""Versioned repair-task selection. Measurements and defect confidence are distinct."""
from collections import defaultdict
from native3d.verifier.reporting.issue_protocol import issue_card

POLICY='native_v2'
SEVERITY={'critical':0,'major':1,'minor':2,'info':3}

def source(i):
    kind=i.get('kind','visual')
    return 'geometry3d' if kind.startswith('3d_') else 'physics' if kind.startswith('physics') else 'semantic' if kind.startswith('semantic') else 'visual'

def eligible(i):
    return (i.get('status','open')=='open' and i.get('actionability','repair')=='repair'
            and not i.get('evidence_class','').startswith('conditional'))

def recommendations(state,issues,attempts,limit=6,basic=False):
    from native3d.verifier.ranking.single_issue_eval import active as single_active
    single=single_active(state)
    if single:limit=1
    additive=state.get('recommendation_policy')=='additive_v1'
    from native3d.advisor.recommendation.packets import priority
    from native3d.advisor.recommendation.budget import enabled as decay_enabled
    decay=additive and decay_enabled(state)
    def score(i):return priority(state,i)['priority_score'] if additive else (1+len(i.get('observations',[])))*float(i.get('confidence',.5))/(1+attempts(i))**2
    groups=defaultdict(list)
    for i in issues:
        if not eligible(i):continue
        from native3d.advisor.recommendation.goals import goal_id as budget_goal
        from native3d.advisor.recommendation.budget import counts as budget_counts
        from native3d.advisor.recommendation.goals import budget_root
        if budget_goal(state,i) and (not budget_root(state,budget_goal(state,i)) or budget_counts(state,i)[0]>=state['repair_goal_index'].get('max_attempts',3)):continue
        if decay and priority(state,i)['priority_score']<=0:continue
        if str(i.get('repair_group_id','')).startswith('closure_action_') and not state.get('recommendation_closure',{}).get('enabled'):
            i={**i,'repair_group_id':i.get('closure_original_repair_group_id')}
        m=i.get('measurement',{})
        # Explicit common repair predicates; repeated instances do not multiply value.
        from native3d.advisor.recommendation.goals import goal_id
        goal=goal_id(state,i)
        if goal:key=('repair_goal',goal)
        elif i.get('kind')=='physics_support_gap':
            target=m.get('target') or (i.get('objects',[])[-1] if len(i.get('objects',[]))==2 else None)
            key=('support',target,round(float(m.get('gap_m',0)),2)) if target and m.get('gap_m') is not None else ('id',i['issue_id'])
        elif i.get('repair_group_id'):
            key=('declared',i['repair_group_id'],source(i),m.get('predicate') or i.get('kind'))
        else:key=('id',i['issue_id'])
        groups[key].append(i)
    rows=[]
    for key,members in groups.items():
        members.sort(key=lambda i:((i.get('severity')!='critical') if additive else SEVERITY.get(i.get('severity'),2),-score(i),i['issue_id']))
        best=members[0];ids=sorted({i['issue_id'] for i in members})
        row={**issue_card(best),'member_issue_ids':ids,'repair_group_id':str(key),'source_branches':sorted({source(i) for i in members}),
             'objects':sorted({o for i in members for o in i.get('objects',[])}),'priority_score':max(score(i) for i in members),
             'ranking_version':POLICY,'ranking_reasons':{'severity':best.get('severity'),'observations':len(best.get('observations',[])),
                 'repair_attempts':attempts(best),'confidence':best.get('confidence',.5),'ranking_confidence':best.get('confidence',.5),
                 'recurrences':best.get('recurrences',0),'group_size':len(ids),'score_aggregation':'max','selection_reason':'global_score'},
             'first_version':min((i.get('first_version',state['version']) for i in members)),
             'last_observed_version':max((i.get('last_observed_version',state['version']) for i in members))}
        if len(ids)>1:row['description']=f"Batch repair ({len(ids)} issues): "+row['description']
        if additive:
            row.update(**{**priority(state,best),'ranking_version':'attempt_decay_v1' if decay else 'additive_v1'})
            row['ranking_reasons'].update(priority(state,best),selection_reason='additive_score',score_aggregation='max')
        if not basic:
            aliases={x for i in members for x in [i['issue_id']]+i.get('aliases',[])}
            row['prior_methods']=[{k:e.get(k) for k in ('action_id','kind','intent','ok','error')} for e in state['events'] if aliases.intersection(e.get('addresses_issue_ids',[]))][-5:]
        rows.append(row)
    rows.sort(key=lambda r:((r.get('severity')!='critical') if additive else SEVERITY.get(r.get('severity'),2),-r['priority_score'],r['issue_id']))
    if limit is None:return rows
    if state.get('fair_review',{}).get('enabled'):
        chosen=[r for r in rows if r.get('severity')=='critical']
        if single:chosen=chosen[:1]
        return chosen+[r for r in rows if r not in chosen][:max(0,limit-len(chosen))]
    if additive:
        chosen=[r for r in rows if r.get('severity')=='critical']
        if single:chosen=chosen[:1]
        pool=[r for r in rows if r not in chosen]
        while pool and len(chosen)<limit:
            covered={b for r in chosen for b in r['source_branches']}
            near=[r for r in pool if r['priority_score']>=pool[0]['priority_score']-5]
            row=next((r for r in near if set(r['source_branches'])-covered),pool[0])
            row['ranking_reasons']['selection_reason']='near_score_branch_coverage' if row!=pool[0] else 'additive_score'
            chosen.append(row);pool.remove(row)
        return chosen
    chosen=[]
    def take(row,reason):
        row['ranking_reasons']['selection_reason']=reason;chosen.append(row)
    for row in rows:
        if row.get('severity')=='critical':take(row,'critical')
    for tier in ('major','minor','info'):
        pool=[r for r in rows if r.get('severity')==tier]
        if len(chosen)>=limit:break
        covered={b for r in chosen for b in r['source_branches']}
        other=['geometry3d','physics','semantic']
        other.sort(key=lambda b:-max((r['priority_score'] for r in pool if b in r['source_branches']),default=-1))
        order=['visual']+other
        # Diversity within severity tiers only; lower severity never displaces higher.
        for branch in order:
            if len(chosen)>=limit:break
            if branch in covered:continue
            candidate=next((r for r in pool if branch in r['source_branches'] and r not in chosen),None)
            if candidate:
                take(candidate,'branch_coverage');covered.update(candidate['source_branches'])
        for row in pool:
            if len(chosen)>=limit:break
            if row not in chosen:take(row,'global_score')
    return chosen
