"""Compact verification receipts and shared index and text decoders."""
VERSION = 'compact_v1'


def pick(rows, index, zero=False):
    if zero and index==0 and type(index) is int:return None
    # Exact known enum spelling is lossless; arbitrary strings/IDs stay invalid.
    if isinstance(index,str) and index in rows:return index
    if type(index) is not int or not 1<=index<=len(rows):raise ValueError('Wire index out of range')
    return rows[index-1]


def text(value, maximum=180):
    if not isinstance(value,str) or len(value)>maximum:raise ValueError('Wire text too long or invalid')
    return value


def receipt(result,base):
    """Small parent card; full lossless receipt is persisted by delivery.project."""
    report=result['report'];compact=report['compact_verifier'];selected=compact['recommendations']
    items=[]
    for r in selected:
        method=r.get('recommended_method',{})
        observations=r.get('details',[])
        condition='; '.join(x.get('current','') for x in observations) or r.get('description','')
        item=[r['issue_id'],r.get('objects',[]),r.get('priority_score'),condition,
              method.get('operation_kind'),method.get('method') or method.get('reason',''),
              method.get('prerequisites','')]
        items.append(item)
    standard=('Finite ','No witness','Static contacts','Graph omissions','Registration is conditional',
              'Wall identity','Camera/room errors','Plane fitting','Screen depth','Regions are image tiles','Global scaling')
    limits=report.get('limitations',[])
    dynamic=[s for s in limits if not s.startswith(standard)]
    out={'ok':result.get('ok'), 'run_id':result.get('run_id'),'verification_id':report.get('verification_id'),
         'io_profile':VERSION,'state':[report.get(k) for k in ('execution_status','coverage_status','scene_quality')],
         'state_columns':['execution','coverage','quality'],'stale':report.get('stale',False),
         'issues':len(report.get('issues',[])),'top_columns':['issue_id','objects','priority','difference','operation','method','prerequisite'],
         'top':items,'other_issue_count':max(0,len(report.get('issues',[]))-len(selected)),
         'repair_outcomes':[[r.get('attempt_id'),r.get('issue_id'),r.get('outcome'),r.get('effect_score')]
                            for r in report.get('repair_outcomes',{}).get('items',[])],
         'branch_status':{k:v.get('status') for k,v in report.get('branches',{}).items()},
         'limitations':dynamic,
         'measurement_limits':'Predicted geometry/registration are conditional; finite sampled contacts cannot certify complete penetration or dynamic stability.',
         'full_limitation_count':len(limits),
         'full_receipt_artifact_id':base['full_receipt_artifact_id'],'full_receipt_path':base['full_receipt_path'],
         'details_pointer':'/report','suggestions_executed':False}
    groups=[{'slot':i+1,'kind':r['report_group'],'representative_issue_id':r['issue_id'],
             'member_issue_ids':[c['issue_id'] for c in r['report_members']],
             'advice_scope':r['advice_scope'],
             'json_pointer':'/report/compact_verifier/recommendations/'+str(i)+'/report_members'}
            for i,r in enumerate(selected) if r.get('report_group')]
    if groups:
        out['report_groups']=groups
        from .report_groups import expand
        covered={r['issue_id'] for r in expand(selected)}
        out['other_issue_count']=sum(r['issue_id'] not in covered for r in report.get('issues',[]))
    if compact.get('learning') is not None:
        out['learning']={k:v for k,v in compact['learning'].items() if k in
            ('status','journal_records','explicit_records','bound_attempts','effect_targets','assessed','unknown',
             'new_problem_types','new_strategy_types','strategy_types','strategy_assignments','errors','diagnostics')}
        # The short handoff contains the mechanism once. Exact step/parameter
        # plans remain directly readable in the already-persisted full receipt.
        out['top_columns']=['issue_id','objects','priority','difference','operation','mechanism','plan_status']
        for item, row in zip(items, selected):
            method = row.get('recommended_method', {})
            item[5] = method.get('mechanism') or method.get('reason','')
            item[6] = method.get('plan_status') or method.get('status') or 'unavailable'
        out['strategy_plans']={'json_pointer':'/report/compact_verifier/recommendations',
                               'count':len(selected)}
        from collections import Counter
        effects=report.get('repair_outcomes',{}).get('items',[])
        out['repair_outcomes']={'attempts':len({r['attempt_id'] for r in effects}),
            'targets':len(effects),'outcomes':dict(Counter(r['outcome'] for r in effects)),
            'json_pointer':'/report/repair_outcomes/items'}
    runtime=report.get('verifier_runtime',{})
    if runtime.get('managed'):
        # Full provenance stays in report.json, never in a model prompt.
        out['runtime']={'profile':runtime['profile'],'pid':runtime['pid'],
                        'config':runtime['config_sha256'][:12],'code':runtime['code_sha256'][:12],
                        'consistent':runtime.get('consistent_at_completion')}
    return out
