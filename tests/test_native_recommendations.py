import copy
from native3d.memory import context

def state():return {'version':1,'events':[],'recommendation_policy':'native_v2','issues':{}}

def issue(i,kind,objects,confidence=.9,**kwargs):
    return {'issue_id':i,'kind':kind,'objects':objects,'severity':'major','status':'open','description':'test',
            'actionability':'repair','confidence':confidence,'observations':[{'verification_id':'one'}],
            'last_observed_version':1,**kwargs}

def test_visual_slot_and_reviews_do_not_steal_repairs():
    s=state()
    for n in range(12):s['issues'][str(n)]=issue(str(n),'physics_penetration',['building'+str(n)],.99,status='needs_review')
    s['issues']['v']=issue('v','visual_facing',['suv'],.93,evidence_class='paired_visual_observation')
    s['issues']['p']=issue('p','physics_support_gap',['sign','wall'])
    s['issues']['s']=issue('s','semantic_missing',['yellow_car'])
    c=context(s)
    assert {r['issue_id'] for r in c['recommendations']}=={'v','p','s'}
    assert len(c['review_issues'])==12
    assert next(r for r in c['recommendations'] if r['issue_id']=='v')['ranking_reasons']['ranking_confidence']==.93

def test_repeated_supports_group_but_facing_stays_independent():
    s=state()
    for n in range(16):
        s['issues'][str(n)]=issue(str(n),'physics_support_gap',['car'+str(n),'ground'],measurement={'gap_m':.05,'target':'ground','predicate':'support_gap'})
    s['issues']['face']=issue('face','visual_facing',['car0'],measurement={'predicate':'functional_facing'})
    rows=context(s,limit=10)['recommendations']
    assert len(rows)==2
    batch=next(r for r in rows if len(r['member_issue_ids'])>1)
    assert len(batch['member_issue_ids'])==16 and batch['priority_score']==1.8

def test_severity_history_and_all_critical_are_preserved():
    s=state()
    s['issues']['major']=issue('major','physics_support_gap',['sign','wall'])
    s['issues']['visual']=issue('visual','visual',['picture'],.99,severity='minor')
    assert context(s,limit=1)['recommendations'][0]['issue_id']=='major'
    for n in range(5):s['issues']['c'+str(n)]=issue('c'+str(n),'physics_penetration',['x'+str(n)],severity='critical')
    assert len(context(s,limit=3)['recommendations'])==5
    before=copy.deepcopy(s);context(s,limit=10);assert before==s


def test_old_observation_is_recheck_not_current_repair():
    s=state()
    s['issues']['old']=issue('old','visual',['plant'],last_observed_version=0)
    c=context(s)
    assert c['recommendations']==[]
    assert c['review_issues'][0]['issue_id']=='old'
