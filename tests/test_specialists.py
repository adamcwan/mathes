import json
from types import SimpleNamespace
from pathlib import Path
import pytest
from native3d.specialists import Specialists,ExploratoryLoop
from native3d import cameras,memory
from native3d.storage import read
from test_service import Engine,MANIFEST

class Backend:
    def __init__(self,actions):self.actions=iter(actions);self.calls=0
    def decide(self,**kwargs):
        self.calls+=1;name,args=next(self.actions);return SimpleNamespace(tool=name,arguments=args)

def task(tmp_path,policy='requested_only'):
    e=Engine();p=tmp_path/'target.blend';e.initialize(None,p)
    return e,{'folder':str(tmp_path),'target':str(p),'baseline':str(p),'reference_image':None,
        'manifest':MANIFEST,'scope':'scene','views':[cameras.resolve({'mode':'existing','camera_id':'Camera'},MANIFEST)],
        'view_policy':policy,'max_views':3}

def test_requested_only_and_paired_cameras(tmp_path):
    e,t=task(tmp_path)
    b=Backend([('submit',{'status':'completed','summary':'Sufficient views','issues':[]})])
    s=Specialists(backend_factory=lambda *a:b);r=s.verify(t,e)
    assert r['status']=='completed' and b.calls==1
    assert len(e.renders)==4
    assert e.renders[0][1]==e.renders[1][1]
    assert e.renders[2][1]==e.renders[3][1]
    trace=read(tmp_path/'trace.json');assert trace['steps'][0]['tool']=='submit'

def test_verifier_can_explore_then_stop(tmp_path):
    e,t=task(tmp_path,'requested_plus_auto')
    b=Backend([('geometry_checks',{}),('render_view',{'view':{'mode':'existing','camera_id':'Camera'}}),
               ('submit',{'status':'completed','summary':'Checked extra view','issues':[]})])
    s=Specialists(backend_factory=lambda *a:b);r=s.verify(t,e)
    assert r['status']=='completed' and b.calls==3 and len(e.renders)==6

def test_repeated_bad_tool_calls_stop(tmp_path):
    b=Backend([('bad',{})]*8)
    r=ExploratoryLoop(b).run('test',{},[],{}, {'type':'object'},tmp_path)
    assert r['status']=='partial' and b.calls==1 and 'unavailable' in r['summary']

def test_invalid_evidence_rejected(tmp_path):
    e,t=task(tmp_path)
    b=Backend([('submit',{'status':'completed','summary':'x','issues':[{'description':'x','evidence_ids':['invented']}]})])
    with pytest.raises(ValueError,match='nonexistent'):Specialists(backend_factory=lambda *a:b).verify(t,e)

def test_orbit_coordinates_and_degenerate_exact():
    m={'objects':{'x':{'center':[0,0,0]}}}
    req=cameras.validate_requests([{'mode':'orbit','target_id':'x','azimuth':90,'elevation':0,'distance':2}])[0]
    c=cameras.resolve(req,m);assert c['position']==pytest.approx([0,2,0])
    with pytest.raises(ValueError):cameras.validate_requests([{'mode':'exact','position':[0,0,0],'look_at':[0,0,1]}])

def test_severity_and_unobserved_issues_not_closed():
    s={'version':1,'events':[],'issues':{'old':{'issue_id':'old','objects':['table'],'description':'x','status':'open','severity':'critical'}},'latest_verified':None}
    report={'status':'completed','verified_version':1,'scope':'local','targets':['chair'],'verification_id':'v','issues':[]}
    memory.apply_report(s,report)
    assert s['issues']['old']['status']=='open'
    assert memory.context(s,limit=0)['recommendations'][0]['issue_id']=='old'

def test_attention_reduces_repeated_repairs_without_hiding_critical():
    s={'version':2,'events':[{'action_id':1,'addresses_issue_ids':['repeated'],'diff':{}}],
       'issues':{name:{'issue_id':name,'objects':[],'status':'open','severity':severity,'confidence':.8}
                 for name,severity in [('repeated','minor'),('new','minor'),('critical','critical')]}}
    ordered=memory.context(s)['recommendations']
    assert [i['issue_id'] for i in ordered]==['critical','new','repeated']
