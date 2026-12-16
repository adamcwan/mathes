import copy
import json
from pathlib import Path
import pytest
from native3d.service import SceneService
from native3d.storage import read,write

CAM={'mode':'exact','position':[4,-4,3],'look_at':[0,0,0],'up':[0,0,1],'projection':'perspective','lens_mm':50,'ortho_scale':5}
MANIFEST={'objects':{},'cameras':{'Camera':CAM},'active_camera':'Camera'}

class Engine:
    def __init__(self):self.calls=0;self.renders=[]
    def initialize(self,source,target):
        target.parent.mkdir(parents=True,exist_ok=True);write(target,MANIFEST);return copy.deepcopy(MANIFEST)
    def execute(self,source,target,code,timeout=300):
        self.calls+=1
        if code=='fail':raise RuntimeError('unique execution error')
        m=read(source)
        m['objects'][code]={'type':'MESH','visible':True,'center':[0,0,0],'bbox_min':[-1,-1,-1],'bbox_max':[1,1,1]}
        write(target,m);return m
    def inspect(self,source):return read(source)
    def render(self,source,target,camera,resolution=512):
        from PIL import Image
        Image.new('RGB',(8,8)).save(target);self.renders.append((str(source),copy.deepcopy(camera)));return str(target)

class Verifier:
    def __init__(self):self.calls=0;self.callback=None;self.last_task=None
    def verify(self,task,engine):
        self.calls+=1;self.last_task=task
        if self.callback:self.callback()
        return {'status':'completed','summary':'Checked','issues':[{'issue_id':'I1','description':'Overlap','objects':['chair'],'severity':'major','evidence_ids':['E1']}],
                'evidence':[{'evidence_id':'E1','description':'mock observation'}]}

@pytest.fixture
def setup(tmp_path):
    engine=Engine();v=Verifier();s=SceneService(tmp_path,engine,v);s.initialize('run','test')
    return s,engine,v

def edit(s,code='chair',version=0,key='edit'):
    return s.execute_code('run',code,'Fix layout',version,key,['I1'])

def test_multiple_edits_never_verify_and_finish_requires_explicit(setup):
    s,e,v=setup;edit(s);edit(s,'table',1,'two')
    assert v.calls==0
    assert not s.finish('run','done')['ok']
    r=s.verify_scene('run',2)
    assert r['ok'] and v.calls==1
    assert r['report']['evaluated_action_ids']==[1,2]
    assert r['report']['compare_version'] is None
    assert s.finish('run','done')['unresolved_issues'][0]['issue_id']=='I1'

def test_failed_edit_records_error_and_does_not_create_objects(setup):
    s,e,v=setup;r=edit(s,'fail')
    assert not r['ok'];assert 'unique execution error' in json.dumps(s.get_context('run'))
    assert s.get_context('run')['scene_manifest']['objects']=={}
    assert v.calls==0

def test_idempotency_and_version_conflict(setup):
    s,e,v=setup;a=edit(s);b=edit(s)
    assert a==b and e.calls==1
    with pytest.raises(ValueError,match='different arguments'):edit(s,'other')
    with pytest.raises(ValueError,match='STALE'):edit(s,'other',0,'new')

def test_stale_verification_cannot_mark_new_version_verified(setup):
    s,e,v=setup;edit(s)
    second=SceneService(s.runs_root,e,v)
    v.callback=lambda:edit(second,'table',1,'parallel')
    r=s.verify_scene('run',1)
    assert r['report']['stale'] and r['report']['current_version']==2
    state=read(s.paths('run').state)
    assert not state['issues'] and state['latest_verified'] is None
    assert not s.finish('run','done')['ok']

def test_verifier_error_does_not_rollback(setup):
    s,e,v=setup;edit(s)
    def fail():raise TimeoutError('slow verifier')
    v.callback=fail;r=s.verify_scene('run',1)
    assert not r['ok'];assert s.get_context('run')['context']['current_version']==1
    assert 'chair' in s.get_context('run')['scene_manifest']['objects']

def test_rollback_preserves_method_history_and_needs_reverify(setup):
    s,e,v=setup;edit(s);s.verify_scene('run',1)
    s.rollback('run',0,1,'rollback','try a different approach')
    state=read(s.paths('run').state)
    assert state['version']==2 and state['issues']['I1']['status']=='needs_review'
    assert state['events'][0]['addresses_issue_ids']==['I1']
    assert not s.finish('run','done')['ok']

def test_resume_and_external_change(setup):
    s,e,v=setup;edit(s)
    s=SceneService(s.runs_root,e,v);assert s.initialize('run')['resumed']
    p=s.paths('run');m=read(p.scene);m['objects']['external']=m['objects']['chair'];write(p.scene,m)
    with pytest.raises(ValueError,match='EXTERNAL'):s.get_context('run')
    r=s.sync_scene('run',1,'sync');assert r['context']['current_version']==2
    assert 'external' in s.get_context('run')['scene_manifest']['objects']

def test_local_verification_does_not_authorize_finish(setup):
    s,e,v=setup;edit(s);s.verify_scene('run',1,scope='local',targets=['chair'])
    assert not s.finish('run','done')['ok']

def test_requested_cameras_validated_before_model_call(setup):
    s,e,v=setup
    with pytest.raises(ValueError,match='Unknown camera'):
        s.verify_scene('run',0,views=[{'mode':'existing','camera_id':'missing'}])
    with pytest.raises(ValueError,match='exceed'):
        s.verify_scene('run',0,views=[{'mode':'existing','camera_id':'Camera'}]*4)
    assert v.calls==0

def test_crash_between_state_and_scene_copy_recovers(setup):
    s,e,v=setup;edit(s);p=s.paths('run')
    p.scene.write_bytes(p.checkpoint(0).read_bytes());write(p.root/'state/pending.json',{'before':0,'after':1})
    assert s.initialize('run')['context']['current_version']==1
    assert p.scene.read_bytes()==p.checkpoint(1).read_bytes()

def test_basic_memory_still_has_latest_error(setup):
    s,e,v=setup;edit(s,'fail')
    basic=SceneService(s.runs_root,e,v,memory_mode='basic').get_context('run')['context']
    assert basic['builder_history']==[] and 'unique execution error' in basic['latest_result']['error']
