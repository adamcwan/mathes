"""Atomic edit/binding and recoverable post-actions; no paid providers."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import pytest
from native3d.service import SceneService
from native3d.observations import SceneObservations
from native3d.storage import read,write,digest
from native3d.server import build_server
from test_service import setup
from test_planned_handoff import ready,plan


def bindings(s):
    p=s.paths('run').root/'scratch/bindings.json';write(p,[{'instance_id':'chair','objects':['chair']}]);return str(p)


@pytest.fixture
def contact_probe(monkeypatch):
    calls=[]
    def probe(*args,**kwargs):
        calls.append(args)
        return {'status':'completed','assets':{},'pairs':[],'supports':[],'limitations':[]}
    monkeypatch.setattr('native3d.evidence_cache.mesh_probe',probe)
    return calls


def test_edit_bind_contacts_render_one_commit(setup,contact_probe):
    s,e,v=setup;path=bindings(s)
    r=s.execute_code('run','chair','build',0,'one',bindings_path=path,post_checks='contacts',render_view='official')
    assert r['ok'] and r['edit_status']=='committed' and r['after_version']==1
    assert r['post_actions']['status']=='completed' and e.calls==1 and len(e.renders)==1
    assert read(s.paths('run').state)['asset_bindings'][0]['instance_id']=='chair'
    assert len(read(s.paths('run').state)['events'])==1 and v.calls==0
    assert len(contact_probe)==1 and any(a['kind']=='image' for a in r['artifacts'])


def test_invalid_binding_never_commits_or_renders(setup):
    s,e,v=setup;path=bindings(s);write(Path(path),[{'instance_id':'chair','objects':['missing']}])
    before=digest(s.paths('run').scene)
    r=s.execute_code('run','chair','build',0,'bad',bindings_path=path,render_view='official')
    assert not r['ok'] and read(s.paths('run').state)['version']==0
    assert digest(s.paths('run').scene)==before and not e.renders
    assert not s.paths('run').checkpoint(1).exists()


def test_script_can_produce_binding_file_and_identical_retry_is_safe(setup,monkeypatch):
    s,e,v=setup;path=s.paths('run').root/'scratch/generated.json';original=e.execute
    def execute(*a,**kw):
        result=original(*a,**kw);write(path,[{'instance_id':'chair','objects':['chair']}]);return result
    monkeypatch.setattr(e,'execute',execute)
    for _ in range(2):
        r=s.execute_code('run','chair','build',0,'one',bindings_path=str(path),render_view='official')
        assert r['post_actions']['status']=='completed'
    assert e.calls==1 and len(e.renders)==1
    write(path,[{'instance_id':'changed','objects':['chair']}])
    with pytest.raises(ValueError,match='BINDINGS_CHANGED'):
        s.execute_code('run','chair','build',0,'one',bindings_path=str(path),render_view='official')


def test_render_retry_after_restart_never_replays_edit_or_completed_checks(setup,contact_probe,monkeypatch):
    s,e,v=setup;original=e.render;attempts=[]
    def render(*a,**kw):
        attempts.append(1)
        if len(attempts)==1:raise RuntimeError('render transient failure')
        return original(*a,**kw)
    monkeypatch.setattr(e,'render',render)
    r=s.execute_code('run','chair','build',0,'one',bindings_path=bindings(s),post_checks='contacts',render_view='official')
    oid=r['post_actions']['observation_id']
    assert r['ok'] and r['post_actions']['status']=='partial'
    assert r['post_actions']['checks']['status']=='completed' and not any(a['kind']=='image' for a in r['artifacts'])
    resumed=SceneService(s.runs_root,e,v)
    assert resumed.resume_scene_observation('run',oid)['post_actions']['status']=='partial'
    fixed=resumed.resume_scene_observation('run',oid,True)
    assert fixed['post_actions']['status']=='completed' and e.calls==1 and len(contact_probe)==1
    assert read(s.paths('run').state)['version']==1 and len(attempts)==2 and v.calls==0


def test_missing_official_camera_never_falls_back(setup):
    s,e,v=setup;p=s.paths('run');state=read(p.state)
    state['manifest']['active_camera']=None
    # Source manifest is inspected by the fake Blender engine after execution.
    write(p.checkpoint(0),state['manifest']);state['scene_sha256']=digest(p.checkpoint(0))
    state['versions']['0']['sha256']=state['scene_sha256'];write(p.scene,state['manifest']);s._save(p,state)
    r=s.execute_code('run','chair','build',0,'one',render_view='official')
    assert r['ok'] and r['post_actions']['render']['status']=='failed'
    assert 'OFFICIAL_CAMERA_REQUIRED' in r['post_actions']['render']['error'] and not e.renders


def test_concurrent_scene_update_preserves_frozen_render_and_marks_stale(setup,monkeypatch):
    s,e,v=setup;original=e.render
    def render(*a,**kw):
        s.execute_code('run','table','independent update',1,'two')
        return original(*a,**kw)
    monkeypatch.setattr(e,'render',render)
    r=s.execute_code('run','chair','build',0,'one',bindings_path=bindings(s),render_view='official')
    assert r['observed_version']==1 and r['current_version']==2 and r['stale']
    assert Path(e.renders[0][0])==s.paths('run').checkpoint(1)
    assert read(s.paths('run').state)['latest_full_verified'] is None and v.calls==0


def test_observation_retry_budget_is_bounded(setup,monkeypatch):
    s,e,v=setup;attempts=[]
    def fail(*a,**kw):attempts.append(1);raise RuntimeError('permanent')
    monkeypatch.setattr(e,'render',fail)
    r=s.execute_code('run','chair','build',0,'one',render_view='official');oid=r['post_actions']['observation_id']
    for _ in range(5):s.resume_scene_observation('run',oid,True)
    assert len(attempts)==3 and e.calls==1


def test_unmapped_changed_mesh_is_partial_not_a_clean_contact_result(setup):
    s,e,v=setup
    r=s.execute_code('run','chair','build',0,'one',post_checks='contacts')
    assert r['post_actions']['checks']['status']=='partial'
    assert r['post_actions']['checks']['unmapped_changed_objects']==['chair']
    assert r['ok'] and not r['post_actions']['visual_verification_run']


def test_await_reuses_post_import_checks_and_does_not_duplicate(ready,contact_probe):
    s,jobs,e=ready
    pid=s.set_build_plan('r',1,'plan',plan=plan())['build_plan']['plan_id']
    bid=s.create_asset_batch('r',idempotency_key='batch',plan_id=pid)['batch']['batch_id']
    jobs.items['J0']['status']='REVIEW_READY'
    r=s.await_asset_batch('r',bid,0,False,post_checks='contacts',render_view='official')
    assert r['batch']['handoff_status']=='imported' and r['post_actions']['status']=='completed'
    assert r['post_actions']['checks']['reused'] and len(contact_probe)==1
    again=s.await_asset_batch('r',bid,0,False,post_checks='contacts',render_view='official')
    assert again['post_actions']['observation_id']==r['post_actions']['observation_id']
    assert jobs.submissions==1 and jobs.accepts==1 and e.calls==1 and len(e.renders)==1
    assert len(contact_probe)==1


def test_pending_batch_never_observes_incomplete_scene(ready):
    s,jobs,e=ready;pid=s.set_build_plan('r',1,'plan',plan=plan())['build_plan']['plan_id']
    bid=s.create_asset_batch('r',idempotency_key='batch',plan_id=pid)['batch']['batch_id']
    r=s.await_asset_batch('r',bid,0,False,render_view='official')
    assert r['post_actions']['status']=='not_started' and not e.renders and e.calls==0


def test_mcp_combined_result_includes_image_without_file_pickup(setup,contact_probe):
    s,e,v=setup
    async def check():
        mcp=build_server(s);tools={x.name:x for x in await mcp.list_tools()}
        assert {'bindings_path','post_checks','render_view'}.issubset(tools['execute_code'].inputSchema['properties'])
        assert 'resume_scene_observation' in tools
        reply=await mcp.call_tool('execute_code',{'run_id':'run','code':'chair','intent':'build','based_on_version':0,
            'idempotency_key':'one','bindings_path':bindings(s),'post_checks':'contacts','render_view':'official'})
        card=json.loads(reply[0].text)
        assert card['edit_status']=='committed' and card['post_actions']['status']=='completed'
        assert any(b.type=='image' for b in reply) and 'base64' not in reply[0].text
    asyncio.run(check())
    events=[json.loads(line) for line in (s.runs_root/'_runtime/tool_calls.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(events)==1 and events[0]['tool']=='execute_code'
    assert all(k not in events[0] for k in ('code','bindings_path','arguments','data'))
