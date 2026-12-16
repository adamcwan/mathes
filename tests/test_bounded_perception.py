"""Offline bounded-agent behavior, real evidence adapters; no API/GPU calls."""
from copy import deepcopy
import sys
import threading
from pathlib import Path

import pytest
from PIL import Image

from native3d import perception_inventory_flow as flow
from native3d.brick_chain import complete, PlanError
from native3d.storage import read, write
from test_perception_inventory_flow import inventory, raw_fixture, load_launcher


def plan(mask='sam3', geometry='moge2', pose='off'):
    return {'providers':{'mask':mask,'geometry':geometry,'detector':'dino'},'pose':pose,
            'nodes':[{'id':'objects','brick':'get_visible_geometry','targets':['piano']},
                     {'id':'room','brick':'room_structure','targets':['ground']}]}


def test_completion_adds_only_required_typed_dependencies():
    a=complete(plan(),inventory(),flow.providers({}))
    b=complete(plan('sam2'),inventory(),flow.providers({}))
    assert not any(n['brick']=='get_bbox' for n in a['nodes'])
    assert sum(n['brick']=='get_bbox' for n in b['nodes'])==2
    assert sum(n['brick']=='get_point_map' for n in b['nodes'])==1
    seen=set()
    for n in b['nodes']:
        assert set(n['inputs'].values())<=seen
        seen.add(n['id'])
    assert any(r['recipe']=='locate' for r in b['requests'])
    mask_only={'nodes':[{'id':'mask','brick':'get_mask','targets':['piano']}], 'pose':'off'}
    c=complete(mask_only,inventory(),flow.providers({}))
    assert [r['recipe'] for r in c['requests']]==['segment']


@pytest.mark.parametrize('mutation',[
    lambda p:p['providers'].update(geometry='unavailable'),
    lambda p:p['nodes'][0].update(brick='execute_code'),
    lambda p:p['nodes'][0].update(targets=['invented']),
    lambda p:p['nodes'][0].update(inputs={'masks':'room'}),
    lambda p:p['nodes'][0].update(inputs={'bad_port':'room'}),
    lambda p:p.update(queries={'piano':'chair . table'}),
    lambda p:p['nodes'].append(deepcopy(p['nodes'][0])),
    lambda p:p['nodes'][1].update(targets=['piano']),
])
def test_invalid_plan_cannot_reach_executor(mutation):
    p=plan();mutation(p)
    with pytest.raises(PlanError): complete(p,inventory(),flow.providers({}))


def test_explicit_provider_and_pose_constraints_are_hard():
    with pytest.raises(PlanError,match='constraint'):
        complete(plan(),inventory(),flow.providers({}),{'geometry':'vggt'})
    with pytest.raises(PlanError,match='pose'):
        complete(plan(pose='required'),inventory(),flow.providers({}),pose_allowed=False)


def test_explicit_dependencies_share_canonical_queries_despite_target_order():
    inv=inventory();inv['nodes'].append({**inv['nodes'][0],'id':'piano2','query':'black piano'})
    p=plan('sam2');p['nodes']=[
        {'id':'box','brick':'get_bbox','targets':['piano2','piano']},
        {'id':'mask','brick':'get_mask','targets':['piano','piano2'],'inputs':{'boxes':'box'}}]
    chain=complete(p,inv,flow.providers({}))
    assert chain['requests'][0]['prompt']==chain['requests'][1]['prompt']


class OfflineRun:
    def __init__(self,tmp_path,*,revise=False,unknown=False,failed=False,invalid=False,always_revise=False):
        self.root=tmp_path;self.roles=[];self.executions=[];self.events=[]
        self.revise=revise;self.unknown=unknown;self.failed=failed;self.invalid=invalid;self.always_revise=always_revise
        self.barrier=threading.Barrier(3,timeout=10);self.started=threading.Event()
        self.ready={'startup_seconds':0};self.closed=False

    def start(self):self.events.append('warm');self.started.set()
    def close(self):self.closed=True
    def release_models(self):self.events.append('release')
    def run(self,requests):
        assert (self.root/'run/inventory_ready.json').is_file()
        assert not self.closed
        self.executions.append(deepcopy(requests));self.events.append('execute')
        if self.unknown:raise TimeoutError('unknown response outcome')
        provider=next((r['provider'] for r in requests if r['recipe']=='geometry'),'moge2')
        raw=raw_fixture(self.root/f'raw_{len(self.executions)}',provider)
        results=[]
        for r in requests:
            if r['recipe']=='segment':
                masks=raw['results'][2]['shell_masks'] if 'ground' in r['prompt'] else raw['results'][0]['masks']
                value={'masks':masks}
            elif r['recipe']=='locate':value={'boxes':[]}
            elif r['recipe']=='room_structure':value=deepcopy(raw['results'][2])
            else:value=deepcopy(raw['results'][1])
            value.update(request_id=r['request_id'],recipe=r['recipe'],status='completed')
            if self.failed and len(self.executions)==1 and r['recipe']=='segment':value.update(status='failed',error='mask failed')
            results.append(value)
        return {'packet':{'results':results},'transport':{'cache_hit':False},'new_model_nodes':[]}

    def call(self,cfg,role,prompt,packet,images,out,**kwargs):
        self.roles.append(role)
        write(Path(out)/'telemetry.json',{'role':role,'usage':{'input_tokens':3,'output_tokens':2}})
        if role=='inventory':
            assert self.started.wait(2)
            assert 'brick_cards' in packet
            return {**inventory(),'chain_plan':{'nodes':[]} if self.invalid else plan()}
        if role=='plan_revise':return {'chain_plan':plan()}
        assert self.events[-1]=='release' or role!='spatial'
        if role in ('assets','fronts') or (role=='spatial' and self.roles.count('spatial')==1):self.barrier.wait()
        if role=='assets':return {'assets':{'piano':'piano','ground':'ground'}}
        if role=='fronts':return {'fronts':{'piano':{'alignment':'uncertain','target_id':None,'cue':'unknown'}}}
        assert role=='spatial'
        ids=[r['request_id'] for r in packet['chain_result']]
        again=self.always_revise or (self.revise and self.roles.count('spatial')==1)
        assessment={'decision':'revise' if again else 'accept','reason':'Observed mask needs box prompt' if again else 'Evidence checked',
                    'evidence_ids':ids}
        if again:assessment['plan']=plan('sam2','vggt')
        return {'scene_graph':[['piano','on','ground']],
                'layout':{'piano':{'position_xyz':[0,0,0],'size_wdh':[1,1,1],'front_xy':[0,1]},'ground':None},
                'layout_sources':{'piano':'geometry_assisted'},'chain_review':assessment}

    def invoke(self,**kw):
        image=self.root/'image.png';Image.new('RGB',(64,64)).save(image)
        return flow.run_pipeline(image,self.root/'run',{'perception':{'model':'offline','reasoning_effort':'high'},'verification':{}},
            planning_mode='bounded',with_sam=kw.pop('with_sam',False),worker_factory=lambda *a:self,call=self.call,**kw)


def test_normal_path_keeps_four_calls_overlap_and_read_only_outputs(tmp_path):
    run=OfflineRun(tmp_path);receipt=run.invoke()
    assert receipt['status']=='completed' and receipt['chain_attempts']==1
    assert sorted(run.roles)==['assets','fronts','inventory','spatial']
    assert receipt['api_calls']==4 and receipt['usage']['input_tokens']==12
    assert run.closed and run.events==['warm','execute','release']
    assert set(read(tmp_path/'run/perception.json'))=={'assets','scene_graph','layout'}
    assert read(tmp_path/'run/perception_evidence.json')['review']['decision']=='accept'
    assert not list(tmp_path.rglob('*.blend'))


def test_model_revision_changes_actual_provider_graph_and_reuses_semantic_roles(tmp_path):
    run=OfflineRun(tmp_path,revise=True,failed=True);receipt=run.invoke()
    assert receipt['status']=='completed' and receipt['chain_attempts']==2
    assert len(run.executions)==2
    assert not any(r['recipe']=='locate' for r in run.executions[0])
    assert any(r['recipe']=='locate' for r in run.executions[1])
    assert next(r for r in run.executions[1] if r['recipe']=='geometry')['provider']=='vggt'
    assert run.roles.count('inventory')==run.roles.count('assets')==run.roles.count('fronts')==1
    assert run.roles.count('spatial')==2
    evidence=read(tmp_path/'run/perception_evidence.json')
    assert evidence['providers']['geometry']=='vggt'
    assert evidence['raw_measurements_ref'].endswith('attempt_2\\measurements.json')
    assert (tmp_path/'run/chain/attempt_1/review.json').is_file()


def test_budget_returns_partial_instead_of_unbounded_retry(tmp_path):
    run=OfflineRun(tmp_path,always_revise=True);receipt=run.invoke()
    assert receipt['status']=='partial' and len(run.executions)==2
    assert read(tmp_path/'run/perception_evidence.json')['review']['budget_exhausted']


def test_unknown_worker_outcome_is_never_replayed(tmp_path):
    run=OfflineRun(tmp_path,unknown=True,always_revise=True);receipt=run.invoke()
    assert receipt['status']=='partial' and len(run.executions)==1
    assert read(tmp_path/'run/perception_evidence.json')['review']['execution_incomplete']


def test_failed_brick_cannot_be_certified_by_model_accept(tmp_path):
    run=OfflineRun(tmp_path,failed=True);receipt=run.invoke()
    assert receipt['status']=='partial' and len(run.executions)==1


def test_completion_failure_can_be_revised_without_executing_invalid_chain(tmp_path):
    run=OfflineRun(tmp_path,invalid=True);receipt=run.invoke()
    assert receipt['chain_attempts']==2 and len(run.executions)==1
    assert run.roles.count('plan_revise')==1




def test_existing_result_cannot_be_collected_as_a_different_planning_mode(tmp_path,monkeypatch):
    launcher=load_launcher()
    write(tmp_path/'reference/receipt.json',{'protocol':flow.PROTOCOL,'status':'completed'})
    monkeypatch.setattr(sys,'argv',['launcher','--image','unused','--out',str(tmp_path),'--planning-mode','bounded'])
    with pytest.raises(RuntimeError,match='planning mode'):launcher.main()


@pytest.mark.parametrize('policy',['optional','required'])
def test_fresh_pose_review_and_core_milestone_are_honest(tmp_path,monkeypatch,policy):
    import time
    from native3d import perception_fixed_flow as base
    run=OfflineRun(tmp_path);original=run.call;observed=[]
    def call(cfg,role,prompt,packet,images,out,**kw):
        if role=='pose_review':
            assert policy=='required'
            assert not (tmp_path/'run/core_ready.json').exists()
            assert observed==['pose_complete']
            run.roles.append(role)
            return {'decision':'accept','reason':'Fresh pose checked against reference'}
        value=original(cfg,role,prompt,packet,images,out,**kw)
        if role=='inventory':value['chain_plan']['pose']=policy
        return value
    def prepare(*a):
        if policy=='optional':
            until=time.monotonic()+5
            while not (tmp_path/'run/core_ready.json').exists():
                assert time.monotonic()<until
                time.sleep(.01)
        observed.append('pose_complete');return {'status':'ready'}
    run.call=call
    monkeypatch.setattr(base,'prepare_bound_sidecar',prepare)
    monkeypatch.setattr(flow,'pose_delivery',lambda *a: (None,{'status':'ready','nodes':[]}))
    receipt=run.invoke(with_sam=True)
    assert receipt['status']=='completed'
    evidence=read(tmp_path/'run/perception_evidence.json')
    assert not evidence['layout_received_fresh_sam3d']
    assert evidence['pose_review']['decision']==('accept' if policy=='required' else 'not_reviewed')
    assert ('pose_review' in run.roles)==(policy=='required')


@pytest.mark.parametrize('status',['pending','unknown'])
def test_explicit_nonterminal_node_status_never_authorizes_revision(tmp_path,status):
    run=OfflineRun(tmp_path,always_revise=True);execute=run.run
    def pending(requests):
        result=execute(requests)
        result['packet']['results'][0]['status']=status
        return result
    run.run=pending
    assert run.invoke()['status']=='partial'
    assert len(run.executions)==1


def test_missing_worker_rows_are_unknown_not_success(tmp_path):
    run=OfflineRun(tmp_path);execute=run.run
    def truncated(requests):
        result=execute(requests);result['packet']['results'].pop();return result
    run.run=truncated
    assert run.invoke()['status']=='partial'
    assert len(run.executions)==1


def test_unknown_api_review_is_not_reissued(tmp_path):
    run=OfflineRun(tmp_path);original=run.call
    def call(cfg,role,prompt,packet,images,out,**kw):
        value=original(cfg,role,prompt,packet,images,out,**kw)
        if role=='spatial':raise TimeoutError('Unknown API response')
        return value
    run.call=call
    assert run.invoke()['status']=='partial'
    assert run.roles.count('spatial')==1 and len(run.executions)==1
