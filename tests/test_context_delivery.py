"""Public-boundary compaction: retained facts, recoverability and independent clients."""
import asyncio
import json
from pathlib import Path
from PIL import Image
from native3d.delivery import project,DeliverySession,REVISION
from native3d.server import content,build_server
from native3d.storage import read,write
from test_native_tasks import native
from test_planned_handoff import ready
from test_planned_handoff import plan


def batch(ready):
    service, jobs, engine = ready
    pid = service.set_build_plan('r', 1, 'plan', plan=plan(True))['build_plan']['plan_id']
    result = service.create_asset_batch('r', idempotency_key='one', plan_id=pid)
    return service, jobs, engine, result['batch']['batch_id']


def test_mutations_never_reinject_memory_or_source(tmp_path):
    raw={'ok':True,'run_root':str(tmp_path),'after_version':2,
         'context':{'current_version':2,'recommendations':[{'description':'old'}]*80,'builder_history':['history']*400},
         'stdout':'debug'*5000,'code':'bpy'*8000,'diff':{'changed':[str(i) for i in range(400)]}}
    card=project(raw,operation='execute_code')
    assert 'recommendations' not in card['context'] and 'code' not in card and 'stdout' not in card
    assert card['diff_counts']['changed']==400 and len(card['changed_objects']['changed'])==6
    assert read(Path(card['full_receipt_path']))==raw
    assert project(raw,'full',operation='execute_code')==raw
    assert card['projection_revision']==REVISION


def test_perception_card_has_graph_without_full_inventory(tmp_path):
    raw={'run_root':str(tmp_path),'ok':True,'submission_accepted':True,'task_status':'submitted',
         'graph_path':str(tmp_path/'report.json'),'result':{'inventory_index':[{'instance_id':str(i)} for i in range(1000)],
          'refinement_review':{'selection':'original','reason':'explanation'*5000},'uncertainties':['identity uncertain']}}
    card=project(raw,operation='submit_perception')
    assert card['result']['inventory_count']==1000 and 'inventory_index' not in card['result']
    assert card['result']['refinement_review']['selection']=='original' and card['graph_path']==raw['graph_path']
    assert len(json.dumps(card))<2500


def test_critical_recommendations_are_never_silently_capped(tmp_path):
    issues=[{'issue_id':str(i),'severity':'critical','description':'error','objects':['asset']} for i in range(500)]
    raw={'run_root':str(tmp_path),'ok':True,'report':{'issues':issues,'branches':{}},'context':{'recommendations':issues}}
    card=project(raw,operation='submit_verification')
    assert len(card['context']['recommendations'])==500 and card['report']['critical_count']==500
    assert card['collections']['/report/issues']['total']==500
    assert read(Path(card['full_receipt_path']))['report']['issues']==issues
    assert {i['issue_id'] for i in card['context']['recommendations']}=={str(i) for i in range(500)}


def test_batch_review_exceptions_are_not_unbounded(tmp_path):
    raw={'run_root':str(tmp_path),'batch':{'batch_id':'B1','handoff_status':'blocked','items':[
        {'job_id':str(i),'review_required':True,'history':['huge']*1000} for i in range(80)]}}
    card=project(raw,operation='await_asset_batch')
    assert len(card['batch']['exceptions'])==3 and card['batch']['exception_count']==80
    assert card['collections']['/batch/items']['total']==80


def test_failed_handoff_explains_retained_candidate_recovery(tmp_path):
    raw={'run_root':str(tmp_path),'batch':{'batch_id':'B','handoff_status':'blocked',
          'import_result':{'ok':False,'error':'E_LAYOUT_CHANGED','scene_unchanged':True},
          'decision_required':[{'job_id':str(i),'reason':'review'} for i in range(80)]}}
    card=project(raw,operation='await_asset_batch')
    assert card['batch']['import_result']['error']=='E_LAYOUT_CHANGED'
    assert len(card['batch']['decision_required'])==3 and card['batch']['decision_required_count']==80


def test_images_dedup_only_after_delivery_and_explicit_replay(tmp_path):
    path=tmp_path/'a.png';Image.new('RGB',(8,8),'red').save(path)
    raw={'artifacts':[{'path':str(path),'kind':'image','artifact_id':'a','scene_version':1}]}
    session=DeliverySession()
    assert not any(x.type=='image' for x in content(raw,session=session,include_images=False))
    assert any(x.type=='image' for x in content(raw,session=session))
    assert not any(x.type=='image' for x in content(raw,session=session))
    assert any(x.type=='image' for x in content(raw,session=session,force_images=True))
    assert any(x.type=='image' for x in content(raw,session=DeliverySession()))
    Image.new('RGB',(8,8),'blue').save(path)
    assert any(x.type=='image' for x in content(raw,session=session))
    assert 'base64' not in content(raw,session=session)[0].text


def test_context_cursor_is_owned_by_caller_and_invalidation_is_real(native):
    service,_=native
    first=service.get_context('case');rev=first['context_revision']
    assert service.get_context('case',known_revision=rev)['unchanged']
    assert not service.get_context('case')['unchanged']
    service.execute_code('case','table','build',0,'table')
    assert not service.get_context('case',known_revision=rev)['unchanged']
    resumed=type(service)(service.runs_root,service.engine,service.specialists)
    assert resumed.get_context('case')['context']['current_version']==1


def test_mcp_receipt_paging_and_explicit_full_context(native):
    service,_=native;root=service.paths('case').root
    rows=[{'issue_id':str(i),'severity':'critical'} for i in range(55)]
    card=project({'ok':True,'run_root':str(root),'unresolved_issues':rows},operation='finish')
    async def check():
        mcp=build_server(service)
        reply=await mcp.call_tool('read_artifact',{'run_id':'case','artifact_id':card['full_receipt_artifact_id'],
            'json_pointer':'/unresolved_issues','item_offset':20,'item_limit':20})
        page=json.loads(reply[0].text)
        assert page['item_count']==55 and page['next_item_offset']==40
        assert json.loads(page['text'])[0]['issue_id']=='20'
        bad=await mcp.call_tool('read_artifact',{'run_id':'case','artifact_id':'../../secret'})
        assert not json.loads(bad[0].text)['ok']
        full=await mcp.call_tool('get_context',{'run_id':'case','result_detail':'full'})
        assert 'builder_history' in json.loads(full[0].text)['context']
    asyncio.run(check())


def test_targeted_context_does_not_bypass_summary(native):
    service,_=native;service.execute_code('case','table','build',0,'table')
    async def check():
        reply=await build_server(service).call_tool('get_context',{'run_id':'case','targets':['table']})
        card=json.loads(reply[0].text)
        assert card['projection_revision']==REVISION
        assert card['retrieval_scope']['targets']==['table']
        assert not card.get('graph_is_complete')
    asyncio.run(check())


def test_resume_packet_does_not_embed_complete_recommendations(native):
    service,_=native
    service.execute_code('case','table','build',0,'table')
    packet=read(service.paths('case').root/'state/resume_packet.json')
    assert packet['schema_version']==3 and packet['phase']=='build'
    assert packet['host_context_compaction']=='not_managed_by_mcp'
    assert 'recommendations' not in packet and packet['key_decisions']
    assert Path(packet['paths']['builder_memory']).is_file()


def test_error_has_lossless_external_recovery(tmp_path):
    raw={'ok':False,'run_root':str(tmp_path),'error':'failure '*1000,'stdout':'log'*5000}
    card=project(raw,operation='execute_code')
    assert len(card['error'])==1200 and card['error_excerpt'] and 'stdout' not in card
    assert read(Path(card['full_receipt_path']))==raw


def test_creator_and_export_outcomes_remain_usable(tmp_path):
    raw={'run_root':str(tmp_path),'ok':True,'results':[{'ok':True,'data':{'job_id':'J1','status':'QUEUED'}}],
         'artifacts':[{'kind':'export','path':str(tmp_path/'scene.blend'),'artifact_id':'scene'}]}
    card=project(raw,operation='create_asset')
    assert card['results'][0]['data']['job_id']=='J1'
    assert card['artifacts'][0]['path'].endswith('scene.blend')


def test_targeted_methods_and_more_than_three_requested_recommendations(tmp_path):
    rows=[{'issue_id':str(i),'severity':'major','measurement':{'gap_m':.01},
        'prior_methods':[{'intent':'raise 1cm','ok':True,'debug':'noisy'}]} for i in range(12)]
    raw={'run_root':str(tmp_path),'requested_recommendation_limit':10,'retrieval_scope':{'targets':['table']},
         'context':{'recommendations':rows}}
    card=project(raw,operation='get_context')
    assert len(card['context']['recommendations'])==10
    assert card['context']['recommendations'][0]['prior_methods'][0]=={'intent':'raise 1cm','ok':True}
    assert card['context']['recommendations'][0]['measurement']=={'gap_m':.01}


def test_parent_handoff_from_cards_without_loading_sources_or_full_graph(ready):
    service,jobs,engine,bid=batch(ready)
    jobs.items['J0']['status']='REVIEW_READY'
    raw=service.await_asset_batch('r',bid,0,False)
    card=project(raw,operation='await_asset_batch')
    assert card['batch']['handoff_status']=='imported'
    assert card['batch']['qualified_import_complete'] and card['context']['current_version']==1
    assert card['batch']['import_result']['ok'] and jobs.submissions==1
    receipt=read(Path(card['full_receipt_path']))
    assert receipt['batch']['batch_id']==bid
    # Reinitialization finds authoritative scene/plan and external memories.
    resumed=project(service.initialize('r'),operation='initialize')
    assert resumed['resumed'] and resumed['context']['current_version']==1
    assert 'goal' in resumed and resumed['resume_packet_path']
