"""Offline protocol, evidence and real Blender checks for the opt-in experts."""
import os
from pathlib import Path
import socket
from types import SimpleNamespace as NS
import time
from unittest.mock import Mock
import itertools

import pytest
from PIL import Image,ImageDraw

from native3d import creator_routes as c, verifier_routes as v, perception_routes as p
from native3d.chain_plan import InvalidRoute,compile_steps,Decision
from native3d.storage import read,write,digest
from native3d.specialists import legacy_imports,Assessment
from native3d import parallel_verifier as parallel

legacy_imports()
BLENDER=os.environ.get('NATIVE3D_TEST_BLENDER')
real=pytest.mark.skipif(not BLENDER, reason='opt in to local Blender')
ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    original=socket.socket.connect
    def blocked(sock,address):
        # Windows asyncio creates its wakeup pair over loopback.
        if address[0] in ('127.0.0.1','::1'):
            return original(sock,address)
        pytest.fail('external requests forbidden in chain fixtures')
    monkeypatch.setattr(socket.socket,'connect',blocked)


def test_constraints_and_late_decision():
    with pytest.raises(InvalidRoute):compile_steps(['a'],dict(a=['b'],b=['a']))
    with pytest.raises(InvalidRoute):compile_steps(['a'],dict(a=['b']),forbidden=['b'])
    assert Decision(lambda: time.sleep(.05)).consume(0)[1]['status']=='timeout'
    with pytest.raises(InvalidRoute):p._validate({'mask':'sam3','detector':'dino'}, {})
    with pytest.raises(InvalidRoute):p._validate({'mask':'sam3'},{'mask':'sam2'})


def image(path):
    im=Image.new('RGBA',(256,256),(0,0,0,0))
    ImageDraw.Draw(im).ellipse((55,55,205,205), fill='green')
    im.save(path)
    im.getchannel('A').save(path.with_name('mask.png'))
    return str(path)


@pytest.mark.parametrize('detector,mask',[('dino','sam2'),('yolo_world','sam2'),('vlm_detect','sam3')])
def test_measured_boxes_and_unique_masks(tmp_path, detector, mask):
    boxes=[[.08,.12,.4,.87],[.58,.12,.88,.87]]
    nodes=[dict(id=str(i),query='chair',bbox_xyxy=b) for i,b in enumerate(boxes)]
    candidates=[dict(bbox_xyxy=[x+.01 for x in b],label='chair',mask_path=image(tmp_path/f'{i}.png'))
                for i,b in enumerate(boxes)]
    def batch(tag,req):
        if tag=='stage2_locate':
            assert req[0]['provider']==detector
            return [dict(status='completed',boxes=candidates[::-1]+candidates)]
        if mask=='sam2':
            assert req[0]['targets'][0]['bbox_xyxy']==candidates[0]['bbox_xyxy']
            return [dict(status='completed',masks=[dict(m,instance_id=str(i)) for i,m in enumerate(candidates)])]
        assert 'targets' not in req[0]
        return [dict(status='completed',masks=candidates[::-1])]
    trace=dict(executed=[],skipped=[])
    result=p.foreground(nodes,dict(detector=detector,mask=mask),trace,batch)
    assert result=={str(i):r['mask_path'] for i,r in enumerate(candidates)}
    assert not trace['degraded']


def test_plan_schedules_only_one_llm(tmp_path):
    ref=Path(image(tmp_path/'x.png'))
    call=Mock(return_value=dict(geometry='vggt',detector='vlm_detect',mask='sam2'))
    opts=dict(selection='auto',available=dict(geometry=['moge2','vggt']),wait_seconds=1)
    selected,_,route=p.plan_for(ref,{},opts,{},tmp_path,None,call,Mock(),lambda:9)
    assert selected['geometry']=='vggt' and route['source']=='model'
    assert call.call_count==1 and call.call_args.kwargs['effort']=='high'
    opts['available']={}
    selected,_,route=p.plan_for(ref,{},opts,{},tmp_path,None,call,Mock(),lambda:9)
    assert selected==p.DEFAULT and call.call_count==1


def spec(tmp_path,mode=None,provider=None,idx=0):
    ref=image(tmp_path/'input.png')
    item=dict(asset_id=f'asset_{idx}',idempotency_key=str(idx),description='green ball',
              reference_image_uri=ref)
    if mode:
        req=dict(input_mode=mode,mesh_provider=provider or 'hunyuan3d')
        if mode=='refine_mask':req['mask_path']=str(tmp_path/'mask.png')
        item.update(creator_route=req)
    return item


def config(mode='explicit'):
    return dict(harness_protocol='native_assisted_build_v1',perception={},
                generation={k:dict(enabled=True) for k in ['hunyuan3d','trellis','image']},
                expert_chains=dict(creator=dict(enabled=True,selection=mode,wait_seconds=1),
                                   verifier=dict(enabled=True,selection=mode,wait_seconds=1)),
                verification=dict(pipeline='parallel_v1'))


def test_conditioning_guards_and_hash(tmp_path):
    item=spec(tmp_path,'direct')
    assert c.choices(item,config())[0]==[['direct','hunyuan3d']]
    item['creator_route']['refine']=True
    with pytest.raises(InvalidRoute):c.choices(item,config())
    item=spec(tmp_path,'text','trellis')
    with pytest.raises(InvalidRoute):c.choices(item,config())
    item=spec(tmp_path,'refine_mask')
    Image.new('L',(70,90)).save(tmp_path/'mask.png')
    with pytest.raises(InvalidRoute):c.choices(item,config())
    item=spec(tmp_path,'direct')
    Image.new('RGB',(256,256),'grey').save(item['reference_image_uri'])
    with pytest.raises(InvalidRoute):c.choices(item,config())
    assert c.choices({**item,'creator_route':{}},config())[0][0][0]=='clean'


def test_mixed_batch_reservation_and_replay(tmp_path,monkeypatch):
    from native3d.asset_batches import AssetBatches
    sent=[]
    def submit(paths,items,engine):
        sent.extend(items)
        return [dict(ok=True,data=dict(job_id='job_'+i['idempotency_key'])) for i in items]
    data=NS(store=None)
    specialists=NS(config=config('auto'),creator=lambda *a:data,create=submit,_pump=Mock())
    paths=NS(root=tmp_path,lock=tmp_path/'state.lock')
    service=NS(specialists=specialists,paths=lambda run:paths,engine=None,
               _load=lambda p:dict(version=1),_check_scene=Mock())
    batches=AssetBatches(service)
    items=[spec(tmp_path,idx=i) for i in range(8)]
    items[0]=spec(tmp_path,'direct','trellis')
    items[1].update(repair_of='old')
    planner=Mock(return_value=dict(choices=[[3,'direct','trellis'],[4,'direct','unknown']]))
    monkeypatch.setattr(c,'suggest',planner)
    receipt=batches.create('run',items,'batch')
    assert receipt['accepted_prototype_count']==8
    assert sent[0]['_creator_plan']['source']=='explicit' and sent[1]['_creator_plan'] is None
    assert sent[2]['_creator_plan']['resolved']['mesh_provider']=='trellis'
    assert sent[3]['_creator_plan']['source']=='recommended_fallback'
    batches.create('run',items,'batch')
    assert len(sent)==8 and planner.call_count==1
    with pytest.raises(ValueError):
        batches.create('run',items[:-1],'batch')


def test_verifier_policy_is_run_local(tmp_path,monkeypatch):
    call=Mock(return_value=dict(initial=v.FULL,final=v.FULL,appearance=['visual'],
                               layout=['geometry3d','semantic'],contact=['physics']))
    monkeypatch.setattr(v,'suggest',call)
    cfg=config('auto')
    assert v.begin(tmp_path,cfg,None)([],False)[0]==list(v.FULL)
    assert v.begin(tmp_path,cfg,None)([dict(intent='material collision')],True)[0]==['physics','visual']
    assert v.begin(tmp_path,cfg,None)([dict(intent='unknown')],True)[0]==list(v.FULL)
    assert v.begin(tmp_path,cfg,['collision'])([],False)[0]==['collision']
    assert call.call_count==1
    with pytest.raises(InvalidRoute):v.normalize([])
    with pytest.raises(InvalidRoute):v.normalize(['unknown'])


@pytest.mark.parametrize('checks',[list(c) for i in range(1,5) for c in itertools.combinations(v.FULL,i)])
def test_verifier_subsets(checks):
    resolved=v.compile_scope(checks,{})['resolved']
    assert ('render' in resolved['steps'])==('visual' in checks)
    assert resolved['facts']['collision']==('physics' in checks)
    assert resolved['facts']['support']==('physics' in checks)
    assert resolved['diagnostic']==(set(checks)!=set(v.FULL))


def test_partial_does_not_commit_history(tmp_path):
    scene=tmp_path/'current.blend'
    scene.write_bytes(b'scene')
    state=dict(version=7,scene_sha256=digest(scene),reports=['full'],latest_verified=6,
               latest_full_verified=6,compact_verifier=dict(attempts=['unreviewed']))
    service=NS(_load=lambda p:state,_card=lambda p,s,**kw:kw,_save=Mock())
    paths=NS(scene=scene,lock=tmp_path/'state.lock')
    result=v.commit(service,paths,dict(verified_version=7,status='completed'),{},tmp_path)
    assert result['report']['coverage_status']=='partial' and state['reports']==['full']
    assert state['latest_full_verified']==6 and state['compact_verifier']['attempts']==['unreviewed']
    service._save.assert_not_called()


@real
def test_blender_physics_subsets(tmp_path,monkeypatch):
    from native3d.blender import BlenderEngine
    from native3d.evidence_cache import mesh_probe
    engine=BlenderEngine(BLENDER)
    src=tmp_path/'fixture.blend'
    engine._run(None,tmp_path/'create',"""
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
for name,loc,scale in [('floor',(0,0,-.1),(5,5,.2)),('box',(0,0,.8),(1,1,1)),('other',(.38,.25,.81),(1,1,1))]:
    bpy.ops.mesh.primitive_cube_add(size=1,location=loc)
    obj=bpy.context.object;obj.name=name;obj.scale=scale
bpy.ops.object.camera_add(location=(3,-6,3));bpy.context.scene.camera=bpy.context.object
bpy.ops.wm.save_as_mainfile(filepath=spec['path'])
""",dict(path=str(src)))
    bindings=[dict(instance_id=k,objects=[k]) for k in ('box','floor','other')]
    graph=dict(inventory=[dict(instance_id=b['instance_id'],label=b['instance_id']) for b in bindings],
               relations=[dict(subject='box',relation='on',target='floor')])
    full=mesh_probe(engine,src,tmp_path/'probe',bindings,graph,{},tmp_path/'state/probe_cache')
    assert full['pairs'] and full['supports']
    monkeypatch.setattr(parallel,'official_image',Mock(side_effect=AssertionError('numeric only')))
    for name in ('collision','floating','semantic','physics'):
        route=v.compile_scope([name],graph)
        folder=tmp_path/name
        task=dict(verification_route=route,folder=str(folder),target=str(src),run_root=str(tmp_path),
                  target_graph=graph,manifest={},asset_bindings=bindings,reference_image=image(tmp_path/'ref.png'))
        result=Assessment.model_validate(parallel.verify(NS(config=config()),task,engine))
        assert result.coverage_status=='partial'
        assert all(r.get('status')!='failed' for r in result.branches.values()),result.branches
        probe=read(folder/'mesh_probe.json')
        if name=='collision':
            assert probe['pairs']==full['pairs'] and not probe['supports']
        if name=='floating':
            assert not probe['pairs'] and probe['supports']==full['supports']
            assert probe['support_stability']['measurements']==full['support_stability']['measurements']
        if name=='semantic':
            assert probe['supports'] and not probe['pairs']
        assert not probe['cache']['hit']
    parallel.official_image.assert_not_called()


@real
@pytest.mark.parametrize('mode,provider',[
    ('direct','trellis'),('clean','trellis'),('refine_mask','hunyuan3d'),('text','hunyuan3d')])
def test_mesh_request_through_blender(tmp_path,monkeypatch,mode,provider):
    from agents.asset_subagent import AssetSubagent,AssetSubagentConfig,_LoopState
    from assets.contracts import AssetJob
    from assets.task_store import AssetTaskStore
    from providers.hunyuan3d import Hunyuan3DGenerationProvider
    from providers.local_image_mesh import LocalImageMeshProvider
    from state.tool_result import ToolResult
    from native3d.blender import BlenderEngine
    from native3d.creator_mesh_fallback import MeshFallbackProvider
    import tools.asset.target_mask as masks
    item=spec(tmp_path,mode,provider)
    plan=c.resolve([item],config(),tmp_path,time.time()+30,Mock())['0']
    sub=object.__new__(AssetSubagent)
    sub.config=AssetSubagentConfig(sub_creator_fast=True,deterministic_fast_path=True)
    sub.scheduler=Mock()
    sub.store=AssetTaskStore(tmp_path/'asset_jobs')
    sub.replay_glb_path=None
    sub.empty_scene=tmp_path/'empty.blend'
    sub.blender_command=Path(BLENDER)
    sub.footprint_axis_snap=False
    sub.front_yaw_picker=Mock()
    sub.front_yaw_picker.run.return_value.to_dict.return_value={'ok':True}
    sub.native_text_fallback=False
    sub._sync_workspace_manifest=Mock()
    job=AssetJob(job_id='job_test',request_id='r',idempotency_key='0',parent_run_id='run',
        asset_id='green',display_name='Green',description='green ball',strategy_requested='3d_gen',
        status='RUNNING',reference_images=[dict(uri=item['reference_image_uri'])] if mode!='text' else [])
    sub.store.save(job)
    folder=sub.store.job_dir(job.job_id)
    write(folder/'creator_route.json',plan)
    glb=tmp_path/'ball.glb'
    BlenderEngine(BLENDER)._run(None,tmp_path/'build',"""
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
bpy.ops.wm.save_as_mainfile(filepath=spec['empty'])
bpy.ops.mesh.primitive_uv_sphere_add(segments=16,ring_count=8,radius=.5)
mat=bpy.data.materials.new('green');mat.diffuse_color=(.1,.6,.1,1)
bpy.context.object.data.materials.append(mat)
bpy.ops.export_scene.gltf(filepath=spec['glb'],export_format='GLB')
""",dict(empty=str(sub.empty_scene),glb=str(glb)))
    import sys
    if provider=='hunyuan3d':
        sdk=Hunyuan3DGenerationProvider(api_key='offline',output_dir=tmp_path/'sdk')
        client=Mock()
        client.submit_text.return_value=client.submit_image.return_value='task-id'
        client.poll.return_value=dict(status='completed')
        client.download_outputs.return_value={'result.glb':str(glb)}
        monkeypatch.setattr(sdk,'_client',lambda:client)
    else:
        write(tmp_path/'pipeline.json',{})
        sdk=LocalImageMeshProvider('trellis',tmp_path/'sdk',dict(
            source_dir=str(tmp_path),model_dir=str(tmp_path),gpu_lock_path=str(tmp_path/'gpu.lock')))
        worker=tmp_path/'offline_worker.py'
        worker.write_text("""import json,pathlib,sys,shutil
request=json.loads(pathlib.Path(sys.argv[1]).read_text('utf-8'))
assert request['provider']=='trellis' and pathlib.Path(request['image']).is_file()
out=pathlib.Path(request['output'])
shutil.copyfile(sys.argv[2],out)
out.with_name('result.json').write_text('{}')
""",encoding='utf8')
        monkeypatch.setattr(sdk,'_worker_command',lambda path:[sys.executable,str(worker),str(path),str(glb)])
    transport=Mock(wraps=sdk.generate)
    monkeypatch.setattr(sdk,'generate',transport)
    wrapped=MeshFallbackProvider(sdk,Mock(),tmp_path/'fallback')
    sub.providers=NS(resolve_generation=Mock(return_value=wrapped if provider=='hunyuan3d' else sdk))
    def clean(_j,_l,args):
        path=Path(args['reference_image_uri'])
        assert path.exists()
        if mode=='refine_mask':
            assert path.name=='masked_reference.png' and read(folder/'mask_transform.json')['padding_px']>0
        monkeypatch.setattr(masks,'load_mask_record',lambda *a:NS(crop_path=str(path),quality='usable'))
        return ToolResult(ok=True,tool='generate_clean_view',summary='clean',data=dict(mask_id='m'))
    sub._generate_clean_view=Mock(side_effect=clean)
    loop=_LoopState(workspace=Mock())
    def review(*a,**kw):
        loop.latest_visual=NS(verdict='pass')
        return ToolResult(ok=True,tool='verify_asset',summary='ok')
    sub._verify_v2=Mock(side_effect=review)
    def finish(*a,**kw):
        loop.finished=True
        job.status='REVIEW_READY'
        return ToolResult(ok=True,tool='finish',summary='ok')
    sub._finish=Mock(side_effect=finish)
    result=sub._fixed_fast_initial(job,loop)
    sent=[call.args[0] for call in transport.call_args_list]
    assert len(sent)==1 and result.status=='REVIEW_READY',result
    if provider=='hunyuan3d':
        assert client.submit_text.call_count==int(mode=='text')
        assert client.submit_image.call_count==int(mode!='text')
        assert not wrapped.fallback.generate.called
    assert sent[0].reference_type==('text' if mode=='text' else 'image')
    if mode=='text':assert sent[0].reference_image_uri is None
    if mode=='direct':assert digest(Path(sent[0].reference_image_uri))==digest(Path(item['reference_image_uri']))
    assert sub._generate_clean_view.call_count==int(mode in ('clean','refine_mask'))
    assert Path(loop.candidates[0].blend_path).is_file()
    sub.providers.resolve_generation.assert_called_once_with(provider)
    sub.front_yaw_picker.run.assert_called_once()
    sub._verify_v2.assert_called_once()
    assert read(folder/'creator_route.json')['executed'][0]['provider']==provider
    assert read(folder/'generator/fixed_fast/operation.json')['arguments']['chain_plan_id']==plan['plan_id']


@real
def test_visual_only_uses_real_render(tmp_path,monkeypatch):
    from native3d.blender import BlenderEngine
    engine=BlenderEngine(BLENDER)
    target=tmp_path/'view.blend'
    engine._run(None,tmp_path/'build',"""
bpy.ops.object.camera_add(location=(0,0,5));bpy.context.scene.camera=bpy.context.object
bpy.ops.wm.save_as_mainfile(filepath=spec['target'])
""",dict(target=str(target)))
    manifest=engine.inspect(target)
    cfg=read(ROOT/'configs/deployed_codex_compact.json')
    cfg['verification'].update(resolution=128,measure_components=False)
    task=dict(verification_route=v.compile_scope(['visual'],{}),target=str(target),manifest=manifest,
        folder=str(tmp_path/'visual'),run_root=str(tmp_path),asset_bindings=[],version=1,
        target_graph=dict(inventory=[dict(instance_id='cube',label='box',reference_bbox_xyxy=[.2,.2,.8,.8])],relations=[]),
        reference_image=image(tmp_path/'ref.png'))
    monkeypatch.setattr(parallel,'prepare_numeric',Mock(side_effect=AssertionError('visual only')))
    requests=[]
    def ask(system,payload,schema,images,dest,api):
        requests.append((dest.name,api['model'],api['reasoning_effort']))
        if dest.name=='visual_region_1_api':
            return dict(result=dict(f=[[0,0,'',1,'visible size mismatch',65,1,1]],new=[]))
        if dest.name.startswith('global_round1'):
            return dict(result=dict(r=[[0,1,65,'confirmed',1,1,'primary']]))
        return dict(result=dict(f=[],new=[]))
    monkeypatch.setattr(parallel,'structured_request',ask)
    report=Assessment.model_validate(parallel.verify(NS(config=cfg),task,engine))
    assert set(report.branches)=={'visual'} and report.status=='completed'
    assert Path(report.evidence[0]['path']).is_file()
    assert {'visual_region_1_api','visual_region_2_api','visual_plausibility_api'}<={v[0] for v in requests}
    assert len(requests)==5 and len(report.issues)==1,(requests,report.branches)
    assert ('visual_overview_api','gpt-6.1-sol','high') in requests
    assert ('visual_plausibility_api','gpt-6.1-sol','low') in requests
    assert all(v[1:]==('gpt-6.1-sol','low') for v in requests if v[0].startswith('visual_region_'))
    assert requests[-1][0].startswith('global_round1')
    parallel.prepare_numeric.assert_not_called()


def test_depth_grid_units_and_visible_bounds():
    import numpy as np
    from native3d.perception_optional import visible_aabb
    from native3d.chain_plan import InvalidRoute
    k=[[4,0,2],[0,4,2],[0,0,1]]
    z=np.ones((4,4))*2
    mask=z>0
    b=visible_aabb(z,k,mask,units='m')
    assert b['min']==[-.75,-.75,2] and b['max']==[.75,.75,2] and b['visible_only']
    with pytest.raises(InvalidRoute):visible_aabb(z,k,mask,units='m',depth_kind='relative_score')
    with pytest.raises(InvalidRoute):visible_aabb(z,k,mask[:2],units='relative')


def test_pose_reprojection_gates():
    import numpy as np
    from native3d.perception_optional import pose_proposal
    from native3d.vp_camera_fit import camera_rotation_c2w,project_world_points
    from native3d.perception_solver import obb_corners
    camera=dict(image_size_wh=[512,512],position_m=[0,0,0],yaw_deg=0,pitch_deg=0,roll_deg=0,
                fov_x_deg=90,scale_factor=1,scale_source='anchor')
    transform=np.eye(4);transform[:3,:3]=camera_rotation_c2w(0,0,0)
    frame=dict(id='predicted_floor_camera_relative',units='relative',camera_to_relative=transform.tolist())
    private=dict(camera=dict(frame=frame,image_size_wh=[512,512],K_pixels=[[256,0,256],[0,256,256],[0,0,1]]))
    obj=dict(bottom_center_m=[0,4,0],size_wdh=[2,.5,1],yaw_deg=90)
    pts,_=project_world_points(obb_corners([0,4,0],[2,.5,1],0),camera)
    node=dict(id='chair',orientation_check=True,bbox_xyxy=(np.r_[pts.min(0),pts.max(0)]/512).tolist())
    row=dict(instance_id='chair',anchor_frame=frame['id'],anchor_xyz=[0,4,0],
             front_evidence='seat',front_status='estimated',yaw_deg=0)
    assert pose_proposal(row,private,obj,node,camera)['yaw_deg']==0
    for bad in [dict(anchor_xyz=[0,-1,0]),dict(instance_id='other'),dict(front_status='ambiguous'),
                dict(anchor_xyz=[0,40,0]),dict(anchor_frame='unknown'),dict(yaw_deg=90)]:
        assert pose_proposal({**row,**bad},private,obj,node,camera) is None


def test_geometry_only_does_not_probe_physics(tmp_path,monkeypatch):
    from native3d import compact_evidence,geometry_bridge
    monkeypatch.setattr(compact_evidence,'mesh_probe',Mock(side_effect=AssertionError('geometry bridge has its own input')))
    calc=Mock(return_value=dict(status='completed',issues=[]))
    monkeypatch.setattr(geometry_bridge,'prepare_geometry3d',calc)
    route=v.compile_scope(['geometry3d'],{})
    task=dict(verification_route=route,folder=str(tmp_path),target='scene',run_root=str(tmp_path),
              target_graph={},manifest={},asset_bindings=[],geometry3d_request={'reference':{'cached':True}})
    result=parallel.verify(NS(config=config()),task,None)
    assert list(result['branches'])==['geometry3d']
    calc.assert_called_once()
    compact_evidence.mesh_probe.assert_not_called()


def test_expert_mcp_schema_and_presets(tmp_path):
    import asyncio
    from native3d.server import build_server
    from native3d.verifier_runtime import effective_verifier
    from scripts.compose_expert_config import compose
    raw=read(ROOT/'configs/deployed_codex_compact.json')
    baseline=effective_verifier(raw)
    active=compose(raw,read(ROOT/'configs/expert_chains.example.json'))
    assert effective_verifier(active)==baseline
    async def tools(cfg):
        mcp=build_server(NS(specialists=NS(config=cfg),runs_root=tmp_path))
        return {r.name:r.inputSchema for r in await mcp.list_tools()}
    original=asyncio.run(tools(raw));new=asyncio.run(tools(active))
    assert original.keys()==new.keys()
    assert 'creator_route' in str(new['create_asset_batch']) and 'creator_route' not in str(original)
    assert 'floating' in str(new['verify_scene']) and 'floating' not in str(original)
    assert all(new[k]==original[k] for k in original if k not in ('create_asset_batch','verify_scene'))


def test_batch_route_survives_real_job_store(tmp_path):
    from native3d.specialists import Specialists
    from native3d.asset_batches import AssetBatches
    cfg=config()
    cfg['asset_cache']={'enabled':True,'root':str(tmp_path/'cache')}
    specialists=Specialists(cfg)
    specialists._pump=Mock()
    paths=NS(root=tmp_path,lock=tmp_path/'run.lock',state=tmp_path/'state.json')
    service=NS(paths=lambda r:paths,engine=NS(executable=BLENDER or 'unused'),
               specialists=specialists,_load=lambda p:dict(version=1),_check_scene=Mock())
    batch=AssetBatches(service)
    items=[spec(tmp_path,'direct','trellis'),spec(tmp_path,'text','hunyuan3d',1)]
    rec=batch.create('test',items,'once')
    assert rec['accepted_prototype_count']==2,rec['rejected_specs']
    data=read(Path(rec['manifest_path']))
    for i,row in enumerate(data['items']):
        jobdir=paths.root/'asset_jobs'/row['job_id']
        route=read(jobdir/'creator_route.json')
        assert route['resolved']['input_mode']==items[i]['creator_route']['input_mode']
        assert route['plan_id']==read(jobdir/'request_scope.json')['spec']['chain_plan_id']
        job=specialists.creator_data(paths,service.engine).store.load(row['job_id'])
        assert len(job.reference_images)==int(i==0)
    batch.create('test',items,'replay')
    assert len(specialists.creator_data(paths,service.engine).store.list_jobs())==2


@pytest.mark.parametrize('offset,scale',[(.12,.5),(.03,.82),(.41,.48)])
def test_generic_instance_guard_survives_renaming_translation_and_order(offset,scale):
    def box(a,b):
        return [offset+scale*a,.2,offset+scale*b,.7]
    nodes=[dict(id=f'anonymous{i}',query='generic item',bbox_xyxy=box(i*.25,i*.25+.2)) for i in range(3)]
    candidates=[dict(label='generic item',bbox_xyxy=b) for b in [box(0,.2),box(.5,.7),box(0,.7)]]
    for ordered in itertools.permutations(nodes):
        matched=p.match_instances(ordered,candidates)
        assert set(matched)=={nodes[0]['id'],nodes[2]['id']}
    assert p._spans_neighbours(nodes[1],box(0,.7),nodes)
    assert not p._spans_neighbours(nodes[1],box(.22,.48),nodes)


def test_planner_can_join_after_geometry_without_wait(tmp_path):
    import threading
    ref=Path(image(tmp_path/'sample.png'))
    gate=threading.Event()
    def choose(*a,**kwargs):
        gate.wait(2)
        return dict(geometry='moge2',detector='dino',mask='sam2')
    deferred=[]
    selected,_,trace=p.plan_for(ref,{},dict(selection='auto',available={'detector':['vlm_detect','dino']}),
                              {},tmp_path,None,choose,Mock(),lambda:20,deferred)
    assert selected==p.DEFAULT and len(deferred)==1
    write(tmp_path/'invocation.json',{})
    gate.set()
    deferred[0][0].future.result(2)
    selected,trace=p.finalize_selection(deferred,selected,trace,tmp_path)
    assert selected['detector']=='dino' and trace['source']=='model' and not deferred


@real
def test_service_diagnostic_end_to_end(tmp_path,monkeypatch):
    from native3d.service import SceneService
    from native3d.specialists import Specialists
    from native3d.blender import BlenderEngine
    from native3d import deployment
    from native3d.delivery import project
    engine=BlenderEngine(BLENDER)
    cfg=config()
    cfg['verification'].update(mode='api_fixed',deadline_seconds=120)
    service=SceneService(tmp_path/'runs',engine,Specialists(cfg))
    service.initialize('verify',reference_image=image(tmp_path/'ref.png'))
    scene=tmp_path/'working.blend'
    engine._run(None,tmp_path/'create',"""
bpy.ops.mesh.primitive_cube_add(size=1,location=(.52,.52,.52))
bpy.ops.wm.save_as_mainfile(filepath=spec['scene'])
""",dict(scene=str(scene)))
    monkeypatch.setattr(deployment,'check_verifier_endpoint',Mock(side_effect=AssertionError('unexpected gateway')))
    card=service.verify_scene('verify',scene_path=str(scene),checks=['collision'])
    assert card['ok'] and card['report']['diagnostic'],card['report']
    assert card['report']['branches']['physics']['pairs']
    delivered=project(card,operation='verify_scene')
    assert delivered['report']['diagnostic'] and Path(delivered['report']['diagnostic_path']).is_file()
    assert delivered['report']['checks']==['collision']
    state=read(service.paths('verify').state)
    assert state['reports']==[] and state['latest_full_verified'] is None
    deployment.check_verifier_endpoint.assert_not_called()


def test_no_second_submission_on_unknown_result(tmp_path):
    from providers.hunyuan3d import Hunyuan3DGenerationProvider
    from providers.contracts import GenerationRequest
    from native3d.creator_mesh_fallback import MeshFallbackProvider
    sdk=Hunyuan3DGenerationProvider(api_key='offline',output_dir=tmp_path/'sdk')
    client=Mock()
    sdk._client=lambda:client
    client.submit_image.side_effect=TimeoutError('unconfirmed')
    fallback=Mock()
    mesh=MeshFallbackProvider(sdk,fallback,tmp_path/'fallback')
    req=GenerationRequest(asset_id='one',display_name='one',description='one object',
        reference_type='image',reference_image_uri=image(tmp_path/'test.png'))
    with pytest.raises(TimeoutError):mesh.generate(req)
    with pytest.raises(RuntimeError,match='UNKNOWN'):mesh.generate(req)
    assert client.submit_image.call_count==1
    fallback.generate.assert_not_called()


def test_long_detector_input_keeps_labels_and_one_gpu_batch(monkeypatch):
    # The cold/offline path cannot depend on a tokenizer cache.
    import sys
    monkeypatch.setitem(sys.modules,'huggingface_hub',None)
    labels=[f'part of size {i}' for i in range(42)] + ['\u706f\u7b3c']*3
    nodes=[dict(id=str(i),query=q,bbox_xyxy=[.1,.1,.8,.8]) for i,q in enumerate(labels)]
    calls=[]
    def batch(tag,req):
        calls.append(tag)
        if tag=='stage2_locate':
            assert len(req)==len(set(r['request_id'] for r in req))>1
            assert all(len(r['prompt'].encode('utf8').replace(b' ',b''))<=252 for r in req)
            assert [s for r in req for s in r['prompt'].split(' . ')]==list(dict.fromkeys(labels))
            return [dict(status='completed',boxes=[dict(label=labels[0],bbox_xyxy=[.1,.1,.8,.8])]) for _ in req]
        assert len(req)==1 and len(req[0]['targets'])==len(nodes)
        return [dict(status='completed',masks=[])]
    trace=dict(executed=[],skipped=[])
    p.foreground(nodes,dict(detector='dino',mask='sam2'),trace,batch)
    assert calls==['stage2_locate','stage2_fg_masks']
    assert len(trace['executed'][0]['matched'])==1
    with pytest.raises(InvalidRoute):
        list(p._dino_queries(['x'*512]))


def test_hunyuan_image_only_variant_rejects_text(tmp_path):
    cfg=config()
    cfg['generation']['hunyuan3d']['backend']='hunyuan36_direct'
    with pytest.raises(InvalidRoute):
        c.choices(spec(tmp_path,'text'),cfg)


def test_slow_verifier_plan_only_affects_later_snapshots(tmp_path,monkeypatch):
    from threading import Event
    gate=Event()
    def respond(*args):
        assert gate.wait(2)
        return dict(initial=v.FULL,final=v.FULL,appearance=['visual'],
                    layout=['geometry3d','semantic'],contact=['physics'])
    mock=Mock(side_effect=respond)
    monkeypatch.setattr(v,'suggest',mock)
    cfg=config('auto')
    cfg['expert_chains']['verifier']['wait_seconds']=0
    events=[dict(intent='material')]
    first=v.begin(tmp_path,cfg,None)(events,True)
    assert first[0]==list(v.FULL)
    gate.set()
    for _ in range(100):
        if read(tmp_path/'verifications/scope_policy/policy.json')['status']=='model':
            break
        time.sleep(.01)
    assert v.begin(tmp_path,cfg,None)(events,True)[0]==['visual']
    assert mock.call_count==1 and first[0]==list(v.FULL)


def test_relation_scoring_checks_vertical_containment():
    import numpy as np
    from scripts.evaluate_perception_chains import relations
    def box(z):
        return dict(center=[0,0,z],extent=[1,1,1],top=z+1,x=0,depth=1,
                    poly=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]))
    params=dict(contact_tol_m=.03,contact_tol_rel=.05,above_max_gap_m=2,on_overlap_frac=.5)
    edge=dict(subject='a',target='b',relation='inside')
    for z,expected in ((0,True),(.4,False)):
        result=relations([],dict(a=('a',box(z)),b=('b',box(0))),[edge],params)
        assert result[0]['correct'] is expected


def test_unmatched_node_cannot_reclaim_a_bound_mask():
    bound={'nodes':[dict(id='x',candidates=['a']),dict(id='y',candidates=['b'])]}
    evidence={'candidates':{'a':{'mask_path':'p'},'b':{'mask_path':'q'}}}
    p.align_bindings(bound,evidence,{'y':'p'})
    assert [n['candidates'] for n in bound['nodes']]==[[],['a']]


@pytest.mark.parametrize('updated', [True,False])
def test_modified_pose_target_is_not_resubmitted(updated,tmp_path):
    from native3d.perception_optional import use_pose
    cfg=dict(pose=dict(mode='fresh',targets=['a'],max_seconds=10))
    bound=dict(nodes=[dict(id='a',candidates=['m'])])
    result=use_pose(cfg,tmp_path,{},bound,[{'id':'a'}],{},
                    dict(bindings={'a':'m'} if updated else {}),{},lambda:50,None,
                    changed_masks=[] if updated else ['a'])
    assert result==dict(status='no_eligible_binding',used={})


def test_no_pose_and_bounded_one_execution():
    opt=dict(expert_chain=dict(pose={'mode':'fresh'}))
    args=NS(chain_template='bounded_hq',chain_selection=None,no_pose=True,chain_attempts=2)
    with pytest.raises(InvalidRoute):
        p.configure(opt,'bounded',args,{})
    args.chain_attempts=1
    p.configure(opt,'bounded',args,{})
    assert 'pose' not in opt['expert_chain']
