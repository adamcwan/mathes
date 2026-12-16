from copy import deepcopy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import json
import os
import time
import pytest
from PIL import Image
from native3d.asset_cache import AssetCache
from native3d.asset_cache_identity import intent, public_projection, target_image
from native3d.specialists import Specialists, legacy_imports
from native3d.storage import RunPaths, write, read, digest


@pytest.fixture
def library(tmp_path):
    cfg={'asset_cache':{'enabled':True,'mode':'visual_gate','root':str(tmp_path/'shared'),
            'api':{'model':'test-vision','base_url':'http://unused','reasoning_effort':'none'},'judge_timeout_seconds':1},
         'asset_verifier':{'review_mode':'quick_three_v1'}}
    ref=tmp_path/'reference.png';Image.new('RGB',(128,128),'brown').save(ref)
    spec={'asset_id':'chair','description':'Wood chair with a cream seat','required_parts':['chair'],
          'members':[],'size_wdh':[1,1,1],'reference_image_uri':str(ref),'idempotency_key':'first','strategy':'3d_gen'}
    context={'reference_image':str(ref),'inventory':[{'instance_id':'chair','category':'chair','label':'wood chair',
        'reference_bbox_xyxy':[.1,.1,.9,.9],'visibility':'visible'}],'relations':[]}
    source=tmp_path/'oldrun';source.mkdir();blend=source/'published.blend';blend.write_bytes(b'reviewed fixture blend')
    package=source/'asset.blend';package.write_bytes(b'normalized fixture blend')
    preview=source/'beauty.png';Image.new('RGB',(64,64),'brown').save(preview)
    review={'delivery_policy':'binary_v1','assessment_status':'complete','delivery_decision':'keep','verdict':'pass',
        'accepted_variations':['Slightly pale finish'],'raw':{'review_protocol':'quick_three_v1'}}
    job={'job_id':'old_job','status':'PUBLISHED','asset_id':'chair','published':{'sha256':digest(blend),'blend_path':str(blend)},
        'revisions':[{'candidate_sha256':digest(blend),'strategy_reason':'image2mesh via hunyuan3d/image_to_3d',
            'validation':{'ok':True},'visual_verification':review}]}
    write(source/'asset_jobs/old_job/generator/candidates/001/generation.json',{'generated':{'provider':'hunyuan3d','metadata':{'task_status':'completed','model':'fixture'}}})
    pkg={'schema_version':'native3d_asset_package.v1','quality_status':'keep','source_sha256':digest(blend),'sha256':digest(package),
        'blend_path':str(package),'preview_paths':[str(preview)],'collection':'N3D_ASSET','root_object':'N3D_ROOT','size_wdh':[1,1,1],
        'up_axis':'+Z','front_axis':'+Y','units':'m','origin':'assembly_bottom_center','size_source':'measured_packaged_geometry'}
    calls=[]
    def judge(images,api,timeout):
        assert len(images)==2 and all(Path(p).is_file() for p in images)
        calls.append((images,api));time.sleep(.02)
        return {'valid':True,'result':'ok','usage':{'prompt_tokens':100,'completion_tokens':1}}
    cache=AssetCache(cfg,judge=judge);entry=cache.admit(source,job,spec,pkg,context)
    assert entry
    return SimpleNamespace(cache=cache,cfg=cfg,spec=spec,context=context,calls=calls,entry=entry,job=job,package=pkg,source=source)


def test_visual_accepts_changed_wording_and_caches_pair(library):
    x=library;spec={**x.spec,'description':'Cream upholstered wooden chair','idempotency_key':'other'}
    request=intent(spec,x.context)
    assert x.cache.lookup(request,'new','j1')['id']==x.entry['id']
    assert x.cache.lookup(request,'new','j2')['id']==x.entry['id']
    assert len(x.calls)==1
    assert x.calls[0][1]['max_output_tokens']==16 and x.calls[0][1]['reasoning_effort']=='none'


def test_read_switch_bypasses_candidate_selection_and_judge_but_keeps_writeback(library,monkeypatch):
    x=library;x.cache.cfg['read_enabled']=False
    monkeypatch.setattr('native3d.asset_cache.target_image',lambda *a:pytest.fail('Read-disabled lookup prepared target'))
    monkeypatch.setattr(x.cache,'candidates',lambda *a:pytest.fail('Read-disabled lookup searched library'))
    request=intent(x.spec,x.context)
    assert x.cache.lookup(request,'new','disabled') is None
    assert x.cache.lookup(request,'new','disabled_explicit',candidates=[x.entry]) is None
    assert not x.calls
    entry=x.cache.admit(x.source,x.job,{**x.spec,'description':'Newly generated corrected chair'},x.package,x.context)
    assert entry and entry['id']!=x.entry['id']


def test_read_switch_prevents_singleflight_completed_entry_reuse(library,tmp_path):
    from native3d.asset_cache_identity import key
    from native3d.asset_cache_scene import POLICY
    x=library;x.cache.cfg['read_enabled']=False
    request=intent(x.spec,x.context)
    signature=key([POLICY,request.get('scene_sha256'),request['hard_key'],x.spec['asset_id'],[],digest(Path(x.spec['reference_image_uri'])),None])
    write(x.cache.root/'operations'/signature/'owner.json',{'entry_id':x.entry['id'],'status':'finished'})
    paths=RunPaths(tmp_path/'new');paths.ensure()
    job=SimpleNamespace(job_id='newjob')
    service=SimpleNamespace(store=SimpleNamespace(job_path=lambda jid:tmp_path/(jid+'.json')))
    with x.cache.generation_slot(request,paths,service,job) as slot:
        assert slot=={'entry':None,'blocked':False,'entry_id':None}
    assert not x.calls


@pytest.mark.parametrize('result',[{'valid':True,'result':'false'},{'valid':False,'error':'timeout'},{'valid':False,'result':'ok because similar'}])
def test_false_and_failed_judgement_never_deliver(library,result):
    x=library;x.cache.judge=lambda *a:result
    assert x.cache.lookup(intent(x.spec,x.context),'new','j') is None
    with x.cache.db() as db:count=db.execute('SELECT count(*) FROM decisions').fetchone()[0]
    assert count==(1 if result.get('valid') else 0)


def test_concurrent_identical_comparison_issues_one_call(library):
    x=library
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(lambda i:x.cache.lookup(intent(x.spec,x.context),'new','j'+str(i)),range(4)))
    assert all(r['id']==x.entry['id'] for r in results) and len(x.calls)==1


def test_repair_words_do_not_gate_reuse_but_corrupt_files_are_unavailable(library):
    x=library
    assert x.cache.lookup(intent({**x.spec,'description':'Regenerate the chair to repair its legs'},x.context),'new','repair')
    assert len(x.calls)==1
    (x.cache.root/'blobs'/x.entry['package_sha256']/'asset.blend').write_bytes(b'damaged')
    assert x.cache.lookup(intent(x.spec,x.context),'new','bad') is None
    assert len(x.calls)==1


def test_missing_node_uses_scene_view_instead_of_semantic_gate(library,tmp_path):
    request=intent({**library.spec,'asset_id':'unmapped'},library.context)
    assert target_image(request,tmp_path/'crop')
    assert library.cache.lookup(request,'new','unmapped')
    assert len(library.calls)==1


def test_prepared_published_packages_are_provider_independent(library):
    x=library
    changed=deepcopy(x.job);changed['revisions'][0]['visual_verification']['delivery_decision']='reject'
    assert x.cache.admit(x.source,changed,x.spec,x.package,x.context) is None
    write(x.source/'asset_jobs/old_job/generator/candidates/001/generation.json',{'generated':{'provider':'trellis','metadata':{'task_status':'completed'}}})
    assert x.cache.admit(x.source,x.job,x.spec,x.package,x.context)
    assert x.cache.admit(x.source,x.job,x.spec,{**x.package,'front_axis':'unknown'},x.context) is None


def test_hit_becomes_normal_current_run_job_without_creator_backend(library,tmp_path,monkeypatch):
    x=library;paths=RunPaths(tmp_path/'newrun');paths.ensure();write(paths.state,{'reference_image':x.spec['reference_image_uri'],'target_graph':{'inventory':x.context['inventory']}})
    engine=SimpleNamespace(executable='unused')
    specialists=Specialists(x.cfg);specialists._asset_cache=x.cache
    monkeypatch.setattr(specialists,'creator',lambda *a,**kw:pytest.fail('Hit initialized heavy Creator'))
    monkeypatch.setattr(specialists,'_pump',lambda *a:None)
    submitted=specialists.create(paths,[{**x.spec,'idempotency_key':'new'}],engine)
    assert submitted[0]['ok'],submitted
    jid=submitted[0]['data']['job_id'];data=specialists.creator_data(paths,engine)
    result=specialists._process_creator_job(paths,data,engine,jid,0)
    assert result.status=='PUBLISHED' and result.job_id==jid
    assert result.usage.provider_calls==0 and result.usage.llm_tokens==0
    package=x.cache.delivered_package(paths,jid,paths.root/'assets/batches/B1/package',x.spec)
    assert Path(package['blend_path']).is_relative_to(paths.root) and package['members']==[]
    assert package['front_axis']=='+Y' and package['size_wdh']==[1,1,1]
    from native3d.asset_batches import AssetBatches
    service=SimpleNamespace(specialists=specialists,engine=engine)
    row=AssetBatches(service)._item(paths,{'job_id':jid,'asset_id':'chair'})
    wire=json.dumps(row)
    assert 'generation_history' not in row and 'usage' not in row and str(x.cache.root) not in wire
    assert 'old_job' not in wire and 'cache_hit' not in wire
    assert row['non_blocking_differences']==['Slightly pale finish']
    from native3d.asset_package import deliver_batch
    folder=paths.root/'assets/batches/B1'
    write(folder/'batch.json',{'specs':[x.spec]})
    write(folder/'manifest.json',{'items':[{'job_id':jid,'asset_id':'chair','status':'PUBLISHED',
        'published':result.published.model_dump(mode='json'),'delivery_policy':'binary_v1','delivery_decision':'keep'}]})
    monkeypatch.setattr('native3d.asset_package.prepare_asset',lambda *a,**kw:pytest.fail('Hit reran normalization/rendering'))
    handoff=deliver_batch(SimpleNamespace(paths=lambda _:paths,specialists=specialists,engine=engine),
        'newrun',{'batch_id':'B1','manifest_path':str(folder/'manifest.json')})
    assert handoff['asset_package']['ready_count']==1 and handoff['asset_package']['blocked_count']==0


def test_public_projection_is_identical_for_both_sources():
    common={'job_id':'j','status':'PUBLISHED','preview_paths':['current.png']}
    a={**common,'cache_hit':True,'usage':{'provider_calls':0},'generation_history':[]}
    b={**common,'cache_hit':False,'usage':{'provider_calls':1},'generation_history':[{'provider':'hunyuan3d'}]}
    assert public_projection(a)==public_projection(b)==common


def test_old_mode_name_and_review_policy_cannot_skip_or_override_vlm(library):
    x=library;x.cache.cfg['mode']='strict_identity'
    assert x.cache.lookup(intent(x.spec,x.context),'new','strict')['id']==x.entry['id']
    assert x.cache.lookup(intent({**x.spec,'description':'different chair'},x.context),'new','different')
    assert len(x.calls)==1
    x.cache.cfg['compatible_review_policies']=['new_protocol']
    assert x.cache.lookup(intent(x.spec,x.context),'new','review_changed')


def test_size_members_and_independent_part_words_are_not_reuse_gates(library):
    from native3d.asset_cache_identity import compatible
    x=library
    assert compatible(intent({**x.spec,'size_wdh':[2,1,1]},x.context),x.entry)
    assert compatible(intent({**x.spec,'size_wdh':[2,2,2]},x.context),x.entry)
    assert compatible(intent({**x.spec,'description':'chair with independently editable legs'},x.context),x.entry)
    changed={**x.spec,'size_wdh':[20,.1,3],'members':['new_child','other_child'],
             'description':'Regenerate an independently editable chair'}
    assert x.cache.lookup(intent(changed,x.context),'new','different_scope')


def test_old_dictionary_node_records_normalized(library,tmp_path):
    x=library;context={**x.context,'inventory':{'chair':x.context['inventory'][0]}}
    request=intent(x.spec,context)
    assert request['identity_key']==intent(x.spec,x.context)['identity_key']
    assert target_image(request,tmp_path/'crop')


def operation_job(tmp_path,name):
    paths=RunPaths(tmp_path/name);paths.ensure()
    service=SimpleNamespace(store=SimpleNamespace(job_path=lambda jid:paths.root/'asset_jobs'/jid/'job.json'))
    job=SimpleNamespace(job_id=name)
    write(service.store.job_path(job.job_id),{'status':'QUEUED'})
    return paths,service,job


def test_generation_singleflight_reuses_completed_leader(library,tmp_path):
    x=library;generated=[]
    def run(i):
        paths,service,job=operation_job(tmp_path,'run'+str(i))
        with x.cache.generation_slot(intent(x.spec,x.context),paths,service,job) as shared:
            assert not shared['blocked']
            if shared['entry'] is None:
                generated.append(i);time.sleep(.12)
                shared['entry_id']=x.entry['id']
                write(service.store.job_path(job.job_id),{'status':'PUBLISHED'})
            return shared['entry_id']
    with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(run,range(4)))
    assert len(generated)==1 and results==[x.entry['id']]*4


def test_unresolved_original_and_lock_timeout_never_regenerate(library,tmp_path,monkeypatch):
    from contextlib import contextmanager
    x=library;request=intent(x.spec,x.context)
    first=operation_job(tmp_path,'first');second=operation_job(tmp_path,'second')
    with x.cache.generation_slot(request,*first) as state:assert not state['blocked']
    with x.cache.generation_slot(request,*second) as state:assert state['blocked'] and state['entry'] is None
    @contextmanager
    def busy(*a,**kw):
        raise TimeoutError('busy original operation')
        yield
    monkeypatch.setattr('native3d.asset_cache.locked',busy)
    with x.cache.generation_slot(request,*second) as state:assert state['blocked']


def test_generation_failure_is_not_retried_by_cache(library,tmp_path):
    entered=[]
    with pytest.raises(RuntimeError,match='provider unknown'):
        with library.cache.generation_slot(intent(library.spec,library.context),*operation_job(tmp_path,'unknown')):
            entered.append(1);raise RuntimeError('provider unknown')
    assert entered==[1]


def test_explicit_regeneration_with_new_request_does_not_join_old_completion(library,tmp_path):
    x=library;spec={**x.spec,'description':'Regenerate the chair'}
    first=operation_job(tmp_path,'repair1');second=operation_job(tmp_path,'repair2')
    with x.cache.generation_slot(intent(spec,x.context),*first) as state:
        state['entry_id']=x.entry['id'];write(first[1].store.job_path(first[2].job_id),{'status':'PUBLISHED'})
    with x.cache.generation_slot(intent({**spec,'idempotency_key':'new_repair'},x.context),*second) as state:
        assert state['entry'] is None and not state['blocked']


def test_cancel_wins_over_prepared_cache_delivery(library,tmp_path,monkeypatch):
    x=library;paths=RunPaths(tmp_path/'cancelrun');paths.ensure();engine=SimpleNamespace(executable='unused')
    specialists=Specialists(x.cfg);service=specialists.creator_data(paths,engine)
    response=service.submit(**{**x.spec,'idempotency_key':'cancel'},auto_start=False)
    job=service.store.load(response.data['job_id']);cancelled=job.model_copy(deep=True)
    cancelled.status='CANCELLED';service.store.append_event(cancelled,'cancel','Cancelled by test')
    result=x.cache.materialize(x.entry,paths,service,job,intent(x.spec,x.context))
    assert result.status=='CANCELLED' and service.store.load(job.job_id).status=='CANCELLED'


def test_placement_feedback_does_not_exclude_sound_asset(library):
    x=library;paths=RunPaths(x.source)
    x.cache.invalidate_job(paths,x.job['job_id'],'Rotate the asset 90 degrees and move it left')
    assert x.cache.valid(x.entry)
    x.cache.invalidate_job(paths,x.job['job_id'],'Missing legs: repair the geometry')
    assert x.cache.valid(x.entry)
    assert x.cache.lookup(intent(x.spec,x.context),'new','after_feedback')


def test_cache_off_uses_original_creator_and_unavailable_cache_falls_back(library,tmp_path,monkeypatch):
    cfg=deepcopy(library.cfg);cfg['asset_cache']['enabled']=False
    specialists=Specialists(cfg);sentinel=object()
    monkeypatch.setattr(specialists,'creator',lambda *a:sentinel)
    assert specialists.creator_data(RunPaths(tmp_path/'off'),None) is sentinel
    assert specialists.asset_cache() is None
    cfg=deepcopy(library.cfg);root=tmp_path/'not_a_directory';root.write_text('unavailable')
    cfg['asset_cache']['root']=str(root)
    assert Specialists(cfg).asset_cache() is None


def test_unavailable_shared_library_still_delivers_generated_package(library,tmp_path,monkeypatch):
    from native3d.asset_package import deliver_batch
    paths=RunPaths(tmp_path/'normal_delivery');paths.ensure();folder=paths.root/'assets/batches/B1'
    manifest=folder/'manifest.json'
    write(manifest,{'items':[{'job_id':'j','asset_id':'chair','status':'PUBLISHED','delivery_policy':'binary_v1',
        'delivery_decision':'keep','published':{'blend_path':library.package['blend_path']}}]})
    write(folder/'batch.json',{'specs':[library.spec]})
    package={**library.package,'asset_id':'chair','version':'v1','preview_paths':library.package['preview_paths']}
    monkeypatch.setattr('native3d.asset_package.prepare_asset',lambda *a,**kw:package)
    service=SimpleNamespace(paths=lambda run:paths,engine=None,
        specialists=SimpleNamespace(config=library.cfg,asset_cache=lambda:None))
    result=deliver_batch(service,'normal_delivery',{'manifest_path':str(manifest),'batch_id':'B1'})
    assert result['asset_package']['ready_count']==1 and result['asset_package']['blocked_count']==0


def test_old_delivery_is_unavailable_after_revision_or_cancellation(library,tmp_path):
    from native3d.asset_package import current_prepared_package
    paths=RunPaths(tmp_path/'revised');paths.ensure();jid='j'
    package={**library.package,'version':'v1'}
    write(paths.root/'asset_jobs'/jid/'delivery/asset.json',package)
    job={'status':'PUBLISHED','published':{'version_id':'v1','sha256':package['source_sha256']}}
    write(paths.root/'asset_jobs'/jid/'job.json',job)
    assert current_prepared_package(paths,jid)==package
    job['published']['version_id']='v2';write(paths.root/'asset_jobs'/jid/'job.json',job)
    assert library.cache.delivered_package(paths,jid,paths.root/'delivery',library.spec) is None
    job['published']['version_id']='v1';job['status']='CANCELLED';write(paths.root/'asset_jobs'/jid/'job.json',job)
    assert current_prepared_package(paths,jid) is None


@pytest.mark.skipif(not os.environ.get('NATIVE3D_TEST_BLENDER'),reason='Real Blender required')
def test_complete_package_import_keeps_children_materials_and_pose(tmp_path):
    from native3d.blender import BlenderEngine
    from native3d.asset_package import build_package_import_code
    legacy_imports();engine=BlenderEngine(os.environ['NATIVE3D_TEST_BLENDER'])
    path=tmp_path/'assembly.blend'
    engine._run(None,tmp_path/'make',r'''
from mathutils import Matrix
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
col=bpy.data.collections.new('N3D_ASSET');bpy.context.scene.collection.children.link(col)
root=bpy.data.objects.new('N3D_ROOT',None);col.objects.link(root)
for i in range(2):
    bpy.ops.mesh.primitive_cube_add(size=2,location=(i*2-1,0,1));obj=bpy.context.object
    for c in list(obj.users_collection):c.objects.unlink(obj)
    col.objects.link(obj);world=obj.matrix_world.copy();obj.parent=root;obj.matrix_world=world
    mat=bpy.data.materials.new('material_'+str(i));obj.data.materials.append(mat)
bpy.ops.wm.save_as_mainfile(filepath=spec['path'])
''',{'path':str(path)})
    checksum=digest(path);package={'blend_path':str(path),'sha256':checksum,'collection':'N3D_ASSET','root_object':'N3D_ROOT','size_wdh':[4,2,2]}
    published=SimpleNamespace(asset_key='current_group',version_id='v1',sha256=checksum,pose_descriptor=None)
    code=build_package_import_code(package,published,{'location':[3,4,5]},target_size_wdh=[8,4,4],fit_mode='uniform_width')
    result=engine._run(None,tmp_path/'import',"bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)\n"+code+r'''
from mathutils import Vector
meshes=[o for o in _collection.all_objects if o.type=='MESH']
points=[o.matrix_world@Vector(v) for o in meshes for v in o.bound_box]
manifest={'meshes':len(meshes),'materials':sorted({m.name for o in meshes for m in o.data.materials}),
          'lo':[min(p[i] for p in points) for i in range(3)],'hi':[max(p[i] for p in points) for i in range(3)],
          'ids':sorted({o.get('ca3d_asset_id') for o in _collection.all_objects})}
''')
    assert result['meshes']==2 and result['materials']==['material_0','material_1']
    assert result['lo']==[-1,2,5] and result['hi']==[7,6,9]
    assert result['ids']==['current_group'] and digest(path)==checksum
