from copy import deepcopy
import json
from pathlib import Path
from PIL import Image
import pytest
from test_shared_asset_cache import library
from native3d.asset_cache import AssetCache
from native3d.asset_cache_identity import intent, compatible
from native3d.asset_cache_scene import scene_identity
from native3d.storage import write


def test_same_asset_crop_does_not_match_a_different_scene(library,tmp_path):
    other=tmp_path/'other.png';Image.new('RGB',(128,128),'blue').save(other)
    request=intent(library.spec,{**library.context,'reference_image':str(other)})
    assert not compatible(request,library.entry)
    assert library.cache.lookup(request,'other_scene','j') is None
    assert not library.calls


def test_scene_identity_ignores_encoding_and_filename_not_pixel_changes(library,tmp_path):
    copied=tmp_path/'copy.bmp'
    with Image.open(library.context['reference_image']) as im:im.save(copied)
    context={**library.context,'reference_image':str(copied)}
    assert scene_identity(context)==scene_identity(library.context)
    assert library.cache.lookup(intent(library.spec,context),'copied_scene','j')
    Image.new('RGB',(128,128),'blue').save(copied)
    assert scene_identity(context)!=scene_identity(library.context)


def test_missing_full_reference_does_not_infer_scene_from_crop(library):
    assert library.cache.lookup(intent(library.spec,{}),'unknown_scene','j') is None
    assert not library.calls


def test_no_text_overlap_does_not_remove_same_scene_candidate(library):
    request=intent({**library.spec,'asset_id':'renamed','description':'甲乙丙丁','required_parts':[]},library.context)
    assert library.cache.lookup(request,'same_scene','j')


def test_legacy_index_migration_separates_unfinished_packages(library):
    x=library;unknown=deepcopy(x.entry);unknown['id']='unfinished';unknown['package']['front_axis']='unknown'
    with x.cache.db() as db:
        db.execute('DELETE FROM entry_scenes')
        db.execute('INSERT INTO entries VALUES(?,?,?,?)',('unfinished',unknown['package_sha256'],'ready',json.dumps(unknown)))
    migrated=AssetCache(x.cfg,judge=x.cache.judge)
    with migrated.db() as db:states=dict(db.execute('SELECT id,state FROM entries'))
    assert states[x.entry['id']]=='ready' and states['unfinished']=='needs_preparation'
    assert len(migrated.candidates(intent(x.spec,x.context)))==1


def test_singleflight_cannot_bypass_negative_visual_decision(library,tmp_path):
    from test_shared_asset_cache import operation_job
    x=library;request=intent(x.spec,x.context)
    first=operation_job(tmp_path,'leader');second=operation_job(tmp_path,'follower')
    with x.cache.generation_slot(request,*first) as state:
        state['entry_id']=x.entry['id'];write(first[1].store.job_path(first[2].job_id),{'status':'PUBLISHED'})
    x.cache.judge=lambda *args:{'valid':True,'result':'false'}
    with x.cache.generation_slot(request,*second) as state:
        assert state['entry'] is None and not state['blocked']


def test_same_scene_is_selected_before_global_text_ranking(library,tmp_path):
    x=library;other=tmp_path/'other.png';Image.new('RGB',(128,128),'blue').save(other)
    other_entry=x.cache.admit(x.source,x.job,{**x.spec,'description':'target_exact'},x.package,
                              {**x.context,'reference_image':str(other)})
    request=intent({**x.spec,'description':'target_exact'},x.context)
    candidates=x.cache.candidates(request)
    assert candidates and {e['id'] for e in candidates}=={x.entry['id']}
    assert other_entry['id'] not in {e['id'] for e in candidates}
