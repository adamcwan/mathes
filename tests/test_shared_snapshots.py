"""Snapshot provenance, crash recovery, concurrency and cache-key equivalence."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import os
import shutil
from unittest.mock import Mock
import pytest
from native3d import shared_snapshots as ss
from native3d.storage import digest, read, write
from test_assisted_build import setup_assisted


@pytest.fixture
def shared(setup_assisted):
    s,e,v,source,graph=setup_assisted
    v.config['verification']['snapshot_mode']='shared_v1'
    return s,e,v,source,graph


def call(shared, **kw):
    s,e,v,source,graph=shared
    return s.verify_scene('run',scene_path=str(source),perception_ref=str(graph),**kw)


def test_formal_entry_freezes_once_and_shares_both_versions(shared,monkeypatch):
    s,e,v,source,graph=shared;copies=[]
    copy=shutil.copyfile
    def tracked(a,b,*args,**kw):
        if str(b).endswith('.blend'):copies.append((str(a),str(b)))
        return copy(a,b,*args,**kw)
    monkeypatch.setattr(shutil,'copyfile',tracked)
    first=call(shared)
    assert len(copies)==2  # capture + compatibility working copy; promotion is rename
    one=s.paths('run').checkpoint(1);before=digest(one)
    m=read(source);m['objects']['part']['bbox_max'][0]=2;write(source,m)
    copies.clear();second=call(shared,compare_version=1)
    assert len(copies)==2
    task=v.last_task
    assert Path(task['target'])==s.paths('run').checkpoint(2)
    assert Path(task['baseline'])==one and digest(one)==before
    assert task['snapshot_refs']['baseline']['sha256']==before
    assert not list(Path(task['folder']).glob('*.blend'))
    assert first['report']['service_timings']['preparation_seconds']>=0
    assert second['report']['snapshot_evidence']['target']['sha256']==digest(source)


def test_reuse_skips_inspect_capture_and_copy(shared,monkeypatch):
    call(shared);s,e,v,source,graph=shared
    monkeypatch.setattr(e,'inspect',Mock(side_effect=AssertionError('No second inspection')))
    original=shutil.copyfile;copies=[]
    def copy(a,b,*args,**kw):
        if str(b).endswith('.blend'):copies.append(str(b))
        return original(a,b,*args,**kw)
    monkeypatch.setattr(shutil,'copyfile',copy)
    result=call(shared)
    assert result['report']['verified_version']==1 and not copies
    assert any(r.get('stage')=='capture' for r in result['report']['service_timings']['reuses'])


def test_old_mode_still_makes_isolated_verification_copy(setup_assisted):
    s,e,v,source,graph=setup_assisted
    s.verify_scene('run',scene_path=str(source),perception_ref=str(graph))
    assert Path(v.last_task['target']).name=='target.blend'
    assert 'snapshot_refs' not in v.last_task


def test_lease_reuse_works_across_threads_but_not_after_request(shared,monkeypatch):
    s,e,v,source,graph=shared;seen=[]
    def callback():
        original=ss.digest
        monkeypatch.setattr(ss,'digest',lambda p:pytest.fail('Live lease must avoid rehash'))
        try:
            with ThreadPoolExecutor(2) as pool:
                seen.extend(pool.map(lambda _:ss.scene_digest(v.last_task),range(2)))
        finally:monkeypatch.setattr(ss,'digest',original)
    v.callback=callback;call(shared)
    assert seen==[digest(source)]*2
    assert ss.trusted_ref(v.last_task) is None  # persisted JSON is not a live lease
    recorded=[];old=ss.digest
    monkeypatch.setattr(ss,'digest',lambda p:(recorded.append(p),old(p))[1])
    assert ss.scene_digest(v.last_task)==digest(source) and recorded


@pytest.mark.skipif(os.name!='nt',reason='Windows enforces deny-write/delete leases')
def test_immutable_lease_denies_tamper_but_working_source_can_change(shared):
    s,e,v,source,graph=shared
    def callback():
        with pytest.raises(OSError):Path(v.last_task['target']).write_bytes(b'tamper')
        with pytest.raises(OSError):Path(v.last_task['target']).unlink()
        m=read(source);m['objects']['part']['bbox_max'][0]=3;write(source,m)
    v.callback=callback;result=call(shared)
    assert result['report']['stale']
    assert read(s.paths('run').state)['latest_full_verified'] is None


def test_tampered_checkpoint_rejected_before_model(shared):
    call(shared);s,e,v,source,graph=shared;calls=v.calls
    s.paths('run').checkpoint(1).write_bytes(b'tampered')
    with pytest.raises(ValueError,match='CHECKPOINT_CHANGED'):call(shared)
    assert v.calls==calls


def test_changed_source_during_capture_never_publishes(shared,monkeypatch):
    s,e,v,source,graph=shared;inspect=e.inspect
    def changed(path):
        result=inspect(path);source.write_bytes(source.read_bytes()+b' ');return result
    monkeypatch.setattr(e,'inspect',changed)
    with pytest.raises(ValueError,match='SCENE_CHANGED_DURING_SNAPSHOT'):call(shared)
    assert read(s.paths('run').state)['version']==0 and v.calls==0


def test_changed_dependency_cannot_reuse_capture(shared,monkeypatch):
    s,e,v,source,graph=shared;dep=source.with_suffix('.png');dep.write_bytes(b'old')
    def snapshot(source,target):
        shutil.copyfile(source,target);m=e.inspect(target)
        m['external_dependencies']=[{'path':str(dep),'sha256':digest(dep)}]
        return m
    e.snapshot_external=Mock(side_effect=snapshot)
    call(shared);dep.write_bytes(b'new');call(shared)
    assert e.snapshot_external.call_count==2
    assert read(s.paths('run').state)['version']==2


def test_capture_compare_and_swap_rejects_concurrent_context_change(shared,monkeypatch):
    s,e,v,source,graph=shared;inspect=e.inspect
    def changed(path):
        m=inspect(path);state=read(s.paths('run').state)
        state['graph_version']=state.get('graph_version',0)+1;write(s.paths('run').state,state)
        return m
    monkeypatch.setattr(e,'inspect',changed)
    with pytest.raises(ValueError,match='STALE_CAPTURE'):call(shared)
    assert v.calls==0 and read(s.paths('run').state)['version']==0


def test_identical_blend_in_new_directory_rechecks_relative_dependencies(shared):
    s,e,v,source,graph=shared
    source.with_suffix('.png').write_bytes(b'old texture')
    def snapshot(src,target):
        shutil.copyfile(src,target);m=e.inspect(target)
        dependency=Path(src).with_suffix('.png')
        m['external_dependencies']=[{'path':str(dependency),'sha256':digest(dependency)}]
        return m
    e.snapshot_external=Mock(side_effect=snapshot)
    call(shared)
    moved=source.parent/'other'/'native.blend';moved.parent.mkdir()
    shutil.copyfile(source,moved);moved.with_suffix('.png').write_bytes(b'new relative texture')
    result=s.verify_scene('run',scene_path=str(moved),perception_ref=str(graph))
    assert e.snapshot_external.call_count==2 and result['report']['verified_version']==2
    assert read(s.paths('run').state)['external_scene']['dependencies'][0]['sha256']==digest(moved.with_suffix('.png'))


def test_failed_working_copy_sync_recovers_published_checkpoint(shared,monkeypatch):
    s,e,v,source,graph=shared;original=shutil.copyfile
    def fail(a,b,*args,**kw):
        if Path(b)==s.paths('run').scene:raise OSError('injected copy failure')
        return original(a,b,*args,**kw)
    monkeypatch.setattr(shutil,'copyfile',fail)
    with pytest.raises(OSError,match='injected'):call(shared)
    paths=s.paths('run');assert read(paths.state)['version']==1
    assert (paths.root/'state/pending.json').exists()
    monkeypatch.setattr(shutil,'copyfile',original)
    assert s.initialize('run')['context']['current_version']==1
    assert digest(paths.scene)==digest(paths.checkpoint(1))
    assert not (paths.root/'state/pending.json').exists()


def test_before_binding_rejects_wrong_scene_and_changed_image(tmp_path):
    from native3d.compact_repairs import bind_before
    from PIL import Image
    image=tmp_path/'before.png';Image.new('RGB',(8,8)).save(image)
    snap={'reference_sha256':'ref','graph_version':1,'scene_sha256':'old'}
    report={'verified_version':1,'verification_id':'V1','status':'completed','branches':{'visual':{'status':'completed'}},
        'snapshot':snap,'evidence':[{'evidence_id':'visual_current','path':str(image),'image_sha256':digest(image)}]}
    state={'reports':[report],'versions':{'1':{'sha256':'old'}}}
    t={'compact_attempts':[{}],'compare_version':1,'snapshot':snap,
       'snapshot_refs':{'baseline':{'sha256':'wrong','scene_version':1,'snapshot_id':'S'}}}
    bind_before(t,state);assert 'compact_before' not in t
    t['snapshot_refs']['baseline']['sha256']='old'
    bind_before(t,state);assert t['compact_before']['scene_sha256']=='old'
    del t['compact_before'];Image.new('RGB',(8,8),'red').save(image)
    bind_before(t,state);assert 'compact_before' not in t


def test_geometry_cache_key_unchanged_by_trusted_hash_handoff(tmp_path,monkeypatch):
    from test_geometry_cache import task
    from native3d import geometry_cache as gc
    t=task(tmp_path);q=t['geometry3d_request'];old=gc.signature(t,q)[0]
    t['_parent_verified_scene']={'path':str(Path(t['target']).resolve()),'sha256':digest(Path(t['target'])),'stamp':ss.stamp(t['target'])}
    original=gc._digest
    def digest_other(path):
        if str(path)==t['target']:pytest.fail('Worker rehashed a parent-verified scene')
        return original(path)
    monkeypatch.setattr(gc,'_digest',digest_other)
    assert gc.signature(t,q)[0]==old
    t['_parent_verified_scene']['stamp'][2]+=1
    with pytest.raises(ValueError,match='SOURCE_MISMATCH'):gc.signature(t,q)
