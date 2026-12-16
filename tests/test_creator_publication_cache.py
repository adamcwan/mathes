from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import threading

import pytest

from native3d.creator_finish_cache import canonical_receipt_current, write_canonical_receipt
from native3d.creator_review_cache import file_digest
from native3d.specialists import legacy_imports

legacy_imports()
from assets.contracts import AssetJob, AssetRevision, ValidationReport, VisualVerificationReport
from assets.service import AssetTaskService
from assets.library import AssetLibrary
from assets import canonicalize, library as library_module
from state.tool_result import ToolFailure


def fixture(tmp_path):
    candidate=tmp_path/'candidate.blend';candidate.write_bytes(b'not-a-live-blender-fixture'*10)
    validation=ValidationReport(ok=True,part_ids=['whole_asset'],bbox_m=[1,1,1],poly_count=12)
    job=AssetJob(job_id='job',request_id='request',idempotency_key='k',parent_run_id='run',
        asset_id='box',display_name='box',strategy_requested='procedural',strategy_resolved='procedural',
        status='REVIEW_READY',revision=1,revisions=[AssetRevision(revision=1,strategy_used='procedural',
            candidate_blend=str(candidate),candidate_sha256=file_digest(candidate),validation=validation,
            visual_verification=VisualVerificationReport(verdict='pass',confidence=.9))])
    service=AssetTaskService(run_id='run',jobs_root=tmp_path/'jobs',library_root=tmp_path/'library',
        blender_command=tmp_path/'not-executed',empty_scene=tmp_path/'empty.blend')
    service.trusted_canonical_receipts=True;service.store.save(job)
    return service,job,candidate,validation


@pytest.mark.parametrize('change',['mesh','constraints','validation','receipt'])
def test_canonical_receipt_requires_unchanged_inputs(tmp_path,change):
    _,job,candidate,validation=fixture(tmp_path)
    write_canonical_receipt(candidate,job,validation)
    assert canonical_receipt_current(candidate,job,validation)
    if change=='mesh':candidate.write_bytes(b'changed')
    elif change=='constraints':job.constraints.poly_budget=10
    elif change=='validation':validation.poly_count=99
    else:(candidate.parent/'canonical.json').write_text('{}')
    assert not canonical_receipt_current(candidate,job,validation)


def test_accept_qualified_revision_does_not_repeat_canonicalization(tmp_path,monkeypatch):
    service,job,candidate,validation=fixture(tmp_path)
    write_canonical_receipt(candidate,job,validation)
    monkeypatch.setattr(canonicalize,'canonicalize_blend_in_place',lambda *a,**kw:pytest.fail('Redundant Blender canonicalization'))
    result=service.manage(action='accept',job_id=job.job_id)
    assert result.ok and service.store.load(job.job_id).status=='PUBLISHED'
    published=service.store.load(job.job_id).published
    assert file_digest(published.blend_path)==file_digest(candidate)
    assert len(service.library.compact_index())==1


def test_modified_reviewed_revision_is_not_accepted(tmp_path,monkeypatch):
    service,job,candidate,validation=fixture(tmp_path)
    write_canonical_receipt(candidate,job,validation);candidate.write_bytes(b'changed-unreviewed-content')
    with pytest.raises(ToolFailure) as error:service.manage(action='accept',job_id=job.job_id)
    assert error.value.error.code=='E_ASSET_CHANGED' and not service.library.compact_index()


def test_interrupted_library_publish_repairs_metadata_without_recopy(tmp_path,monkeypatch):
    _,job,candidate,validation=fixture(tmp_path)
    lib=AssetLibrary(tmp_path/'repair')
    original=library_module.atomic_write_json
    def fail_metadata(path,*a,**kw):
        if Path(path).name=='provenance.json':raise OSError('Injected local metadata failure')
        return original(path,*a,**kw)
    monkeypatch.setattr(library_module,'atomic_write_json',fail_metadata)
    kwargs={'asset_key':'box','candidate_blend':candidate,'validation':validation,'provenance':{'job_id':job.job_id}}
    with pytest.raises(OSError):lib.publish(**kwargs)
    retained=next((tmp_path/'repair').glob('box/versions/*/asset.blend'))
    before=file_digest(retained)
    monkeypatch.setattr(library_module,'atomic_write_json',original)
    result=lib.publish(**kwargs)
    assert file_digest(retained)==before and len(lib.compact_index())==1
    assert all(Path(p).is_file() for p in [result.manifest_path,result.provenance_path,result.validation_path])
    assert lib.publish(**kwargs).version_id==result.version_id
    assert len(lib.compact_index())==1


def test_twelve_parallel_publications_do_not_lose_index_entries(tmp_path):
    _,job,candidate,validation=fixture(tmp_path)
    lib=AssetLibrary(tmp_path/'parallel');barrier=threading.Barrier(12)
    def publish(i):
        barrier.wait(5)
        return lib.publish(asset_key='asset_'+str(i),candidate_blend=candidate,validation=validation,provenance={})
    with ThreadPoolExecutor(max_workers=12) as pool:rows=list(pool.map(publish,range(12)))
    assert len(lib.compact_index())==12 and len({r.asset_key for r in rows})==12


def test_publication_retry_uses_original_qualified_revision(tmp_path,monkeypatch):
    service,job,candidate,validation=fixture(tmp_path)
    counts={'canonical':0,'publish':0}
    def canonical(*a,**kw):
        counts['canonical']+=1;candidate.write_bytes(candidate.read_bytes()+b'-canonical-tags')
        return SimpleNamespace(ok=True)
    monkeypatch.setattr(canonicalize,'canonicalize_blend_in_place',canonical)
    original=service.library.publish
    def fail_once(**kwargs):
        counts['publish']+=1
        if counts['publish']==1:raise OSError('Injected publication failure')
        return original(**kwargs)
    monkeypatch.setattr(service.library,'publish',fail_once)
    with pytest.raises(OSError):service.manage(action='accept',job_id=job.job_id)
    assert service.store.load(job.job_id).status=='PUBLISHING'
    result=service.manage(action='accept',job_id=job.job_id)
    assert result.ok and service.store.load(job.job_id).status=='PUBLISHED'
    assert counts=={'canonical':1,'publish':2}
