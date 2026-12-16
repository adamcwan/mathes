import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from native3d.gateway_runtime import connection_evidence
from native3d.inference import complete,last_request_receipt
from native3d.storage import write,read


def test_connect_refused_is_unsent_but_read_error_is_unknown():
    outer=RuntimeError('transport');outer.__cause__=httpx.ConnectError('local refused')
    info=connection_evidence(outer)
    assert info['request_delivery']=='not_sent' and info['unknown_outcome'] is False
    assert [x['type'] for x in info['exception_chain']]==['RuntimeError','ConnectError']
    outer.__cause__=httpx.ReadError('response lost')
    assert connection_evidence(outer)['unknown_outcome']


def test_every_request_checks_gateway_and_never_posts_after_failed_preflight(tmp_path):
    post=Mock(return_value=SimpleNamespace(model='offline',usage=None))
    ensure=Mock()
    client=SimpleNamespace(base_url='http://127.0.0.1:8792/v1',_native3d_gateway_state=str(tmp_path),
          _native3d_gateway_ensure=ensure,chat=SimpleNamespace(completions=SimpleNamespace(create=post)))
    complete(client,{'model':'offline','messages':[]});complete(client,{'model':'offline','messages':[]})
    assert ensure.call_count==2 and post.call_count==2
    ensure.side_effect=RuntimeError('E_GATEWAY_CIRCUIT_OPEN')
    with pytest.raises(RuntimeError):complete(client,{'model':'offline','messages':[]})
    assert post.call_count==2
    receipt=last_request_receipt(client)
    assert receipt['model_requests']==0 and receipt['request_delivery']=='not_sent'
    assert not list(tmp_path.rglob('pending.json'))


def test_known_unsent_failure_does_not_quarantine_or_retry(tmp_path):
    post=Mock(side_effect=httpx.ConnectError('refused'))
    client=SimpleNamespace(base_url='http://127.0.0.1:8792/v1',_native3d_gateway_state=str(tmp_path),
           chat=SimpleNamespace(completions=SimpleNamespace(create=post)))
    with pytest.raises(httpx.ConnectError):complete(client,{'model':'offline','messages':[]})
    assert post.call_count==1 and not last_request_receipt(client)['unknown_outcome']
    assert not list(tmp_path.rglob('pending.json'))


def test_cached_creator_does_not_skip_gateway_check(tmp_path,monkeypatch):
    from native3d.specialists import Specialists
    from native3d.storage import RunPaths
    check=Mock();monkeypatch.setattr('native3d.deployment.check_creator_endpoint',check)
    s=Specialists();p=RunPaths(tmp_path/'run')
    cached=object();s._creators[str(p.root)]=cached
    assert s.creator(p,SimpleNamespace()) is cached
    assert s.creator(p,SimpleNamespace()) is cached
    assert check.call_count==2


def test_verifier_preflight_happens_before_scene_ingest(tmp_path,monkeypatch):
    from native3d.service import SceneService
    engine=Mock();s=SceneService(tmp_path,engine,SimpleNamespace(config={'verification':{'mode':'api_fixed'}}))
    monkeypatch.setattr('native3d.deployment.check_verifier_endpoint',Mock(side_effect=RuntimeError('offline gateway')))
    ingest=Mock();monkeypatch.setattr('native3d.external_scene.ingest',ingest)
    with pytest.raises(RuntimeError,match='offline gateway'):s.verify_scene('run',scene_path='no.blend')
    ingest.assert_not_called();engine.inspect.assert_not_called()


def test_known_not_sent_retained_mesh_can_resume_once(tmp_path):
    from native3d.specialists import legacy_imports
    legacy_imports()
    from assets.contracts import AssetJob
    from native3d.creator_review_recovery import record_failure,recovery_card,request_resume
    job=AssetJob(job_id='a',request_id='r',idempotency_key='k',parent_run_id='run',
                 asset_id='a',display_name='a',strategy_requested='3d_gen')
    job.status='FAILED_RETRYABLE';job.error_code='E_FAST_VERIFY'
    mesh=tmp_path/'candidate.blend';mesh.write_bytes(b'existing mesh')
    record_failure(tmp_path,job,mesh,{'request_id':'r','request_delivery':'not_sent','unknown_outcome':False})
    card=recovery_card(tmp_path,job)
    assert card['allowed'] and card['reason']=='known_not_sent' and card['new_generation_requests']==0
    request_resume(tmp_path,job)
    assert not recovery_card(tmp_path,job)['allowed']
