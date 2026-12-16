"""Recover a saved assessment through the configured client without another inference."""
import io
import json
import urllib.request

import pytest

from native3d.fixed_api import recover_request
from native3d.storage import write

ENDPOINT = "https://example.invalid/v1"


@pytest.fixture
def pending(tmp_path, monkeypatch):
    monkeypatch.setenv("NATIVE3D_VERIFIER_API_KEY", "offline-only")
    monkeypatch.delenv("NATIVE3D_API_KEY", raising=False)
    write(tmp_path / "request.json", {
        "request_id": "a" * 32,
        "target_base_url": ENDPOINT,
        "schema": {"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}},
    })
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("unexpected network call"))
    return tmp_path


@pytest.mark.parametrize("state", ["running", "completed"])
def test_recovery_only_queries_the_original_request(pending, monkeypatch, state):
    calls = []

    def get(request, timeout):
        assert request.get_header("Authorization") == "Bearer offline-only"
        calls.append((request.get_method(), request.full_url))
        result = {"state": state}
        if state == "completed":
            result["response"] = {"choices": [{"message": {"content": '{"ok":true}'}}]}
        return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(urllib.request, "urlopen", get)
    record = recover_request(pending, {"base_url": ENDPOINT})
    assert calls == [("GET", ENDPOINT + "/native3d/requests/" + "a" * 32)]
    assert record["model_requests"] == 0 and record["state"] == state
    assert (pending / "recovered_result.json").is_file() == (state == "completed")
    if state == "completed":
        assert record["recovered_without_post"] and record["result"] == {"ok": True}


def test_recovery_rejects_a_different_endpoint(pending):
    with pytest.raises(ValueError, match="original endpoint"):
        recover_request(pending, {"base_url": "https://other.invalid/v1"})


def test_recovery_requires_a_credential(pending, monkeypatch):
    monkeypatch.delenv("NATIVE3D_VERIFIER_API_KEY")
    with pytest.raises(ValueError, match="credential"):
        recover_request(pending, {"base_url": ENDPOINT})
