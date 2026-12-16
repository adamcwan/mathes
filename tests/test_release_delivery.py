"""An optional last repair batch never borrows evidence from an older snapshot."""
from types import SimpleNamespace

import pytest

from native3d import external_scene
from native3d.storage import digest


@pytest.mark.parametrize("mode", ["reviewed", "repaired", "stale", "different_bytes", "no_review"])
def test_final_export_is_snapshot_specific(tmp_path, mode):
    (tmp_path / "exports").mkdir()
    image = tmp_path / "current.png"
    image.write_bytes(b"last reviewed render")
    scene = tmp_path / "working.blend"
    scene.write_bytes(b"reviewed")
    report = dict(verification_id="V2", status="completed", verified_version=2,
                  external_scene_sha256=digest(scene), stale=mode == "stale",
                  evidence=[dict(evidence_id="visual_current", path=str(image))],
                  branches={"visual": {"status": "completed"}})
    if mode in ("different_bytes", "repaired"):
        scene.write_bytes(b"edited")
    version = 3 if mode == "repaired" else 2
    state = dict(version=version, latest_full_verified=2, reference_image=str(image),
                 manifest={}, issues={}, reports=[] if mode == "no_review" else [report],
                 external_scene={"path": str(scene), "sha256": digest(scene)})
    paths = SimpleNamespace(root=tmp_path, lock=tmp_path / "lock", checkpoint=lambda v: scene,
                            artifact=lambda p, v, kind, *a: {"kind": kind})
    service = SimpleNamespace(paths=lambda r: paths, _load=lambda p: state,
                              _check_scene=lambda p, s: None, _card=lambda p, s, **kw: kw)
    card = external_scene.export_scene(service, "run", "delivered")
    receipt = card["delivery_snapshot"]
    assert receipt["scene_sha256"] == digest(scene)
    assert card["verification_status"] == receipt["verification_status"]
    if mode == "reviewed":
        assert receipt["image_is_current_verified_snapshot"] and card["coverage"]
        assert card["quality_status"] == "fully_verified"
        return
    assert card["quality_status"] == "not_fully_verified" and not card["coverage"]
    assert receipt["image_path"] is None and receipt["verification_id"] is None
    if mode == "no_review":
        assert receipt["verification_status"] == "not_run"
    else:
        assert receipt["verification_status"] == "not_current"
        assert receipt["last_review"]["verification_id"] == "V2"
        assert receipt["last_review"]["applies_to_export"] is False
        assert card["limitations"]
