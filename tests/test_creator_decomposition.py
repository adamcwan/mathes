"""Contract tests for the opt-in Creator post-delivery queue. No external services."""

import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from native3d.asset_package import PACKAGE_VERSION
from native3d.config import EXAMPLE, load_config
from native3d.creator_decomposition import decisions, jobs
from native3d.creator_decomposition.pipeline import Pipeline
from native3d.creator_decomposition.scope import is_assembly
from native3d.measured_candidates import refresh_measured
from native3d.server import build_server
from native3d.service import SceneService
from native3d.storage import digest, read, write

BATCH = "B" + "1" * 24
ITEMS = [{"asset_id": "unit"}]


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("MATHES_LLM_URL", "https://example.invalid/v1")
    monkeypatch.setenv("NATIVE3D_TOOL_ROLE", "host")
    obj = read(EXAMPLE)

    def load():
        return load_config(tmp_path / "mathes.json", raw=json.dumps(obj).encode())

    return obj, load


def test_default_equivalence_and_mcp_visibility(profile, monkeypatch, tmp_path):
    obj, load = profile

    def tools(c):
        mcp = build_server(SceneService(tmp_path, None, SimpleNamespace(config=c)))
        return {x.name: x.inputSchema for x in asyncio.run(mcp.list_tools())}

    disabled = load()
    assert "decomposition" not in disabled
    orig = tools(disabled)
    assert "decompose_asset_batch" not in orig
    fine = obj["modules"]["creator"].pop("fine_grained")
    for k in ["decomposition_assets", "decomposition_llm"]:
        del obj["concurrency"][k]
    assert load() == disabled
    obj["modules"]["creator"]["fine_grained"] = dict(fine, enabled=True)
    cfg = load()
    assert cfg["decomposition"]["limits"] == dict(assets=5, llm=4)
    assert cfg["decomposition"]["api"]["reasoning_effort"] == "high"
    assert {k: v for k, v in cfg.items() if k != "decomposition"} == disabled
    host = tools(cfg)
    assert set(host) - set(orig) == {"decompose_asset_batch", "get_decomposition_batch"}
    assert all(host[k] == v for k, v in orig.items())
    monkeypatch.setenv("NATIVE3D_TOOL_ROLE", "perception")
    assert tools(cfg) == tools(disabled)
    with pytest.raises(ValueError, match="DISABLED"):
        SceneService(
            tmp_path, None, SimpleNamespace(config=disabled)
        ).decompose_asset_batch("test", BATCH, ITEMS, "key")
    assert not (tmp_path / "test").exists()


@pytest.mark.parametrize(
    "k,v",
    [
        ("enabled", 1),
        ("review", True),
        ("cache", "yes"),
        ("max_assets", False),
        ("deadline_seconds", 0),
    ],
)
def test_config_rejects_invalid_values(profile, k, v):
    obj, load = profile
    obj["modules"]["creator"]["fine_grained"][k] = v
    with pytest.raises(ValueError):
        load()


@pytest.fixture
def prepared(profile, tmp_path):
    obj, load = profile
    obj["modules"]["creator"]["fine_grained"]["enabled"] = True
    obj["providers"]["separate"] = dict(
        type="openai_responses",
        api_key_env="EXAMPLE",
        base_url="https://example.invalid/v1",
        models=dict(decomposition="custom"),
        max_concurrency=2,
    )
    obj["modules"]["creator"]["fine_grained"]["llm"] = "separate"
    cfg = load()
    opts = cfg["decomposition"]
    assert opts["api"]["model"] == "custom"
    assert opts["api"]["request_limits"][0][1] == 2
    opts["paths"] = {k: str(tmp_path / "weights") for k in opts["paths"]}
    (tmp_path / "weights").mkdir()
    s = SceneService(tmp_path, None, SimpleNamespace(config=cfg))
    p = s.paths("example")
    p.ensure()
    write(p.state, dict(harness_protocol=cfg["harness_protocol"]))
    index = s._asset_batches().folder("example", BATCH) / "asset_index.json"
    original = p.root / "original.blend"
    original.write_bytes(b"input")
    row = dict(
        asset_id="unit",
        quality_status="keep",
        collection="N3D_ASSET",
        root_object="N3D_ROOT",
        sha256=digest(original),
        blend_path=str(original),
    )
    write(
        index,
        dict(
            schema_version=PACKAGE_VERSION,
            batch_id=BATCH,
            assets=[row, dict(row, asset_id="unapproved", quality_status="reject")],
        ),
    )
    return s, index, original


def submit(s, key="a", items=ITEMS):
    return s.decompose_asset_batch("example", BATCH, items, key)


def done(s, card):
    until = time.monotonic() + 6
    while time.monotonic() < until:
        result = s.get_decomposition_batch("example", card["decomposition_id"])
        if result["status"] == "completed":
            return result["items"][0]
        time.sleep(0.02)
    pytest.fail("No receipt")


def test_submit_nonblocking_idempotent_and_read_only(prepared, monkeypatch):
    s, index, original = prepared
    before = (digest(index), digest(original))
    release = threading.Event()
    active = threading.Event()
    calls = []

    def worker(self, tasks):
        calls.append(len(tasks))
        active.set()
        assert release.wait(5)
        d, a = tasks[0]
        d.mkdir()
        target = d / "assembled.blend"
        target.write_bytes(b"new")
        self.update(
            a["asset_id"],
            status="ready",
            part_count=2,
            stage="done",
            assembled_path=str(target),
            support_path=str(target),
            assembled_sha256=digest(target),
            support_sha256=digest(target),
        )

    monkeypatch.setattr(Pipeline, "run", worker)
    first = submit(s)
    try:
        assert active.wait(3)
        assert submit(s)["decomposition_id"] == first["decomposition_id"]
        assert first["items"][0]["status"] == "queued"
        assert (
            s.get_decomposition_batch("example", first["decomposition_id"])["status"]
            != "completed"
        )
        assert not s.paths("example").scene.exists()
    finally:
        release.set()
    assert done(s, first)["status"] == "ready"
    second = submit(s, "second")
    assert done(s, second)["cached"]
    assert calls == [1]
    assert before == (digest(index), digest(original))
    a = read(index)
    a["assets"][0]["version"] = "v2"
    write(index, a)
    with pytest.raises(ValueError, match="CONFLICT"):
        submit(s)


def test_only_explicit_kept_assets_and_original_fallback(prepared):
    s, index, original = prepared
    for items in (
        [],
        ITEMS + ITEMS,
        [dict(asset_id="absent")],
        [dict(asset_id="unapproved")],
        [dict(asset_id="unit", blend_path="x")],
    ):
        with pytest.raises(ValueError):
            submit(s, items=items)
    with pytest.raises(ValueError):
        s.decompose_asset_batch("example", "../oops", ITEMS, "a")
    with pytest.raises(ValueError):
        s.get_decomposition_batch("example", "../oops")
    assert not (s.paths("example").root / "decompositions").exists()
    s.specialists.config["decomposition"]["paths"]["python"] = "missing_file_py"
    assert done(s, submit(s))["reason"] == "missing_dependencies"
    original.write_bytes(b"edited")
    assert done(s, submit(s, "b"))["reason"] == "source_changed"
    assert original.read_bytes() == b"edited"


def test_stale_job_only_retires_pending_items(tmp_path, monkeypatch):
    p = tmp_path / "index.json"
    data = dict(
        status="running",
        owner={"pid": 1},
        started_at=time.time() - 10,
        expires_at=time.time() + 10,
        items=[dict(status="ready"), dict(status="running")],
    )
    monkeypatch.setattr(jobs, "process_running", lambda x: False)
    write(p, data)
    completed = jobs.current(p)["items"]
    assert completed[0] == {"status": "ready"}
    assert completed[1].pop("elapsed_s") >= 10
    assert completed[1] == dict(stage="done", status="retained", reason="interrupted")
    data["expires_at"] = time.time() - 1
    write(p, data)
    assert jobs.current(p)["items"][1]["reason"] == "deadline"


def test_measured_history_only_drops_exempt_internal_check():
    old = dict(
        issue_id="old",
        objects=["unit"],
        structure_check=dict(detached_groups=[], detached_count=0),
    )
    other = dict(
        issue_id="other",
        objects=["unit"],
        relation_count=1,
        relation_checks=[dict(subject="unit", target="wall", relation="against")],
    )
    rows, audit = refresh_measured(
        [old, other], dict(unit={"state": "assembly_parts_exempt"}), []
    )
    assert [r["issue_id"] for r in rows] == ["other"]
    assert audit[0]["state"] == "assembly_parts_exempt"
    assert len(refresh_measured([old], {}, [])[0]) == 1


def test_fake_or_incomplete_marker_never_bypasses_checks():
    class Obj(dict):
        pass

    root = Obj(
        native3d_segmented_assembly=True,
        native3d_is_root=True,
        native3d_instance_id="i",
        native3d_import_signature="yes",
        native3d_decomposition_request="d",
        native3d_decomposition_id="d",
        native3d_decomposition_sha256="s",
        native3d_asset_sha256="o",
        native3d_source_asset_id="asset",
    )
    root.name = "root"
    root.type = "EMPTY"
    root.children = []
    binding = dict(instance_id="i", objects=["root"])
    receipt = dict(
        root="root", id="d", asset_id="asset", sha256="s", source="o", count=1
    )
    assert not is_assembly(binding, {"root": root}, receipt)
    for i in (0, 1):
        child = Obj(
            native3d_part_id=i,
            native3d_instance_id="i",
            native3d_decomposition_id="d",
            native3d_source_asset_id="asset",
            decomposition_role="support" if not i else "part",
        )
        child.name = "o" + str(i)
        child.type = "MESH"
        root.children.append(child)
        binding["objects"].append(child.name)
    assert is_assembly(binding, {"root": root}, receipt)
    from native3d.creator_decomposition.scope import assembly_members
    extra = Obj(native3d_instance_id="i")
    extra.name, extra.type = "addition", "MESH"
    root.children.append(extra)
    binding["objects"].append(extra.name)
    assert not is_assembly(binding, {"root": root}, receipt)
    assert assembly_members(binding, {"root": root}, receipt) == {"o0", "o1"}
    from types import SimpleNamespace
    support = root.children.pop(0)
    binding["objects"].remove(support.name)
    extra["native3d_source_asset_id"] = "asset"
    assert not assembly_members(binding, {"root": root}, receipt)
    extra.data = SimpleNamespace(polygons=[1])
    assert assembly_members(binding, {"root": root}, receipt) == {"o1"}
    assert not is_assembly(binding, {"root": root}, receipt)
    for key, value in (("native3d_source_asset_id", "other"), ("native3d_instance_id", "other"),
                       ("decomposition_role", "support")):
        extra[key] = value
        assert not assembly_members(binding, {"root": root}, receipt)
        extra.pop(key)
        extra.update(native3d_source_asset_id="asset", native3d_instance_id="i")
    extra.hide_render = True
    assert not assembly_members(binding, {"root": root}, receipt)
    extra.hide_render = False
    assert not assembly_members(binding, {"root": root}, dict(receipt, count=2))
    root.children.insert(0, support)
    binding["objects"].insert(1, support.name)
    extra.update(root.children[1])
    assert not assembly_members(binding, {"root": root}, receipt)
    root.children.pop()
    binding["objects"].pop()
    root.children[-1]["native3d_instance_id"] = "other"
    assert not is_assembly(binding, {"root": root}, receipt)


def test_plan_discards_untrusted_and_duplicate_regions():
    raw = dict(
        route="cells",
        support=[],
        protect=[1],
        repair="local",
        classes=[["a/path", "round", [1, 2, 5, 2]], ["part", "flat", [[2, 3]]]],
    )
    result = decisions.validate(raw, dict(levels=[], shaft=None), 3)
    assert result["items"] == [["a_path", [2], "round"], ["part", [3], "flat"]]


def test_refined_snapshot_is_local_stamped_and_immutable(prepared, monkeypatch):
    from native3d.creator_decomposition.revisions import publish, resolve

    s, index, original = prepared
    manifest = dict(
        batch_id=BATCH,
        asset_id="unit",
        instance_id="first",
        original=digest(original),
        stamp="geometry",
    )
    key = publish(index, manifest, lambda p: p.write_bytes(b"refined"))
    item = dict(asset_id="unit", instance_id="first", source_revision=key)
    source = resolve(index, item, {"sha256": digest(original)})
    assert source["stamp"] == "geometry"
    revised = Path(source["blend_path"])
    assert revised.read_bytes() == b"refined"
    called = []

    def observe(self, tasks):
        for _, asset in tasks:
            called.append(Path(asset["blend_path"]))
            self.update(asset["asset_id"], status="retained", reason="no_supported_cut")

    monkeypatch.setattr(Pipeline, "run", observe)
    assert done(s, submit(s, "rev", [item]))["reason"] == "no_supported_cut"
    assert called == [revised]
    with pytest.raises(ValueError, match="CONFLICT"):
        submit(s, "rev")
    with pytest.raises(ValueError):
        submit(s, "bad", [dict(item, source_revision="../asset.blend")])
    assert (
        done(s, submit(s, "foreign", [dict(item, instance_id="other")]))["reason"]
        == "revision_unavailable"
    )
    revised.write_bytes(b"changed")
    assert done(s, submit(s, "stale", [item]))["reason"] == "revision_unavailable"
    assert called == [revised] and original.read_bytes() == b"input"


def test_bad_revision_does_not_abort_sibling(prepared, monkeypatch):
    s, index, _ = prepared
    data = read(index)
    data["assets"].append(dict(data["assets"][0], asset_id="second"))
    write(index, data)

    def worker(self, tasks):
        for _, asset in tasks:
            self.update(
                asset["asset_id"], status="retained", reason="no_separable_loads"
            )

    monkeypatch.setattr(Pipeline, "run", worker)
    bad = dict(asset_id="unit", instance_id="one", source_revision="R" + "0" * 32)
    card = submit(s, "isolated", [bad, dict(asset_id="second")])
    done(s, card)
    rows = s.get_decomposition_batch("example", card["decomposition_id"])["items"]
    assert [r["reason"] for r in rows] == ["revision_unavailable", "no_separable_loads"]


def test_dropped_side_labels_cannot_reenter_the_plan():
    st = dict(
        levels=[],
        shaft=None,
        regions={str(k): {} for k in (1, 2, 3)},
        planning_ids=[1, 3],
    )
    row = decisions.validate(
        dict(
            route="surface_loads",
            support=[],
            repair="local",
            protect=[2],
            classes=[["unit", "round", [1, 2, 3]]],
        ),
        st,
        3,
    )
    assert row["protect"] == []
    assert [i[1] for i in row["items"]] == [[1], [3]]
