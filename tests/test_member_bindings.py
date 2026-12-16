"""Explicit member identities and redirected tool responses."""
import asyncio
import json
import sys
from pathlib import Path

import pytest

from native3d.external_scene import bindings_from_tags
from native3d.scene_contract import validate_bindings
from native3d.verification_bindings import resolve


def group():
    return {"objects": {
        "base": dict(instance_id="host", type="EMPTY", native3d_is_root=True),
        "surface": dict(instance_id="host", type="MESH", parent="base"),
    }}


def member(**extra):
    return dict(dict(instance_id="detail", representation="composite_member",
                     represented_by="host"), **extra)


@pytest.mark.parametrize("kind", ["composite_member", "alias"])
@pytest.mark.parametrize("explicit", [True, False])
def test_members_share_one_measured_host(tmp_path, kind, explicit):
    manifest = group()
    manifest["objects"]["base"]["native3d_members_json"] = '["detail"]'
    rows = [member(representation=kind)]
    if explicit:
        rows.append(dict(instance_id="host", root_object="base"))
    path = tmp_path / "bindings.json"
    path.write_text(json.dumps(rows), encoding="utf8")
    bindings, saved = resolve({}, manifest, {}, path=path)
    assert bindings[0]["measurement_scope"] == "unresolved_member"
    assert bindings[0]["objects"] == [] and bindings[0]["assembly_id"] == "host"
    assert saved["detail"]["representation"] == "embedded"
    assert resolve({"verification_binding_specs": saved}, manifest, {}) == (bindings, saved)
    excluded = {n for r in bindings for n in r["objects"]}
    auto, _ = bindings_from_tags(manifest, {}, excluded)
    merged = validate_bindings(bindings + [r for r in auto if r["instance_id"] not in saved], manifest, {})
    assert len(merged) == 2
    assert sorted(n for r in merged for n in r["objects"]) == ["base", "surface"]


@pytest.mark.parametrize("row", [
    member(assembly_id="other"), member(represented_by="missing"),
    member(represented_by="detail"), member(represented_by=None),
    member(root_object="base"), member(objects=["surface"]),
    member(representation="geometry"),
])
def test_invalid_declarations_are_rejected(row):
    with pytest.raises(ValueError):
        resolve({}, group(), {}, [row])


@pytest.mark.parametrize("conflict", ["ambiguous", "empty", "different_host", "real", "claimed"])
def test_explicit_members_cannot_steal_tagged_geometry(conflict):
    manifest = group()
    objects = manifest["objects"]
    rows = [member()]
    if conflict == "ambiguous":
        objects["another"] = dict(objects["base"])
    if conflict == "empty":
        del objects["surface"]
    if conflict == "different_host":
        objects["other"] = dict(instance_id="other", native3d_is_root=True, type="MESH",
                                native3d_members_json='["detail"]')
    if conflict == "real":
        objects["detail"] = dict(instance_id="detail", native3d_is_root=True, type="MESH")
    if conflict == "claimed":
        rows.append(dict(instance_id="other", objects=["surface"]))
    with pytest.raises(ValueError, match="E_BINDINGS_INPUT"):
        resolve({}, manifest, {}, rows)


def test_tool_pipe_reply_is_lossless_under_legacy_decoding(tmp_path):
    reply = {"ok": True, "content": ["\u6d4b\u8bd5 \u2014 \U0001f4a1", '{"text":"a\\nb"}']}
    script = Path(__file__).resolve().parents[1] / "scripts/native3d_call.py"

    async def handler(reader, writer):
        await reader.readline()
        writer.write((json.dumps(reply, ensure_ascii=False) + "\n").encode("utf8"))
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def request():
        async with await asyncio.start_server(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            (tmp_path / "bridge_ready.json").write_text(json.dumps({"port": port}), encoding="utf8")
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-B", str(script), "--run-dir", str(tmp_path), "--call", "sample",
                "--json", "{}", "--out", str(tmp_path / "receipt.json"), stdout=asyncio.subprocess.PIPE)
            data, _ = await asyncio.wait_for(process.communicate(), timeout=20)
            assert process.returncode == 0
            assert data.isascii()
            assert json.loads(data.decode("gbk")) == json.loads(data.decode("utf8")) == reply

    asyncio.run(request())
