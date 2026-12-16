"""Public checkout and configuration isolation."""
import json
from pathlib import Path

import pytest

from native3d.config import EXAMPLE, ROOT, load_config
from native3d.provision import render_skills
from native3d.release_contract import RELEASE_ID


def test_checkout_has_resolvable_templates(tmp_path):
    path = tmp_path / "custom settings" / "mathes.json"
    config = load_config(path, raw=EXAMPLE.read_bytes(), offline=True)
    rendered = render_skills(config, path, tmp_path / "stage")
    sources = ROOT / "skills"
    assert (ROOT / "LICENSE").is_file()
    assert config["release_id"] == RELEASE_ID
    for item in sources.rglob("*.md"):
        output = rendered / item.relative_to(sources)
        assert "{{MATHES_" not in output.read_text("utf8")
    launch = rendered / "agentic-3d-reconstruction/references/perception.md"
    assert path.as_posix() in launch.read_text("utf8")


@pytest.mark.parametrize("field", ["api_key", "access_token", "authorization", "password", "headers"])
def test_config_rejects_inline_credentials_even_in_unused_providers(field):
    raw = json.loads(EXAMPLE.read_text("utf8"))
    raw["providers"]["unused"] = {field: "dummy"}
    with pytest.raises(ValueError, match="inline secret"):
        load_config(raw=json.dumps(raw).encode(), offline=True)


def test_private_account_info_is_not_in_the_default_contract():
    config = load_config(raw=EXAMPLE.read_bytes(), offline=True)
    accounts = config["creator_resources"]["accounts"]
    assert len(accounts) == 1
    assert accounts[0]["key_env"] == "MATHES_GEN_KEY"
    assert not config.get("decomposition", {}).get("enabled")
    assert not config["verification"]["api"].get("managed_gateway")
    assert config["perception"]["planning_mode"] == "subagent_chain"


def test_no_credential_lookup_from_unrelated_directories(tmp_path, monkeypatch):
    from native3d.deployment import load_environment

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NATIVE3D_API_KEY", raising=False)
    monkeypatch.setattr("native3d.deployment.secret", lambda path: pytest.fail("unexpected credential read"))
    load_environment(config={"creator_resources": {}})
    load_environment(config=load_config(raw=EXAMPLE.read_bytes(), offline=True))


def test_standalone_skill_installer_resolves_machine_paths(tmp_path):
    import subprocess
    import sys

    config = tmp_path / "mathes.json"
    config.write_bytes(EXAMPLE.read_bytes())
    dest = tmp_path / "trial skills"
    subprocess.run([
        sys.executable, "-B", str(ROOT / "scripts/deploy_native_skills.py"),
        "--config", str(config), "--destination", str(dest),
        "--record", str(tmp_path / "record" / "deployment.json"),
    ], cwd=tmp_path, check=True)
    text = (dest / "agentic-3d-reconstruction/references/perception.md").read_text("utf8")
    assert config.resolve().as_posix() in text
    assert "{{MATHES_" not in text


def test_bundled_defaults_do_not_point_to_any_key_files():
    from native3d.config import DEFAULTS

    for settings in (DEFAULTS, EXAMPLE):
        contents = json.loads(settings.read_text("utf8"))
        def check(node):
            if isinstance(node, dict):
                assert not {"key_file", "api_key_file", "api_key", "access_token"} & node.keys()
                for value in node.values():
                    check(value)
            elif isinstance(node, list):
                for value in node:
                    check(value)
        check(contents)
