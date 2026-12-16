import importlib.util
import json
import sys
from pathlib import Path


def test_custom_deployment_keeps_project_and_global_roles_isolated(tmp_path, monkeypatch):
    script=Path(__file__).resolve().parents[1]/'scripts/deploy_native_skills.py'
    spec=importlib.util.spec_from_file_location('isolated_deploy',script)
    deploy=importlib.util.module_from_spec(spec);spec.loader.exec_module(deploy)
    project=tmp_path/'project';destination=tmp_path/'sandbox/skills'
    for name in deploy.NAMES:
        source=project/'skills'/name;source.mkdir(parents=True)
        (source/'SKILL.md').write_text('---\nname: '+name+'\n---\nInspect reference and submit.','utf-8')
    existing=project/'.codex/agents/native3d-perception.toml'
    existing.parent.mkdir(parents=True);existing.write_text('original project role','utf-8')
    record=tmp_path/'record/deployment.json'
    monkeypatch.setattr(deploy,'ROOT',project)
    monkeypatch.setattr(sys,'argv',['deploy','--source-root',str(project/'skills'),'--destination',str(destination),'--record',str(record)])
    deploy.main()
    assert existing.read_text('utf-8')=='original project role'
    installed=destination.parent/'agents/native3d-perception.toml'
    assert 'Inspect reference and submit.' in installed.read_text('utf-8')
    rows=json.loads(record.read_text('utf-8'))['files']
    assert rows[-1]['deployment_type']=='generated_preloaded_role'


def test_only_external_provider_endpoints_are_accepted():
    import pytest
    from native3d import deployment
    for check, configuration in [
        (deployment.check_creator_endpoint, {"creator_resources": {"managed_gateway": True}}),
        (deployment.check_verifier_endpoint, {"verification": {"api": {"managed_gateway": True}}}),
    ]:
        with pytest.raises(ValueError, match="Configure an existing"):
            check(configuration)
        assert check({}) is None
