import json
from pathlib import Path
import sys
import pytest
from native3d import cli, provision
from native3d.config import ROOT, EXAMPLE, load_config


@pytest.fixture
def home(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ['MATHES_LLM_URL','MATHES_CONFIG','MATHES_GEN_KEY','MATHES_LLM_KEY']:
        monkeypatch.delenv(key,raising=False)
    assert cli.main(['init'])==0
    return tmp_path/'mathes.json'


def test_init_safety_and_offline(home,capsys):
    assert cli.main(['init'])==2
    assert home.read_bytes()==EXAMPLE.read_bytes()
    capsys.readouterr()
    assert cli.main(['models','list'])==0
    names=[r['model'] for r in json.loads(capsys.readouterr().out) if r['selected']]
    assert names==['moge2','sam2','sam3','trellis_cpp']
    with pytest.raises(ValueError):load_config(home)


def test_offline_doctor_and_secret_redaction(home,capsys,monkeypatch):
    monkeypatch.setenv('MATHES_GEN_KEY','private-do-not-log')
    monkeypatch.setenv('MATHES_LLM_KEY','private-key')
    capsys.readouterr()
    assert cli.main(['doctor','--json'])==1
    output=capsys.readouterr().out
    assert 'private-do-not-log' not in output and 'private-key' not in output
    s=json.loads(output)
    assert 'Set the endpoint for main_llm' in s['errors']
    assert s['roles']['taxonomy']['model']=='gpt-5.6-sol'
    assert s['roles']['visual_global_priority']['max_output_tokens']==2048
    assert s['roles']['visual_global_priority']['reasoning_effort']=='medium'
    assert s['capacity']['mesh']['effective']==6


def test_vision_setup_scope(home,monkeypatch,capsys):
    data=json.loads(home.read_text())
    data['local_models']['install']=['moge2','sam2']
    home.write_text(json.dumps(data))
    capsys.readouterr()
    assert cli.main(['setup'])==0
    result=json.loads(capsys.readouterr().out)
    assert len(result['commands'])==3
    assert 'transformers' not in str(result)
    assert not (home.parent/'.runtime').exists()
    calls=[]
    monkeypatch.setattr(provision.subprocess,'run',lambda cmd,check:calls.append(cmd))
    assert cli.main(['setup','--apply'])==0 and result['commands']==calls
    data['paths']['vision_python']=sys.executable
    home.write_text(json.dumps(data))
    calls.clear()
    assert cli.main(['setup','--apply'])==0 and not calls


def test_local_deployment_paths_only(home,monkeypatch):
    skills=home.parent/'local skills'
    src=ROOT/'skills'
    snapshot={p:p.read_bytes() for p in src.rglob('*.md')}
    assert cli.main(['deploy-skills','--destination',str(skills)])==0
    assert (home.parent/'agents/native3d-perception.toml').is_file()
    assert all(p.read_bytes()==b for p,b in snapshot.items())
    body=(skills/'agentic-3d-reconstruction/references/perception.md').read_text('utf8')
    assert home.as_posix() in body and Path(sys.executable).as_posix() in body
    assert 'configs/deployed_codex_compact.json' not in body
    assert (ROOT/'scripts/run_bricks_perception.py').as_posix() in body
    assert (skills/'native3d-perception/SKILL.md').read_bytes()==(src/'native3d-perception/SKILL.md').read_bytes()


def test_explicit_budget(home):
    data=json.loads(home.read_text())
    data['overrides']={'creator_batch':{'run_job_budget':{'enabled':True,'max_jobs':2}}}
    home.write_text(json.dumps(data))
    from native3d.capacity import summary
    assert summary(load_config(home,offline=True))['mesh']['effective']==2
