"""Deploy the three project skills, retaining a reviewable before/after record."""
import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from native3d.agent_profile import perception_role
NAMES=('agentic-3d-reconstruction','native3d-perception','native3d-verifier')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--destination',type=Path,default=Path.home()/'.agents/skills')
    parser.add_argument('--record',type=Path,required=True)
    parser.add_argument('--agents-destination',type=Path,default=None)
    parser.add_argument('--source-root',type=Path,help='Copy an already rendered skill tree verbatim')
    parser.add_argument('--config',type=Path,default=None)
    args=parser.parse_args();rows=[]
    if args.destination.resolve().is_relative_to((ROOT/'skills').resolve()):
        parser.error('Choose a destination outside the source skill directory')
    if args.source_root is None:
        from native3d.config import config_path, load_config
        from native3d.provision import render_skills
        args.config=config_path(args.config)
        config=load_config(args.config,offline=True)
        args.source_root=render_skills(config,args.config,args.record.parent/'source')
    baseline_path=args.record.parent/'before_manifest.json'
    baseline={str(Path(r['path']).resolve()):r['before_sha256'] for r in json.loads(baseline_path.read_text(encoding='utf-8'))} if baseline_path.exists() else {}
    for name in NAMES:
        source=args.source_root/name
        for path in source.rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts:continue
            relative=Path(name)/path.relative_to(source);dest=args.destination/relative
            before=hashlib.sha256(dest.read_bytes()).hexdigest() if dest.exists() else None
            shared=dest.exists() and path.samefile(dest)
            if shared:before=baseline.get(str(path.resolve()),before)
            if dest.exists() and not shared:
                backup=args.record.parent/'installed_before'/relative
                if not backup.exists():backup.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(dest,backup)
            if not shared:
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
            after=hashlib.sha256(dest.read_bytes()).hexdigest()
            assert after==hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append({'source':str(path),'installed':str(dest),'before_sha256':before,'after_sha256':after,
                'deployment_type':'existing_shared_source_link' if shared else 'copied'})
    # Preload the exact same specialist instructions. Custom test destinations
    # remain isolated; never change the user's role during a temp deployment.
    role_text,skill_hash=perception_role(args.source_root/'native3d-perception/SKILL.md')
    live_destination=args.destination.resolve()==(Path.home()/'.agents/skills').resolve()
    role_source=(args.record.parent/'generated_agents')/'native3d-perception.toml'
    role_source.parent.mkdir(parents=True,exist_ok=True);role_source.write_text(role_text,encoding='utf-8')
    role_dir=args.agents_destination or (Path.home()/'.codex/agents' if live_destination else args.destination.parent/'agents')
    role_dest=role_dir/'native3d-perception.toml';role_before=hashlib.sha256(role_dest.read_bytes()).hexdigest() if role_dest.exists() else None
    if role_dest.exists() and role_dest.resolve()!=role_source.resolve():
        backup=args.record.parent/'installed_before/agents/native3d-perception.toml'
        if not backup.exists():backup.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(role_dest,backup)
    role_dest.parent.mkdir(parents=True,exist_ok=True)
    if role_dest.resolve()!=role_source.resolve():shutil.copyfile(role_source,role_dest)
    rows.append({'source':str(role_source),'installed':str(role_dest),'before_sha256':role_before,
        'after_sha256':hashlib.sha256(role_dest.read_bytes()).hexdigest(),'skill_sha256':skill_hash,'deployment_type':'generated_preloaded_role'})
    args.record.parent.mkdir(parents=True,exist_ok=True)
    from native3d.config import load_config
    deployment_config=load_config(args.config, offline=True) if args.config else {}
    args.record.write_text(json.dumps({'installed_at':datetime.now(timezone.utc).isoformat(),
        'protocol_revision':deployment_config.get('harness_protocol','native_assisted_build_v1'),
        'deployment_revision':deployment_config.get('deployment_revision','unspecified'),'files':rows,
        'host_refresh':'Reconnect native-agent-3d or open a fresh host session to load updated server/tool schemas and skills.'},indent=2),encoding='utf-8')
    print(json.dumps({'skills':list(NAMES),'files':len(rows),'destination':str(args.destination),'record':str(args.record)}))

if __name__=='__main__':main()
