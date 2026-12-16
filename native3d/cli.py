"""User-facing entry points. The service protocol stays on stdout without CLI banners."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

from .config import ROOT, EXAMPLE, config_path, load_config


def _script(name, args):
    file=ROOT/'scripts'/name
    sys.argv=[str(file),*map(str,args)]
    runpy.run_path(str(file),run_name='__main__')
    return 0


def _print(data):
    print(json.dumps(data,ensure_ascii=False,indent=2))


def main(argv=None):
    parser=argparse.ArgumentParser(prog='mathes')
    parser.add_argument('--config',type=Path,help='Path to mathes.json')
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('init',help='Create mathes.json without overwriting settings')
    p=sub.add_parser('setup',help='Plan a managed vision environment')
    p.add_argument('--apply',action='store_true')
    p.add_argument('--torch-index')
    p=sub.add_parser('doctor',help='Check paths, capacity and model settings offline')
    p.add_argument('--json',action='store_true')
    p.add_argument('--strict',action='store_true')
    p=sub.add_parser('models',help='Inspect selected models or import local files')
    model=p.add_subparsers(dest='action',required=True)
    model.add_parser('list')
    p=model.add_parser('install')
    p.add_argument('names',nargs='*')
    p.add_argument('--from',dest='source',type=Path,required=True)
    p.add_argument('--dry-run',action='store_true')
    sub.add_parser('advisor-install',help='Explicitly download the pinned optional CPU encoder')
    p=sub.add_parser('deploy-skills',help='Deploy path-resolved host instructions to an explicit destination')
    p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--agents-destination',type=Path)
    p=sub.add_parser('serve',help='Start a fresh stdio MCP process')
    p.add_argument('--verifier-profile',choices=['compact'],default='compact')
    sub.add_parser('check',help='Exercise an MCP handshake in a fresh process',add_help=False)
    sub.add_parser('perception',help='Forward arguments to the existing launcher',add_help=False)
    argv=list(sys.argv[1:] if argv is None else argv)
    if '--config' in argv:
        i=argv.index('--config')
        argv=argv[i:i+2]+argv[:i]+argv[i+2:]
    args,extra=parser.parse_known_args(argv)
    if extra and args.command not in ('perception','check'):
        parser.error('unrecognized options: '+' '.join(extra))
    try:
        if args.command=='init':
            path=args.config or Path.cwd()/'mathes.json'
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as dest:
                dest.write(EXAMPLE.read_bytes())
            print(path.resolve())
            return 0
        path=config_path(args.config)
        if args.command in ('serve','perception','check'):
            script={'serve':'serve_release.py','perception':'run_bricks_perception.py',
                    'check':'check_bricks_release.py'}[args.command]
            return _script(script,['--config',path,*extra])
        c=load_config(path,offline=True)
        if 'mathes' not in c:
            parser.error('Provisioning requires the v1 mathes.json format')
        from .dependencies import install_bundle, model_status
        from native3d.runtime.provision import setup, doctor, render_skills
        if args.command=='models':
            if args.action=='list':_print(list(model_status(c)))
            else:_print(install_bundle(c,args.source,args.names,dry_run=args.dry_run))
        elif args.command=='setup':
            _print(setup(c,args.apply,torch_index=args.torch_index))
        elif args.command=='doctor':
            report=doctor(c)
            if args.json:_print(report)
            else:
                print('Ready' if report['ok'] else 'Setup incomplete')
                for k,cap in report['capacity'].items():print(k,'slots',cap['effective'])
                for s in report['errors']:print('ERROR',s)
                for s in report['warnings']:print('WARN',s)
            return int(not report['ok'] or (args.strict and bool(report['warnings'])))
        elif args.command=='advisor-install':
            if 'advisor_minilm' not in c['mathes']['install']:
                parser.error('Select advisor_minilm in local_models.install first')
            os.environ['MATHES_ADVISOR_DIR']=str(Path(c['mathes']['models'])/'advisor')
            return _script('setup_advisor_similarity.py',[])
        elif args.command=='deploy-skills':
            from datetime import datetime, timezone
            dest=args.destination.resolve()
            if dest.is_relative_to((ROOT/'skills').resolve()):
                parser.error('Choose a destination outside the source skill directory')
            batch=Path(c['mathes']['workspace'])/'skill_deployments'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            source=render_skills(c,path,batch/'source')
            deploy=['--config',path,'--destination',dest,'--source-root',source,'--record',batch/'manifest.json',
                    '--agents-destination',args.agents_destination or dest.parent/'agents']
            return _script('deploy_native_skills.py',deploy)
        return 0
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as exc:
        print('mathes:',str(exc),file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
