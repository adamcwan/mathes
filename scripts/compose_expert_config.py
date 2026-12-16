"""Create a local opt-in config without overwriting the deployed profile."""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from native3d.runtime.chain_plan import MODES,require
from native3d.runtime.storage import read
from native3d.config import config_path,load_config


def compose(base,overlay,automatic=()):
    if set(overlay)!={'perception','expert_chains'} or set(overlay['perception'])!={'expert_chain'}:
        raise ValueError('Expected only the expert chain overlay')
    config={**base,'perception':{**base['perception'],**overlay['perception']},
            'expert_chains':overlay['expert_chains']}
    options={'perception':config['perception']['expert_chain'],**config['expert_chains']}
    for expert,policy in options.items():
        require(expert,('perception','creator','verifier'),'expert')
        require(policy.get('selection','recommended'),MODES,'selection')
        if not 0<=policy.get('wait_seconds',0)<=15:raise ValueError('Invalid wait')
        if expert in automatic:policy['selection']='auto'
    return config


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=config_path())
    parser.add_argument('--overlay',type=Path,default=ROOT/'configs/expert_chains.example.json')
    parser.add_argument('--auto',nargs='+',choices=['perception','creator','verifier'],default=[])
    parser.add_argument('--creator-wait',type=float,help='Bound the optional auto decision in seconds (0..15)')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=compose(load_config(args.base),read(args.overlay),args.auto)
    if args.creator_wait is not None:
        if not 0<=args.creator_wait<=15 or 'creator' not in args.auto:
            parser.error('--creator-wait requires --auto creator and 0..15 seconds')
        result['expert_chains']['creator']['wait_seconds']=args.creator_wait
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf-8') as out:
        json.dump(result,out,ensure_ascii=False,indent=2)
    print(args.out.resolve())


if __name__=='__main__':
    main()
