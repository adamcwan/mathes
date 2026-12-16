"""Launch one isolated compact Perception task for an arbitrary reference."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    if len(sys.argv)==3 and sys.argv[1]=='--supervise':
        from native3d.perception.task import supervise
        supervise(sys.argv[2]);return
    from native3d.config import config_path, load_config
    p=argparse.ArgumentParser();p.add_argument('--image',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--name',default='reference')
    p.add_argument('--config',type=Path,default=config_path())
    p.add_argument('--model');p.add_argument('--effort',choices=['low','medium','high'])
    p.add_argument('--flow',choices=['inventory'])
    p.add_argument('--geometry-provider',choices=['moge2','da3_small','vggt'])
    p.add_argument('--mask-provider',choices=['sam3','sam2'])
    p.add_argument('--detector-provider',choices=['dino','yolo_world'])
    p.add_argument('--no-pose',action='store_true')
    p.add_argument('--planning-mode',choices=['fixed','bounded','single_chain_3stage','subagent_chain'])
    p.add_argument('--chain-selection',choices=['recommended','explicit','auto'])
    p.add_argument('--chain-template',choices=['camera0_constrained_3stage','bounded_hq'])
    p.add_argument('--chain-attempts',type=int,choices=[1,2])
    p.add_argument('--wait-for',choices=['inventory','core','complete'],default=None)
    p.add_argument('--wait-seconds',type=float,default=None)
    from native3d.perception.bricks.contracts import PAPER_TASKS
    group=p.add_argument_group('Optional Perception brick outputs (separate job)')
    group.add_argument('--brick-task',choices=PAPER_TASKS,nargs='+')
    group.add_argument('--reuse-run',type=Path)
    group.add_argument('--targets-file',type=Path)
    group.add_argument('--target-ids',nargs='+')
    group.add_argument('--allow-priors',action='store_true')
    group.add_argument('--use-inventory-boxes',action='store_true')
    group.add_argument('--grid-cache',type=Path)
    group.add_argument('--reuse-masks',type=Path)
    group.add_argument('--cache-only',action='store_true')
    group.add_argument('--pose-cache',type=Path)
    group.add_argument('--fresh-pose',action='store_true')
    p.add_argument('--deadline',type=int,default=900);a=p.parse_args()
    if a.brick_task:
        from native3d.perception.bricks.executor import run
        if any((a.wait_for,a.wait_seconds is not None,a.planning_mode,a.chain_selection,
                a.chain_template,a.chain_attempts,a.no_pose,a.model,a.effort,a.flow)):
            p.error('Brick outputs are isolated jobs. Do not mix scene scheduling options.')
        if not a.name or a.name in ('.','..') or Path(a.name).name!=a.name:
            p.error('Use a new single directory name for --name')
        from native3d.dependencies import apply_backend
        cfg=load_config(a.config)
        apply_backend(cfg)
        result=run(a.image.resolve(),a.out.resolve()/a.name,cfg,
                   a.brick_task,source=a.reuse_run.resolve() if a.reuse_run else None,
                   targets_file=a.targets_file,target_ids=a.target_ids,geometry=a.geometry_provider,
                   detector=a.detector_provider,mask=a.mask_provider,inventory_boxes=a.use_inventory_boxes,
                   allow_priors=a.allow_priors,grid_cache=a.grid_cache,cache_only=a.cache_only,
                   reuse_masks=a.reuse_masks,
                   pose_cache=a.pose_cache,fresh_pose=a.fresh_pose,deadline=a.deadline)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return
    if any((a.reuse_run,a.targets_file,a.target_ids,a.allow_priors,a.use_inventory_boxes,
            a.grid_cache,a.reuse_masks,a.cache_only,a.pose_cache,a.fresh_pose)):
        p.error('Isolated brick options require --brick-task')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);folder=out/a.name
    # A second launcher invocation collects the retained result, never silently
    # duplicates a still-running or interrupted perception job.
    from native3d.perception.task import control_path
    if folder.exists() and not (control_path(folder)/'spec.json').exists():
        receipt=folder/'receipt.json'
        if receipt.exists():
            retained=json.loads(receipt.read_text('utf-8'))
            if a.planning_mode and retained.get('planning_mode','fixed')!=a.planning_mode:
                raise RuntimeError('Existing result uses a different planning mode; use a new output/name.')
            if a.chain_attempts is not None and retained.get('chain_max_attempts')!=a.chain_attempts:
                raise RuntimeError('Existing result uses a different chain budget; use a new output/name.')
            for key in ('chain_selection','chain_template'):
                if getattr(a,key) and retained.get(key)!=getattr(a,key):
                    raise RuntimeError('Existing result uses a different chain. Use a new output/name.')
            for key in ('geometry','mask','detector'):
                selected=getattr(a,key+'_provider')
                if selected and retained.get('providers',{}).get(key)!=selected:
                    raise RuntimeError('Existing job uses a different provider. Choose a new output directory or job name.')
            if retained.get('protocol') not in ('inventory_bricks_v1','single_chain_3stage_v1','subagent_brick_chain_v1'):
                raise RuntimeError('Existing task uses an incompatible format. Choose a new output directory or name.')
            print(json.dumps(retained,ensure_ascii=False));return
        raise RuntimeError('Original Perception folder exists; inspect its retained process/log instead of starting another job.')
    cfg=load_config(a.config)
    provider=cfg.get('perception',{})
    if provider.get('bricks_flow','inventory') != 'inventory':
        p.error('Use the bundled inventory flow')
    a.wait_for=a.wait_for or 'inventory'
    from native3d.perception.task import start,collect
    options={'model':a.model or provider['model'], 'effort':a.effort or provider['reasoning_effort'],
             'geometry-provider':a.geometry_provider or provider.get('geometry_provider','moge2'),
             'mask-provider':a.mask_provider or provider.get('mask_provider','sam3'),
             'detector-provider':a.detector_provider or provider.get('detector_provider','dino'),
             'no-pose':bool(a.no_pose or not provider.get('pose_enabled',True))}
    options['config']=str(a.config.resolve())
    mode=a.planning_mode or provider.get('planning_mode','fixed')
    if a.chain_attempts is not None and mode!='bounded':p.error('--chain-attempts requires bounded planning')
    if mode in ('bounded','subagent_chain'):
        # Config providers are defaults, CLI providers are hard constraints.
        # Do not accidentally pin every configured provider in bounded/subagent_chain mode.
        for key in ('geometry','mask','detector'):
            options[key+'-provider']=getattr(a,key+'_provider')
        options['planning-mode']=mode
    elif mode=='single_chain_3stage':
        options['planning-mode']='single_chain_3stage'
    elif a.planning_mode:
        options['planning-mode']=a.planning_mode
    if a.chain_attempts is not None:
        options['chain-attempts']=a.chain_attempts
    if a.chain_selection: options['chain-selection']=a.chain_selection
    if a.chain_template: options['chain-template']=a.chain_template
    start(folder,a.image,options,a.deadline)
    result=collect(folder,a.wait_for,a.wait_seconds if a.wait_seconds is not None else (60 if a.wait_for=='inventory' else a.deadline+5))
    print(json.dumps(result,ensure_ascii=False),flush=True)
    if result.get('status')=='failed':raise SystemExit(1)
    return


if __name__=='__main__':main()
