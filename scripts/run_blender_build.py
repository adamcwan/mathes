"""Run one owned Blender script with known executable, log and total deadline.

No automatic retry, scene mutation outside the supplied script, or model calls.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from native3d.config import _blender
DEFAULT_BLENDER = _blender()


def run(script, *, blender=DEFAULT_BLENDER, cwd=None, log=None, timeout=900, factory_startup=False):
    from native3d.creator.generation.local_mesh import stop_owned_child
    from native3d.creator.local import process_identity
    from native3d.runtime.storage import write
    script=Path(script).resolve()
    if not script.is_file() or not Path(blender).is_file():
        raise FileNotFoundError('Blender executable and script must exist')
    if not 0<float(timeout)<=86400:
        raise ValueError('Positive finite total timeout of at most one day required')
    cwd=Path(cwd).resolve() if cwd else script.parent
    log=Path(log).resolve() if log else cwd/(script.stem+'.blender.log')
    if log==script:
        raise ValueError('Log must not overwrite the build script')
    log.parent.mkdir(parents=True,exist_ok=True)
    command=[str(blender),'--background']
    if factory_startup:command+=['--factory-startup']
    command+=['--python-exit-code','1','--python',str(script)]
    options={'creationflags':getattr(subprocess,'CREATE_NO_WINDOW',0)} if os.name=='nt' else {'start_new_session':True}
    clock=time.monotonic()
    receipt=log.with_suffix('.process.json')
    with log.open('a',encoding='utf-8') as stream:
        stream.write('\n'+json.dumps({'event':'build_launch','epoch':time.time(),'script':str(script)})+'\n');stream.flush()
        extra_paths=[str(script.parent),str(ROOT)]
        existing_pp=os.environ.get('PYTHONPATH','')
        if existing_pp:extra_paths.append(existing_pp)
        env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8','PYTHONPATH':os.pathsep.join(extra_paths)}
        child=subprocess.Popen(command,cwd=cwd,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
            env=env,**options)
        started={'status':'running','pid':child.pid,'birth':process_identity(child.pid),
                 'script':str(script),'log':str(log),'started_epoch':time.time()}
        try:
            write(receipt,started)
            print(json.dumps(started,ensure_ascii=False),flush=True)
            code=child.wait(timeout=float(timeout))
        except subprocess.TimeoutExpired:
            stop_owned_child(child)
            result={'status':'failed','error_code':'E_BUILD_DEADLINE','seconds':time.monotonic()-clock,
                    'log':str(log),'script':str(script),'pid':child.pid,'owned_child_stopped':True}
            write(receipt,{**started,**result})
            return result
        except BaseException:
            stop_owned_child(child)
            raise
    result={'status':'completed' if code==0 else 'failed','exit_code':code,
            'seconds':time.monotonic()-clock,'log':str(log),'script':str(script),'pid':child.pid}
    write(receipt,{**started,**result})
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--script',type=Path,required=True)
    p.add_argument('--blender')
    p.add_argument('--config')
    p.add_argument('--cwd',type=Path)
    p.add_argument('--log',type=Path)
    p.add_argument('--timeout',type=float,default=900)
    p.add_argument('--factory-startup',action='store_true')
    args=p.parse_args()
    if not args.blender:
        from native3d.config import load_config
        args.blender=load_config(args.config)['runtime']['NATIVE3D_BLENDER']
    result=run(args.script,blender=args.blender,cwd=args.cwd,log=args.log,timeout=args.timeout,factory_startup=args.factory_startup)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    if result['status']!='completed':raise SystemExit(1)


if __name__=='__main__':main()
