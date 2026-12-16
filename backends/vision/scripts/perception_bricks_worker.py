"""Synchronous native-model worker; never imports native BLAS in an asyncio loop."""
import argparse
import json
import os
import sys
import time
from contextlib import redirect_stdout,redirect_stderr
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--image',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
    start=time.time()
    # Keep this stream alive for logging handlers initialized by model imports.
    log=(out/'providers.log').open('a',encoding='utf-8',buffering=1)
    with redirect_stdout(log),redirect_stderr(log):
        import scipy.linalg
        import torch
        if 'sam3' in os.getenv('MATHES_MODELS','sam3').split(','):
            from transformers import Sam3Model,Sam3Processor
        from pipeline.bricks import PerceptionBricks
        from perception_bricks_mcp import compute_batch
        session=PerceptionBricks(args.image,out/'evidence')
    print(json.dumps({'type':'ready','startup_seconds':time.time()-start,'scipy_version':scipy.__version__,
                     'scipy_path':scipy.__file__,'native_import_context':'synchronous worker before requests'}),flush=True)
    counter=0
    try:
        for line in sys.stdin:
            request=json.loads(line)
            if request.get('shutdown'):break
            if request.get('release_models'):
                with redirect_stdout(log),redirect_stderr(log):
                    session.close()  # Retain CPU node results, release provider/GPU contexts.
                print(json.dumps({'id':request['id'],'released':True}),flush=True)
                continue
            counter+=1
            try:
                with redirect_stdout(log),redirect_stderr(log):
                    value=compute_batch(session,request['requests'],out,counter)
                print(json.dumps({'id':request['id'],'value':value},ensure_ascii=False,allow_nan=False),flush=True)
            except Exception as exc:print(json.dumps({'id':request['id'],'error':str(exc)}),flush=True)
    finally:
        session.close()
        log.close()


if __name__=='__main__':main()
