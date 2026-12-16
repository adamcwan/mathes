from pathlib import Path
import json,os,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from native3d.verifier.runtime import load_runtime
runtime=load_runtime()
runtime.apply_environment()
settings=runtime.config
# Load native scientific extensions on the process main thread, before the
# MCP executor/Creator workers exist. On Windows their first import from a
# numeric worker can spend minutes in extension-module initialization.
geometry_tools=settings.get('verification',{}).get('geometry_tools',{})
if geometry_tools and geometry_tools.get('enabled',True):
 tick=time.perf_counter()
 import scipy.optimize
 import scipy.spatial
 print(json.dumps({'event':'geometry_dependencies_preloaded',
                   'seconds':round(time.perf_counter()-tick,6)}),file=sys.stderr,flush=True)
from native3d.runtime.deployment import start_server
start_server(runtime=runtime)
