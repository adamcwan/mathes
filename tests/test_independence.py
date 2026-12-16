import os
import subprocess
import sys
from pathlib import Path

def test_imports_do_not_require_original_or_working_directory(tmp_path):
    root=Path(__file__).resolve().parents[1]
    env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME')}
    code='''from pathlib import Path
import native3d
from native3d.specialists import legacy_imports
legacy_imports()
import agents.asset_llm_wiring, providers.registry
root=Path(native3d.__file__).resolve().parents[1]
assert Path(agents.asset_llm_wiring.__file__).resolve().is_relative_to(root)
assert Path(providers.registry.__file__).resolve().is_relative_to(root)
print("independent imports OK")
'''
    # A source checkout has no installed wheel. Put only this checkout on the isolated path.
    code = "import sys; sys.path.insert(0, sys.argv[1])\n" + code
    p=subprocess.run([sys.executable,'-I','-B','-c',code,str(root)],cwd=tmp_path,env=env,capture_output=True,text=True)
    assert p.returncode==0,p.stderr
