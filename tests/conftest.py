"""Exercise this checkout even on machines with other skill releases installed."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def installed_skills(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("skill_install")
    skills = workspace / "skills"
    subprocess.run([
        sys.executable, "-B", str(ROOT / "scripts/deploy_native_skills.py"),
        "--source-root", str(ROOT / "skills"),
        "--destination", str(skills),
        "--agents-destination", str(workspace / "agents"),
        "--record", str(workspace / "deployment.json"),
    ], check=True, cwd=workspace)
    return skills


@pytest.fixture(autouse=True, scope="session")
def service_environment(tmp_path_factory):
    # The real service normally supplies this before loading the reference helpers.
    with pytest.MonkeyPatch.context() as env:
        if "NATIVE3D_DEPENDENCY_ROOT" not in os.environ:
            env.setenv("NATIVE3D_DEPENDENCY_ROOT", str(tmp_path_factory.mktemp("model_root")))
        yield
