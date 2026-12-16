"""Keep third-party image/array writers within the Windows path budget."""
import os
import tempfile
from pathlib import Path


def evidence_directory(destination, namespace, key):
    destination = Path(destination)
    # Reserve room for job_00/node_00_overlay.png and other nested artifacts.
    if os.name != 'nt' or len(str(destination.resolve())) <= 200:
        return destination
    persistent = Path(__file__).resolve().parents[3] / '.runtime/evidence'
    roots = [os.environ.get('NATIVE3D_PERCEPTION_CACHE_ROOT'), persistent,
             Path(tempfile.gettempdir()) / 'native3d']
    for root in roots:
        if root is not None and len(str(Path(root).resolve())) <= 130:
            return Path(root).resolve() / namespace / key
    raise OSError('No short evidence cache root; set NATIVE3D_PERCEPTION_CACHE_ROOT')
