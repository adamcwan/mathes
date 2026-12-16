"""Local scene, target graph and recording verifier for the snapshot tests."""
from copy import deepcopy

import pytest
from PIL import Image

from native3d.service import SceneService
from native3d.storage import digest, write
from test_service import Engine, MANIFEST, Verifier


@pytest.fixture
def setup_assisted(tmp_path):
    ref = tmp_path / 'reference.png'
    Image.new('RGB', (32, 32), 'white').save(ref)
    scene = tmp_path / 'native.blend'
    manifest = deepcopy(MANIFEST)
    manifest['objects']['part'] = dict(type='MESH', visible=True, center=[0, 0, 0],
                                       bbox_min=[-1, -1, -1], bbox_max=[1, 1, 1],
                                       instance_id='chair', native3d_is_root=True)
    write(scene, manifest)
    graph = tmp_path / 'perception.json'
    write(graph, dict(inventory=[dict(instance_id='chair', label='chair')], relations=[],
                      reference_sha256=digest(ref)))
    engine, verifier = Engine(), Verifier()
    verifier.config = dict(harness_protocol='native_assisted_build_v1', verification={})
    service = SceneService(tmp_path / 'runs', engine, verifier)
    service.initialize('run', 'test', str(ref))
    return service, engine, verifier, scene, graph
