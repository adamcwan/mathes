"""Guard that scientific extensions load before the service starts workers."""
import runpy
import sys
import types
from pathlib import Path
import pytest


@pytest.mark.parametrize('geometry_settings', [{'enabled': True}, {'signature_timeout_seconds': 10}])
def test_service_preloads_geometry_dependencies_before_server(monkeypatch, tmp_path, capsys, geometry_settings):
    import json
    config = tmp_path / 'config.json'
    current = json.loads((Path(__file__).resolve().parents[1] / 'configs/deployed_codex_compact.json').read_text('utf-8'))
    current['verification']['geometry_tools'] = geometry_settings
    config.write_text(json.dumps(current), encoding='utf-8')
    loaded = []
    import builtins
    original = builtins.__import__

    def recording_import(name, *args, **kwargs):
        if name in ('scipy.optimize', 'scipy.spatial'):
            loaded.append(name)
            return types.ModuleType('scipy')
        return original(name, *args, **kwargs)

    def start_server(runtime):
        assert runtime.path == config.resolve()
        assert loaded == ['scipy.optimize', 'scipy.spatial']
        loaded.append('server')

    monkeypatch.setattr(builtins, '__import__', recording_import)
    monkeypatch.setitem(sys.modules, 'native3d.deployment', types.SimpleNamespace(start_server=start_server))
    monkeypatch.setattr(sys, 'argv', ['serve_release.py', '--config', str(config)])
    runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/serve_release.py'))
    assert loaded[-1] == 'server'
    assert 'geometry_dependencies_preloaded' in capsys.readouterr().err
