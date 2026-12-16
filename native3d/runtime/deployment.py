"""Start the MCP service with explicitly configured model endpoints."""
from __future__ import annotations

import os

from .credentials import read_credential as secret


def check_creator_endpoint(config):
    if config.get('creator_resources', {}).get('managed_gateway'):
        raise ValueError('Configure an existing Creator endpoint in mathes.json')


def check_verifier_endpoint(config):
    if config.get('verification', {}).get('api', {}).get('managed_gateway'):
        raise ValueError('Configure an existing Verifier endpoint in mathes.json')


def load_environment(include_creator=True, config=None):
    """Handle explicit references in expanded configurations used by maintenance tools."""
    from native3d.config import load_config
    cfg = load_config() if config is None else config
    if cfg.get('mathes'):
        # The public configuration resolves credentials at the request boundary.
        return
    if include_creator:
        from native3d.creator.resources import account_key_path
        api = cfg.get('llm_api', {})
        if not os.environ.get('NATIVE3D_API_KEY') and api.get('api_key_file'):
            os.environ['NATIVE3D_API_KEY'] = secret(api['api_key_file'])
        if api.get('base_url'):
            os.environ.setdefault('NATIVE3D_BASE_URL', api['base_url'])
        for account in cfg.get('creator_resources', {}).get('accounts', []):
            name = account.get('key_env')
            if name and account.get('key_file') and not os.environ.get(name):
                path = account_key_path(account)
                if not account.get('optional') or path.is_file():
                    os.environ[name] = secret(path)
    blender = cfg.get('runtime', {}).get('NATIVE3D_BLENDER')
    if blender:
        os.environ.setdefault('NATIVE3D_BLENDER', str(blender))


def start_server(runtime=None):
    from native3d.verifier.runtime import load_runtime
    runtime = runtime or load_runtime()
    runtime.apply_environment()
    runtime.assert_current()
    cfg = runtime.config
    if os.environ.get('NATIVE3D_TOOL_ROLE') != 'perception':
        check_creator_endpoint(cfg)
        check_verifier_endpoint(cfg)
    load_environment(include_creator=cfg.get('specialist_execution') != 'host_native', config=cfg)
    from native3d.server import main
    main(runtime=runtime)
