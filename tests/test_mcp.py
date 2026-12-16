import asyncio
import json
import os
import sys
import pytest
from pathlib import Path
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
from native3d.server import build_server,content
from native3d.service import SceneService
from test_service import Engine

def test_real_stdio_discovery_and_errors(tmp_path):
    async def run():
        root=Path(__file__).resolve().parents[1]
        params=StdioServerParameters(command=sys.executable,args=['-m','native3d.server','--config',str(root/'configs/deployed_codex_compact.json'),'--runs-root',str(tmp_path)],cwd=str(root))
        async with stdio_client(params) as (reader,writer):
            async with ClientSession(reader,writer) as client:
                await client.initialize()
                tools=(await client.list_tools()).tools
                names={t.name for t in tools}
                assert names=={'initialize','get_context','verify_scene','manage_asset','read_artifact','finish',
                               'get_runtime_status','create_asset_batch','get_asset_batch','await_asset_batch',
                               'fit_camera','fit_lighting'}
                verify=next(t for t in tools if t.name=='verify_scene')
                assert {'repair_attempts','asset_bindings','geometry3d_request'} <= set(verify.inputSchema['properties'])
                assert 'at most two reviews' in verify.description
                result=await client.call_tool('get_context',{'run_id':'missing'})
                data=json.loads(result.content[0].text)
                assert not data['ok'] and 'not initialized' in data['error']
    asyncio.run(run())

def test_image_content_is_not_just_path(tmp_path):
    from PIL import Image
    p=tmp_path/'image.png';Image.new('RGB',(8,8)).save(p)
    blocks=content({'artifacts':[{'path':str(p),'kind':'image'}]})
    assert blocks[1].type=='image' and blocks[1].data

@pytest.mark.skipif(not os.environ.get('NATIVE3D_TEST_BLENDER'),reason='Local Blender opt-in')
def test_generated_cursor_launcher_real_scene_protocol(tmp_path):
    async def run():
        root=Path(__file__).resolve().parents[1]
        launcher=root/'.cursor/mcp.json'
        if launcher.is_file():
            cfg=json.loads(launcher.read_text())['mcpServers']['native-agent-3d']
        else:
            # Exercise the original strict export protocol without a private launcher.
            settings=json.loads((root/'configs/deployed_codex_compact.json').read_text())
            settings.pop('harness_protocol')
            settings['runtime']['NATIVE3D_BLENDER']=os.environ['NATIVE3D_TEST_BLENDER']
            config=tmp_path/'strict.json'
            config.write_text(json.dumps(settings))
            cfg=dict(command=sys.executable,args=['-m','native3d.server','--config',str(config)],
                     env={'PYTHONPATH':str(root)})
        params=StdioServerParameters(command=cfg['command'],args=cfg['args']+['--runs-root',str(tmp_path)],
            env={**os.environ,**cfg['env']},cwd=str(tmp_path))
        async with stdio_client(params) as (reader,writer):
            async with ClientSession(reader,writer) as client:
                await client.initialize()
                async def call(name,args):
                    result=await client.call_tool(name,args)
                    return json.loads(result.content[0].text)
                r=await call('initialize',{'run_id':'protocol','goal':'No model calls'})
                assert r['ok'],r
                r=await call('execute_code',{'run_id':'protocol','code':'import bpy\nbpy.ops.mesh.primitive_cube_add()',
                    'intent':'add cube','based_on_version':0,'idempotency_key':'one'})
                assert r['ok'],r
                r=await call('get_context',{'run_id':'protocol'})
                assert r['context']['current_version']==1 and not r['context']['verification_current']
                r=await call('finish',{'run_id':'protocol','summary':'not verified'})
                assert not r['ok'] and 'VERIFY_REQUIRED' in r['error']
    asyncio.run(run())
