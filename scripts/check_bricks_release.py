"""Fresh deployed stdio and Blender readiness; no generation/model requests."""
import argparse
import asyncio
import uuid
import json
import os
from pathlib import Path
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT=Path(__file__).resolve().parents[1]
PYTHON=Path(sys.executable)


async def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,help='Run a Blender initialization with this local image')
    sys.path.insert(0,str(ROOT))
    from native3d.config import config_path, load_config
    parser.add_argument('--config',type=Path)
    options=parser.parse_args()
    reference=options.reference
    if reference is not None:
        reference=reference.resolve(strict=True)
    settings=config_path(options.config)
    cfg=load_config(settings)
    args=[str(ROOT/'scripts/serve_release.py'),'--config',str(settings),
          '--verifier-profile','compact']
    params=StdioServerParameters(command=str(PYTHON),args=args,cwd=str(ROOT),
        env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'})
    async with stdio_client(params) as (reader,writer):
        async with ClientSession(reader,writer) as session:
            hello=await session.initialize();tools=(await session.list_tools()).tools
            names={t.name for t in tools}
            required={'initialize','get_context','create_asset_batch','get_asset_batch',
                'await_asset_batch','manage_asset','verify_scene','read_artifact','finish','get_runtime_status'}
            assert required <= names, sorted(required-names)
            verify=next(t for t in tools if t.name=='verify_scene')
            assert {'repair_attempts','asset_bindings','geometry3d_request'} <= set(verify.inputSchema['properties'])
            report={'status':'tools_ok','tools':sorted(names),'tool_description_characters':sum(len(t.description or '') for t in tools),
                'server_instructions':hello.instructions,'mesh_provider':cfg['generation']['mesh_provider'],
                'mesh_slots':cfg['creator_batch']['mesh_stage_slots'],
                'mesh_fallback':cfg['generation']['mesh_fallback'],
                'geometry_tools':cfg['verification']['geometry_tools'],
                'verifier_model':cfg['verification']['api']['model'],
                'api_provider':cfg['verification']['api'].get('provider'),
                'api_reasoning_effort':cfg['verification']['api'].get('reasoning_effort'),
                'recommendation_quotas':cfg['verification']['compact'],
                'new_model_calls':0,'new_generation_calls':0}
            if reference is not None:
                result=await session.call_tool('initialize',{'run_id':'deployment_check_'+uuid.uuid4().hex[:12],
                    'goal':'Readiness probe only; no asset generation or verification inference.',
                    'reference_image':str(reference)})
                if result.isError:
                    raise RuntimeError('Blender readiness probe failed')
                for part in result.content:
                    if getattr(part,'type',None) == 'text':
                        receipt=json.loads(part.text)
                        if receipt.get('ok') is False:
                            raise RuntimeError('Blender initialization failed. Check paths.blender and the run directory.')
                report['blender_initialize']='completed'
            else:
                report['blender_initialize']='skipped_missing_reference'
            path=Path(cfg['runtime']['NATIVE3D_RUNS_ROOT'])/'stdio_readiness.json';path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(report,indent=2),encoding='utf-8')
            print(json.dumps(report),flush=True)


if __name__=='__main__':asyncio.run(main())
