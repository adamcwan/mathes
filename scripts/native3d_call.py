"""Unified stdio-MCP bridge and CLI caller for NativeAgent3D service runs.

Usage:
  Serve (background):
    python scripts/native3d_call.py --serve --run-dir ABS_RUN_DIR [--config ABS_CONFIG]
  Call a tool:
    python scripts/native3d_call.py --call initialize --run-dir ABS_RUN_DIR --args req.json --out resp.json
    python scripts/native3d_call.py --call verify_scene --run-dir ABS_RUN_DIR --json '{"run_id":"..."}' --out resp.json
  Stop server:
    python scripts/native3d_call.py --stop --run-dir ABS_RUN_DIR
"""
import argparse
import asyncio
import base64
import datetime
import json
import os
import sys
from pathlib import Path

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RELEASE))
from native3d.config import config_path
DEFAULT_CONFIG = config_path()


async def serve(run_dir: Path, config_path: Path, verifier_profile: str):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    run_dir.mkdir(parents=True, exist_ok=True)
    stop_event = asyncio.Event()
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(RELEASE / 'scripts' / 'serve_release.py'), '--config', str(config_path), '--verifier-profile', verifier_profile],
        cwd=str(RELEASE),
        env=dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8'),
    )
    with (run_dir / 'service.stderr.log').open('a', encoding='utf-8') as err:
        async with stdio_client(params, errlog=err) as (reader_stream, writer_stream):
            async with ClientSession(reader_stream, writer_stream, read_timeout_seconds=datetime.timedelta(seconds=3600)) as session:
                await session.initialize()
                lock = asyncio.Lock()

                async def handle(reader, writer):
                    try:
                        raw = await reader.readline()
                        req = json.loads(raw.decode('utf-8'))
                        if req.get('control') == 'stop':
                            writer.write((json.dumps({'ok': True, 'stopping': True}) + '\n').encode('utf-8'))
                            await writer.drain()
                            stop_event.set()
                            return
                        start = datetime.datetime.now(datetime.timezone.utc).isoformat()
                        async with lock:
                            result = await session.call_tool(req['name'], req.get('arguments', {}))
                        obj = result.model_dump(mode='json')
                        obj['bridge_timing'] = {'start': start, 'end': datetime.datetime.now(datetime.timezone.utc).isoformat()}
                        out = Path(req['out'])
                        out.parent.mkdir(parents=True, exist_ok=True)
                        out.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
                        compact = []
                        for i, item in enumerate(obj.get('content', [])):
                            if item.get('type') == 'text':
                                compact.append(item['text'])
                            elif item.get('type') == 'image' and item.get('data'):
                                img_path = out.with_name(f'{out.stem}_image_{i}.png')
                                img_path.write_bytes(base64.b64decode(item['data']))
                                compact.append('IMAGE_PATH=' + str(img_path))
                        reply = {'ok': not obj.get('isError', False), 'out': str(out), 'content': compact}
                        writer.write((json.dumps(reply, ensure_ascii=False) + '\n').encode('utf-8'))
                        await writer.drain()
                    except Exception as exc:
                        writer.write((json.dumps({'ok': False, 'error': repr(exc)}, ensure_ascii=False) + '\n').encode('utf-8'))
                        await writer.drain()
                    finally:
                        writer.close()
                        await writer.wait_closed()

                server = await asyncio.start_server(handle, '127.0.0.1', 0, limit=32 * 1024 * 1024)
                port = server.sockets[0].getsockname()[1]
                (run_dir / 'bridge_ready.json').write_text(
                    json.dumps({
                        'port': port,
                        'bridge_pid': os.getpid(),
                        'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        'config': str(config_path),
                        'verifier_profile': verifier_profile,
                    }, ensure_ascii=False, indent=2),
                    encoding='utf-8',
                )
                async with server:
                    await stop_event.wait()


async def send(run_dir: Path, payload: dict):
    info = json.loads((run_dir / 'bridge_ready.json').read_text(encoding='utf-8'))
    reader, writer = await asyncio.open_connection('127.0.0.1', int(info['port']), limit=32 * 1024 * 1024)
    writer.write((json.dumps(payload, ensure_ascii=False) + '\n').encode('utf-8'))
    await writer.drain()
    line = await reader.readline()
    writer.close()
    await writer.wait_closed()
    # A redirected caller may use the system code page for text pipes.
    # Escape only the transport JSON. The receipt and console remain UTF-8.
    if not sys.stdout.isatty() and not line.isascii():
        print(json.dumps(json.loads(line), ensure_ascii=True), flush=True)
    else:
        print(line.decode('utf-8'), end='', flush=True)


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='NativeAgent3D MCP bridge and tool caller')
    parser.add_argument('--run-dir', required=True, help='Run directory storing bridge_ready.json and logs')
    parser.add_argument('--serve', action='store_true', help='Run persistent local MCP bridge')
    parser.add_argument('--stop', action='store_true', help='Stop running local MCP bridge')
    parser.add_argument('--config', default=str(DEFAULT_CONFIG), help='Service config JSON path')
    parser.add_argument('--verifier-profile', default='compact', help='Verifier profile')
    parser.add_argument('--call', help='Tool name to invoke')
    parser.add_argument('--args', help='Path to JSON file with tool arguments')
    parser.add_argument('--json', dest='inline_json', help='Inline JSON string with tool arguments')
    parser.add_argument('--out', help='Output JSON path for tool receipt')
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    if args.serve:
        asyncio.run(serve(run_dir, Path(args.config).resolve(), args.verifier_profile))
    elif args.stop:
        asyncio.run(send(run_dir, {'control': 'stop'}))
    elif args.call:
        if not args.out:
            parser.error('--out is required when using --call')
        if args.args:
            arguments = json.loads(Path(args.args).read_text(encoding='utf-8-sig'))
        elif args.inline_json:
            arguments = json.loads(args.inline_json)
        else:
            arguments = {}
        asyncio.run(send(run_dir, {'name': args.call, 'arguments': arguments, 'out': str(Path(args.out).resolve())}))
    else:
        parser.error('Choose one of --serve, --call, or --stop')


if __name__ == '__main__':
    main()
