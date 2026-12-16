"""Real brick/adapter test using an explicitly retained first-pass inventory.

No model calls, scene rebuild or provider fallback. Use a new output per run.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from native3d import perception_inventory_flow as flow
from native3d.config import config_path,load_config
from native3d.storage import read, write, digest


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--inventory', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--geometry-provider', choices=flow.GEOMETRY_PROVIDERS, required=True)
    p.add_argument('--mask-provider', choices=flow.MASK_PROVIDERS, default='sam3')
    p.add_argument('--detector-provider', choices=flow.DETECTOR_PROVIDERS, default='dino')
    p.add_argument('--config', type=Path, default=config_path())
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    inventory = flow.validate_inventory(read(a.inventory))
    invocation = read(a.inventory.parent / 'invocation.json', {})
    if invocation.get('reference_sha256') and invocation['reference_sha256'] != digest(a.image):
        raise ValueError('Retained inventory belongs to another image')
    selected = flow.providers({'geometry_provider': a.geometry_provider, 'mask_provider': a.mask_provider, 'detector_provider': a.detector_provider})
    requests = flow.build_requests(inventory, selected)
    write(a.out/'requests.json', requests)
    from native3d.dependencies import apply_backend
    compiled = load_config(a.config)
    apply_backend(compiled)
    config = compiled['perception']
    python = config.get('vision_python') or sys.executable
    worker = flow.make_worker(a.image, a.out/'inference', python)
    t = time.perf_counter()
    try:
        value = worker.run(requests)
        tool_seconds = time.perf_counter()-t
        write(a.out/'measurements.json', value['packet'])
    finally:
        worker.close()
    adapter_start = time.perf_counter()
    bundle, private = flow.adapt_measurements(a.image, a.out/'measurements.json', inventory, selected, a.out/'evidence')
    nodes = flow.bind_inventory(inventory, bundle, private)
    geometry = flow.geometry_evidence(bundle, private, nodes)
    write(a.out/'prepared_evidence.json', geometry)
    result = {'providers': selected, 'tool_seconds_including_startup': tool_seconds,
        'adapter_seconds': time.perf_counter()-adapter_start, 'wall_seconds': time.perf_counter()-t,
        'geometry_path': private['geometry'], 'geometry_scale_status': private['geometry_scale_status'],
        'relative_frame_available': geometry['relative_frame_available'], 'camera_intrinsics_available': bool(geometry['camera']['K_pixels']),
        'primary_planes': len(geometry['room']['primary_planes']), 'additional_plane_fits': len(geometry['room']['additional_plane_fits']),
        'candidate_count': len(bundle['candidates']), 'bound_node_count': sum(bool(n['candidates']) for n in nodes['nodes']),
        'transport': value['transport'], 'agent_or_api_calls': 0,
        'brick_failures': [{'recipe': r['recipe'], 'error': r.get('error')} for r in value['packet']['results'] if r.get('status') != 'completed']}
    write(a.out/'provider_check.json', result)
    print(json.dumps(result, ensure_ascii=False))
    if not private['geometry'] or result['brick_failures']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
