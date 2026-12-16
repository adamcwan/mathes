"""Prepare historical kept packages once, then admit; no asset generation."""
import argparse,json,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from native3d.config import load_config
from native3d.asset_cache import AssetCache
from native3d.asset_cache_scene import scene_identity
from native3d.asset_cache_prepare import ensure_prepared
from native3d.blender import BlenderEngine
from native3d.storage import read,write

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--scene-reference',type=Path);p.add_argument('--run-id',action='append')
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--refresh-previews',action='store_true')
    args=p.parse_args();cfg=load_config(args.config);cache=AssetCache(cfg)
    from native3d.deployment import load_environment
    load_environment(include_creator=False,config=cfg)
    engine=BlenderEngine(cfg['runtime']['NATIVE3D_BLENDER'])
    with cache.db() as db:entries=[json.loads(r[0]) for r in db.execute("SELECT record FROM entries WHERE state='needs_preparation'")]
    scene=scene_identity({'reference_image':str(args.scene_reference)}) if args.scene_reference else None
    entries=[e for e in entries if (not scene or e.get('scene_sha256')==scene) and (not args.run_id or e['provenance']['run_id'] in args.run_id)]
    started=time.monotonic();rows=[]
    def prepare(e):
        row={'entry_id':e['id'],'asset_id':e['request']['spec'].get('asset_id'),'run_id':e['provenance']['run_id']}
        try:
            run_id=e['provenance']['run_id'];job_id=e['provenance']['job_id']
            ref=Path(e['request']['context'].get('reference_image',''))
            roots=[Path(cfg['runtime']['NATIVE3D_RUNS_ROOT'])/run_id]+[r for r in ref.parents if r.name==run_id]
            run=next((r for r in roots if (r/'asset_jobs'/job_id/'job.json').is_file()),None)
            if not run:raise ValueError('original_job_unavailable')
            job=read(run/'asset_jobs'/job_id/'job.json')
            package={**e['package'],'blend_path':str(cache.root/'blobs'/e['package_sha256']/'asset.blend'),
                'sha256':e['package_sha256'],'source_sha256':e['provenance']['published_sha256'],
                'version':job['published']['version_id']}
            prepared=ensure_prepared(engine,package,cfg,cache.root/'preparation'/e['id'])
            admitted=cache.admit(run,job,e['request']['spec'],prepared,e['request']['context'])
            if not admitted:raise ValueError('admission_failed')
            row.update(status='ready',new_entry_id=admitted['id'],front=prepared.get('canonical_front_evidence'),seconds=prepared.get('preparation_seconds'))
        except Exception as exc:row.update(status='pending',error_type=type(exc).__name__,error=str(exc)[:300])
        return row
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(prepare,e) for e in entries]):
            row=future.result();rows.append(row);write(args.report,{'elapsed_seconds':time.monotonic()-started,'records':rows,'generation_calls':0})
            print(json.dumps({k:v for k,v in row.items() if k not in ('front',)},ensure_ascii=False),flush=True)
    refreshed=[]
    if args.refresh_previews:
        from native3d.asset_cache_preview import refresh_entry_preview
        with cache.db() as db:ready=[json.loads(r[0]) for r in db.execute("SELECT record FROM entries WHERE state='ready'")]
        for entry in ready:
            if scene and entry.get('scene_sha256')!=scene:continue
            if args.run_id and entry['provenance']['run_id'] not in args.run_id:continue
            if refresh_entry_preview(cache,entry):refreshed.append(entry['id'])
    write(args.report,{'elapsed_seconds':time.monotonic()-started,'records':rows,'generation_calls':0,'refreshed_previews':refreshed})
    print(json.dumps({'total':len(rows),'ready':sum(r['status']=='ready' for r in rows),'refreshed_previews':len(refreshed),'elapsed_seconds':time.monotonic()-started}))
if __name__=='__main__':main()
