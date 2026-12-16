"""Admit finished, front-aligned packages without inference or scene edits."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from native3d.config import load_config
from native3d.asset_cache import AssetCache
from native3d.storage import read,write


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--candidates',required=True,type=Path)
    p.add_argument('--config',type=Path)
    p.add_argument('--report',required=True,type=Path)
    p.add_argument('--limit',type=int,default=0)
    args=p.parse_args();cfg=load_config(args.config);cache=AssetCache(cfg)
    started=time.monotonic();rows=[];indices={};admitted=set()
    for line in args.candidates.read_text(encoding='utf-8').splitlines():
        candidate=json.loads(line)
        if not candidate.get('job_path'):continue
        if args.limit and len(rows)>=args.limit:break
        row={'record_id':candidate['record_id'],'scene':candidate['scene_run_id'],'asset_id':candidate['asset_id'],'status':'ineligible'}
        try:
            job=read(Path(candidate['job_path']))
            for package_hint in candidate.get('package_candidates',[]):
                path=package_hint['asset_index']
                if path not in indices:indices[path]=read(Path(path),{})
                package=next((a for a in indices[path].get('assets',[]) if a.get('sha256')==package_hint.get('sha256') and a.get('asset_id')==candidate['asset_id']),None)
                if not package:continue
                nodes=[candidate['main_node_exact_id_match']] if candidate.get('main_node_exact_id_match') else []
                members=candidate.get('resolved_member_nodes') or []
                nodes.extend(members.values() if isinstance(members,dict) else members)
                context={'reference_image':candidate.get('scene_reference'),'inventory':nodes,'relations':[]}
                entry=cache.admit(Path(candidate['run_root']),job,candidate.get('request_spec') or
                    {'asset_id':candidate['asset_id'],'description':candidate.get('command',''),'members':candidate.get('declared_members') or [],'required_parts':candidate.get('required_parts') or []},package,context)
                if entry:
                    row.update(status='ready',entry_id=entry['id'],package_sha256=entry['package_sha256']);admitted.add(entry['id']);break
        except Exception as exc:row.update(status='unavailable',error_type=type(exc).__name__,
            error_code=getattr(exc,'winerror',None) or getattr(exc,'errno',None),
            reason=str(exc)[:500] if isinstance(exc,(OSError,ValueError)) else type(exc).__name__)
        rows.append(row)
        if len(rows)%25==0:print(json.dumps({'checked':len(rows),'ready_unique':len(admitted)}),flush=True)
    result={'checked_candidates':len(rows),'ready_unique':len(admitted),'model_calls':0,'blender_calls':0,
            'elapsed_seconds':time.monotonic()-started,'library_root':str(cache.root),'records':rows}
    write(args.report,result)
    print(json.dumps({k:v for k,v in result.items() if k!='records'}))


if __name__=='__main__':main()
