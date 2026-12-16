"""Index existing finished packages by full reference scene, without inference.

Unconfirmed fronts stay in needs_preparation, outside the ready library. This
never labels an unknown orientation as a verified front or edits old Blender files.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from native3d.config import load_config
from native3d.asset_cache import AssetCache
from native3d.asset_cache_scene import POLICY
from native3d.storage import read,write


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();cache=AssetCache(load_config(args.config))
    with cache.db() as db:entries=[json.loads(r[0]) for r in db.execute('SELECT record FROM entries')]
    result={'policy':POLICY,'counts':dict(Counter(e['state'] for e in entries)),
        'model_calls':0,'blender_calls':0,'records':[{
            'entry_id':e['id'],'state':e['state'],'scene_sha256':e.get('scene_sha256'),
            'asset_id':e['request']['spec']['asset_id'],'source':e.get('provenance'),
            'up_axis':e['package'].get('up_axis'),'front_axis':e['package'].get('front_axis'),
        } for e in entries]}
    write(args.report,result);print(json.dumps({k:v for k,v in result.items() if k!='records'}))


if __name__=='__main__':main()
