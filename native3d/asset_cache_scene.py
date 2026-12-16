"""Scene identity and admission format for already finished Creator packages.

Scene identity comes from the full reference pixels, never an asset crop, run
name, requested size or member IDs. Package checks describe preparation state;
they are not semantic compatibility rules for a new request.
"""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from PIL import Image, ImageOps

POLICY = 'scene_visual_v2'


@lru_cache(maxsize=256)
def _image_identity(path, size, mtime_ns):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
        h = hashlib.sha256(('scene_rgb_v1:' + str(image.size)).encode())
        h.update(image.tobytes())
        return h.hexdigest()


def scene_identity(context):
    path = (context or {}).get('reference_image')
    if not path:
        return None
    try:
        path = Path(path).resolve(); stat = path.stat()
        return _image_identity(str(path), stat.st_size, stat.st_mtime_ns)
    except (OSError, ValueError):
        return None


def prepared_package(package):
    """The library contains +Z-up/+Y-front, bottom-centred metre packages."""
    if any(package.get(k) != v for k, v in {
        'schema_version': 'native3d_asset_package.v1', 'collection': 'N3D_ASSET',
        'root_object': 'N3D_ROOT', 'up_axis': '+Z', 'front_axis': '+Y',
        'units': 'm', 'origin': 'assembly_bottom_center',
        'size_source': 'measured_packaged_geometry',
    }.items()):
        return False
    size = package.get('size_wdh')
    return (isinstance(size, (list, tuple)) and len(size) == 3 and
            all(isinstance(v, (int, float)) and not isinstance(v, bool) and
                math.isfinite(v) and v > 0 for v in size))


def entry_scene(entry):
    return entry.get('scene_sha256') or scene_identity(entry.get('request', {}).get('context'))


def migrate_index(cache):
    """Idempotent metadata migration; never render, guess a front or edit blobs."""
    from .storage import locked, write
    with locked(cache.root / 'scene_index.lock'):
        with cache.db() as db:
            rows = db.execute('SELECT id,record FROM entries WHERE id NOT IN '
                              '(SELECT id FROM entry_scenes)').fetchall()
        for entry_id, raw in rows:
            entry = json.loads(raw)
            scene = entry_scene(entry)
            state = ('needs_preparation' if not prepared_package(entry.get('package', {}))
                     else 'ready' if scene else 'needs_scene_identity')
            entry.update(scene_sha256=scene, state=state, reuse_policy=POLICY)
            write(cache.root / 'entries' / (entry_id + '.json'), entry)
            with cache.db() as db:
                db.execute('UPDATE entries SET state=?,record=? WHERE id=?',
                           (state, json.dumps(entry), entry_id))
                db.execute('INSERT OR REPLACE INTO entry_scenes VALUES(?,?)', (entry_id, scene))
