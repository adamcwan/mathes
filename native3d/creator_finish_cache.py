"""Proof of completed canonicalization for an unchanged immutable revision."""
from pathlib import Path
from .creator_review_cache import digest, file_digest
from .storage import read, write


def _identity(candidate,job,validation):
    from assets import canonicalize, validator
    from tools.blender import candidate_exec
    from state import manifest_inspector, scene_manifest
    return {'revision':1,'candidate_revision':job.revision,'asset_id':job.asset_id,'candidate_sha256':file_digest(candidate),
        'constraints':digest(job.constraints.model_dump(mode='json')),
        'validation':digest(validation.model_dump(mode='json')),
        'policy':[file_digest(canonicalize.__file__),file_digest(candidate_exec.__file__),file_digest(validator.__file__),
                  file_digest(manifest_inspector.__file__),file_digest(scene_manifest.__file__),file_digest(__file__),
                  file_digest(Path(__file__).with_name('creator_finalization.py'))]}


def write_canonical_receipt(candidate,job,validation):
    if not validation.ok:
        raise ValueError('Cannot record a canonical revision with failed validation')
    record=_identity(candidate,job,validation)
    record['record_digest']=digest(record)
    write(Path(candidate).parent/'canonical.json',record)


def canonical_receipt_current(candidate,job,validation):
    if validation is None or not validation.ok:
        return False
    try:
        record=read(Path(candidate).parent/'canonical.json',{})
        return (record.get('record_digest')==digest({k:v for k,v in record.items() if k!='record_digest'})
                and {k:v for k,v in record.items() if k!='record_digest'}==_identity(candidate,job,validation))
    except (OSError,ValueError,TypeError,KeyError):
        return False
