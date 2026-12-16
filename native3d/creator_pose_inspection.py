"""Original rigid yaw plus full inspection; no model or provider calls.

The saved file is inspected at its actual final path. A durable before-image
protects the in-place operation. Only a returned (terminated-child) failure is
restored. An exception or interrupted spawn is unknown, never another rotation.
"""
from pathlib import Path

from .creator_normalization import normalize_with_inspection,blender_identity
from .creator_review_cache import digest,file_digest
from .storage import locked,read,write


def _signed(row):
    return {**row,'record_digest':digest(row)}


def apply_with_inspection(blender,blend,folder,code,*,timeout_seconds=300):
    from assets import apply_yaw
    from state.atomic_io import atomic_copy
    from state.sync_coordinator import ExecutionResult
    blend=Path(blend).resolve();folder=Path(folder)
    path=folder/'pose_apply.json'
    signature=digest({'source_path':str(blend),'code':code,'blender':blender_identity(blender),
                      'policy':[file_digest(__file__),file_digest(apply_yaw.__file__)]})
    with locked(folder/'pose_apply.lock'):
        current=file_digest(blend);old=read(path,{})
        if old:
            if old.get('record_digest')!=digest({k:v for k,v in old.items() if k!='record_digest'}):
                raise RuntimeError('E_FRONT_APPLY_UNKNOWN: changed local pose receipt; retain original mesh')
            if old.get('signature')!=signature:
                raise RuntimeError('E_FRONT_APPLY_UNKNOWN: local pose contract changed; do not reapply')
            if old.get('status')=='completed' and old.get('after_sha256')==current:
                return ExecutionResult(ok=True,stdout='CA3D_POSE_ALREADY_COMPLETED')
            if old.get('status')!='failed_restored' or old.get('before_sha256')!=current:
                raise RuntimeError('E_FRONT_APPLY_UNKNOWN: unresolved local transform; do not reapply')
        backup=folder/('before_'+current[:12]+'.blend')
        if backup.exists():
            if file_digest(backup)!=current:
                raise RuntimeError('E_FRONT_APPLY_UNKNOWN: before-image changed; retain both files')
        else:
            atomic_copy(blend,backup)
        # Confirm the copy before recording permission to mutate this candidate.
        if file_digest(backup)!=current or file_digest(blend)!=current:
            raise RuntimeError('E_FRONT_APPLY_UNKNOWN: candidate changed before pose application')
        journal={'schema_version':1,'signature':signature,'status':'applying','before_sha256':current,
                 'source_path':str(blend),'backup':str(backup)}
        write(path,_signed(journal))
        # A raised exception deliberately leaves "applying" and the backup.
        # managed_run returns only after the actual child exits (including kill
        # and communicate on timeout). No automatic second execute is allowed.
        result=normalize_with_inspection(blender,blend,blend,code,
            timeout_seconds=timeout_seconds,capture_kind='pose')
        if not result.ok:
            if file_digest(backup)!=current:
                raise RuntimeError('E_FRONT_APPLY_UNKNOWN: failed pose has no valid before-image')
            atomic_copy(backup,blend)
            if file_digest(blend)!=current:
                raise RuntimeError('E_FRONT_APPLY_UNKNOWN: failed pose restoration is unconfirmed')
            write(path,_signed({**journal,'status':'failed_restored','error_code':result.error_code}))
            return result
        write(path,_signed({**journal,'status':'completed','after_sha256':file_digest(blend)}))
        return result
