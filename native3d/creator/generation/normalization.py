"""Normalize geometry and inspect the canonical pose."""

import json
import os
import tempfile
from pathlib import Path

from native3d.creator.review.cache import digest, file_digest
from native3d.runtime.storage import read, write, locked
from native3d.runtime.execution import remaining_timeout


def policy():
    from assets import strategy
    from state import manifest_inspector,scene_manifest
    from tools.blender import candidate_exec
    return [file_digest(p) for p in [__file__,strategy.__file__,manifest_inspector.__file__,
                                    scene_manifest.__file__,candidate_exec.__file__]]


def blender_identity(executable):
    path=Path(executable).resolve()
    return {'path':str(path),'mtime_ns':path.stat().st_mtime_ns,'bytes':path.stat().st_size}


def normalize_with_inspection(blender_command,source,target,code,*,timeout_seconds=300,capture_kind='normalization'):
    from state.manifest_inspector import INSPECT_SCRIPT,INSPECT_OK
    from state.sync_coordinator import ExecutionResult
    from tools.blender.candidate_exec import execute_candidate
    target=Path(target)
    with tempfile.TemporaryDirectory(prefix='ca3d_norm_inspect_') as directory:
        output=Path(directory)/'inspect.json'
        inspect=INSPECT_SCRIPT.replace('__OUT_JSON__',str(output).replace('\\','\\\\'))
        result=execute_candidate(blender_command,source,target,code,
            # Preserve the original normalization + default inspector budget;
            # the speed target is not a reason to shorten a valid asset's time.
            timeout_seconds=remaining_timeout(timeout_seconds+120),post_save_script=inspect)
        if not result.ok:return result
        if INSPECT_OK not in ((result.stdout or '')+'\n'+(result.stderr or '')) or not output.is_file():
            return ExecutionResult(ok=False,error_code='E_MANIFEST_INSPECT',
                error_message='Normalization completed without full inspection; retain generated mesh')
        try:
            payload=json.loads(output.read_text(encoding='utf-8'))
            if not isinstance(payload,dict):raise ValueError('Expected full manifest object')
        except (OSError,ValueError) as exc:
            return ExecutionResult(ok=False,error_code='E_MANIFEST_INVALID_JSON',error_message=str(exc)[:300])
    try:
        receipt={'schema_version':1,'capture_kind':capture_kind,'source_path':os.path.normcase(str(target.resolve())),
                 'blend_sha256':file_digest(target),'payload':payload,
                 'policy':policy(),'blender':blender_identity(blender_command)}
        receipt['record_digest']=digest(receipt)
        write(target.parent/'ninspect.json',receipt)
    except OSError:
        # The optional cache cannot reject a successfully normalized candidate.
        # Workspace sync performs its original fresh inspection on a cache miss.
        pass
    return result


def captured_manifest(blend,inspector,*,checkpoint_id,manifest_version,diagnostics=None):
    from state.manifest_inspector import ManifestInspector
    if type(inspector) is not ManifestInspector:return None
    blend=Path(blend)
    try:
        row=read(blend.parent/'ninspect.json',{})
        if not isinstance(row,dict) or row.get('schema_version')!=1:return None
        if row.get('source_path')!=os.path.normcase(str(blend.resolve())):return None
        if row.get('record_digest')!=digest({k:v for k,v in row.items() if k!='record_digest'}):return None
        if not isinstance(row.get('payload'),dict):return None
        if row.get('policy')!=policy() or row.get('blender')!=blender_identity(inspector.blender_command):return None
        if row.get('blend_sha256')!=file_digest(blend):return None
        manifest=inspector.manifest_from_payload(row['payload'],blend,
            checkpoint_id=checkpoint_id,manifest_version=manifest_version)
        if manifest.blend_sha256!=row['blend_sha256']:return None
        if diagnostics is not None:diagnostics['capture_kind']=row.get('capture_kind','normalization')
        return manifest
    except (OSError,ValueError,KeyError,TypeError):
        return None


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
