"""Run the original canonicalization and full inspector in one local process.

Reload the saved candidate before inspecting, just as the two-process path does.
No reduced mesh probe, changed threshold, visual judgment, or generation occurs.
"""
import json
from pathlib import Path
import subprocess
import tempfile

from .creator_local import managed_run
from .execution_limits import remaining_timeout


def canonicalize_and_validate(blender_command, candidate, *, asset_id, validator,
                              required_parts=None, target_dimensions_m=None,
                              poly_budget=None, timeout_seconds=300):
    from assets.canonicalize import build_canonicalize_bpy
    from state.manifest_inspector import INSPECT_SCRIPT, INSPECT_OK, ManifestInspector
    from assets.validator import AssetValidator
    from state.tool_result import ToolFailure
    from tools.blender.candidate_exec import _normalize_llm_bpy, WRAPPER, EXEC_OK

    candidate=Path(candidate).resolve();blender_command=Path(blender_command)
    if not blender_command.is_file():
        raise ToolFailure.of('E_BLENDER_NOT_FOUND','Blender is unavailable; retained candidate was not processed')
    if not candidate.is_file() or candidate.stat().st_size<64:
        raise ToolFailure.of('E_ASSET_VALIDATION','Candidate is missing or empty')
    inspector=validator.inspector
    if (type(validator) is not AssetValidator or type(inspector) is not ManifestInspector
            or validator.blender_command is None
            or Path(validator.blender_command).resolve()!=blender_command.resolve()
            or Path(inspector.blender_command).resolve()!=blender_command.resolve()):
        raise ToolFailure.of('E_VALIDATOR_NO_INSPECTOR','Full manifest conversion is required for bundled finalization')
    with tempfile.TemporaryDirectory(prefix='ca3d_finalize_') as directory:
        folder=Path(directory);action=folder/'canonical.py';script_path=folder/'finalize.py'
        output=folder/'inspect.json'
        action.write_text(_normalize_llm_bpy(build_canonicalize_bpy(asset_id=asset_id)),encoding='utf-8')
        wrapper=WRAPPER.replace('__CODE__',str(action).replace('\\','\\\\')).replace('__SAVE__',str(candidate).replace('\\','\\\\'))
        inspect=INSPECT_SCRIPT.replace('__OUT_JSON__',str(output).replace('\\','\\\\'))
        code=('import bpy\nexec(compile('+repr(wrapper)+',"canonical_wrapper","exec"),{})\n'
              'bpy.ops.wm.open_mainfile(filepath='+repr(str(candidate))+')\n'
              'exec(compile('+repr(inspect)+',"full_inspector","exec"),{})\n'
              'print("CA3D_FINALIZATION_OK")\n')
        script_path.write_text(code,encoding='utf-8')
        try:
            process=managed_run([str(blender_command),'--background',str(candidate),'--python',str(script_path)],
                capture_output=True,text=True,encoding='utf-8',errors='replace',
                timeout=remaining_timeout(timeout_seconds),stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except subprocess.TimeoutExpired as exc:
            raise ToolFailure.of('E_BLENDER_TIMEOUT','Bundled local finalization timed out; retain the original generation') from exc
        log=(process.stdout or '')+'\n'+(process.stderr or '')
        if process.returncode or not all(marker in log for marker in (EXEC_OK,INSPECT_OK,'CA3D_FINALIZATION_OK')):
            raise ToolFailure.of('E_ASSET_VALIDATION','Full canonicalization and inspection did not both finish',
                                 returncode=process.returncode,stdout_tail=log[-2000:])
        if not output.is_file():
            raise ToolFailure.of('E_MANIFEST_INVALID_JSON','Full inspector output is missing')
        try:raw=json.loads(output.read_text(encoding='utf-8'))
        except (ValueError,OSError) as exc:
            raise ToolFailure.of('E_MANIFEST_INVALID_JSON','Full inspector output could not be read') from exc
    manifest=inspector.manifest_from_payload(raw,candidate,checkpoint_id=0,manifest_version=0)
    return validator.validate_inspected_manifest(manifest,asset_id=asset_id,required_parts=required_parts,
            target_dimensions_m=target_dimensions_m,poly_budget=poly_budget)
