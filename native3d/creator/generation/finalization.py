"""Run canonicalization, inspection and render jobs in Blender."""

import json
import subprocess
import tempfile
import shutil
import uuid
from pathlib import Path
from dataclasses import asdict

from native3d.creator.local import managed_run
from native3d.runtime.execution import remaining_timeout
from native3d.creator.review.cache import digest, file_digest
from native3d.runtime.storage import locked, read, write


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


def render_review_bundle(front, picker, blender_command, source_blend, working_copy, out_dir,
                         *, resolution=None, views=None, exposure=0.0, film_transparent=False,
                         include_world_axes=False, timeout_seconds=480):
    if front.get('review_mode')=='quick_three_v1':
        from native3d.creator.review.quick import render
        return render(front,picker,blender_command,source_blend,working_copy,out_dir)
    from assets import front_yaw_picker
    from tools.scene import asset_studio_render as studio
    from PIL import Image
    if include_world_axes:
        # The optional legacy orientation task retains its separate evidence.
        return studio.render_asset_studio(blender_command, source_blend, working_copy, out_dir,
            resolution=resolution, views=views, exposure=exposure,
            film_transparent=film_transparent, include_world_axes=True, timeout_seconds=timeout_seconds)
    if not views or len(views) != 4:
        raise ValueError('E_JOINT_EVIDENCE_INCOMPLETE: bundled review requires four quality views')
    source, working = Path(source_blend).resolve(), Path(working_copy).resolve()
    before = file_digest(source)
    if before != front['source_sha256']:
        raise RuntimeError('E_JOINT_EVIDENCE_STALE: candidate changed before bundled rendering')
    request = {'source':before, 'views':views, 'resolution':resolution or [512,512],
        'exposure':exposure, 'film_transparent':film_transparent,
        'front_config':asdict(picker.config),
        'blender':{'path':str(Path(blender_command).resolve()),
                   'mtime_ns':Path(blender_command).stat().st_mtime_ns},
        'policy':[file_digest(__file__),file_digest(studio.__file__),file_digest(front_yaw_picker.__file__)]}
    key = digest(request)
    # A sibling of j/, not a deep child, keeps ordinary Windows run IDs valid.
    folder = Path(front.get('job_root') or Path(front['folder']).parent)/'b'/key[:10]
    receipt_path = folder/'render.json'
    with locked(folder/'render.lock',timeout=remaining_timeout(timeout_seconds)):
        old = read(receipt_path,{})
        if old and old.get('key') != key:
            raise RuntimeError('E_JOINT_EVIDENCE_STALE: render key collision; preserve earlier evidence')
        valid = (old and old.get('record_digest') == digest({k:v for k,v in old.items() if k!='record_digest'})
                 and set(old.get('front_paths',{})) == set('ABCD') and len(old.get('quality_paths',[])) == 4
                 and len(old.get('image_sha256',{})) == 8)
        if valid:
            valid = all(Path(p).is_file() and file_digest(p)==h for p,h in old['image_sha256'].items())
        if valid:
            record = old
            calls = 0
        else:
            attempt = folder/uuid.uuid4().hex[:6]
            front_dir, quality_dir = attempt/'f', attempt/'q'
            front_dir.mkdir(parents=True,exist_ok=True)
            quality_dir.mkdir(parents=True,exist_ok=True)
            working.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,working)
            # Keep both existing scripts intact. Reload before the second one:
            # cameras/lights/world changes from the first cannot contaminate it.
            first = picker.build_render_script(front_dir)
            second = studio.build_studio_script(quality_dir,resolution=resolution,views=views,
                exposure=exposure,film_transparent=film_transparent)
            script = ('import bpy\nexec(compile('+repr(first)+',"front_script","exec"),{})\n'
                'bpy.ops.wm.open_mainfile(filepath='+repr(str(working))+')\n'
                'exec(compile('+repr(second)+',"quality_script","exec"),{})\n'
                'print("CA3D_REVIEW_BUNDLE_OK")\n')
            with tempfile.TemporaryDirectory(prefix='ca3d_review_bundle_') as td:
                code = Path(td)/'bundle.py'
                code.write_text(script,encoding='utf-8')
                # Front historically opens the original location; keep relative
                # texture resolution identical before reloading the studio copy.
                process = managed_run([str(blender_command),'--background',str(source),'--python',str(code)],
                    capture_output=True,text=True,encoding='utf-8',errors='replace',
                    timeout=remaining_timeout(timeout_seconds),stdin=subprocess.DEVNULL,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            output = (process.stdout or '')+'\n'+(process.stderr or '')
            if process.returncode or not all(m in output for m in
                [front_yaw_picker.RENDER_OK,studio.RENDER_OK,'CA3D_REVIEW_BUNDLE_OK']):
                raise RuntimeError('E_JOINT_RENDER_INCOMPLETE: both original render passes must finish; '+output[-800:])
            front_paths = picker.collect_rendered_views(front_dir)
            quality_images = studio.collect_studio_images(quality_dir,views)
            paths = [*front_paths.values(),*[Path(x.path) for x in quality_images]]
            for path in paths:
                with Image.open(path) as image:
                    image.verify()
            if file_digest(source) != before:
                raise RuntimeError('E_JOINT_EVIDENCE_STALE: bundled rendering changed the candidate')
            record = {'key':key,'source_sha256':before,'request':request,
                'front_paths':{k:str(p) for k,p in front_paths.items()},
                'quality_paths':[x.path for x in quality_images],
                'image_sha256':{str(p):file_digest(p) for p in paths}}
            record['record_digest'] = digest(record)
            write(receipt_path,record)
            calls = 1
        if file_digest(source) != before:
            raise RuntimeError('E_JOINT_EVIDENCE_STALE: source changed during render delivery')
        front.update(image_paths=record['front_paths'],
            image_sha256={k:record['image_sha256'][p] for k,p in record['front_paths'].items()},
            bundle_signature=key,render_invocations_this_call=calls,bundle_receipt=str(receipt_path))
        write(Path(front['folder'])/'joint_front_views.json',front)
        from state.tool_result import ImageRef
        return [ImageRef(path=p,camera_id=f'v{i:02d}',pass_name='beauty') for i,p in enumerate(record['quality_paths'])]
