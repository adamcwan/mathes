"""Execute incremental bpy against a blend and save a candidate blend."""

from __future__ import annotations

import re
import subprocess
from native3d.creator.local import managed_run
import tempfile
import time
from pathlib import Path

from state.sync_coordinator import ExecutionResult

EXEC_OK = "CA3D_EXEC_OK"

COMPAT_PREAMBLE = r'''
import bpy as _bpy_ca3d

def ca3d_bsdf(mat):
    """Return Principled BSDF node; rename to 'Principled BSDF' for legacy LLM code."""
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    for n in nodes:
        if n.type == "BSDF_PRINCIPLED":
            if n.name != "Principled BSDF":
                try:
                    n.name = "Principled BSDF"
                except Exception:
                    pass
            return n
    n = nodes.new("ShaderNodeBsdfPrincipled")
    try:
        n.name = "Principled BSDF"
    except Exception:
        pass
    return n

def _ca3d_alias_principled(mat):
    return ca3d_bsdf(mat)

# Rewrite-friendly helper used after use_nodes=True in patched code paths
'''

WRAPPER = r'''
import bpy
import sys
from pathlib import Path

code_path = Path(r"""__CODE__""")
save_path = Path(r"""__SAVE__""")

try:
    code = code_path.read_text(encoding="utf-8")
    ns = {"bpy": bpy}
    exec(compile(code, str(code_path), "exec"), ns, ns)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    # Avoid same-file background save issues
    bpy.ops.wm.save_as_mainfile(filepath=str(save_path))
    print("CA3D_EXEC_OK")
except Exception:
    import traceback
    traceback.print_exc()
    sys.exit(1)
'''


def _normalize_llm_bpy(
    code: str,
    *,
    runtime_preamble: str | None = None,
    runtime_postlude: str | None = None,
) -> str:
    """Normalize common Blender API differences in generated scripts."""
    patched = code
    patched = patched.replace("bpy.ops.camera.add", "bpy.ops.object.camera_add")
    patched = patched.replace("bpy.ops.light.add", "bpy.ops.object.light_add")
    patched = patched.replace("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE")
    patched = re.sub(
        r"(\b[A-Za-z_][\w]*)\.node_tree\.nodes\[\s*[\"']Principled BSDF[\"']\s*\]",
        r"ca3d_bsdf(\1)",
        patched,
    )
    parts = [COMPAT_PREAMBLE]
    if runtime_preamble and str(runtime_preamble).strip():
        parts.append(str(runtime_preamble).rstrip() + "\n")
    parts.append(patched)
    if runtime_postlude and str(runtime_postlude).strip():
        parts.append(str(runtime_postlude).lstrip())
    return "\n".join(parts)


def execute_candidate(
    blender_command: str | Path,
    source_blend: Path,
    candidate_blend: Path,
    code: str,
    *,
    timeout_seconds: int = 300,
    runtime_preamble: str | None = None,
    runtime_postlude: str | None = None,
    post_save_script: str | None = None,
) -> ExecutionResult:
    blender_command = Path(blender_command)
    source_blend = Path(source_blend).resolve()
    candidate_blend = Path(candidate_blend).resolve()
    if not blender_command.exists():
        return ExecutionResult(
            ok=False,
            error_code="E_BLENDER_NOT_FOUND",
            error_message=str(blender_command),
        )

    started = time.time()
    code = _normalize_llm_bpy(
        code,
        runtime_preamble=runtime_preamble,
        runtime_postlude=runtime_postlude,
    )
    with tempfile.TemporaryDirectory(prefix="ca3d_exec_") as td:
        td_path = Path(td)
        code_path = td_path / "action.py"
        wrap_path = td_path / "wrapper.py"
        code_path.write_text(code, encoding="utf-8")
        wrap = (
            WRAPPER.replace("__CODE__", str(code_path).replace("\\", "\\\\"))
            .replace("__SAVE__", str(candidate_blend).replace("\\", "\\\\"))
        )
        if post_save_script is not None:
            # Inspect the saved bytes after reloading, just like a separate
            # inspector invocation. Keep action normalization and WRAPPER intact.
            wrap += ('\nbpy.ops.wm.open_mainfile(filepath='+repr(str(candidate_blend))+')\n'
                'exec(compile('+repr(post_save_script)+',"post_save_inspection","exec"),{})\n'
                'print("CA3D_EXEC_POST_SAVE_OK")\n')
        wrap_path.write_text(wrap, encoding="utf-8")
        cmd = [
            str(blender_command),
            "--background",
            str(source_blend),
            "--python",
            str(wrap_path),
        ]
        try:
            proc = managed_run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
             stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired as e:
            return ExecutionResult(
                ok=False,
                stdout=(e.stdout or "") if isinstance(e.stdout, str) else "",
                stderr=(e.stderr or "") if isinstance(e.stderr, str) else "",
                duration_ms=int((time.time() - started) * 1000),
                error_code="E_BLENDER_TIMEOUT",
                error_message=str(e),
            )

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        duration_ms = int((time.time() - started) * 1000)
        if EXEC_OK not in stdout and EXEC_OK not in stderr:
            return ExecutionResult(
                ok=False,
                stdout=stdout,
                stderr=stderr,
                duration_ms=duration_ms,
                error_code="E_BLENDER_NO_SUCCESS_MARKER"
                if proc.returncode == 0
                else "E_BLENDER_EXEC",
                error_message="Execution failed or missing CA3D_EXEC_OK",
            )
        if not candidate_blend.exists():
            return ExecutionResult(
                ok=False,
                stdout=stdout,
                stderr=stderr,
                duration_ms=duration_ms,
                error_code="E_BLEND_PROMOTE",
                error_message="Candidate blend was not written",
            )
        if post_save_script is not None and (proc.returncode or 'CA3D_EXEC_POST_SAVE_OK' not in stdout):
            return ExecutionResult(ok=False,stdout=stdout,stderr=stderr,duration_ms=duration_ms,
                error_code='E_MANIFEST_INSPECT',error_message='Post-save inspection did not complete; retained mesh was not accepted')
        return ExecutionResult(ok=True, stdout=stdout, stderr=stderr, duration_ms=duration_ms)
