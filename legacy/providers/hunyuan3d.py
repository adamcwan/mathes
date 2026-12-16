"""Hunyuan3D 3.1 GenerationProvider through Tencent TokenHub."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from providers.contracts import (
    CapabilityStatus,
    GeneratedAsset,
    GenerationProvider,
    GenerationRequest,
)
from providers.tokenhub_v1 import (
    DEFAULT_MODEL,
    DEFAULT_QUERY_URL,
    DEFAULT_SUBMIT_URL,
    TokenHub3DClient,
)
from providers.unavailable import ProviderUnavailableError
from state.atomic_io import atomic_write_json

LAST_SUCCESS_NAME = "last_success.json"
PENDING_TASK_NAME = "pending_task.json"


def load_hunyuan3d_api_key(path: str | Path) -> str:
    from native3d.runtime.credentials import read_credential
    return read_credential(path)


def resolve_hunyuan3d_api_key(
    *,
    explicit_key: str | None = None,
    key_path: str | Path | None = None,
    project_root: Path | None = None,
) -> str | None:
    if explicit_key and str(explicit_key).strip():
        return str(explicit_key).strip()
    env = os.environ.get("HUNYUAN3D_API_KEY", "").strip()
    if env:
        return env
    return None


def _valid_glb(path: str | Path | None) -> bool:
    if not path:
        return False
    try:
        value = Path(path)
        return value.is_file() and value.stat().st_size >= 64
    except OSError:
        return False


def _request_fingerprint(
    request: GenerationRequest,
    *,
    model: str,
    generate_type: str,
    image_face_count: int,
    text_face_count: int,
    enable_pbr: bool,
) -> str:
    mode = str(request.reference_type or "text")
    payload: dict[str, Any] = {
        "mode": mode,
        "model": model,
        "generate_type": generate_type,
        "face_count": image_face_count if mode == "image" else text_face_count,
        "enable_pbr": enable_pbr,
    }
    if mode == "image":
        image_path = Path(str(request.reference_image_uri or ""))
        payload["image_sha256"] = (
            hashlib.sha256(image_path.read_bytes()).hexdigest()
            if image_path.is_file()
            else None
        )
        payload["reference_views"] = [
            {
                "view_type": view.view_type,
                "image_sha256": (
                    hashlib.sha256(Path(view.image_uri).read_bytes()).hexdigest()
                    if Path(view.image_uri).is_file()
                    else None
                ),
            }
            for view in sorted(request.reference_views, key=lambda item: item.view_type)
        ]
    else:
        payload["prompt"] = (
            request.description or request.display_name or request.asset_id
        ).strip()
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class Hunyuan3DGenerationProvider(GenerationProvider):
    def __init__(
        self,
        *,
        api_key: str | None,
        output_dir: str | Path,
        submit_url: str = DEFAULT_SUBMIT_URL,
        query_url: str = DEFAULT_QUERY_URL,
        timeout_s: float = 180.0,
        poll_interval_s: float = 15.0,
        poll_timeout_s: float = 1500.0,
        model: str = DEFAULT_MODEL,
        generate_type: str = "Normal",
        image_face_count: int = 200000,
        text_face_count: int = 50000,
        enable_pbr: bool = True,
    ):
        self.api_key = str(api_key or "").strip() or None
        self.output_dir = Path(output_dir)
        self.submit_url = submit_url
        self.query_url = query_url
        self.timeout_s = float(timeout_s)
        self.poll_interval_s = float(poll_interval_s)
        self.poll_timeout_s = float(poll_timeout_s)
        self.model = str(model)
        self.generate_type = str(generate_type)
        self.image_face_count = int(image_face_count)
        self.text_face_count = int(text_face_count)
        self.enable_pbr = bool(enable_pbr)

    def capabilities(self) -> list[CapabilityStatus]:
        available = bool(self.api_key)
        reason = None if available else "HUNYUAN3D_API_KEY / token file not configured"
        return [
            CapabilityStatus(
                name="text_to_3d",
                available=available,
                provider="hunyuan3d",
                reason=reason,
            ),
            CapabilityStatus(
                name="image_to_3d",
                available=available,
                provider="hunyuan3d",
                reason=reason,
            ),
        ]

    def _client(self) -> TokenHub3DClient:
        if not self.api_key:
            raise ProviderUnavailableError("hunyuan3d", "API key not configured")
        return TokenHub3DClient(
            self.api_key,
            submit_url=self.submit_url,
            query_url=self.query_url,
            timeout_s=self.timeout_s,
            poll_interval_s=self.poll_interval_s,
            poll_timeout_s=self.poll_timeout_s,
        )

    def _asset_dir(self, asset_id: str) -> Path:
        return self.output_dir / str(asset_id)

    def _last_success_path(self, asset_id: str) -> Path:
        return self._asset_dir(asset_id) / LAST_SUCCESS_NAME

    def _pending_task_path(self, asset_id: str) -> Path:
        return self._asset_dir(asset_id) / PENDING_TASK_NAME

    def _load_pending_task(self, asset_id: str) -> dict[str, Any] | None:
        path = self._pending_task_path(asset_id)
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return dict(value) if isinstance(value, dict) else None

    def _save_pending_task(self, asset_id: str, payload: dict[str, Any]) -> None:
        path = self._pending_task_path(asset_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, payload)

    def load_cached(
        self, asset_id: str, *, request_fingerprint: str | None = None
    ) -> GeneratedAsset | None:
        path = self._last_success_path(asset_id)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not _valid_glb(data.get("glb_path")):
            return None
        metadata = dict(data.get("metadata") or {})
        if (
            request_fingerprint is not None
            and metadata.get("request_fingerprint") != request_fingerprint
        ):
            return None
        metadata["reused"] = True
        return GeneratedAsset(
            asset_id=str(data.get("asset_id") or asset_id),
            provider="hunyuan3d",
            glb_path=str(data["glb_path"]),
            preview_path=str(data["preview_path"]) if data.get("preview_path") else None,
            metadata=metadata,
        )

    def _save_success(self, generated: GeneratedAsset) -> None:
        if not _valid_glb(generated.glb_path):
            return
        dest = self._asset_dir(generated.asset_id)
        dest.mkdir(parents=True, exist_ok=True)
        payload = {
            "asset_id": generated.asset_id,
            "glb_path": generated.glb_path,
            "preview_path": generated.preview_path,
            "metadata": generated.metadata,
        }
        self._last_success_path(generated.asset_id).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def request_fingerprint(self, request: GenerationRequest) -> str:
        return _request_fingerprint(
            request,
            model=self.model,
            generate_type=self.generate_type,
            image_face_count=self.image_face_count,
            text_face_count=self.text_face_count,
            enable_pbr=self.enable_pbr,
        )

    def generate(self, request: GenerationRequest) -> GeneratedAsset:
        request_fingerprint = self.request_fingerprint(request)
        original_pending=self._load_pending_task(request.asset_id)
        if original_pending and original_pending.get('status') not in {'failed','completed','rejected'} and original_pending.get('request_fingerprint')!=request_fingerprint:
            raise RuntimeError('E_PROVIDER_PENDING: inspect the existing mesh request before changing its specification')
        cached = self.load_cached(
            request.asset_id, request_fingerprint=request_fingerprint
        )
        if cached is not None:
            self._pending_task_path(request.asset_id).unlink(missing_ok=True)
            return cached
        client = self._client()
        mode = request.reference_type
        out_dir = self._asset_dir(request.asset_id) / f"hunyuan3d_{mode}"
        out_dir.mkdir(parents=True, exist_ok=True)
        pending = self._load_pending_task(request.asset_id)
        if pending and pending.get('status') in {'submitting','unknown'} and not pending.get('task_id'):
            raise RuntimeError('E_PROVIDER_OUTCOME_UNKNOWN: mesh submission may have been accepted; do not resubmit or switch modes')

        def submit(method,*args,**kwargs):
            record={'request_fingerprint':request_fingerprint,'asset_id':request.asset_id,'mode':mode,
                'model':self.model,'status':'submitting','submitted_at':datetime.now(timezone.utc).isoformat()}
            self._save_pending_task(request.asset_id,record)
            try:return method(*args,**kwargs)
            except Exception as exc:
                text=str(exc)
                if getattr(exc,'submission_rejected',False):
                    record['status']='rejected'
                    record['error_code']=getattr(exc,'code','')
                else:
                    record['status']='failed' if any('TokenHub HTTP '+str(code) in text for code in range(400,500)) else 'unknown'
                if getattr(exc,'task_id',None):
                    record['task_id']=exc.task_id
                    if getattr(exc,'response_status',None)=='failed':record['status']='failed'
                record['error_type']=type(exc).__name__;self._save_pending_task(request.asset_id,record)
                raise
        resume_pending = bool(
            pending
            and pending.get("request_fingerprint") == request_fingerprint
            and pending.get("task_id")
            and pending.get("status") not in {"failed", "completed"}
        )
        if resume_pending:
            task_id = str(pending["task_id"])
        else:
            if mode == "image":
                if not request.reference_image_uri:
                    raise ProviderUnavailableError(
                        "hunyuan3d", "image_to_3d requires reference_image_uri"
                    )
                if request.reference_views:
                    task_id = submit(client.submit_multiview,
                        request.reference_image_uri,
                        [
                            (view.view_type, view.image_uri)
                            for view in request.reference_views
                        ],
                        model=self.model,
                        face_count=self.image_face_count,
                        generate_type=self.generate_type,
                        enable_pbr=self.enable_pbr,
                    )
                else:
                    task_id = submit(client.submit_image,
                        request.reference_image_uri,
                        model=self.model,
                        face_count=self.image_face_count,
                        generate_type=self.generate_type,
                        enable_pbr=self.enable_pbr,
                    )
            else:
                prompt = (
                    request.description or request.display_name or request.asset_id
                ).strip()
                if not prompt:
                    raise ProviderUnavailableError(
                        "hunyuan3d", "text_to_3d requires description"
                    )
                task_id = submit(client.submit_text,
                    prompt,
                    model=self.model,
                    face_count=self.text_face_count,
                    generate_type=self.generate_type,
                    enable_pbr=self.enable_pbr,
                )
            pending = {
                "task_id": task_id,
                "request_fingerprint": request_fingerprint,
                "asset_id": request.asset_id,
                "mode": mode,
                "model": self.model,
                "generate_type": self.generate_type,
                "submitted_at": datetime.now(timezone.utc).isoformat(),
                "status": "submitted",
            }
            self._save_pending_task(request.asset_id, pending)
        try:
            task = pending['cloud_result'] if pending.get('status') == 'cloud_completed' else client.poll(task_id, model=self.model)
        except Exception as exc:
            pending = dict(pending or {})
            pending["last_error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
            pending["updated_at"] = datetime.now(timezone.utc).isoformat()
            text = str(exc).lower()
            if "tokenhub job failed" in text or "tokenhub request failed" in text:
                pending["status"] = "failed"
            else:
                pending["status"] = "polling"
            self._save_pending_task(request.asset_id, pending)
            raise
        # Cloud admission is free before local download/conversion/review. Keep
        # the private result so download recovery never submits another mesh.
        pending.update(status='cloud_completed', cloud_result=task)
        self._save_pending_task(request.asset_id, pending)
        callback = getattr(self, '_native3d_cloud_complete', None)
        if callback: callback()
        files = client.download_outputs(task, out_dir)
        glb = files.get("result.glb")
        if not glb:
            raise RuntimeError(f"Hunyuan3D task {task_id} produced no GLB download")
        generated = GeneratedAsset(
            asset_id=request.asset_id,
            provider="hunyuan3d",
            glb_path=glb,
            preview_path=files.get("preview.png"),
            metadata={
                "provider": "hunyuan3d",
                "mode": mode,
                "task_id": task_id,
                "task_status": task.get("status"),
                "files": files,
                "model": self.model,
                "generate_type": self.generate_type,
                "face_count": (
                    self.image_face_count if mode == "image" else self.text_face_count
                ),
                "enable_pbr": self.enable_pbr,
                "reference_views": [
                    {
                        "view_type": view.view_type,
                        "image_uri": view.image_uri,
                    }
                    for view in request.reference_views
                ],
                "request_fingerprint": request_fingerprint,
                "canonical_front_unverified": True,
                "resumed_pending_task": resume_pending,
                "reused": False,
            },
        )
        self._save_success(generated)
        self._pending_task_path(request.asset_id).unlink(missing_ok=True)
        return generated
