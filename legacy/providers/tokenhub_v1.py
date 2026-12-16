"""Minimal TokenHub HY-3D submit/query client."""

from __future__ import annotations

import base64
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import requests
from PIL import Image

DEFAULT_SUBMIT_URL = "https://tokenhub.tencentmaas.com/v1/api/3d/submit"
DEFAULT_QUERY_URL = "https://tokenhub.tencentmaas.com/v1/api/3d/query"
DEFAULT_MODEL = "hy-3d-3.1"
MULTIVIEW_TYPES = {
    "left",
    "right",
    "back",
    "top",
    "bottom",
    "left_front",
    "right_front",
}


class TokenHubRequestError(RuntimeError):
    """Distinguish an explicit no-job rejection from an uncertain POST outcome."""
    def __init__(self, message, *, http_status, data):
        super().__init__(message)
        self.http_status = http_status
        self.task_id = str(data.get('id') or '')
        self.response_status = str(data.get('status') or '').lower()
        error = data.get('error') or {}
        self.code = str(error.get('code') or data.get('code') or '') if isinstance(error, dict) else str(data.get('code') or '')
        self.submission_rejected = not self.task_id and (400 <= http_status < 500 or
            (http_status < 400 and self.response_status == 'failed' and bool(error)))
        self.quota_exceeded = http_status == 429 or self.code == 'RequestLimitExceeded.JobNumExceed'


class TokenHub3DClient:
    def __init__(
        self,
        api_key: str,
        *,
        submit_url: str = DEFAULT_SUBMIT_URL,
        query_url: str = DEFAULT_QUERY_URL,
        timeout_s: float = 180.0,
        poll_interval_s: float = 15.0,
        poll_timeout_s: float = 1500.0,
    ):
        self.api_key = str(api_key).strip()
        self.submit_url = str(submit_url)
        self.query_url = str(query_url)
        self.timeout_s = float(timeout_s)
        self.poll_interval_s = float(poll_interval_s)
        self.poll_timeout_s = float(poll_timeout_s)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        from native3d.runtime.execution import remaining_timeout
        response = requests.post(
            url,
            headers=self._headers(),
            json=payload,
            timeout=remaining_timeout(self.timeout_s),
        )
        try:
            data = response.json()
        except Exception:
            data = {"message": response.text[:1000]}
        if response.status_code >= 400:
            message = data.get("message") or data.get("error") or data.get("code")
            raise TokenHubRequestError(f"TokenHub HTTP {response.status_code}: {message}",
                                       http_status=response.status_code, data=data)
        if data.get("error") or str(data.get("status") or "").lower() == "failed":
            message = data.get("error") or data.get("message") or data.get("code")
            raise TokenHubRequestError(f"TokenHub request failed: {message}",
                                       http_status=response.status_code, data=data)
        return data

    @staticmethod
    def encode_image(path: str | Path) -> str:
        image = Image.open(path).convert("RGB")
        image.thumbnail((1280, 1280))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def submit_text(
        self,
        prompt: str,
        *,
        model: str = DEFAULT_MODEL,
        face_count: int = 50000,
        generate_type: str = "Normal",
        enable_pbr: bool = True,
    ) -> str:
        data = self._post(
            self.submit_url,
            {
                "model": model,
                "prompt": prompt,
                "face_count": int(face_count),
                "generate_type": generate_type,
                "enable_pbr": bool(enable_pbr),
            },
        )
        job_id = str(data.get("id") or "")
        if not job_id:
            raise RuntimeError("TokenHub submit response did not contain an id")
        return job_id

    def submit_image(
        self,
        image_path: str | Path,
        *,
        model: str = DEFAULT_MODEL,
        face_count: int = 200000,
        generate_type: str = "Normal",
        enable_pbr: bool = True,
    ) -> str:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        data = self._post(
            self.submit_url,
            {
                "model": model,
                "image_base64": self.encode_image(path),
                "face_count": int(face_count),
                "generate_type": generate_type,
                "enable_pbr": bool(enable_pbr),
            },
        )
        job_id = str(data.get("id") or "")
        if not job_id:
            raise RuntimeError("TokenHub submit response did not contain an id")
        return job_id

    def submit_multiview(
        self,
        primary_image_path: str | Path,
        supplemental_views: list[tuple[str, str | Path]],
        *,
        model: str = DEFAULT_MODEL,
        face_count: int = 200000,
        generate_type: str = "Normal",
        enable_pbr: bool = True,
    ) -> str:
        primary = Path(primary_image_path)
        if not primary.is_file():
            raise FileNotFoundError(primary)
        if not supplemental_views:
            raise ValueError("supplemental_views required for multiview submission")
        seen: set[str] = set()
        encoded_views: list[dict[str, str]] = []
        for raw_view_type, raw_path in supplemental_views:
            view_type = str(raw_view_type).strip().lower()
            if view_type not in MULTIVIEW_TYPES:
                raise ValueError(f"unsupported multiview type: {view_type}")
            if view_type in seen:
                raise ValueError(f"duplicate multiview type: {view_type}")
            path = Path(raw_path)
            if not path.is_file():
                raise FileNotFoundError(path)
            seen.add(view_type)
            encoded_views.append(
                {
                    "view_type": view_type,
                    "view_image_base64": self.encode_image(path),
                }
            )
        data = self._post(
            self.submit_url,
            {
                "model": model,
                "image_base64": self.encode_image(primary),
                "multi_view_images": encoded_views,
                "face_count": int(face_count),
                "generate_type": generate_type,
                "enable_pbr": bool(enable_pbr),
            },
        )
        job_id = str(data.get("id") or "")
        if not job_id:
            raise RuntimeError("TokenHub submit response did not contain an id")
        return job_id

    def query(self, job_id: str, *, model: str = DEFAULT_MODEL) -> dict[str, Any]:
        return self._post(self.query_url, {"model": model, "id": job_id})

    def poll(self, job_id: str, *, model: str = DEFAULT_MODEL) -> dict[str, Any]:
        deadline = time.monotonic() + self.poll_timeout_s
        last: dict[str, Any] = {}
        while time.monotonic() < deadline:
            last = self.query(job_id, model=model)
            status = str(last.get("status") or "").lower()
            if status == "completed":
                return last
            if status == "failed":
                message = last.get("error") or last.get("message") or last.get("code")
                raise RuntimeError(f"TokenHub job failed: {message}")
            time.sleep(self.poll_interval_s)
        raise TimeoutError(
            f"TokenHub job {job_id} timed out; last_status={last.get('status')}"
        )

    def download_outputs(
        self, task: dict[str, Any], out_dir: str | Path
    ) -> dict[str, str]:
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        files: dict[str, str] = {}
        for item in task.get("data") or []:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("type") or "").lower()
            url = str(item.get("url") or "")
            if kind == "glb" and url and "result.glb" not in files:
                response = requests.get(url, timeout=max(self.timeout_s, 180.0))
                response.raise_for_status()
                dest = root / "result.glb"
                dest.write_bytes(response.content)
                files["result.glb"] = str(dest)
            preview_url = str(item.get("preview_image_url") or "")
            if preview_url and "preview.png" not in files:
                response = requests.get(
                    preview_url, timeout=max(self.timeout_s, 180.0)
                )
                response.raise_for_status()
                dest = root / "preview.png"
                dest.write_bytes(response.content)
                files["preview.png"] = str(dest)
        return files
