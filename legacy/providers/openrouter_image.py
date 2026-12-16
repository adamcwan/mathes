"""OpenRouter Image API client (Gemini / Nano Banana family)."""

from __future__ import annotations

import base64
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

import requests

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "google/gemini-3.1-flash-image"


def _resolution_for_model(model: str, resolution: str) -> str:
    """Seedream rejects 1K (1024x1024); its minimum is about 3.7 megapixels."""
    chosen = str(resolution or "1K").strip()
    if "seedream" in str(model or "").lower() and chosen.upper() in {"1K", "1024", "1024X1024"}:
        return "2K"
    return chosen


class ImageGenerationClient(ABC):
    @abstractmethod
    def generate(
        self,
        *,
        prompt: str,
        output_path: Path,
        reference_image_uris: list[str] | None = None,
        aspect_ratio: str = "1:1",
        resolution: str = "1K",
    ) -> str:
        """Generate an image to output_path; return absolute path string."""


class OpenRouterImageClient(ImageGenerationClient):
    provider='openrouter'
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout_s: float = 120.0,
        resolution: str = "1K",
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.resolution = str(resolution or "1K")

    def _to_reference_part(self, uri: str) -> dict[str, Any]:
        path = Path(uri)
        if path.is_file():
            suffix = path.suffix.lower().lstrip(".") or "png"
            mime = {
                "jpg": "image/jpeg",
                "jpeg": "image/jpeg",
                "png": "image/png",
                "webp": "image/webp",
            }.get(suffix, "image/png")
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            url = f"data:{mime};base64,{b64}"
        else:
            url = uri
        return {"type": "image_url", "image_url": {"url": url}}

    def generate(
        self,
        *,
        prompt: str,
        output_path: Path,
        reference_image_uris: list[str] | None = None,
        aspect_ratio: str = "1:1",
        resolution: str = "1K",
    ) -> str:
        resolution = _resolution_for_model(self.model, self.resolution or resolution)
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "n": 1,
        }
        refs = [u for u in (reference_image_uris or []) if str(u).strip()]
        if refs:
            body["input_references"] = [
                self._to_reference_part(str(u)) for u in refs[:4]
            ]
        resp = requests.post(
            f"{self.base_url}/images",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=self.timeout_s,
        )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"OpenRouter image API {resp.status_code}: {resp.text[:500]}"
            )
        data = resp.json()
        items = list(data.get("data") or [])
        if not items:
            raise RuntimeError(f"OpenRouter image API returned no images: {data!r}")
        item = items[0]
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if item.get("b64_json"):
            output_path.write_bytes(base64.b64decode(str(item["b64_json"])))
        elif item.get("url"):
            urlretrieve(str(item["url"]), output_path)
        else:
            raise RuntimeError(f"OpenRouter image item missing url/b64_json: {item!r}")
        return str(output_path.resolve())


class FixtureImageClient(ImageGenerationClient):
    """Offline stub: writes a solid-color PNG."""
    provider='fixture'

    def generate(
        self,
        *,
        prompt: str,
        output_path: Path,
        reference_image_uris: list[str] | None = None,
        aspect_ratio: str = "1:1",
        resolution: str = "1K",
    ) -> str:
        from PIL import Image

        _ = (prompt, reference_image_uris, aspect_ratio, resolution)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (512, 512), (210, 200, 190)).save(output_path)
        return str(output_path.resolve())


def build_image_client(
    cfg: dict[str, Any] | None,
    *,
    api_key: str | None = None,
) -> ImageGenerationClient | None:
    """Build image client from generation.image config; None if disabled."""
    image_cfg = dict((cfg or {}).get("image") or {})
    if image_cfg.get("enabled") is False:
        return None
    provider = str(image_cfg.get("provider") or "openrouter").strip().lower()
    if provider == "fixture":
        return FixtureImageClient()
    if provider == 'openai_image':
        from native3d.providers.image import ImageAPI
        return ImageAPI(api_key,image_cfg)
    if provider == 'tokenhub_hy_image':
        from .tokenhub_image import TokenHubImageClient,ENDPOINT,MODEL
        if not api_key:raise ValueError('TokenHub image key is required')
        return TokenHubImageClient(api_key,endpoint=str(image_cfg.get('endpoint') or ENDPOINT),
            model=str(image_cfg.get('model') or MODEL),timeout_s=float(image_cfg.get('timeout_s') or 600),
            resolution=str(image_cfg.get('resolution') or '2K'),seed=image_cfg.get('seed'))
    if provider!='openrouter':raise ValueError('Unsupported image provider: '+provider)
    if not api_key:
        return None
    return OpenRouterImageClient(
        api_key,
        base_url=str(image_cfg.get("base_url") or DEFAULT_BASE_URL),
        model=str(image_cfg.get("model") or DEFAULT_MODEL),
        timeout_s=float(image_cfg.get("timeout_s") or 120.0),
        resolution=str(image_cfg.get("resolution") or "1K"),
    )
