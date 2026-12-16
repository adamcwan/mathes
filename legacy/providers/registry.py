from __future__ import annotations

from pathlib import Path
from typing import Any

from providers.contracts import (
    CapabilityStatus,
    GenerationProvider,
    PerceptionProvider,
)
from providers.fixture import FixtureGenerationProvider, FixturePerceptionProvider
from providers.harmony_vggt import HarmonyVggtPerceptionProvider
from providers.vggt_outdoor import OutdoorVggtPerceptionProvider
from providers.layout_http import LayoutHttpPerceptionProvider
from providers.sam3d import Sam3dPerceptionProvider
from providers.unavailable import UnavailableGenerationProvider, UnavailablePerceptionProvider


class ProviderRegistry:
    def __init__(self):
        self._perception: dict[str, PerceptionProvider] = {}
        self._generation: dict[str, GenerationProvider] = {}
        self.default_generation = 'hunyuan3d'

    def register_perception(self, name: str, provider: PerceptionProvider) -> None:
        self._perception[name] = provider

    def register_generation(self, name: str, provider: GenerationProvider) -> None:
        self._generation[name] = provider

    def has_generation(self, name: str) -> bool:
        return name in self._generation

    def list_generation(self) -> list[str]:
        return sorted(self._generation.keys())

    def resolve_perception(self, requested: str = "auto") -> PerceptionProvider:
        if requested == "auto":
            for name in ("layout_http", "vggt", "sam3d", "fixture"):
                if name not in self._perception:
                    continue
                prov = self._perception[name]
                caps = prov.capabilities()
                if any(c.available for c in caps):
                    return prov
            return UnavailablePerceptionProvider()
        if requested not in self._perception:
            return UnavailablePerceptionProvider(f"provider not registered: {requested}")
        return self._perception[requested]

    def resolve_generation(self, requested: str = "auto") -> GenerationProvider:
        if requested == "auto":
            # Resolve exactly the configured provider. Never silently replace an
            # unavailable local provider with cloud generation or fixtures.
            for name in (self.default_generation,):
                if name not in self._generation:
                    continue
                prov = self._generation[name]
                caps = prov.capabilities()
                if any(c.available for c in caps):
                    return prov
            return UnavailableGenerationProvider()
        if requested not in self._generation:
            return UnavailableGenerationProvider(f"provider not registered: {requested}")
        return self._generation[requested]

    def capability_summary(self) -> dict[str, CapabilityStatus]:
        out: dict[str, CapabilityStatus] = {}
        for prov in list(self._perception.values()) + list(self._generation.values()):
            for cap in prov.capabilities():
                key = f"{cap.provider}:{cap.name}"
                out[key] = cap
        return out


def build_offline_registry(
    assets_dir: str,
    *,
    project_root: str | Path | None = None,
    generation_cfg: dict[str, Any] | None = None,
) -> ProviderRegistry:
    """Build providers for a run.

    Always registers fixture + layout_http.
    Registers Hunyuan3D even without a key so production generation fails clearly.
    """
    reg = ProviderRegistry()
    reg.register_perception("fixture", FixturePerceptionProvider())
    reg.register_perception("unavailable", UnavailablePerceptionProvider())
    # Always register; analyze() returns skipped_tasks if the local service is down.
    reg.register_perception("layout_http", LayoutHttpPerceptionProvider())
    # Harmony VGGT + SAM3D: adapters live in-process; heavy models stay in other envs.
    reg.register_perception("vggt", HarmonyVggtPerceptionProvider())
    reg.register_perception("vggt_outdoor", OutdoorVggtPerceptionProvider())
    reg.register_perception("sam3d", Sam3dPerceptionProvider())
    reg.register_generation("fixture", FixtureGenerationProvider(assets_dir))
    reg.register_generation("unavailable", UnavailableGenerationProvider())

    cfg = dict(generation_cfg or {})
    reg.default_generation = str(cfg.get('mesh_provider') or 'hunyuan3d')
    from providers.local_image_mesh import LocalImageMeshProvider
    for name in ('trellis','triposr'):
        local=dict(cfg.get(name) or {})
        if local.get('enabled'):
            reg.register_generation(name,LocalImageMeshProvider(name,Path(assets_dir)/name,local))
    if cfg.get('http_mesh',{}).get('enabled'):
        from native3d.providers.mesh import HttpMesh
        reg.register_generation('http_mesh',HttpMesh(Path(assets_dir)/'http_mesh',cfg['http_mesh']))
    hunyuan_cfg = dict(cfg.get("hunyuan3d") or {})
    enabled = hunyuan_cfg.get("enabled")
    if enabled is False:
        return reg

    root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    if hunyuan_cfg.get('backend')=='hunyuan36_direct':
        import os
        from providers.hunyuan36 import Hunyuan36GenerationProvider,BASE,MODEL
        reg.register_generation('hunyuan3d',Hunyuan36GenerationProvider(
            api_key=hunyuan_cfg.get('api_key') or os.environ.get('NATIVE3D_HUNYUAN36_API_KEY'),output_dir=Path(assets_dir)/'hunyuan36',
            model=hunyuan_cfg.get('model') or MODEL,
            base_url=hunyuan_cfg.get('base_url',BASE),face_count=int(hunyuan_cfg.get('face_count',500000)),
            tex_res=hunyuan_cfg.get('tex_res','4k'),poll_timeout_s=float(hunyuan_cfg.get('poll_timeout_s',3000))))
        return reg
    try:
        from providers.hunyuan3d import (
            Hunyuan3DGenerationProvider,
            resolve_hunyuan3d_api_key,
        )

        api_key = resolve_hunyuan3d_api_key(
            explicit_key=hunyuan_cfg.get("api_key"),
            key_path=hunyuan_cfg.get("api_key_path"),
            project_root=root,
        )
        out_dir = Path(
            hunyuan_cfg.get("output_dir") or (Path(assets_dir) / "hunyuan3d")
        )
        reg.register_generation(
            "hunyuan3d",
            Hunyuan3DGenerationProvider(
                api_key=api_key,
                output_dir=out_dir,
                submit_url=str(
                    hunyuan_cfg.get("submit_url")
                    or "https://tokenhub.tencentmaas.com/v1/api/3d/submit"
                ),
                query_url=str(
                    hunyuan_cfg.get("query_url")
                    or "https://tokenhub.tencentmaas.com/v1/api/3d/query"
                ),
                timeout_s=float(hunyuan_cfg.get("timeout_s") or 180.0),
                poll_interval_s=float(hunyuan_cfg.get("poll_interval_s") or 15.0),
                poll_timeout_s=float(hunyuan_cfg.get("poll_timeout_s") or 1500.0),
                model=str(hunyuan_cfg.get("model") or "hy-3d-3.1"),
                generate_type=str(
                    hunyuan_cfg.get("generate_type") or "Normal"
                ),
                image_face_count=int(
                    hunyuan_cfg.get("image_face_count") or 200000
                ),
                text_face_count=int(
                    hunyuan_cfg.get("text_face_count") or 50000
                ),
                enable_pbr=bool(hunyuan_cfg.get("enable_pbr", True)),
            ),
        )
    except Exception:
        reg.register_generation(
            "hunyuan3d",
            UnavailableGenerationProvider(
                "Hunyuan3D provider initialization failed"
            ),
        )
    return reg
