from __future__ import annotations

import json
import uuid
from pathlib import Path

from providers.contracts import (
    CapabilityStatus,
    EvidenceBundle,
    GeneratedAsset,
    GenerationProvider,
    GenerationRequest,
    PerceivedEntity,
    PerceptionProvider,
    PerceptionRequest,
)


class FixturePerceptionProvider(PerceptionProvider):
    def __init__(self, fixture_path: str | Path | None = None):
        self.fixture_path = Path(fixture_path) if fixture_path else None

    def capabilities(self) -> list[CapabilityStatus]:
        return [
            CapabilityStatus(name=t, available=True, provider="fixture")
            for t in ["segment", "depth", "camera", "pose", "layout"]
        ] + [
            CapabilityStatus(
                name="reconstruct",
                available=False,
                provider="fixture",
                reason="fixture does not emit meshes",
            )
        ]

    def analyze(self, request: PerceptionRequest) -> EvidenceBundle:
        if self.fixture_path and self.fixture_path.exists():
            data = json.loads(self.fixture_path.read_text(encoding="utf-8"))
            return EvidenceBundle.model_validate(data)

        completed = [t for t in request.tasks if t != "reconstruct"]
        skipped = {t: "fixture does not emit meshes" for t in request.tasks if t == "reconstruct"}
        entities = [
            PerceivedEntity(
                entity_id=aid,
                label=aid,
                bbox_2d=[0.1, 0.1, 0.4, 0.4],
                pose={"location": [0.0, 0.0, 0.75]},
                confidence=0.8,
            )
            for aid in (request.asset_ids or ["object_01"])
        ]
        return EvidenceBundle(
            evidence_id=f"fix_{uuid.uuid4().hex[:8]}",
            provider="fixture",
            provider_version="0.1.0",
            requested_tasks=list(request.tasks),
            completed_tasks=completed,
            skipped_tasks=skipped,
            entities=entities,
            camera={"fx": 1000.0, "fy": 1000.0, "cx": 512.0, "cy": 384.0},
            planes=[{"name": "table", "normal": [0, 0, 1], "point": [0, 0, 0.75]}],
            confidence_summary={t: 0.8 for t in completed},
        )


class FixtureGenerationProvider(GenerationProvider):
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)

    def capabilities(self) -> list[CapabilityStatus]:
        return [
            CapabilityStatus(name="text_to_3d", available=True, provider="fixture"),
            CapabilityStatus(name="image_to_3d", available=True, provider="fixture"),
        ]

    def generate(self, request: GenerationRequest) -> GeneratedAsset:
        # Write a tiny placeholder "glb" marker file (not a real mesh).
        dest_dir = self.output_dir / request.asset_id / "source"
        dest_dir.mkdir(parents=True, exist_ok=True)
        glb = dest_dir / "generated.glb"
        glb.write_bytes(b"FIXTURE_GLB_PLACEHOLDER")
        meta = dest_dir / "meta.json"
        meta.write_text(
            json.dumps(
                {
                    "asset_id": request.asset_id,
                    "provider": "fixture",
                    "description": request.description,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return GeneratedAsset(
            asset_id=request.asset_id,
            provider="fixture",
            glb_path=str(glb),
            metadata={"fixture": True, "meta": str(meta)},
        )
