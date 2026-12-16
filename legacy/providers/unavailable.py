from __future__ import annotations

from providers.contracts import (
    CapabilityStatus,
    EvidenceBundle,
    GeneratedAsset,
    GenerationProvider,
    GenerationRequest,
    PerceptionProvider,
    PerceptionRequest,
)


class ProviderUnavailableError(RuntimeError):
    def __init__(self, provider: str, reason: str):
        super().__init__(f"{provider}: {reason}")
        self.provider = provider
        self.reason = reason


class UnavailablePerceptionProvider(PerceptionProvider):
    def __init__(self, reason: str = "no perception API configured"):
        self.reason = reason

    def capabilities(self) -> list[CapabilityStatus]:
        return [
            CapabilityStatus(name=t, available=False, provider="unavailable", reason=self.reason)
            for t in ["segment", "depth", "camera", "pose", "layout", "reconstruct"]
        ]

    def analyze(self, request: PerceptionRequest) -> EvidenceBundle:
        return EvidenceBundle(
            evidence_id="unavailable",
            provider="unavailable",
            requested_tasks=list(request.tasks),
            completed_tasks=[],
            skipped_tasks={t: self.reason for t in request.tasks},
        )


class UnavailableGenerationProvider(GenerationProvider):
    def __init__(self, reason: str = "no generation API configured"):
        self.reason = reason

    def capabilities(self) -> list[CapabilityStatus]:
        return [
            CapabilityStatus(name="text_to_3d", available=False, provider="unavailable", reason=self.reason),
            CapabilityStatus(name="image_to_3d", available=False, provider="unavailable", reason=self.reason),
        ]

    def generate(self, request: GenerationRequest) -> GeneratedAsset:
        raise ProviderUnavailableError("unavailable", self.reason)
