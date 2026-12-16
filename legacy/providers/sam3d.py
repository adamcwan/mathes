"""SAM3D perception stub.

Register the name so the subagent can list it. Until weights live under
model/perception/weights/sam3d, analyze() returns skipped_tasks only.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from providers.contracts import (
    CapabilityStatus,
    EvidenceBundle,
    PerceptionProvider,
    PerceptionRequest,
)

_FILE = Path(__file__).resolve()
DEFAULT_WEIGHTS = Path(os.getenv("MATHES_WEIGHTS", _FILE.parents[2] / ".runtime/models/weights")) / "sam3d"


def resolve_sam3d_root() -> Path | None:
    raw = os.environ.get("CA3D_SAM3D_ROOT")
    if raw:
        return Path(raw).expanduser()
    return None


class Sam3dPerceptionProvider(PerceptionProvider):
    def __init__(self, *, weights_dir: Path | None = None, root: Path | None = None):
        self.weights_dir = Path(weights_dir) if weights_dir else DEFAULT_WEIGHTS
        self.root = root or resolve_sam3d_root()

    def _reason(self) -> str:
        if self.root is None or not Path(self.root).exists():
            return "SAM3D not installed; set CA3D_SAM3D_ROOT when ready"
        if not self.weights_dir.exists() or not any(self.weights_dir.glob("*")):
            return f"SAM3D weights missing under {self.weights_dir}"
        return "SAM3D adapter not wired yet"

    def capabilities(self) -> list[CapabilityStatus]:
        reason = self._reason()
        return [
            CapabilityStatus(name="layout", available=False, provider="sam3d", reason=reason),
            CapabilityStatus(name="pose", available=False, provider="sam3d", reason=reason),
            CapabilityStatus(name="reconstruct", available=False, provider="sam3d", reason=reason),
        ]

    def analyze(self, request: PerceptionRequest) -> EvidenceBundle:
        reason = self._reason()
        tasks = list(request.tasks) or ["layout"]
        return EvidenceBundle(
            evidence_id=f"sam3d_skip_{uuid.uuid4().hex[:8]}",
            provider="sam3d",
            requested_tasks=tasks,
            completed_tasks=[],
            skipped_tasks={t: reason for t in tasks},
            layout_quality={"recommended_use": "unavailable"},
        )
