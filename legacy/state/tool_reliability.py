"""Internal tool-result reliability assessment (not scene quality)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ReliabilityDecision = Literal["trusted", "partial", "untrusted", "unavailable"]
AssessorMode = Literal["rules", "luna_hybrid", "disabled"]

TOOLS_REQUIRING_ASSESSMENT = frozenset(
    {"create_asset", "revise_asset", "perceive_layout", "perceive_scene", "verify_scene"}
)


class ToolReliabilityAssessment(BaseModel):
    assessment_id: str
    source_tool: str
    source_round: int | None = None
    source_action_id: int | None = None
    correlation_ids: dict[str, str] = Field(default_factory=dict)
    result_fingerprint: str = ""
    decision: ReliabilityDecision = "unavailable"
    dimensions: dict[str, str] = Field(default_factory=dict)
    usable_facts: list[str] = Field(default_factory=list)
    uncertain_facts: list[str] = Field(default_factory=list)
    rejected_facts: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    inconsistencies: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    assessor: AssessorMode = "rules"
    stale: bool = False

    def compact(self) -> dict[str, Any]:
        return {
            "assessment_id": self.assessment_id,
            "source_tool": self.source_tool,
            "decision": self.decision,
            "usable_facts": self.usable_facts[:6],
            "uncertain_facts": self.uncertain_facts[:4],
            "rejected_facts": self.rejected_facts[:4],
            "reasons": self.reasons[:4],
        }
