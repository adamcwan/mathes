"""Build Plan: modeling units and intended workflow. No poses or scene status."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RepeatCopy(BaseModel):
    """A farther copy of one generated prototype. Mesh data is shared."""

    id: str
    position_xyz: list[float] = Field(default_factory=list)
    yaw_deg: float = 0.0


class BuildUnit(BaseModel):
    id: str
    description: str = ""
    tool: str = "create_asset"
    strategy: str | None = None
    includes: list[str] = Field(default_factory=list)
    notes: str | None = None
    repeat: list[RepeatCopy] = Field(default_factory=list)


class ExecutionStep(BaseModel):
    action: str
    targets: list[str] = Field(default_factory=list)
    tools: list[str] | None = None
    purpose: str | None = None


class BuildPlan(BaseModel):
    summary: str = ""
    done_when: str = ""
    build_units: list[BuildUnit] = Field(default_factory=list)
    execution_plan: list[ExecutionStep] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return (
            not self.summary
            and not self.done_when
            and not self.build_units
            and not self.execution_plan
        )

    def unit_by_id(self) -> dict[str, BuildUnit]:
        return {unit.id: unit for unit in self.build_units}

    def included_ids(self) -> set[str]:
        out: set[str] = set()
        for unit in self.build_units:
            for iid in unit.includes:
                if iid:
                    out.add(str(iid))
        return out

    def to_agent_dict(self) -> dict[str, Any]:
        if self.is_empty():
            return {}
        units: list[dict[str, Any]] = []
        for unit in self.build_units:
            row: dict[str, Any] = {
                "id": unit.id,
                "description": unit.description,
                "tool": unit.tool,
            }
            if unit.strategy:
                row["strategy"] = unit.strategy
            if unit.includes:
                row["includes"] = list(unit.includes)
            if unit.notes:
                row["notes"] = unit.notes
            if unit.repeat:
                row["repeat"] = [copy.model_dump() for copy in unit.repeat]
            units.append(row)
        steps: list[dict[str, Any]] = []
        for step in self.execution_plan:
            row = {"action": step.action}
            if step.targets:
                row["targets"] = list(step.targets)
            if step.tools:
                row["tools"] = list(step.tools)
            if step.purpose:
                row["purpose"] = step.purpose
            steps.append(row)
        payload: dict[str, Any] = {}
        if self.summary:
            payload["summary"] = self.summary
        if self.done_when:
            payload["done_when"] = self.done_when
        payload["build_units"] = units
        if steps:
            payload["execution_plan"] = steps
        return payload


def empty_build_plan() -> BuildPlan:
    return BuildPlan()
