"""Internal 3D verification contracts (opt-in checks geometry_3d / reference_3d).

Results are dumped into VerificationBundle.facts['verification_3d'] and
CheckResult.details. Public VerificationBundle schema is unchanged.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "3d_verify_v1"

Applicability = Literal[
    "measured",
    "estimated",
    "not_applicable",
    "not_evaluated",
]
MetricStatus = Literal["pass", "warn", "fail", "skipped", "not_evaluated"]
AdjustmentKind = Literal[
    "translate_world_xyz",
    "scale_wdh_ratio",
    "ground_to_support",
    "separate_pair",
    "fix_topology",
    "move_origin",
    "resize_dimension",
    "repair_uv",
    "repair_material",
    "refine_silhouette",
    "ground_root",
    "rotate_to_align",
    "place_on_surface",
]


class Measurement3D(BaseModel):
    target_id: str = ""
    part_id: str | None = None
    pair: list[str] | None = None
    metric: str
    observed: Any = None
    expected: Any = None
    delta: Any = None
    tolerance: Any = None
    confidence: float = 0.0
    status: MetricStatus = "not_evaluated"
    applicability: Applicability = "not_evaluated"
    evidence_ids: list[str] = Field(default_factory=list)
    notes: str = ""


class Relation3D(BaseModel):
    pair: list[str]
    relation: str
    status: MetricStatus = "warn"
    confidence: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class RecommendedAdjustment(BaseModel):
    kind: AdjustmentKind
    target_id: str = ""
    pair: list[str] | None = None
    values: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    rationale: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class CoordinateAlignment(BaseModel):
    mode: Literal[
        "identity",
        "se2",
        "sim2",
        "relative_only",
        "unavailable",
    ] = "unavailable"
    yaw_delta_deg: float | None = None
    scale: float | None = None
    residual_m: float | None = None
    pairwise_distance_residual: float | None = None
    scale_policy: Literal["metric", "relative_only", "unknown"] = "unknown"
    notes: str = ""


class Verification3DFacts(BaseModel):
    schema_version: str = SCHEMA_VERSION
    scope: Literal["scene", "asset"]
    source_evidence_ids: list[str] = Field(default_factory=list)
    coordinate_alignment: CoordinateAlignment = Field(
        default_factory=CoordinateAlignment
    )
    measurements: list[Measurement3D] = Field(default_factory=list)
    relations: list[Relation3D] = Field(default_factory=list)
    recommended_adjustments: list[RecommendedAdjustment] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    probe_report_path: str | None = None
    compact: bool = False
    full_report_path: str | None = None
    extras: dict[str, Any] = Field(default_factory=dict)

    def merge_into(self, facts: dict[str, Any]) -> dict[str, Any]:
        out = dict(facts or {})
        existing = out.get("verification_3d")
        if isinstance(existing, dict) and existing.get("schema_version") == SCHEMA_VERSION:
            # Merge measurements/relations rather than overwrite sibling checks.
            prev = Verification3DFacts.model_validate(existing)
            combined = Verification3DFacts(
                schema_version=SCHEMA_VERSION,
                scope=self.scope or prev.scope,
                source_evidence_ids=list(
                    dict.fromkeys(prev.source_evidence_ids + self.source_evidence_ids)
                ),
                coordinate_alignment=(
                    self.coordinate_alignment
                    if self.coordinate_alignment.mode != "unavailable"
                    else prev.coordinate_alignment
                ),
                measurements=list(prev.measurements) + list(self.measurements),
                relations=list(prev.relations) + list(self.relations),
                recommended_adjustments=(
                    list(prev.recommended_adjustments)
                    + list(self.recommended_adjustments)
                ),
                artifacts={**prev.artifacts, **self.artifacts},
                probe_report_path=self.probe_report_path or prev.probe_report_path,
                extras={**prev.extras, **self.extras},
            )
            out["verification_3d"] = combined.model_dump()
        else:
            out["verification_3d"] = self.model_dump()
        return out


def aggregate_check_status(
    measurements: list[Measurement3D],
    relations: list[Relation3D] | None = None,
) -> MetricStatus:
    statuses = [m.status for m in measurements if m.status not in {"skipped", "not_evaluated"}]
    if relations:
        statuses.extend(
            r.status for r in relations if r.status not in {"skipped", "not_evaluated"}
        )
    if not statuses:
        return "not_evaluated"
    if any(s == "fail" for s in statuses):
        return "fail"
    if any(s == "warn" for s in statuses):
        return "warn"
    return "pass"


def compact_verification_3d(
    v3d: dict[str, Any] | None,
    *,
    worst_k: int = 3,
    full_report_path: str | None = None,
) -> dict[str, Any]:
    """Compress verification_3d for tool results (fail/warn only, worst-k)."""
    if not v3d:
        return {}
    k = max(1, int(worst_k))
    out: dict[str, Any] = {
        "schema_version": v3d.get("schema_version"),
        "scope": v3d.get("scope"),
        "compact": True,
        "probe_report_path": v3d.get("probe_report_path"),
    }
    if full_report_path:
        out["full_report_path"] = full_report_path

    measurements: list[dict[str, Any]] = []
    for measurement in v3d.get("measurements") or []:
        if not isinstance(measurement, dict):
            continue
        if measurement.get("status") in {"fail", "warn"}:
            measurements.append(measurement)
    out["measurements"] = measurements[: max(k * 4, k)]

    relations: list[dict[str, Any]] = []
    for relation in v3d.get("relations") or []:
        if not isinstance(relation, dict):
            continue
        if relation.get("status") in {"fail", "warn"}:
            relations.append(relation)
    out["relations"] = relations[:k]

    adjustments: list[dict[str, Any]] = []
    for adj in v3d.get("recommended_adjustments") or []:
        if isinstance(adj, dict):
            adjustments.append(adj)
    out["recommended_adjustments"] = adjustments[:k]
    out["extras"] = dict(v3d.get("extras") or {})
    return out
