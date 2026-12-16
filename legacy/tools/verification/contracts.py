"""Shared protocols for verification requests, evidence and outcomes."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

VerifyScope = Literal["scene", "asset"]
CheckStatus = Literal["pass", "warn", "fail", "skipped", "not_evaluated"]
OverallStatus = Literal["pass", "warn", "fail"]
ViewType = Literal["main", "reference", "orbit", "focus", "asset_focus", "multiview", "custom"]


class ViewSpec(BaseModel):

    type: ViewType = "main"
    target_id: str | None = None
    camera_name: str | None = None
    azimuth_deg: float | None = None
    elevation_deg: float | None = None
    distance_scale: float | None = None
    purpose: str = ""


class ObservationSpec(BaseModel):

    view_id: str
    mode: str = "focus"  # focus | orbit | main | free
    purpose: str = ""
    camera: dict[str, Any] = Field(default_factory=dict)
    expected_visible: list[str] = Field(default_factory=list)
    required: bool = True


class CheckResult(BaseModel):

    name: str
    status: CheckStatus = "pass"
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    blocking: bool = False


class VerificationRequest(BaseModel):

    scope: VerifyScope
    focus: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    views: list[ViewSpec] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    include_external_visual: bool = False
    max_views: int = 4
    # asset scope only
    asset_id: str | None = None
    version_id: str | None = None


class VerificationBundle(BaseModel):

    verification_id: str
    scope: VerifyScope
    focus: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    comparison_goals: list[str] = Field(default_factory=list)
    views: list[ViewSpec] = Field(default_factory=list)
    observations: list[ObservationSpec] = Field(default_factory=list)
    image_paths: list[str] = Field(default_factory=list)
    facts: dict[str, Any] = Field(default_factory=dict)
    checks: list[CheckResult] = Field(default_factory=list)
    judgements: dict[str, Any] = Field(default_factory=dict)
    overall: OverallStatus = "pass"
    technical_status: Literal["ok", "error", "partial"] = "ok"
    summary: str = ""
    camera_meta: list[dict[str, Any]] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    verified_action_id: int | None = None
    created_at: str = ""
    # optional external visual note (supervisor text, not absolute truth)
    external_visual: dict[str, Any] | None = None
    external_orientation: dict[str, Any] | None = None
    agent_issue_brief: str = ""

    def blocking_failures(self) -> list[CheckResult]:
        return [c for c in self.checks if c.status == "fail" and c.blocking]

    def visual_verdict_summary(self) -> str | None:
        if not self.external_visual:
            return None
        ev = self.external_visual
        verdict = str(ev.get("verdict") or "unknown")
        avg = ev.get("average_score")
        conf = ev.get("confidence")
        parts = [f"visual_verdict={verdict}"]
        if avg is not None:
            parts.append(f"avg={float(avg):.2f}")
        if conf is not None:
            parts.append(f"confidence={float(conf):.2f}")
        return " ".join(parts)

    def orientation_verdict_summary(self) -> str | None:
        if not self.external_orientation:
            return None
        ev = self.external_orientation
        verdict = str(ev.get("verdict") or "unknown")
        yaw = ev.get("suggested_delta_yaw_deg")
        parts = [f"orientation_verdict={verdict}"]
        if yaw is not None:
            parts.append(f"suggested_yaw={float(yaw):.1f}")
        up_fix = ev.get("suggested_up_fix")
        if up_fix and up_fix != "none":
            parts.append(f"up_fix={up_fix}")
        return " ".join(parts)

    def to_tool_result(self) -> dict[str, Any]:
        facts = dict(self.facts)
        v3d = facts.get("verification_3d")
        if isinstance(v3d, dict) and not v3d.get("compact"):
            from tools.verification.three_d_contracts import compact_verification_3d

            facts["verification_3d"] = compact_verification_3d(
                v3d,
                full_report_path=v3d.get("full_report_path")
                or v3d.get("probe_report_path"),
            )
        return {
            "ok": self.technical_status != "error",
            "verification_id": self.verification_id,
            "scope": self.scope,
            "focus": list(self.focus),
            "overall": self.overall,
            "technical_status": self.technical_status,
            "summary": self.summary,
            "visual_verdict_summary": self.visual_verdict_summary(),
            "image_paths": list(self.image_paths),
            "facts": facts,
            "checks": [c.model_dump() for c in self.checks],
            "judgements": dict(self.judgements),
            "questions": list(self.questions),
            "comparison_goals": list(self.comparison_goals),
            "views": [v.model_dump() for v in self.views],
            "observations": [o.model_dump() for o in self.observations],
            "camera_meta": list(self.camera_meta),
            "evidence_ids": list(self.evidence_ids),
            "verified_action_id": self.verified_action_id,
            "external_visual": self.external_visual,
            "external_orientation": self.external_orientation,
            "agent_issue_brief": self.agent_issue_brief,
            "guidance": (
                "OBSERVATION ONLY: hard checks report measurable facts; they do not "
                "prove reference fidelity. Compare renders with the reference yourself. "
                "external_visual (if present) is supervisor text evidence, not an order. "
                "geometry_3d.relations report contact/support failures when declared in "
                "set_asset_plan.geometry_relations. Cite verification_id when revising."
            ),
        }


_DEFAULT_VERIFY_SUGGESTED = (
    "set_plan to summarize findings, then execute_code on roots; "
    "revise_asset only if identity wrong after pose."
)


def _check_items(data: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in data.get("checks") or []:
        if isinstance(item, dict):
            out.append(item)
        elif hasattr(item, "model_dump"):
            out.append(item.model_dump())
    return out


def _find_check(checks: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for check in checks:
        if str(check.get("name") or "") == name:
            return check
    return None


def _gap_severity(text: str) -> float:
    match = re.search(r"(?:xy_)?gap=([-+]?\d+(?:\.\d+)?)", str(text or ""), re.I)
    if not match:
        return 0.0
    return abs(float(match.group(1)))


def _collision_rows(check: dict[str, Any] | None, *, limit: int = 3) -> list[str]:
    if not check:
        return []
    rows: list[str] = []
    metrics = check.get("details") or {}
    pairs = list((metrics.get("metrics") or {}).get("pairs") or [])
    scored: list[tuple[float, str]] = []
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        a, b = str(pair.get("a") or ""), str(pair.get("b") or "")
        if not a or not b:
            continue
        try:
            if pair.get("ratio") is not None:
                ratio = float(pair.get("ratio"))
                scored.append((ratio, f"{a} vs {b} ratio={ratio:.2f}"))
            elif pair.get("mesh_hits") is not None:
                hits = int(pair.get("mesh_hits"))
                scored.append((float(hits), f"{a} vs {b} ratio=0.00"))
            else:
                scored.append((0.0, f"{a} vs {b}"))
        except (TypeError, ValueError):
            scored.append((0.0, f"{a} vs {b}"))
    if not scored:
        findings = list(metrics.get("findings") or [])
        if not findings and check.get("summary"):
            findings = [p.strip() for p in str(check["summary"]).split(";") if p.strip()]
        for finding in findings:
            text = str(finding).strip()
            if text.lower().startswith("collision:"):
                text = text[len("collision:") :].strip()
            elif text.lower().startswith("bbox overlap "):
                text = text[len("bbox overlap ") :].strip()
            if " vs " not in text:
                continue
            scored.append((0.0, text))
    scored.sort(key=lambda item: item[0], reverse=True)
    for _, text in scored:
        if text not in rows:
            rows.append(text)
        if len(rows) >= limit:
            break
    return rows


def _floating_rows(check: dict[str, Any] | None, *, limit: int = 3) -> list[str]:
    if not check:
        return []
    scored: list[tuple[float, str]] = []
    for item in list((check.get("details") or {}).get("findings") or []):
        text = str(item).strip()
        if text:
            scored.append((_gap_severity(text), text))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [text for _, text in scored[:limit]]


def _relation_rows(check: dict[str, Any] | None, *, limit: int = 8) -> list[str]:
    if not check:
        return []
    rows: list[str] = []
    for item in list((check.get("details") or {}).get("rows") or []):
        if not isinstance(item, dict):
            continue
        detail = str(item.get("detail") or "").strip()
        if detail:
            rows.append(detail)
        if len(rows) >= limit:
            break
    if not rows:
        for item in list((check.get("details") or {}).get("findings") or []):
            text = str(item).strip()
            if text:
                rows.append(text)
            if len(rows) >= limit:
                break
    return rows


def _visual_block(check: dict[str, Any] | None, payload: dict[str, Any]) -> list[str]:
    """Build visual: lines from external_visual check or payload.external_visual."""
    dump: dict[str, Any] = {}
    if check:
        dump = dict(check.get("details") or {})
        if not dump.get("verdict") and check.get("summary"):
            # status-only fallback
            pass
    if not dump.get("verdict"):
        ext = payload.get("external_visual")
        if isinstance(ext, dict):
            dump = dict(ext)
    if not dump and not check:
        return []
    verdict = str(dump.get("verdict") or "").strip()
    if not verdict and check:
        status = str(check.get("status") or "")
        if status == "skipped":
            return ["visual: skipped (external verifier not configured)"]
        if status in {"fail", "warn", "pass"}:
            verdict = status
    if not verdict:
        return []
    avg = dump.get("average_score")
    conf = dump.get("confidence")
    head = f"visual: verdict={verdict}"
    try:
        if avg is not None:
            head += f" avg={float(avg):.1f}"
        if conf is not None:
            head += f" conf={float(conf):.2f}"
    except (TypeError, ValueError):
        pass
    lines = [head]
    blocking = [str(x).strip() for x in (dump.get("blocking_findings") or []) if str(x).strip()]
    if not blocking:
        blocking = [
            str(x).strip()
            for x in (dump.get("findings") or [])
            if str(x).strip() and not str(x).startswith("verdict=")
        ]
    if blocking:
        lines.append("  findings: " + "; ".join(blocking))
    edits = str(dump.get("edit_suggestions") or "").strip().replace("\n", " ")
    if edits:
        lines.append(f"  edits: {edits}")
    poses = [
        str(x).strip()
        for x in (dump.get("pose_layout_suggestions") or [])
        if str(x).strip()
    ]
    if poses:
        lines.append("  pose: " + "; ".join(poses))
    return lines


def _flag_label(name: str, status: str) -> str:
    if name == "grounding":
        return f"floating={status}"
    if name == "external_visual":
        return f"visual={status}"
    if name == "plan_relations":
        return f"relations={status}"
    if name == "scene_relations":
        return f"relations={status}"
    return f"{name}={status}"


def format_verify_observation(
    data: dict[str, Any] | None,
    *,
    budget: int = 4000,
) -> str:
    """Verify card: raw visual first, then top-k physics / relations. No overall."""
    payload = dict(data or {})
    if payload.get("agent_issue_brief"):
        vid = str(payload.get("verification_id") or "-")
        views = payload.get("image_paths") or payload.get("views") or []
        n_views = len(views) if isinstance(views, list) else 0
        if not n_views:
            n_views = len(payload.get("camera_meta") or [])
        lines = [f"verify_scene {vid} views={n_views}"]
        visual_check = _find_check(_check_items(payload), "external_visual")
        visual_lines = _visual_block(visual_check, payload)
        if visual_lines:
            head = visual_lines[0]
            if "verdict=" in head:
                verdict = head.split("verdict=", 1)[1].split()[0].strip()
                lines.append(f"visual: verdict={verdict}")
            else:
                lines.append(head.split("avg=")[0].strip())
        lines.append(str(payload["agent_issue_brief"]).strip())
        return "\n".join(lines)[: max(200, int(budget))]

    if payload.get("verify_card") and not payload.get("checks"):
        return str(payload["verify_card"]).strip()[: max(200, int(budget))]

    vid = str(payload.get("verification_id") or "-")
    views = payload.get("image_paths") or payload.get("views") or []
    n_views = len(views) if isinstance(views, list) else 0
    if not n_views:
        n_views = len(payload.get("camera_meta") or [])

    checks = _check_items(payload)
    collision_check = _find_check(checks, "collision")
    grounding_check = _find_check(checks, "grounding")
    relations_check = _find_check(checks, "scene_relations") or _find_check(
        checks, "plan_relations"
    )
    visual_check = _find_check(checks, "external_visual")

    collision_rows = _collision_rows(collision_check)
    floating_rows = _floating_rows(grounding_check)
    relation_rows = _relation_rows(relations_check, limit=3)
    visual_lines = _visual_block(visual_check, payload)

    def _assemble() -> str:
        lines = [f"verify_scene {vid} views={n_views}"]
        lines.extend(visual_lines)
        if collision_rows:
            lines.append("physics:")
            for row in collision_rows:
                lines.append(f"  - {row}")
        if floating_rows:
            lines.append("floating:")
            for row in floating_rows:
                lines.append(f"  - {row}")
        if relation_rows:
            lines.append("relations:")
            for row in relation_rows:
                lines.append(f"  - {row}")
        return "\n".join(lines)

    text = _assemble()
    limit = max(200, int(budget))
    while len(text) > limit:
        if len(collision_rows) > 1:
            collision_rows.pop()
        elif floating_rows:
            floating_rows.pop()
        elif relation_rows:
            relation_rows.pop()
        else:
            break
        text = _assemble()
    return text[:limit] if len(text) > limit else text


def parse_verify_summary_flags(summary: str) -> tuple[str, list[str]]:
    """Parse overall + fail/warn checks from a verify_scene summary line."""
    text = str(summary or "")
    overall = "unknown"
    if "overall=" in text:
        overall = text.split("overall=", 1)[1].split(";", 1)[0].split()[0].strip()
    flagged: list[str] = []
    if "checks=" in text:
        raw = text.split("checks=", 1)[1].strip()
        inner = raw
        if inner.startswith("["):
            end = inner.find("]")
            inner = inner[1:end] if end >= 0 else inner[1:]
        for part in inner.split(","):
            token = part.strip().strip("'\"")
            if ":" not in token:
                continue
            name, status = token.split(":", 1)
            name, status = name.strip(), status.strip()
            if status in {"fail", "warn"} and name:
                flagged.append(f"{name}={status}")
    return overall, flagged


def verify_needs_pose_fix(payload: Any) -> bool:
    """True when collision/floating or visual revise/fail needs pose attention."""
    if payload is None:
        return False
    if isinstance(payload, str):
        text = payload
        return (
            "collision=fail" in text
            or "floating=warn" in text
            or "floating=fail" in text
            or "grounding=warn" in text
            or "grounding=fail" in text
            or "visual=revise" in text
            or "visual=fail" in text
            or "external_visual=warn" in text
            or "external_visual=fail" in text
            or "layout=fail" in text
        )
    if not isinstance(payload, dict):
        return False
    card = payload.get("verify_card")
    if card and verify_needs_pose_fix(str(card)):
        return True
    for check in _check_items(payload):
        name = str(check.get("name") or "")
        status = str(check.get("status") or "")
        if name == "collision" and status == "fail":
            return True
        if name == "grounding" and status in {"fail", "warn"}:
            return True
        if name == "external_visual" and status in {"fail", "warn"}:
            return True
        if name == "layout" and status == "fail":
            return True
    ext = payload.get("external_visual")
    if isinstance(ext, dict):
        verdict = str(ext.get("verdict") or "").lower()
        if verdict in {"revise", "fail"}:
            return True
    summary = str(payload.get("summary") or "")
    _, flagged = parse_verify_summary_flags(summary)
    return any(
        x
        in {
            "collision=fail",
            "grounding=warn",
            "grounding=fail",
            "external_visual=warn",
            "external_visual=fail",
            "layout=fail",
        }
        for x in flagged
    )


def verify_visual_needs_attention(payload: Any) -> bool:
    """True when external visual verdict is revise or fail."""
    if payload is None:
        return False
    if isinstance(payload, str):
        return (
            "visual=revise" in payload
            or "visual=fail" in payload
            or "external_visual=warn" in payload
            or "external_visual=fail" in payload
            or "verdict=revise" in payload
            or "verdict=fail" in payload
        )
    if not isinstance(payload, dict):
        return False
    card = payload.get("verify_card")
    if card and verify_visual_needs_attention(str(card)):
        return True
    for check in _check_items(payload):
        if str(check.get("name") or "") != "external_visual":
            continue
        status = str(check.get("status") or "")
        if status in {"fail", "warn"}:
            return True
        details = check.get("details") or {}
        verdict = str(details.get("verdict") or "").lower()
        if verdict in {"revise", "fail"}:
            return True
    ext = payload.get("external_visual")
    if isinstance(ext, dict):
        return str(ext.get("verdict") or "").lower() in {"revise", "fail"}
    return False


def verify_layout_collision_failed(payload: Any) -> bool:
    """Backward-compatible alias: collision/floating/visual need attention."""
    return verify_needs_pose_fix(payload)


def compute_overall(checks: list[CheckResult]) -> OverallStatus:
    """Aggregate evaluated checks only."""
    active = [c for c in checks if c.status not in {"skipped", "not_evaluated"}]
    if any(c.status == "fail" for c in active):
        return "fail"
    if any(c.status == "warn" for c in active):
        return "warn"
    return "pass"


def compute_asset_overall(
    checks: list[CheckResult],
    *,
    external_visual: dict[str, Any] | None = None,
    external_orientation: dict[str, Any] | None = None,
) -> OverallStatus:
    """Asset verify overall is visual-primary.

    Mechanical fails stay on checks; they do not set overall=fail unless
    artifact_integrity blocked observation (no blend/mesh to look at).
    """
    integrity = next((c for c in checks if c.name == "artifact_integrity"), None)
    if (
        integrity is not None
        and integrity.status == "fail"
        and integrity.blocking
    ):
        return "fail"

    if external_visual:
        verdict = str(external_visual.get("verdict") or "").strip().lower()
        if verdict in {"fail", "failed"}:
            return "fail"
        if verdict in {"warn", "warning"}:
            return "warn"
        if verdict in {"pass", "ok"}:
            return "pass"

    obs = next((c for c in checks if c.name == "observability"), None)
    if obs is not None and obs.status == "fail":
        return "fail"
    active = [c for c in checks if c.status not in {"skipped", "not_evaluated"}]
    if any(c.status in {"fail", "warn"} for c in active):
        return "warn"
    return "pass"
