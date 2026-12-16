"""In-memory conversion of old mixed PlanState into PerceptionResults + BuildPlan.

Never writes the source JSON. Callers must not save solely because of this conversion.
"""

from __future__ import annotations

from typing import Any

from state.build_plan import BuildPlan, BuildUnit, ExecutionStep
from state.perception_results import (
    InventoryItem,
    LayoutEstimate,
    LayoutPose,
    PerceptionRelation,
    PerceptionResults,
)
from state.run_state import PlanState, RunState
from state.scene_relation_vocab import normalize_scene_relation


def _inventory_from_legacy(plan: PlanState) -> list[InventoryItem]:
    items: list[InventoryItem] = []
    for inst in plan.layout_instances or []:
        items.append(
            InventoryItem(
                instance_id=str(inst.instance_id),
                asset_id=str(inst.asset_id or inst.instance_id) or None,
                label=str(inst.label or ""),
                category=str(inst.category or ""),
                importance=str(inst.importance or "secondary"),
                visual_notes=str(inst.visual_notes or ""),
                display_name=str(inst.display_name or inst.label or inst.instance_id),
                parent_id=inst.parent_id,
                attach=inst.attach,
                role=str(inst.role or "host"),
            )
        )
    return items


def _relations_from_legacy(plan: PlanState) -> list[PerceptionRelation]:
    out: list[PerceptionRelation] = []
    seen: set[tuple[str, str, str]] = set()
    for rel in plan.scene_relations or []:
        subj = str(rel.subject or "").strip()
        tgt = str(rel.target or "").strip()
        name = normalize_scene_relation(str(rel.relation or "").strip())
        if not subj or not tgt or not name:
            continue
        key = (subj, name, tgt)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            PerceptionRelation(
                subject=subj,
                relation=name,
                target=tgt,
                notes=str(rel.notes or ""),
            )
        )
    return out


def _layout_from_legacy(plan: PlanState) -> list[LayoutEstimate]:
    rows: list[LayoutEstimate] = []
    for inst in plan.layout_instances or []:
        ne = inst.numeric_estimate
        pos = list(ne.position_xyz) if ne and ne.position_xyz else None
        size = list(ne.size_wdh) if ne and ne.size_wdh else None
        if pos is None and size is None:
            continue
        rows.append(
            LayoutEstimate(
                instance_id=str(inst.instance_id),
                position_xyz=pos,
                size_wdh=size,
                yaw_deg=float(getattr(ne, "yaw_deg", 0.0) or 0.0),
                notes=str(inst.notes or ""),
            )
        )
    return rows


def perception_from_legacy_plan(
    plan: PlanState | None,
    *,
    round_index: int | None = None,
) -> PerceptionResults:
    if plan is None or not plan.layout_instances:
        return PerceptionResults(status="not_run")
    return PerceptionResults(
        status="completed",
        round=round_index,
        summary="migrated from legacy plan",
        inventory=_inventory_from_legacy(plan),
        relations=_relations_from_legacy(plan),
        estimated_layout=_layout_from_legacy(plan),
    )


def build_plan_from_legacy_plan(plan: PlanState | None) -> BuildPlan:
    if plan is None:
        return BuildPlan()
    absorbed: dict[str, str] = {}
    includes: dict[str, list[str]] = {}
    for hint in plan.build_hints or []:
        iid = str(hint.instance_id or "").strip()
        if not iid:
            continue
        host = str(getattr(hint, "absorbed_by", None) or "").strip()
        if (hint.method or "") == "skip" or host:
            if host:
                absorbed[iid] = host
                includes.setdefault(host, [])
                if iid not in includes[host]:
                    includes[host].append(iid)
            continue
        for child in getattr(hint, "co_generate", None) or []:
            cid = str(child).strip()
            if not cid:
                continue
            includes.setdefault(iid, [])
            if cid not in includes[iid]:
                includes[iid].append(cid)
            absorbed.setdefault(cid, iid)

    units: list[BuildUnit] = []
    for hint in plan.build_hints or []:
        iid = str(hint.instance_id or "").strip()
        if not iid or iid in absorbed:
            continue
        method = str(hint.method or "create_asset").strip() or "create_asset"
        if method == "skip":
            continue
        inst = next(
            (i for i in (plan.layout_instances or []) if i.instance_id == iid),
            None,
        )
        description = ""
        if inst is not None:
            description = str(inst.label or inst.display_name or inst.visual_notes or iid)
        notes = str(hint.notes or "") or None
        strategy = str(hint.strategy or "").strip() or None
        if strategy in {"auto", "hybrid"}:
            strategy = None
        units.append(
            BuildUnit(
                id=iid,
                description=description,
                tool=method,
                strategy=strategy,
                includes=list(includes.get(iid) or []),
                notes=notes,
            )
        )

    steps: list[ExecutionStep] = []
    if units:
        code_ids = [u.id for u in units if u.tool == "execute_code"]
        asset_ids = [u.id for u in units if u.tool != "execute_code"]
        if code_ids:
            steps.append(ExecutionStep(action="execute_code", targets=code_ids))
        if asset_ids:
            steps.append(ExecutionStep(action="create_asset", targets=asset_ids))
        steps.append(
            ExecutionStep(
                action="refine",
                tools=["verify_scene", "physics_adjust", "execute_code", "revise_asset"],
            )
        )
        steps.append(ExecutionStep(action="finish"))

    return BuildPlan(
        summary=str(plan.overall_description or ""),
        build_units=units,
        execution_plan=steps,
    )


def migrate_legacy_run_state_in_memory(state: RunState) -> RunState:
    """Fill perception_results / build_plan from old plan if the new fields are empty."""
    plan = state.plan
    pr = state.perception_results
    if pr is None or (pr.status == "not_run" and not pr.inventory):
        converted = perception_from_legacy_plan(plan, round_index=None)
        if converted.status == "completed":
            state.perception_results = converted
        elif state.perception_results is None:
            state.perception_results = converted
    bp = state.build_plan
    if bp is None or bp.is_empty():
        converted_plan = build_plan_from_legacy_plan(plan)
        if not converted_plan.is_empty():
            state.build_plan = converted_plan
        elif state.build_plan is None:
            state.build_plan = converted_plan
    return state


def _layout_poses(raw: Any) -> list[LayoutPose] | None:
    if not isinstance(raw, list) or len(raw) < 2:
        return None
    poses: list[LayoutPose] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        pos = item.get("position_xyz")
        if not isinstance(pos, (list, tuple)) or len(pos) < 2:
            continue
        z = float(pos[2]) if len(pos) > 2 else 0.0
        row = item.get("row")
        col = item.get("col")
        poses.append(
            LayoutPose(
                position_xyz=[float(pos[0]), float(pos[1]), z],
                yaw_deg=float(item.get("yaw_deg") or 0.0),
                row=int(row) if row is not None else None,
                col=int(col) if col is not None else None,
            )
        )
    return poses or None


def perception_from_workflow_payload(
    *,
    inventory_upserts: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    estimates: list[dict[str, Any]],
    round_index: int | None,
    summary: str = "",
    layout_source: str = "",
    metric_status: str = "",
    camera_view: str = "",
    shell_layout: str = "",
    has_ceiling: bool = False,
) -> PerceptionResults:
    inventory: list[InventoryItem] = []
    for raw in inventory_upserts:
        iid = str(raw.get("instance_id") or "").strip()
        if not iid:
            continue
        inventory.append(
            InventoryItem(
                instance_id=iid,
                asset_id=str(raw.get("asset_id") or iid) or None,
                label=str(raw.get("label") or ""),
                category=str(raw.get("category") or ""),
                importance=str(raw.get("importance") or "secondary"),
                visual_notes=str(raw.get("visual_notes") or ""),
                display_name=str(raw.get("display_name") or raw.get("label") or iid),
                parent_id=(str(raw["parent_id"]) if raw.get("parent_id") else None),
                attach=(str(raw["attach"]) if raw.get("attach") else None),
                role=str(raw.get("role") or "host"),
            )
        )
    relations: list[PerceptionRelation] = []
    seen: set[tuple[str, str, str]] = set()
    for raw in edges:
        subj = str(raw.get("subject") or "").strip()
        tgt = str(raw.get("target") or "").strip()
        name = normalize_scene_relation(str(raw.get("relation") or "").strip())
        if not subj or not tgt or not name:
            continue
        key = (subj, name, tgt)
        if key in seen:
            continue
        seen.add(key)
        relations.append(
            PerceptionRelation(
                subject=subj,
                relation=name,
                target=tgt,
                notes=str(raw.get("notes") or ""),
            )
        )
    layout: list[LayoutEstimate] = []
    for raw in estimates:
        iid = str(raw.get("instance_id") or "").strip()
        if not iid:
            continue
        pos = raw.get("position_xyz")
        size = raw.get("size_wdh")
        layout.append(
            LayoutEstimate(
                instance_id=iid,
                position_xyz=list(pos) if pos else None,
                size_wdh=list(size) if size else None,
                yaw_deg=float(raw.get("yaw_deg") or 0.0),
                notes=str(raw.get("notes") or ""),
                source=str(raw.get("source") or ""),
                poses=_layout_poses(raw.get("poses")),
            )
        )
    return PerceptionResults(
        status="completed",
        round=round_index,
        summary=summary,
        inventory=inventory,
        relations=relations,
        estimated_layout=layout,
        layout_source=layout_source,
        metric_status=metric_status,
        camera_view=camera_view,
        shell_layout=shell_layout,
        has_ceiling=has_ceiling,
    )
