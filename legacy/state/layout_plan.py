"""Keep editable layout intentions separate from measurements taken from Blender."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from assets.canonical_pose import (
    normalize_size_wdh,
    placement_from_xyz_yaw,
    rotation_euler_to_yaw_deg,
)
from assets.pose_descriptor import compare_semantic_dimensions
from assets.contracts import utc_now

ProposedAction = Literal[
    "keep_desired_and_adjust_scene",
    "revise_desired_from_evidence",
    "needs_more_observation",
    "none",
]
ReconcileStatus = Literal[
    "aligned",
    "diverged",
    "missing_observed",
    "missing_desired",
    "pending",
]


# v2 public models


class SupportRelation(BaseModel):
    relation: str = "supported_by"  # supported_by | on_top_of | hanging_from
    target: str = "floor"


class RelativePosition(BaseModel):
    relation: str  # left_of | right_of | in_front_of | behind | next_to | ...
    target: str
    notes: str = ""


class OrientationRule(BaseModel):
    mode: str = "faces_direction"  # faces_direction | faces_target | parallel_to | free
    target: str | None = None
    yaw_hint_deg: float | None = None
    notes: str = ""


class SemanticPlacement(BaseModel):
    support: SupportRelation = Field(default_factory=SupportRelation)
    relative_positions: list[RelativePosition] = Field(default_factory=list)
    orientation: OrientationRule = Field(default_factory=OrientationRule)
    notes: str = ""


class NumericLayoutEstimate(BaseModel):
    """Position, width/depth/height and yaw in the active coordinate system."""

    position_xyz: list[float] | None = None
    size_wdh: list[float] | None = None  # [W, D, H] -> local [X, Y, Z]
    yaw_deg: float = 0.0

    def to_placement_hint(self) -> dict[str, Any]:
        return placement_from_xyz_yaw(
            position_xyz=self.position_xyz,
            yaw_deg=self.yaw_deg,
        )


# Legacy models (migration / internal observed)


class DesiredLayout(BaseModel):

    estimated_bbox: list[float] | None = None  # legacy [W,H,D] semantic
    relative_relations: list[str] = Field(default_factory=list)
    provisional_pose: dict[str, Any] = Field(default_factory=dict)
    priority: int = 0
    confidence: float = 0.3
    notes: str = ""


class ObservedLayout(BaseModel):
    """Measurements from the scene manifest. Only the observer writes these fields."""

    asset_version: str | None = None
    pose_descriptor_version: int | None = None
    world_bbox: dict[str, Any] | None = None
    root_transform: dict[str, Any] = Field(default_factory=dict)
    contacts: list[str] = Field(default_factory=list)
    overlaps: list[str] = Field(default_factory=list)
    last_observed_round: int | None = None
    last_observed_action_id: int | None = None
    size_wdh_observed: list[float] | None = None
    yaw_deg_observed: float | None = None


class Reconciliation(BaseModel):
    deltas: list[str] = Field(default_factory=list)
    status: ReconcileStatus = "pending"
    evidence_ids: list[str] = Field(default_factory=list)
    proposed_action: ProposedAction = "none"
    agent_decision: str = ""
    agent_reason: str = ""


class LayoutRevision(BaseModel):
    round: int | None = None
    action_id: int | None = None
    changed_fields: list[str] = Field(default_factory=list)
    reason: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    at: str = Field(default_factory=utc_now)


class LayoutInstance(BaseModel):
    """Keep semantic placement, numeric estimates and observed layout distinct."""

    instance_id: str
    asset_id: str
    display_name: str = ""
    label: str = ""
    category: str = ""
    importance: str = "secondary"  # primary|secondary|background
    visual_notes: str = ""
    parent_id: str | None = None
    attach: str | None = None  # on|hang|inside|float
    role: str = "host"  # shell|host|attached
    status: str = "planned"  # planned|created|imported|placed|verified|absorbed
    # v2 public
    semantic_placement: SemanticPlacement = Field(default_factory=SemanticPlacement)
    numeric_estimate: NumericLayoutEstimate = Field(default_factory=NumericLayoutEstimate)
    confidence: float = 0.5
    notes: str = ""
    # legacy / internal
    desired: DesiredLayout = Field(default_factory=DesiredLayout)
    observed: ObservedLayout = Field(default_factory=ObservedLayout)
    reconciliation: Reconciliation = Field(default_factory=Reconciliation)
    revision_history: list[LayoutRevision] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        desired = dict(out.get("desired") or {})
        numeric = dict(out.get("numeric_estimate") or {})
        semantic = dict(out.get("semantic_placement") or {})

        # Migrate provisional_pose / estimated_bbox -> numeric_estimate
        pose = dict(desired.get("provisional_pose") or {})
        if "position_xyz" not in numeric and pose.get("location"):
            numeric["position_xyz"] = list(pose["location"])
        if "yaw_deg" not in numeric:
            if "yaw_deg" in pose:
                numeric["yaw_deg"] = float(pose["yaw_deg"])
            elif pose.get("rotation_euler"):
                numeric["yaw_deg"] = rotation_euler_to_yaw_deg(list(pose["rotation_euler"]))
        if "size_wdh" not in numeric and desired.get("estimated_bbox"):
            bbox = list(desired["estimated_bbox"])
            # legacy was often [W,H,D]; convert to [W,D,H] when length==3
            if len(bbox) >= 3:
                # Prefer explicit size_wdh if present elsewhere; else assume WHD→WDH
                # Heuristic: if middle is clearly height (largest) treat as [W,H,D]
                w, a, b = float(bbox[0]), float(bbox[1]), float(bbox[2])
                if a >= w and a >= b:
                    numeric["size_wdh"] = [w, b, a]  # [W,H,D] -> [W,D,H]
                else:
                    numeric["size_wdh"] = [w, a, b]

        # Migrate relative_relations strings -> relative_positions
        rels = list(desired.get("relative_relations") or [])
        if rels and "relative_positions" not in semantic:
            parsed: list[dict[str, Any]] = []
            for r in rels:
                text = str(r)
                parts = text.replace(",", " ").split()
                if len(parts) >= 2:
                    parsed.append(
                        {"relation": parts[0], "target": parts[1], "notes": text}
                    )
                else:
                    parsed.append({"relation": "related_to", "target": text, "notes": text})
            semantic["relative_positions"] = parsed

        if desired.get("notes") and "notes" not in semantic:
            semantic["notes"] = str(desired["notes"])

        if "confidence" not in out and "confidence" in desired:
            out["confidence"] = desired["confidence"]

        # Sync numeric back into desired for legacy readers
        if numeric:
            out["numeric_estimate"] = numeric
            ne = NumericLayoutEstimate.model_validate(numeric)
            desired.setdefault("provisional_pose", {})
            if isinstance(desired.get("provisional_pose"), dict):
                hint = ne.to_placement_hint()
                desired["provisional_pose"] = {
                    **dict(desired.get("provisional_pose") or {}),
                    **hint,
                }
            if ne.size_wdh:
                # keep legacy estimated_bbox as [W,H,D] for old compact views
                w, d, h = ne.size_wdh
                desired["estimated_bbox"] = [w, h, d]
            out["desired"] = desired
        if semantic:
            out["semantic_placement"] = semantic
        return out

    def sync_desired_from_v2(self) -> None:
        """Keep legacy desired fields in sync after v2 edits."""
        ne = self.numeric_estimate
        self.desired.provisional_pose = {
            **dict(self.desired.provisional_pose or {}),
            **ne.to_placement_hint(),
        }
        if ne.size_wdh:
            w, d, h = normalize_size_wdh(ne.size_wdh) or [0, 0, 0]
            self.desired.estimated_bbox = [w, h, d]
        self.desired.confidence = float(self.confidence)
        self.desired.notes = self.notes or self.semantic_placement.notes
        rels = [
            f"{r.relation} {r.target}" for r in self.semantic_placement.relative_positions
        ]
        self.desired.relative_relations = rels

    def compact(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "instance_id": self.instance_id,
            "asset_id": self.asset_id,
            "status": self.status,
            "semantic_placement": self.semantic_placement.model_dump(),
            "numeric_estimate": self.numeric_estimate.model_dump(),
            "confidence": self.confidence,
            "notes": self.notes,
        }
        if self.label:
            out["label"] = self.label
        if self.category:
            out["category"] = self.category
        if self.importance and self.importance != "secondary":
            out["importance"] = self.importance
        if self.visual_notes:
            out["visual_notes"] = self.visual_notes
        if self.parent_id:
            out["parent_id"] = self.parent_id
        if self.attach:
            out["attach"] = self.attach
        if self.role and self.role != "host":
            out["role"] = self.role
        return out

    def inventory_compact(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "asset_id": self.asset_id,
            "label": self.label or self.display_name or self.asset_id,
            "category": self.category,
            "importance": self.importance,
            "visual_notes": self.visual_notes,
            "parent_id": self.parent_id,
            "attach": self.attach,
            "role": self.role,
            "status": self.status,
        }

    def observation_compact(self) -> dict[str, Any]:
        opose = self.observed.root_transform or {}
        oloc = opose.get("location")
        in_scene = (
            oloc is not None
            and isinstance(oloc, (list, tuple))
            and len(oloc) >= 3
        ) or self.status in {"imported", "placed", "verified"}
        return {
            "instance_id": self.instance_id,
            "asset_id": self.asset_id,
            "status": self.status,
            "scene_presence": "in_scene" if in_scene else "planned",
            "observed_pose": opose,
            "observed_bbox": (self.observed.world_bbox or {}).get("size"),
            "yaw_deg_observed": self.observed.yaw_deg_observed,
            "overlaps": list(self.observed.overlaps),
            "reconcile": self.reconciliation.status,
            "proposed_action": self.reconciliation.proposed_action,
            "deltas": list(self.reconciliation.deltas)[:4],
        }


# Alias for docs / callers
LayoutObjectPlan = LayoutInstance


def upsert_desired_instance(
    instances: list[LayoutInstance],
    *,
    instance_id: str,
    asset_id: str,
    patch: dict[str, Any],
    reason: str,
    evidence_ids: list[str] | None = None,
    round_index: int | None = None,
    action_id: int | None = None,
    display_name: str = "",
) -> LayoutInstance:
    found = next((x for x in instances if x.instance_id == instance_id), None)
    if found is None:
        found = LayoutInstance(
            instance_id=instance_id,
            asset_id=asset_id or instance_id,
            display_name=display_name or asset_id or instance_id,
        )
        instances.append(found)
    changed: list[str] = []

    # v2 fields
    if "semantic_placement" in patch:
        found.semantic_placement = SemanticPlacement.model_validate(
            patch["semantic_placement"]
        )
        changed.append("semantic_placement")
    if "numeric_estimate" in patch:
        found.numeric_estimate = NumericLayoutEstimate.model_validate(
            patch["numeric_estimate"]
        )
        changed.append("numeric_estimate")
    if "confidence" in patch:
        found.confidence = float(patch["confidence"])
        changed.append("confidence")
    if "notes" in patch:
        found.notes = str(patch["notes"])
        changed.append("notes")

    # legacy desired nested or flat
    desired_patch = dict(patch.get("desired") or {})
    # also accept flat legacy keys at top level
    for key in (
        "estimated_bbox",
        "relative_relations",
        "provisional_pose",
        "priority",
        "confidence",
        "notes",
    ):
        if key in patch and key not in desired_patch and key not in {
            "confidence",
            "notes",
        }:
            desired_patch[key] = patch[key]
        elif key in patch and key in {"confidence", "notes"} and key not in (
            "semantic_placement",
            "numeric_estimate",
        ):
            # already handled as v2 top-level when present; still sync desired
            if key == "confidence" and "confidence" not in changed:
                found.confidence = float(patch["confidence"])
                changed.append("confidence")
            if key == "notes" and "notes" not in changed:
                found.notes = str(patch["notes"])
                changed.append("notes")

    for key in (
        "estimated_bbox",
        "relative_relations",
        "provisional_pose",
        "priority",
        "confidence",
        "notes",
    ):
        if key in desired_patch:
            setattr(found.desired, key, desired_patch[key])
            changed.append(f"desired.{key}")

    # If only legacy desired was patched, refresh v2 numeric/semantic.
    # Clear overlapping numeric fields so migration re-reads desired.*
    if "numeric_estimate" not in patch and (
        "provisional_pose" in desired_patch or "estimated_bbox" in desired_patch
    ):
        if "provisional_pose" in desired_patch:
            found.numeric_estimate.position_xyz = None
            # keep yaw only if not provided in pose
            pose = dict(desired_patch.get("provisional_pose") or {})
            if "location" in pose:
                found.numeric_estimate.position_xyz = None  # force remigrate
            if "yaw_deg" in pose or "rotation_euler" in pose:
                # temporary sentinel: migration fills yaw from pose
                found.numeric_estimate.yaw_deg = 0.0
        if "estimated_bbox" in desired_patch:
            found.numeric_estimate.size_wdh = None
        # Rebuild via validator with numeric fields cleared where needed
        dump = found.model_dump()
        if "provisional_pose" in desired_patch:
            dump["numeric_estimate"] = {
                **dict(dump.get("numeric_estimate") or {}),
                "position_xyz": None,
            }
            pose = dict(desired_patch.get("provisional_pose") or {})
            if "yaw_deg" in pose or pose.get("rotation_euler"):
                dump["numeric_estimate"].pop("yaw_deg", None)
        if "estimated_bbox" in desired_patch:
            dump.setdefault("numeric_estimate", {})
            dump["numeric_estimate"]["size_wdh"] = None
        migrated = LayoutInstance.model_validate(dump)
        # Apply location directly from pose for clarity
        pose = dict(found.desired.provisional_pose or {})
        if pose.get("location"):
            migrated.numeric_estimate.position_xyz = list(pose["location"])
        if "yaw_deg" in pose:
            migrated.numeric_estimate.yaw_deg = float(pose["yaw_deg"])
        elif pose.get("rotation_euler"):
            migrated.numeric_estimate.yaw_deg = rotation_euler_to_yaw_deg(
                list(pose["rotation_euler"])
            )
        found.numeric_estimate = migrated.numeric_estimate
        changed.append("numeric_estimate(from_legacy)")
    if "semantic_placement" not in patch and "relative_relations" in desired_patch:
        dump = found.model_dump()
        dump["semantic_placement"] = {}
        migrated = LayoutInstance.model_validate(dump)
        found.semantic_placement = migrated.semantic_placement
        changed.append("semantic_placement(from_legacy)")

    if "status" in patch:
        found.status = str(patch["status"])
        changed.append("status")
    if "display_name" in patch:
        found.display_name = str(patch["display_name"])
        changed.append("display_name")
    for key in ("label", "category", "importance", "visual_notes", "role"):
        if key in patch:
            setattr(found, key, str(patch[key]))
            changed.append(key)
    if "parent_id" in patch:
        raw_p = patch.get("parent_id")
        found.parent_id = str(raw_p) if raw_p else None
        changed.append("parent_id")
    if "attach" in patch:
        raw_a = patch.get("attach")
        found.attach = str(raw_a) if raw_a else None
        changed.append("attach")
    if "asset_id" in patch and patch["asset_id"]:
        found.asset_id = str(patch["asset_id"])
        changed.append("asset_id")

    found.sync_desired_from_v2()
    found.revision_history.append(
        LayoutRevision(
            round=round_index,
            action_id=action_id,
            changed_fields=changed or ["plan"],
            reason=reason or "update_layout_plan",
            evidence_ids=list(evidence_ids or []),
        )
    )
    return found


def set_plan_objects(
    instances: list[LayoutInstance],
    objects: list[dict[str, Any]],
    *,
    remove_instance_ids: list[str] | None = None,
    reason: str = "set_plan",
    evidence_ids: list[str] | None = None,
    round_index: int | None = None,
    action_id: int | None = None,
) -> list[str]:
    notes: list[str] = []
    remove = set(remove_instance_ids or [])
    if remove:
        kept = [i for i in instances if i.instance_id not in remove]
        removed_n = len(instances) - len(kept)
        instances[:] = kept
        if removed_n:
            notes.append(f"removed={removed_n}")
    for raw in objects:
        iid = str(raw.get("instance_id") or raw.get("asset_id") or "").strip()
        if not iid:
            continue
        aid = str(raw.get("asset_id") or iid)
        upsert_desired_instance(
            instances,
            instance_id=iid,
            asset_id=aid,
            patch=raw,
            reason=reason,
            evidence_ids=evidence_ids,
            round_index=round_index,
            action_id=action_id,
            display_name=str(raw.get("display_name") or aid),
        )
        notes.append(f"upsert:{iid}")
    return notes


def sync_observed_from_manifest(
    instances: list[LayoutInstance],
    *,
    assets: list[dict[str, Any]],
    round_index: int | None = None,
    action_id: int | None = None,
) -> list[str]:
    notes: list[str] = []
    by_asset = {a.get("asset_id"): a for a in assets if a.get("asset_id")}
    for inst in instances:
        entry = by_asset.get(inst.asset_id)
        if entry is None:
            if inst.status in {"imported", "placed", "verified"}:
                inst.reconciliation.status = "missing_observed"
                inst.reconciliation.deltas = ["asset missing from manifest"]
                inst.reconciliation.proposed_action = "needs_more_observation"
                notes.append(f"{inst.instance_id}: missing_observed")
            continue
        pose = entry.get("pose") or {}
        bbox = entry.get("bbox")
        inst.observed.root_transform = {
            "location": pose.get("location"),
            "rotation_euler": pose.get("rotation_euler"),
            "scale": pose.get("scale"),
        }
        if pose.get("rotation_euler"):
            inst.observed.yaw_deg_observed = rotation_euler_to_yaw_deg(
                list(pose["rotation_euler"])
            )
        if isinstance(bbox, dict):
            inst.observed.world_bbox = bbox
            size = bbox.get("size")
            if isinstance(size, list) and len(size) >= 3:
                # world size is XYZ; under canonical approx WDH
                inst.observed.size_wdh_observed = [
                    float(size[0]),
                    float(size[1]),
                    float(size[2]),
                ]
        elif bbox is not None:
            inst.observed.world_bbox = {"size": bbox}
        inst.observed.last_observed_round = round_index
        inst.observed.last_observed_action_id = action_id
        if inst.status == "planned":
            inst.status = "imported"
        notes.append(f"{inst.instance_id}: observed synced")
    known = {i.asset_id for i in instances}
    for aid, entry in by_asset.items():
        if aid in known:
            continue
        pose = dict(entry.get("pose") or {})
        inst = LayoutInstance(
            instance_id=str(aid),
            asset_id=str(aid),
            status="imported",
            observed=ObservedLayout(
                root_transform=pose,
                world_bbox=entry.get("bbox")
                if isinstance(entry.get("bbox"), dict)
                else {"size": entry.get("bbox")},
                last_observed_round=round_index,
                last_observed_action_id=action_id,
                yaw_deg_observed=rotation_euler_to_yaw_deg(list(pose.get("rotation_euler") or [])),
            ),
            reconciliation=Reconciliation(
                status="missing_desired",
                proposed_action="revise_desired_from_evidence",
                deltas=["imported without desired layout entry"],
            ),
        )
        instances.append(inst)
        notes.append(f"{inst.instance_id}: auto stub missing_desired")
    return notes


def _bbox_overlap(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    if not a or not b:
        return False
    amin = a.get("min")
    amax = a.get("max")
    bmin = b.get("min")
    bmax = b.get("max")
    if not (amin and amax and bmin and bmax):
        return False
    for i in range(3):
        if float(amax[i]) < float(bmin[i]) or float(bmax[i]) < float(amin[i]):
            return False
    return True


def reconcile_layout(
    instances: list[LayoutInstance],
    *,
    evidence_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for i, a in enumerate(instances):
        a.observed.overlaps = []
        for j, b in enumerate(instances):
            if i >= j:
                continue
            if _bbox_overlap(a.observed.world_bbox, b.observed.world_bbox):
                a.observed.overlaps.append(b.instance_id)
                b.observed.overlaps.append(a.instance_id)

    for inst in instances:
        deltas: list[str] = []
        dloc = inst.numeric_estimate.position_xyz
        opose = inst.observed.root_transform or {}
        oloc = opose.get("location")
        if dloc and oloc and len(dloc) >= 3 and len(oloc) >= 3:
            dist = sum((float(dloc[k]) - float(oloc[k])) ** 2 for k in range(3)) ** 0.5
            if dist > 0.25:
                deltas.append(f"location_delta={dist:.3f}m")
        dyaw = float(inst.numeric_estimate.yaw_deg or 0.0)
        oyaw = inst.observed.yaw_deg_observed
        if oyaw is not None:
            yaw_delta = abs(((dyaw - float(oyaw) + 180) % 360) - 180)
            if yaw_delta > 15.0:
                deltas.append(f"yaw_delta={yaw_delta:.1f}deg")
        if inst.observed.overlaps:
            deltas.append(f"overlaps={inst.observed.overlaps}")
        has_observed_pose = (
            oloc is not None and isinstance(oloc, (list, tuple)) and len(oloc) >= 3
        )
        if not has_observed_pose and dloc:
            if inst.status == "planned":
                deltas.append("awaiting_create")
            else:
                deltas.append("not_yet_observed")
        if has_observed_pose and not dloc:
            deltas.append("no_desired_pose")
        desired_size = inst.numeric_estimate.size_wdh
        obs_size = inst.observed.size_wdh_observed
        if not obs_size and isinstance(inst.observed.world_bbox, dict):
            raw = inst.observed.world_bbox.get("size")
            if isinstance(raw, list) and len(raw) >= 3:
                obs_size = [float(raw[0]), float(raw[1]), float(raw[2])]
        if has_observed_pose and desired_size and obs_size and len(desired_size) >= 3:
            w, d, h = normalize_size_wdh(desired_size) or desired_size
            hard, _, _ = compare_semantic_dimensions(
                target_whd=[float(w), float(h), float(d)],
                bbox_xyz=[float(obs_size[0]), float(obs_size[1]), float(obs_size[2])],
            )
            if hard:
                deltas.append("size_diverged")

        if not deltas:
            status: ReconcileStatus = "aligned"
            action: ProposedAction = "none"
        elif deltas == ["awaiting_create"]:
            status = "pending"
            action = "none"
        elif "not_yet_observed" in deltas:
            status = "missing_observed"
            action = "needs_more_observation"
        elif any(x.startswith("overlaps") for x in deltas) or any(
            x.startswith("location_delta") for x in deltas
        ) or any(x.startswith("yaw_delta") for x in deltas):
            status = "diverged"
            action = "keep_desired_and_adjust_scene"
        else:
            status = "diverged"
            action = "revise_desired_from_evidence"

        inst.reconciliation = Reconciliation(
            deltas=deltas,
            status=status,
            evidence_ids=list(evidence_ids or []),
            proposed_action=action,
        )
        reports.append(
            {
                "instance_id": inst.instance_id,
                "status": status,
                "proposed_action": action,
                "deltas": deltas,
            }
        )
    return reports


def layout_compact_summary(instances: list[LayoutInstance]) -> list[dict[str, Any]]:
    return [i.compact() for i in instances]


def layout_observation_summary(instances: list[LayoutInstance]) -> list[dict[str, Any]]:
    return [i.observation_compact() for i in instances]
