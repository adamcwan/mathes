from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from assets.contracts import ValidationIssue, ValidationReport
from assets.pose_descriptor import (
    build_pose_descriptor_from_bbox,
    compare_semantic_dimensions,
)
from state.manifest_inspector import ManifestInspector
from state.scene_manifest import SceneManifest


class AssetValidator:
    def __init__(self, blender_command: Path | None = None, inspector: ManifestInspector | None = None):
        self.blender_command = Path(blender_command) if blender_command else None
        self.inspector = inspector

    def validate_manifest(
        self,
        manifest: SceneManifest,
        *,
        asset_id: str,
        required_parts: list[str] | None = None,
        target_dimensions_m: list[float] | None = None,
        poly_budget: int | None = None,
    ) -> ValidationReport:
        hard: list[ValidationIssue] = []
        warn: list[ValidationIssue] = []
        required_parts = required_parts or []

        assets = [a for a in manifest.assets if a.asset_id == asset_id]
        if not assets:
            assets = [
                a
                for a in manifest.assets
                if (a.root_collection or "") == f"ASSET__{asset_id}" or a.asset_id == asset_id
            ]
        if not assets:
            hard.append(
                ValidationIssue(
                    code="E_ASSET_ROOT_MISSING",
                    message=f"No asset '{asset_id}' / ASSET__{asset_id} found in candidate blend",
                )
            )
            return ValidationReport(ok=False, hard_failures=hard, warnings=warn)

        if len(assets) > 1:
            warn.append(
                ValidationIssue(
                    code="W_MULTIPLE_ASSET_ENTRIES",
                    message=f"Multiple manifest entries for {asset_id}",
                    severity="warning",
                )
            )

        entry = assets[0]
        root = entry.root_collection or ""
        if root and root != f"ASSET__{asset_id}":
            warn.append(
                ValidationIssue(
                    code="E_ASSET_COLLECTION_NAME",
                    message=f"Expected root collection ASSET__{asset_id}, got {root}",
                    severity="warning",
                )
            )

        part_ids = [p.part_id for p in entry.parts if p.part_id]
        if not part_ids:
            hard.append(
                ValidationIssue(
                    code="E_ASSET_NO_PARTS",
                    message="Asset has no ca3d_part_id mesh parts",
                )
            )

        missing = [p for p in required_parts if p not in part_ids]
        for p in missing:
            warn.append(
                ValidationIssue(
                    code="E_REQUIRED_PART_MISSING",
                    message=f"Required part missing: {p}",
                    part_id=p,
                    severity="warning",
                )
            )

        # cameras/lights in asset blend are discouraged
        if manifest.cameras:
            warn.append(
                ValidationIssue(
                    code="W_ASSET_HAS_CAMERA",
                    message="Candidate contains cameras; prefer stripping before publish",
                    severity="warning",
                )
            )
        if manifest.lights:
            warn.append(
                ValidationIssue(
                    code="W_ASSET_HAS_LIGHT",
                    message="Candidate contains lights; prefer stripping before publish",
                    severity="warning",
                )
            )

        bbox = None
        if entry.bbox is not None and entry.bbox.size:
            bbox = list(entry.bbox.size)

        # Aggregate poly count from part mesh_stats when available via orphan/object dump
        poly_count = 0
        mesh_parts = 0
        tiny_parts = 0
        for p in entry.parts:
            # PartSummary may not hold mesh_stats; try object field only for name
            mesh_parts += 1
        # Prefer materials/objects from full manifest if present
        for obj in getattr(manifest, "orphan_objects", []) or []:
            stats = getattr(obj, "mesh_stats", None) or {}
            poly_count += int(stats.get("polygons") or 0)
        # Also scan asset materials/objects via details later; use bbox volume gate
        if bbox:
            vol = max(bbox[0], 1e-6) * max(bbox[1], 1e-6) * max(bbox[2], 1e-6)
            if vol < 1e-5:
                warn.append(
                    ValidationIssue(
                        code="E_ASSET_TOO_FLAT",
                        message=f"Asset bbox volume too small ({vol:.2e}); likely stacked thin plates",
                        severity="warning",
                    )
                )
            sorted_axes = sorted(bbox)
            if sorted_axes[0] < 0.02 and sorted_axes[2] > 0.2 and sorted_axes[0] / max(sorted_axes[2], 1e-6) < 0.03:
                warn.append(
                    ValidationIssue(
                        code="E_ASSET_DEGENERATE_PROPORTION",
                        message=(
                            f"Degenerate proportions {bbox}; "
                            "parts appear stacked as thin sheets rather than a real object"
                        ),
                        severity="warning",
                    )
                )

        pose_desc = None
        if target_dimensions_m and bbox:
            hard_msgs, warn_msgs, semantic = compare_semantic_dimensions(
                target_whd=list(target_dimensions_m),
                bbox_xyz=list(bbox),
            )
            for msg in hard_msgs + warn_msgs:
                warn.append(
                    ValidationIssue(
                        code="W_DIMENSION_MISMATCH",
                        message=msg,
                        severity="warning",
                    )
                )
            pose_desc = build_pose_descriptor_from_bbox(
                bbox_xyz=list(bbox),
                target_whd=list(target_dimensions_m),
                source_type="procedural",
                evidence=["validator_semantic_fit"],
            )
            pose_desc.semantic_dimensions = semantic
        elif bbox:
            pose_desc = build_pose_descriptor_from_bbox(
                bbox_xyz=list(bbox),
                source_type="unknown",
                evidence=["validator_bbox_only"],
            )

        if poly_budget is not None and poly_count and poly_count > poly_budget:
            hard.append(
                ValidationIssue(
                    code="E_POLY_BUDGET",
                    message=f"poly_count {poly_count} exceeds budget {poly_budget}",
                )
            )

        if len(set(part_ids)) != len(part_ids):
            warn.append(
                ValidationIssue(
                    code="W_DUPLICATE_PART_IDS",
                    message=f"Duplicate part ids: {part_ids}",
                    severity="warning",
                )
            )

        return ValidationReport(
            ok=len(hard) == 0,
            hard_failures=hard,
            warnings=warn,
            part_ids=part_ids,
            bbox_m=bbox,
            poly_count=poly_count or None,
            pose_descriptor=pose_desc,
            details={
                "root_collection": root,
                "asset_id": entry.asset_id,
                "mesh_parts": mesh_parts,
                "semantic_dimensions": (
                    pose_desc.semantic_dimensions.model_dump() if pose_desc else None
                ),
            },
        )

    def validate_blend(
        self,
        blend_path: Path,
        *,
        asset_id: str,
        required_parts: list[str] | None = None,
        target_dimensions_m: list[float] | None = None,
        poly_budget: int | None = None,
    ) -> ValidationReport:
        blend_path = Path(blend_path)
        if not blend_path.exists() or blend_path.stat().st_size < 64:
            return ValidationReport(
                ok=False,
                hard_failures=[
                    ValidationIssue(
                        code="E_ASSET_BLEND_MISSING",
                        message=f"candidate blend missing or empty: {blend_path}",
                    )
                ],
            )
        if self.inspector is None or self.blender_command is None:
            return ValidationReport(
                ok=False,
                hard_failures=[
                    ValidationIssue(
                        code="E_VALIDATOR_NO_INSPECTOR",
                        message="Blender inspector not configured",
                    )
                ],
            )
        man = self.inspector.inspect_blend(blend_path, checkpoint_id=0, manifest_version=0)
        return self.validate_inspected_manifest(man, asset_id=asset_id,
            required_parts=required_parts, target_dimensions_m=target_dimensions_m, poly_budget=poly_budget)

    def validate_inspected_manifest(
        self,
        man: SceneManifest,
        *,
        asset_id: str,
        required_parts: list[str] | None = None,
        target_dimensions_m: list[float] | None = None,
        poly_budget: int | None = None,
    ) -> ValidationReport:
        """Original full-manifest checks, including orphan mesh polygon budgets."""
        # Enrich poly_count from object mesh_stats on asset parts via orphan+asset objects
        # ManifestInspector stores mesh_stats on ObjectSummary; AssetManifestEntry.parts are PartSummary.
        # Recompute poly from all mesh objects in orphan list is incomplete; inspect again via details.
        report = self.validate_manifest(
            man,
            asset_id=asset_id,
            required_parts=required_parts,
            target_dimensions_m=target_dimensions_m,
            poly_budget=poly_budget,
        )
        # Collect poly from materials/objects if inspector put mesh objects only as parts names.
        # Prefer summing polygons from orphan_objects and known object names matching parts.
        poly = 0
        for obj in man.orphan_objects:
            stats = obj.mesh_stats or {}
            poly += int(stats.get("polygons") or 0)
        # Some inspectors only put objects under assets indirectly; leave as is if zero.
        if poly > 0:
            report.poly_count = poly
            if poly_budget is not None and poly > poly_budget:
                report.hard_failures.append(
                    ValidationIssue(
                        code="E_POLY_BUDGET",
                        message=f"poly_count {poly} exceeds budget {poly_budget}",
                    )
                )
                report.ok = False
        return report


def sanitize_part_id(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip().lower()).strip("_")
    return s or "part"
