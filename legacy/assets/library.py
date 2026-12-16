"""Store versioned asset packages and their manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from assets.contracts import PublishRecord, ValidationReport, utc_now
from assets.pose_descriptor import AssetPoseDescriptor, load_pose_descriptor
from state.atomic_io import atomic_copy, atomic_write_json, file_sha256, read_json
from native3d.runtime.storage import locked


class AssetLibrary:

    def __init__(self, library_root: Path):
        self.root = Path(library_root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"

    def asset_dir(self, asset_key: str) -> Path:
        d = self.root / asset_key
        d.mkdir(parents=True, exist_ok=True)
        return d

    def version_dir(self, asset_key: str, version_id: str) -> Path:
        d = self.asset_dir(asset_key) / "versions" / version_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def publish(
        self, *, asset_key: str, candidate_blend: Path, validation: ValidationReport,
        provenance: dict[str,Any], preview_paths: list[Path] | None = None,
        part_ids: list[str] | None = None,
        pose_descriptor: AssetPoseDescriptor | dict[str,Any] | None = None,
        expected_sha256: str | None = None,
    ) -> PublishRecord:
        sha=file_sha256(Path(candidate_blend))
        if expected_sha256 and sha!=expected_sha256:
            raise ValueError('E_ASSET_CHANGED: reviewed revision changed before publication')
        with locked(self.version_dir(asset_key,sha[:16])/'publish.lock',timeout=120):
            return self._publish(asset_key=asset_key,candidate_blend=candidate_blend,validation=validation,
                provenance=provenance,preview_paths=preview_paths,part_ids=part_ids,
                pose_descriptor=pose_descriptor,expected_sha256=sha)

    def _publish(
        self,
        *,
        asset_key: str,
        candidate_blend: Path,
        validation: ValidationReport,
        provenance: dict[str, Any],
        preview_paths: list[Path] | None = None,
        part_ids: list[str] | None = None,
        pose_descriptor: AssetPoseDescriptor | dict[str, Any] | None = None,
        expected_sha256: str | None = None,
    ) -> PublishRecord:
        candidate_blend = Path(candidate_blend).resolve()
        if not candidate_blend.exists():
            raise FileNotFoundError(f"candidate blend missing: {candidate_blend}")

        sha = file_sha256(candidate_blend)
        if expected_sha256 and sha!=expected_sha256:
            raise ValueError('E_ASSET_CHANGED: source changed while publication was queued')
        version_id = sha[:16]
        vdir = self.version_dir(asset_key, version_id)
        blend_dst = vdir / "asset.blend"
        pose = load_pose_descriptor(pose_descriptor) or load_pose_descriptor(
            validation.pose_descriptor
        )
        if blend_dst.exists():
            if file_sha256(blend_dst)!=sha:
                raise ValueError('E_LIBRARY_CONTENT_MISMATCH: retained published bytes do not match their version')
            try:
                previous=read_json(vdir/'asset_manifest.json')
                complete=(previous.get('sha256')==sha and previous.get('asset_key')==asset_key
                    and read_json(vdir/'provenance.json').get('sha256')==sha
                    and read_json(vdir/'validation.json').get('ok') is True)
            except (OSError,ValueError,TypeError,AttributeError):
                complete=False
        else:
            complete=False
        if complete:
            existing_pose = None
            man_path = vdir / "asset_manifest.json"
            if man_path.exists():
                try:
                    existing_pose = load_pose_descriptor(read_json(man_path).get("pose_descriptor"))
                except Exception:  # noqa: BLE001
                    existing_pose = pose
            record = PublishRecord(
                asset_key=asset_key,
                version_id=version_id,
                blend_path=str(blend_dst),
                manifest_path=str(vdir / "asset_manifest.json"),
                provenance_path=str(vdir / "provenance.json"),
                validation_path=str(vdir / "validation.json"),
                preview_paths=[str(p) for p in sorted((vdir/'preview').glob('*')) if p.is_file()],
                sha256=sha,
                pose_descriptor=existing_pose or pose,
            )
            self._index_add(record)
            return record

        if not blend_dst.exists():
            atomic_copy(candidate_blend, blend_dst)
        if file_sha256(blend_dst)!=sha:
            raise ValueError('E_ASSET_CHANGED: copied revision does not match the reviewed bytes')

        preview_dst_dir = vdir / "preview"
        preview_dst_dir.mkdir(parents=True, exist_ok=True)
        saved_previews: list[str] = []
        for src in preview_paths or []:
            src = Path(src)
            if not src.exists():
                continue
            dst = preview_dst_dir / src.name
            atomic_copy(src, dst)
            saved_previews.append(str(dst))

        manifest = {
            "asset_key": asset_key,
            "version_id": version_id,
            "root_collection": f"ASSET__{asset_key}",
            "part_ids": part_ids or validation.part_ids,
            "bbox_m": validation.bbox_m,
            "poly_count": validation.poly_count,
            "published_at": utc_now(),
            "sha256": sha,
            "pose_descriptor": pose.model_dump() if pose else None,
        }
        manifest_path = vdir / "asset_manifest.json"
        provenance_path = vdir / "provenance.json"
        validation_path = vdir / "validation.json"
        atomic_write_json(manifest_path, manifest)
        atomic_write_json(provenance_path, {**provenance, "published_at": utc_now(), "sha256": sha})
        atomic_write_json(validation_path, validation)

        record = PublishRecord(
            asset_key=asset_key,
            version_id=version_id,
            blend_path=str(blend_dst),
            manifest_path=str(manifest_path),
            provenance_path=str(provenance_path),
            validation_path=str(validation_path),
            preview_paths=saved_previews,
            sha256=sha,
            pose_descriptor=pose,
        )
        self._index_add(record)
        return record

    def get(self, asset_key: str, version_id: str) -> PublishRecord:
        vdir = self.version_dir(asset_key, version_id)
        blend = vdir / "asset.blend"
        if not blend.exists():
            raise KeyError(f"published asset not found: {asset_key}@{version_id}")
        pose = None
        man_path = vdir / "asset_manifest.json"
        if man_path.exists():
            try:
                pose = load_pose_descriptor(read_json(man_path).get("pose_descriptor"))
            except Exception:  # noqa: BLE001
                pose = None
        return PublishRecord(
            asset_key=asset_key,
            version_id=version_id,
            blend_path=str(blend),
            manifest_path=str(vdir / "asset_manifest.json"),
            provenance_path=str(vdir / "provenance.json"),
            validation_path=str(vdir / "validation.json"),
            preview_paths=[str(p) for p in sorted((vdir / "preview").glob("*"))],
            sha256=file_sha256(blend),
            pose_descriptor=pose,
        )

    def list_versions(self, asset_key: str) -> list[str]:
        versions = self.asset_dir(asset_key) / "versions"
        if not versions.exists():
            return []
        return sorted([p.name for p in versions.iterdir() if p.is_dir()])

    def compact_index(self) -> list[dict[str, Any]]:
        if not self.index_path.exists():
            return []
        data = read_json(self.index_path)
        return list(data.get("assets") or [])

    def _index_add(self, record: PublishRecord) -> None:
        with locked(self.root/'index.lock',timeout=120):
            items = self.compact_index()
            items = [
                x
                for x in items
                if not (x.get("asset_key") == record.asset_key and x.get("version_id") == record.version_id)
            ]
            items.append(record.model_dump())
            atomic_write_json(self.index_path, {"updated_at": utc_now(), "assets": items})
