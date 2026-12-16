"""Deep Blender inspector -> SceneManifest."""

from __future__ import annotations

import json
import subprocess
from native3d.creator_local import managed_run
import tempfile
from pathlib import Path
from typing import Any

from state.atomic_io import file_sha256
from state.scene_manifest import (
    AnimationSummary,
    AssetManifestEntry,
    CameraSummary,
    LightSummary,
    MaterialSummary,
    ObjectSummary,
    PartSummary,
    PhysicsWorldSummary,
    SceneManifest,
    SceneSummary,
)
from state.tool_result import ToolFailure


INSPECT_OK = "CA3D_INSPECT_OK"

INSPECT_SCRIPT = r'''
import bpy
import json
import mathutils
from pathlib import Path

OUT = Path(r"""__OUT_JSON__""")

def vec(v):
    return [float(v[0]), float(v[1]), float(v[2])]

def bbox_world(obj):
    try:
        corners = [obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box]
        xs = [c.x for c in corners]; ys = [c.y for c in corners]; zs = [c.z for c in corners]
        mn = [min(xs), min(ys), min(zs)]
        mx = [max(xs), max(ys), max(zs)]
        center = [(mn[i]+mx[i])/2 for i in range(3)]
        size = [mx[i]-mn[i] for i in range(3)]
        return {"min": mn, "max": mx, "center": center, "size": size}
    except Exception:
        return None

def merge_bbox(a, b):
    if a is None:
        return b
    if b is None:
        return a
    mn = [min(a["min"][i], b["min"][i]) for i in range(3)]
    mx = [max(a["max"][i], b["max"][i]) for i in range(3)]
    center = [(mn[i]+mx[i])/2 for i in range(3)]
    size = [mx[i]-mn[i] for i in range(3)]
    return {"min": mn, "max": mx, "center": center, "size": size}

def mesh_stats(obj):
    if obj.type != "MESH" or obj.data is None:
        return {}
    m = obj.data
    return {"vertices": len(m.vertices), "edges": len(m.edges), "polygons": len(m.polygons)}

def material_summary(mat):
    info = {
        "name": mat.name,
        "users": int(getattr(mat, "users", 0)),
        "use_nodes": bool(getattr(mat, "use_nodes", True)),
        "base_color": None,
        "metallic": None,
        "roughness": None,
        "ior": None,
        "alpha": None,
        "emission": None,
        "image_textures": [],
        "node_count": 0,
        "node_summary": [],
    }
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return info
    info["node_count"] = len(nt.nodes)
    principled = None
    for n in nt.nodes:
        info["node_summary"].append(n.type)
        if n.type == "BSDF_PRINCIPLED":
            principled = n
        if n.type == "TEX_IMAGE" and getattr(n, "image", None):
            img = n.image
            info["image_textures"].append({
                "name": img.name,
                "filepath": getattr(img, "filepath", ""),
                "colorspace": getattr(getattr(img, "colorspace_settings", None), "name", ""),
            })
    if principled is not None:
        def sock(name):
            s = principled.inputs.get(name)
            return s
        bc = sock("Base Color")
        if bc is not None:
            info["base_color"] = [float(x) for x in bc.default_value]
        for key, names in {
            "metallic": ["Metallic"],
            "roughness": ["Roughness"],
            "ior": ["IOR"],
            "alpha": ["Alpha"],
        }.items():
            for nm in names:
                s = sock(nm)
                if s is not None:
                    try:
                        info[key] = float(s.default_value)
                    except Exception:
                        pass
                    break
        em = sock("Emission Color") or sock("Emission")
        if em is not None:
            try:
                info["emission"] = [float(x) for x in em.default_value]
            except Exception:
                pass
    return info

scene = bpy.context.scene
objs = []
for obj in bpy.data.objects:
    props = obj
    uuid = props.get("ca3d_uuid") if "ca3d_uuid" in props else None
    asset_id = props.get("ca3d_asset_id") if "ca3d_asset_id" in props else None
    part_id = props.get("ca3d_part_id") if "ca3d_part_id" in props else None
    role = props.get("ca3d_semantic_role") if "ca3d_semantic_role" in props else None
    rb = None
    if getattr(obj, "rigid_body", None) is not None:
        r = obj.rigid_body
        rb = {
            "type": str(getattr(r, "type", "")),
            "mass": float(getattr(r, "mass", 0.0)),
            "collision_shape": str(getattr(r, "collision_shape", "")),
            "friction": float(getattr(r, "friction", 0.0)),
            "restitution": float(getattr(r, "restitution", 0.0)),
        }
    anim = None
    if obj.animation_data and obj.animation_data.action:
        anim = {"action": obj.animation_data.action.name}
    objs.append({
        "uuid": uuid,
        "name": obj.name,
        "type": obj.type,
        "asset_id": asset_id,
        "part_id": part_id,
        "semantic_role": role,
        "parent": obj.parent.name if obj.parent else None,
        "children": [c.name for c in obj.children],
        "collections": [c.name for c in obj.users_collection],
        "location": vec(obj.location),
        "rotation_mode": obj.rotation_mode,
        "rotation_euler": vec(obj.rotation_euler),
        "rotation_quaternion": [float(x) for x in obj.rotation_quaternion],
        "scale": vec(obj.scale),
        "bbox": bbox_world(obj),
        "visible": not obj.hide_viewport,
        "hide_render": bool(obj.hide_render),
        "mesh_stats": mesh_stats(obj),
        "material_slots": [slot.material.name for slot in obj.material_slots if slot.material],
        "modifiers": [m.name for m in obj.modifiers],
        "constraints": [c.name for c in obj.constraints],
        "rigid_body": rb,
        "animation": anim,
        "ca3d_scene_root": bool(props.get("ca3d_scene_root")) if "ca3d_scene_root" in props else False,
    })

assets = {}
orphan = []
for o in objs:
    aid = o.get("asset_id")
    is_scene_root = bool(o.get("ca3d_scene_root")) or (
        o.get("type") == "EMPTY" and o.get("name") and any(
            (c or "").startswith("ASSET__") and (c or "")[len("ASSET__"):] == o.get("name")
            for c in (o.get("collections") or [])
        )
    )
    if not aid:
        # Root empties may lack ca3d_asset_id; recover from ASSET__ collection
        for cname in o.get("collections") or []:
            if cname.startswith("ASSET__"):
                aid = cname[len("ASSET__"):]
                break
        if not aid and is_scene_root and o.get("name"):
            aid = o.get("name")
    if not aid:
        orphan.append(o)
        continue
    entry = assets.setdefault(aid, {
        "asset_id": aid,
        "display_name": aid,
        "status": "present",
        "root_collection": None,
        "parts": [],
        "materials": [],
        "physics": {},
        "pose": {"location": o["location"], "rotation_euler": o["rotation_euler"], "scale": o.get("scale")},
        "bbox": o.get("bbox"),
        "pose_from_root": False,
    })
    entry["bbox"] = merge_bbox(entry.get("bbox"), o.get("bbox"))
    for cname in o.get("collections") or []:
        if cname.startswith("ASSET__"):
            entry["root_collection"] = cname
    # Upgrade pose when we see the scene root empty (name == asset_id or tagged)
    if is_scene_root or o.get("name") == aid:
        entry["pose"] = {
            "location": o["location"],
            "rotation_euler": o["rotation_euler"],
            "scale": o.get("scale"),
        }
        entry["pose_from_root"] = True
        # Root is not a part
        continue
    part_id = o.get("part_id") or o["name"]
    entry["parts"].append({
        "part_id": part_id,
        "object": o["name"],
        "parent_part_id": None,
        "role": o.get("semantic_role") or "other",
        "uuid": o.get("uuid"),
    })
    for m in o.get("material_slots") or []:
        if m not in entry["materials"]:
            entry["materials"].append(m)
    if o.get("rigid_body"):
        entry["physics"] = {
            "mass_kg": o["rigid_body"].get("mass"),
            "collision_shape": o["rigid_body"].get("collision_shape"),
            "rigid_body_type": o["rigid_body"].get("type"),
        }

# Collection-named assets without tagged objects
for col in bpy.data.collections:
    if col.name.startswith("ASSET__"):
        aid = col.name[len("ASSET__"):]
        assets.setdefault(aid, {
            "asset_id": aid,
            "display_name": aid,
            "status": "present",
            "root_collection": col.name,
            "parts": [],
            "materials": [],
            "physics": {},
            "pose": {},
            "bbox": None,
        })

materials = [material_summary(m) for m in bpy.data.materials]
lights = []
for obj in bpy.data.objects:
    if obj.type != "LIGHT":
        continue
    data = obj.data
    lights.append({
        "name": obj.name,
        "type": str(getattr(data, "type", "POINT")),
        "location": vec(obj.location),
        "rotation_euler": vec(obj.rotation_euler),
        "energy": float(getattr(data, "energy", 0.0)),
        "color": [float(x) for x in getattr(data, "color", (1,1,1))],
        "size": float(getattr(data, "size", 0.0)) if hasattr(data, "size") else None,
        "shadow": bool(getattr(data, "use_shadow", True)) if hasattr(data, "use_shadow") else None,
    })

cameras = []
active = scene.camera.name if scene.camera else None
for obj in bpy.data.objects:
    if obj.type != "CAMERA":
        continue
    data = obj.data
    cameras.append({
        "name": obj.name,
        "location": vec(obj.location),
        "rotation_euler": vec(obj.rotation_euler),
        "lens": float(getattr(data, "lens", 50.0)),
        "sensor_width": float(getattr(data, "sensor_width", 36.0)),
        "clip_start": float(getattr(data, "clip_start", 0.1)),
        "clip_end": float(getattr(data, "clip_end", 1000.0)),
        "type": str(getattr(data, "type", "PERSP")),
        "dof": {"use": bool(getattr(data.dof, "use_dof", False))} if hasattr(data, "dof") else {},
        "is_active": obj.name == active,
    })

rbw = getattr(scene, "rigidbody_world", None)
physics_world = {
    "enabled": rbw is not None,
    "gravity": vec(scene.gravity) if hasattr(scene, "gravity") else [0,0,-9.81],
    "steps_per_second": int(getattr(rbw, "steps_per_second", 0) or 0) if rbw else None,
    "substeps_per_frame": int(getattr(rbw, "substeps_per_frame", 0) or 0) if rbw else None,
    "cache_start": None,
    "cache_end": None,
}

def count_fcurves(action):
    # Blender <=4.x: action.fcurves; Blender 5.x layered actions may differ
    if hasattr(action, "fcurves"):
        try:
            return len(action.fcurves)
        except Exception:
            pass
    total = 0
    layers = getattr(action, "layers", None)
    if layers:
        for layer in layers:
            for strip in getattr(layer, "strips", []) or []:
                ch = getattr(strip, "channelbag", None)
                if ch is not None and hasattr(ch, "fcurves"):
                    total += len(ch.fcurves)
    return total

actions = [a.name for a in bpy.data.actions]
animation = {
    "frame_start": int(scene.frame_start),
    "frame_end": int(scene.frame_end),
    "current_frame": int(scene.frame_current),
    "action_names": actions,
    "fcurve_count": sum(count_fcurves(a) for a in bpy.data.actions),
    "keyframe_min": None,
    "keyframe_max": None,
    "drivers": [],
}

world_color = None
world_hdri = None
if scene.world and scene.world.use_nodes and scene.world.node_tree:
    for n in scene.world.node_tree.nodes:
        if n.type == "BACKGROUND":
            try:
                world_color = [float(x) for x in n.inputs[0].default_value]
            except Exception:
                pass
        if n.type == "TEX_ENVIRONMENT" and getattr(n, "image", None):
            world_hdri = n.image.filepath

view_transform = None
try:
    view_transform = scene.view_settings.view_transform
except Exception:
    pass

payload = {
    "blender_version": bpy.app.version_string,
    "scene": {
        "name": scene.name,
        "frame_start": int(scene.frame_start),
        "frame_end": int(scene.frame_end),
        "frame_current": int(scene.frame_current),
        "render_engine": str(scene.render.engine),
        "resolution_x": int(scene.render.resolution_x),
        "resolution_y": int(scene.render.resolution_y),
        "view_transform": view_transform,
        "world_color": world_color,
        "world_hdri": world_hdri,
        "unit": "METERS",
        "unit_system": str(getattr(scene.unit_settings, "system", "METRIC")),
        "gravity": vec(scene.gravity) if hasattr(scene, "gravity") else [0,0,-9.81],
        "active_camera": active,
        "collection_roots": [c.name for c in scene.collection.children],
        "object_count": len(bpy.data.objects),
        "mesh_count": len([o for o in bpy.data.objects if o.type == "MESH"]),
        "light_count": len([o for o in bpy.data.objects if o.type == "LIGHT"]),
        "camera_count": len([o for o in bpy.data.objects if o.type == "CAMERA"]),
    },
    "assets": list(assets.values()),
    "orphan_objects": orphan,
    "materials": materials,
    "lights": lights,
    "cameras": cameras,
    "physics_world": physics_world,
    "animation": animation,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print("CA3D_INSPECT_OK")
'''


class ManifestInspector:
    def __init__(
        self,
        blender_command: str | Path,
        *,
        timeout_seconds: int = 120,
    ):
        self.blender_command = Path(blender_command)
        self.timeout_seconds = timeout_seconds

    def inspect_blend(
        self,
        blend_path: Path,
        *,
        checkpoint_id: int,
        manifest_version: int,
    ) -> SceneManifest:
        blend_path = Path(blend_path).resolve()
        if not self.blender_command.exists():
            raise ToolFailure.of("E_BLENDER_NOT_FOUND", f"Blender not found: {self.blender_command}")
        if not blend_path.exists():
            raise FileNotFoundError(blend_path)

        with tempfile.TemporaryDirectory(prefix="ca3d_inspect_") as td:
            td_path = Path(td)
            out_json = td_path / "inspect.json"
            script_path = td_path / "inspect.py"
            script = INSPECT_SCRIPT.replace("__OUT_JSON__", str(out_json).replace("\\", "\\\\"))
            script_path.write_text(script, encoding="utf-8")

            cmd = [
                str(self.blender_command),
                "--background",
                str(blend_path),
                "--python",
                str(script_path),
            ]
            try:
                proc = managed_run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_seconds,
                 stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except subprocess.TimeoutExpired as e:
                raise ToolFailure.of("E_BLENDER_TIMEOUT", str(e)) from e

            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
            if INSPECT_OK not in stdout and INSPECT_OK not in stderr:
                raise ToolFailure.of(
                    "E_MANIFEST_INSPECT",
                    "Inspector did not print success marker",
                    stdout_tail=stdout[-2000:],
                    stderr_tail=stderr[-2000:],
                    returncode=proc.returncode,
                )
            if not out_json.exists():
                raise ToolFailure.of("E_MANIFEST_INVALID_JSON", "Inspector JSON missing")
            try:
                raw: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8"))
            except json.JSONDecodeError as e:
                raise ToolFailure.of("E_MANIFEST_INVALID_JSON", str(e)) from e

        return self.manifest_from_payload(raw, blend_path, checkpoint_id=checkpoint_id,
                                          manifest_version=manifest_version)

    def manifest_from_payload(self, raw: dict[str, Any], blend_path: Path, *,
                              checkpoint_id: int, manifest_version: int) -> SceneManifest:
        """Use the exact same conversion for standalone and bundled inspection."""
        blend_hash = file_sha256(blend_path)
        man = SceneManifest(
            manifest_version=manifest_version,
            checkpoint_id=checkpoint_id,
            blender_version=str(raw.get("blender_version", "unknown")),
            blend_sha256=blend_hash,
            scene=SceneSummary.model_validate(raw.get("scene", {})),
            assets=[AssetManifestEntry.model_validate(a) for a in raw.get("assets", [])],
            orphan_objects=[ObjectSummary.model_validate(o) for o in raw.get("orphan_objects", [])],
            materials=[MaterialSummary.model_validate(m) for m in raw.get("materials", [])],
            lights=[LightSummary.model_validate(l) for l in raw.get("lights", [])],
            cameras=[CameraSummary.model_validate(c) for c in raw.get("cameras", [])],
            physics_world=PhysicsWorldSummary.model_validate(raw["physics_world"])
            if raw.get("physics_world")
            else None,
            animation=AnimationSummary.model_validate(raw["animation"])
            if raw.get("animation")
            else None,
        )
        man.recompute_summary()
        # content hash over stable dump excluding content_hash itself
        payload = man.model_dump(mode="json")
        payload.pop("content_hash", None)
        import hashlib

        man.content_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return man

    def is_stale(self, blend_path: Path, manifest: SceneManifest) -> bool:
        if not blend_path.exists():
            return True
        return file_sha256(blend_path) != manifest.blend_sha256
