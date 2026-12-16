"""Non-destructive Blender geometry probe for geometry_3d checks.

Copies source blend → working copy, runs background analysis, never mutates source.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from native3d.creator_local import managed_run
import tempfile
from pathlib import Path
from typing import Any, Literal

from state.atomic_io import file_sha256
from state.tool_result import ToolFailure

MESH_OK = "CA3D_MESH_OK"
DEFAULT_FACE_BUDGET = 250_000
DEFAULT_MAX_PAIRS = 12

ANALYZE_SCRIPT = r'''
import bpy
import bmesh
import json
import math
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pathlib import Path

OUT = Path(r"""__OUT_JSON__""")
SCOPE = """__SCOPE__"""
ASSET_FILTER = __ASSET_FILTER__
FACE_BUDGET = int(__FACE_BUDGET__)
MAX_PAIRS = int(__MAX_PAIRS__)
INCLUDE_BVH = bool(__INCLUDE_BVH__)
INCLUDE_UV = bool(__INCLUDE_UV__)
TARGET_SIZE_WDH = __TARGET_SIZE_WDH__
SUPPORT_EDGES = __SUPPORT_EDGES__
SHELL_INSTANCE_IDS = __SHELL_INSTANCE_IDS__
KNOWN_INSTANCE_IDS = set(str(x) for x in (ASSET_FILTER or []))
KNOWN_INSTANCE_IDS.update(str(x) for x in (SHELL_INSTANCE_IDS or []))
for _e in (SUPPORT_EDGES or []):
    if _e.get("subject"):
        KNOWN_INSTANCE_IDS.add(str(_e["subject"]))
    if _e.get("support"):
        KNOWN_INSTANCE_IDS.add(str(_e["support"]))
CONTACT_EPS_M = 0.005

def _vec(v):
    return [float(v[0]), float(v[1]), float(v[2])]

def _bbox_world(obj):
    try:
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        xs = [c.x for c in corners]; ys = [c.y for c in corners]; zs = [c.z for c in corners]
        mn = [min(xs), min(ys), min(zs)]
        mx = [max(xs), max(ys), max(zs)]
        return {
            "min": mn, "max": mx,
            "center": [(mn[i]+mx[i])*0.5 for i in range(3)],
            "size": [mx[i]-mn[i] for i in range(3)],
        }
    except Exception:
        return None

def _merge_bbox(a, b):
    if a is None: return b
    if b is None: return a
    mn = [min(a["min"][i], b["min"][i]) for i in range(3)]
    mx = [max(a["max"][i], b["max"][i]) for i in range(3)]
    return {
        "min": mn, "max": mx,
        "center": [(mn[i]+mx[i])*0.5 for i in range(3)],
        "size": [mx[i]-mn[i] for i in range(3)],
    }

def _asset_id_of(obj):
    n = str(obj.name or "")
    if n in KNOWN_INSTANCE_IDS:
        return n
    aid = obj.get("ca3d_asset_id")
    if aid:
        return str(aid)
    for col in obj.users_collection:
        name = str(col.name or "")
        if name.startswith("ASSET__"):
            return name[len("ASSET__"):]
    if "__" in n:
        return n.split("__", 1)[0]
    return None

def _part_id_of(obj):
    pid = obj.get("ca3d_part_id")
    if pid:
        return str(pid)
    n = str(obj.name or "")
    if "__" in n:
        return n.split("__", 1)[1]
    return n or None

def _role_of(obj):
    role = obj.get("ca3d_role") or obj.get("ca3d_semantic_role") or obj.get("role")
    text = (str(obj.name or "") + " " + str(_part_id_of(obj) or "")).lower()
    for role, words in (
        ("screen_ui", ("screen_ui", "ui_line", "display_line", "screen_line", "__code_")),
        ("screen_surface", ("screen_surface", "display_surface", "screen_panel", "__screen")),
        ("keyboard", ("keyboard", "keycap", "keys")),
        ("chassis", ("chassis", "base_body", "laptop_base")),
        ("hinge", ("hinge",)),
    ):
        if any(word in text for word in words):
            return role
    return str(role) if role else None

def _mesh_integrity(obj):
    report = {
        "vertices": 0, "edges": 0, "faces": 0, "tris": 0,
        "components": 0,
        "degenerate_faces": 0, "zero_area_faces": 0,
        "non_manifold_edges": 0, "boundary_edges": 0,
        "loose_verts": 0, "loose_edges": 0,
        "nan_coords": 0, "inverted_normals": 0,
        "has_uv": False, "uv_layers": 0, "zero_uv_area_faces": 0,
        "image_texture_slots": 0, "principled_count": 0,
        "empty_material_slots": 0,
        "face_budget_exceeded": False,
        "applicability": {"topology": "measured", "uv": "not_applicable", "bvh": "not_evaluated"},
    }
    if obj.type != "MESH" or obj.data is None:
        return report
    mesh = obj.data
    report["vertices"] = len(mesh.vertices)
    report["edges"] = len(mesh.edges)
    report["faces"] = len(mesh.polygons)
    report["tris"] = sum(max(0, len(p.vertices) - 2) for p in mesh.polygons)
    for v in mesh.vertices:
        co = v.co
        if not (math.isfinite(co.x) and math.isfinite(co.y) and math.isfinite(co.z)):
            report["nan_coords"] += 1
    # materials / UV
    for slot in obj.material_slots:
        if slot.material is None:
            report["empty_material_slots"] += 1
            continue
        mat = slot.material
        nt = getattr(mat, "node_tree", None)
        if nt is None:
            continue
        for n in nt.nodes:
            if n.type == "BSDF_PRINCIPLED":
                report["principled_count"] += 1
            if n.type == "TEX_IMAGE" and getattr(n, "image", None):
                report["image_texture_slots"] += 1
    report["uv_layers"] = len(mesh.uv_layers)
    report["has_uv"] = report["uv_layers"] > 0
    if report["image_texture_slots"] > 0:
        report["applicability"]["uv"] = "measured" if report["has_uv"] else "measured"
    else:
        report["applicability"]["uv"] = "not_applicable"
    if report["faces"] > FACE_BUDGET:
        report["face_budget_exceeded"] = True
        report["applicability"]["topology"] = "not_evaluated"
        return report
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        # components via tag flood
        for v in bm.verts:
            v.tag = False
        comps = 0
        for v in bm.verts:
            if v.tag:
                continue
            comps += 1
            stack = [v]
            v.tag = True
            while stack:
                cur = stack.pop()
                for e in cur.link_edges:
                    ov = e.other_vert(cur)
                    if not ov.tag:
                        ov.tag = True
                        stack.append(ov)
        report["components"] = comps
        for e in bm.edges:
            if not e.is_manifold:
                if e.is_boundary:
                    report["boundary_edges"] += 1
                else:
                    report["non_manifold_edges"] += 1
            if len(e.link_faces) == 0:
                report["loose_edges"] += 1
        for v in bm.verts:
            if not v.link_faces:
                report["loose_verts"] += 1
        for f in bm.faces:
            area = f.calc_area()
            if area <= 1e-12:
                report["zero_area_faces"] += 1
                report["degenerate_faces"] += 1
            # inverted normal heuristic vs geometric cross
            if len(f.verts) >= 3:
                a, b, c = f.verts[0].co, f.verts[1].co, f.verts[2].co
                geo = (b - a).cross(c - a)
                if geo.length > 1e-12 and geo.dot(f.normal) < 0:
                    report["inverted_normals"] += 1
        if INCLUDE_UV and report["has_uv"]:
            uv_layer = bm.loops.layers.uv.active
            if uv_layer is not None:
                for f in bm.faces:
                    uvs = [l[uv_layer].uv for l in f.loops]
                    if len(uvs) < 3:
                        continue
                    # shoelace area in UV
                    s = 0.0
                    for i in range(len(uvs)):
                        u0, v0 = uvs[i]
                        u1, v1 = uvs[(i + 1) % len(uvs)]
                        s += float(u0) * float(v1) - float(u1) * float(v0)
                    if abs(s) * 0.5 <= 1e-12:
                        report["zero_uv_area_faces"] += 1
    finally:
        bm.free()
    return report

def _world_bvh(obj):
    mesh = obj.data
    verts = [obj.matrix_world @ v.co for v in mesh.vertices]
    polys = [tuple(p.vertices) for p in mesh.polygons]
    if not verts or not polys:
        return None
    return BVHTree.FromPolygons(verts, polys)

deps = bpy.context.evaluated_depsgraph_get()
mesh_objs = []
for obj in bpy.data.objects:
    if obj.type != "MESH":
        continue
    aid = _asset_id_of(obj)
    if SCOPE == "scene" and KNOWN_INSTANCE_IDS:
        if aid not in KNOWN_INSTANCE_IDS:
            continue
    elif SCOPE == "scene" and ASSET_FILTER and aid is not None and aid not in ASSET_FILTER:
        continue
    if SCOPE == "asset" and ASSET_FILTER and aid is not None and aid not in ASSET_FILTER:
        continue
    mesh_objs.append(obj)

objects = []
by_asset = {}
total_faces = 0
for obj in mesh_objs:
    integ = _mesh_integrity(obj)
    total_faces += int(integ["faces"])
    bb = _bbox_world(obj)
    aid = _asset_id_of(obj)
    entry = {
        "name": obj.name,
        "asset_id": aid,
        "component_id": obj.get("ca3d_component_id"),
        "part_id": _part_id_of(obj),
        "role": _role_of(obj),
        "bbox_world": bb,
        "matrix_world": [list(row) for row in obj.matrix_world],
        "surface_normal_local": list(obj.get("ca3d_surface_normal_local") or [0.0, 0.0, 1.0]),
        "integrity": integ,
        "mesh_source": "raw",
    }
    objects.append(entry)
    if aid:
        bucket = by_asset.setdefault(aid, {"asset_id": aid, "objects": [], "bbox_world": None, "face_count": 0})
        bucket["objects"].append(obj.name)
        bucket["bbox_world"] = _merge_bbox(bucket["bbox_world"], bb)
        bucket["face_count"] += int(integ["faces"])

assets = list(by_asset.values())
# Register shell instance meshes (execute_code room shell, e.g. shelf)
for iid in (SHELL_INSTANCE_IDS or []):
    if iid in by_asset:
        continue
    obj = bpy.data.objects.get(str(iid))
    if obj is None or obj.type != "MESH":
        continue
    bb = _bbox_world(obj)
    integ = _mesh_integrity(obj)
    by_asset[iid] = {
        "asset_id": iid,
        "objects": [obj.name],
        "bbox_world": bb,
        "face_count": int(integ["faces"]),
    }
assets = list(by_asset.values())
# canonical size compare for asset scope
canonical = None
if TARGET_SIZE_WDH and SCOPE == "asset" and assets:
    bb = assets[0].get("bbox_world") or {}
    size = bb.get("size") or [0, 0, 0]
    ratios = []
    for i, label in enumerate(("width/X", "depth/Y", "height/Z")):
        want = float(TARGET_SIZE_WDH[i]) if i < len(TARGET_SIZE_WDH) else 0.0
        got = float(size[i]) if i < len(size) else 0.0
        ratio = (got / want) if want > 1e-9 else None
        ratios.append({"axis": label, "target": want, "observed": got, "ratio": ratio})
    zmin = (bb.get("min") or [0, 0, 0])[2]
    canonical = {
        "target_size_wdh": list(TARGET_SIZE_WDH),
        "observed_size_xyz": size,
        "axis_ratios": ratios,
        "z_min": zmin,
        "support_center_xy": [
            (bb.get("center") or [0, 0, 0])[0],
            (bb.get("center") or [0, 0, 0])[1],
        ],
    }

pairs = []
pairs_aabb_debug = []
support_contacts = []
stability = []

def _instance_mesh_objects(iid):
    bucket = by_asset.get(iid)
    if bucket:
        objs = [bpy.data.objects.get(n) for n in bucket.get("objects") or []]
        return [o for o in objs if o is not None and o.type == "MESH"]
    obj = bpy.data.objects.get(str(iid))
    if obj is not None and obj.type == "MESH":
        return [obj]
    return []

def _combined_bvh(mesh_objects):
    verts_all = []
    polys_all = []
    offset = 0
    for obj in mesh_objects:
        mesh = obj.data
        if mesh is None:
            continue
        local_verts = [obj.matrix_world @ v.co for v in mesh.vertices]
        verts_all.extend(local_verts)
        for poly in mesh.polygons:
            polys_all.append(tuple(idx + offset for idx in poly.vertices))
        offset += len(local_verts)
    if not verts_all or not polys_all:
        return None
    if len(polys_all) > FACE_BUDGET:
        return None
    return BVHTree.FromPolygons(verts_all, polys_all)

def _bottom_sample_points(mesh_objects, max_samples=48):
    verts = []
    for obj in mesh_objects:
        for v in obj.data.vertices:
            verts.append(obj.matrix_world @ v.co)
    if not verts:
        return []
    zmin = min(v.z for v in verts)
    zmax = max(v.z for v in verts)
    band = max(0.002, (zmax - zmin) * 0.08)
    samples = [v for v in verts if v.z <= zmin + band]
    if len(samples) > max_samples:
        step = max(1, len(samples) // max_samples)
        samples = samples[::step][:max_samples]
    return samples

if SCOPE == "scene" and INCLUDE_BVH and assets:
    trees = {}
    centers = {}
    for a in assets:
        aid = a["asset_id"]
        objs = _instance_mesh_objects(aid)
        if not objs:
            continue
        objs_sorted = sorted(objs, key=lambda o: len(o.data.polygons) if o.data else 0, reverse=True)
        o0 = objs_sorted[0]
        if o0.data and len(o0.data.polygons) <= FACE_BUDGET:
            trees[aid] = _world_bvh(o0)
        centers[aid] = a["bbox_world"]["center"] if a.get("bbox_world") else [0, 0, 0]
    aids = list(trees.keys())
    pair_limit = max(MAX_PAIRS, len(aids) * (len(aids) - 1) // 2) if len(aids) <= 12 else MAX_PAIRS
    pair_count = 0
    for i in range(len(aids)):
        for j in range(i + 1, len(aids)):
            if pair_count >= pair_limit:
                break
            a, b = aids[i], aids[j]
            if a in (SHELL_INSTANCE_IDS or []) and b in (SHELL_INSTANCE_IDS or []):
                continue
            ta, tb = trees.get(a), trees.get(b)
            if ta is None or tb is None:
                continue
            ba = by_asset[a]["bbox_world"]
            bb = by_asset[b]["bbox_world"]
            sep = any(ba["max"][k] < bb["min"][k] or bb["max"][k] < ba["min"][k] for k in range(3))
            if sep:
                continue
            inter_vol = 1.0
            for k in range(3):
                inter_vol *= max(0.0, min(ba["max"][k], bb["max"][k]) - max(ba["min"][k], bb["min"][k]))
            pairs_aabb_debug.append({"a": a, "b": b, "bbox_intersection_volume": inter_vol})
            overlap_hits = ta.overlap(tb)
            n_hits = len(overlap_hits) if overlap_hits else 0
            nearest = ta.find_nearest(Vector(centers[b]))
            min_dist = float(nearest[3]) if nearest and nearest[3] is not None else None
            relation = "penetrating_candidate" if n_hits > 0 else "near_contact"
            pairs.append({
                "a": a, "b": b,
                "triangle_pair_hits": n_hits,
                "bbox_intersection_volume": inter_vol,
                "min_distance_proxy_m": min_dist,
                "relation": relation,
                "confidence": 0.6 if n_hits > 0 else 0.45,
            })
            pair_count += 1
        if pair_count >= pair_limit:
            break

    for edge in (SUPPORT_EDGES or []):
        subj = str(edge.get("subject") or "")
        supp = str(edge.get("support") or "")
        rel = str(edge.get("relation") or "on")
        row = {
            "subject": subj,
            "support": supp,
            "relation": rel,
            "gap_m": None,
            "n_samples": 0,
            "status": "missing_mesh",
        }
        sm = _instance_mesh_objects(subj)
        tm = _instance_mesh_objects(supp)
        if not sm or not tm:
            support_contacts.append(row)
            continue
        sa = (by_asset.get(subj) or {}).get("bbox_world")
        ta = (by_asset.get(supp) or {}).get("bbox_world")
        if not sa or not ta:
            row["status"] = "missing_mesh"
            support_contacts.append(row)
            continue
        ox = min(sa["max"][0], ta["max"][0]) - max(sa["min"][0], ta["min"][0])
        oy = min(sa["max"][1], ta["max"][1]) - max(sa["min"][1], ta["min"][1])
        dx = max(ta["min"][0] - sa["max"][0], sa["min"][0] - ta["max"][0], 0.0)
        dy = max(ta["min"][1] - sa["max"][1], sa["min"][1] - ta["max"][1], 0.0)
        xy_gap = (dx * dx + dy * dy) ** 0.5
        vertical = float(sa["min"][2]) - float(ta["max"][2])
        row["overlap_xy"] = bool(ox > 0.0 and oy > 0.0)
        row["xy_gap_m"] = xy_gap
        row["vertical_gap_m"] = vertical
        row["n_samples"] = 0
        if not row["overlap_xy"]:
            row["gap_m"] = xy_gap
            row["status"] = "off_support"
            support_contacts.append(row)
            continue
        row["gap_m"] = vertical
        if abs(vertical) <= CONTACT_EPS_M:
            row["status"] = "supported"
        elif vertical > CONTACT_EPS_M:
            row["status"] = "floating"
        else:
            row["status"] = "penetrating"
        support_contacts.append(row)

payload = {
    "protocol_version": "mesh_facts_v1",
    "scope": SCOPE,
    "asset_filter": ASSET_FILTER,
    "object_count": len(objects),
    "mesh_object_count": len(mesh_objs),
    "total_faces": total_faces,
    "objects": objects,
    "assets": assets,
    "canonical": canonical,
    "pairs": pairs,
    "pairs_aabb_debug": pairs_aabb_debug,
    "support_contacts": support_contacts,
    "supports": [],
    "stability": stability,
    "face_budget": FACE_BUDGET,
    "max_pairs": MAX_PAIRS,
}
OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print("CA3D_MESH_OK")
'''


def analyze_on_copy(
    blender_command: Path,
    source_blend: Path,
    working_copy: Path,
    out_json: Path,
    *,
    scope: Literal["scene", "asset"] = "asset",
    asset_ids: list[str] | None = None,
    target_size_wdh: list[float] | None = None,
    include_uv: bool = True,
    include_bvh_pairs: bool = True,
    face_budget: int = DEFAULT_FACE_BUDGET,
    max_pairs: int = DEFAULT_MAX_PAIRS,
    support_edges: list[dict[str, str]] | None = None,
    shell_instance_ids: list[str] | None = None,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    blender_command = Path(blender_command)
    source_blend = Path(source_blend).resolve()
    working_copy = Path(working_copy).resolve()
    out_json = Path(out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)

    if not source_blend.is_file():
        raise ToolFailure.of("E_INVALID_ARGUMENT", f"source blend missing: {source_blend}")

    before_hash = file_sha256(source_blend)
    working_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_blend, working_copy)

    asset_filter = json.dumps(list(asset_ids or []))
    size_json = repr(list(target_size_wdh)) if target_size_wdh else "None"
    support_json = json.dumps(list(support_edges or []))
    shell_json = json.dumps(list(shell_instance_ids or []))
    script = (
        ANALYZE_SCRIPT.replace("__OUT_JSON__", str(out_json).replace("\\", "\\\\"))
        .replace("__SCOPE__", scope)
        .replace("__ASSET_FILTER__", asset_filter)
        .replace("__FACE_BUDGET__", str(int(face_budget)))
        .replace("__MAX_PAIRS__", str(int(max_pairs)))
        .replace("__INCLUDE_BVH__", "True" if include_bvh_pairs else "False")
        .replace("__INCLUDE_UV__", "True" if include_uv else "False")
        .replace("__TARGET_SIZE_WDH__", size_json)
        .replace("__SUPPORT_EDGES__", support_json)
        .replace("__SHELL_INSTANCE_IDS__", shell_json)
    )

    with tempfile.TemporaryDirectory(prefix="ca3d_mesh_") as td:
        script_path = Path(td) / "analyze_mesh.py"
        script_path.write_text(script, encoding="utf-8")
        cmd = [
            str(blender_command),
            "--background",
            str(working_copy),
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
                timeout=timeout_seconds,
             stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired as e:
            raise ToolFailure.of("E_BLENDER_TIMEOUT", str(e)) from e
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if MESH_OK not in out:
            raise ToolFailure.of(
                "E_BLENDER_EXEC",
                "Mesh analysis failed or missing CA3D_MESH_OK",
                stdout_tail=(proc.stdout or "")[-2000:],
                stderr_tail=(proc.stderr or "")[-2000:],
            )

    after_hash = file_sha256(source_blend)
    if after_hash != before_hash:
        raise ToolFailure.of(
            "E_BLEND_PROMOTE",
            "Main blend hash changed during geometry_3d analyze_on_copy",
        )

    if not out_json.is_file():
        raise ToolFailure.of("E_BLENDER_EXEC", f"Missing mesh report: {out_json}")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    data["source_blend"] = str(source_blend)
    data["source_sha256"] = before_hash
    data["working_copy"] = str(working_copy)
    data["report_path"] = str(out_json)
    return data
