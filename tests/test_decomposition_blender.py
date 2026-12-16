"""Real Blender round trip and numeric verification. No GPU models or API required."""

import os
from pathlib import Path

import pytest

from native3d.asset_package import PACKAGE_VERSION
from native3d.blender import BlenderEngine
from native3d.creator_decomposition.jobs import SCHEMA
from native3d.creator_decomposition.scope import approved_instances
from native3d.external_scene import bindings_from_tags
from native3d.fixed_verifier import official_image
from native3d.scene_probe import probe
from native3d.storage import digest, read, write

BLENDER = os.getenv("NATIVE3D_TEST_BLENDER")
pytestmark = pytest.mark.skipif(not BLENDER, reason="Real Blender opt-in")


def test_assembly_retains_identity_and_external_physics(tmp_path):
    engine = BlenderEngine(BLENDER)
    run = tmp_path / "example"
    did = "D" + "7" * 24
    folder = run / "decompositions" / did
    folder.mkdir(parents=True)
    asset = run / "source.blend"
    derived = folder / "assembled.blend"
    engine._run(
        None,
        run / "create",
        r"""
bpy.ops.wm.read_factory_settings(use_empty=True)
coll=bpy.data.collections.new('N3D_ASSET')
bpy.context.scene.collection.children.link(coll)
root=bpy.data.objects.new('N3D_ROOT',None)
coll.objects.link(root)
def box(z,w):
    bpy.ops.mesh.primitive_cube_add(size=w,location=(0,0,z))
    o=bpy.context.object
    for c in list(o.users_collection):c.objects.unlink(o)
    coll.objects.link(o)
    o.parent=root
    return o
base=box(.5,1)
bpy.ops.wm.save_as_mainfile(filepath=spec['source'])
root['native3d_segmented_assembly']=True
for i,obj in enumerate((base,box(1.6,.5))):
    obj['native3d_part_id']=i
    obj['decomposition_role']='part' if i else 'support'
bpy.ops.wm.save_as_mainfile(filepath=spec['derived'])
""",
        dict(source=str(asset), derived=str(derived)),
    )
    index = run / "asset_index.json"
    original = dict(
        asset_id="unit",
        version="v1",
        collection="N3D_ASSET",
        root_object="N3D_ROOT",
        quality_status="keep",
        blend_path=str(asset),
        sha256=digest(asset),
        members=["embedded"],
        front_axis="+Y",
        semantic_front_evidence="measured",
    )
    write(index, dict(schema_version=PACKAGE_VERSION, assets=[original]))
    item = dict(
        asset_id="unit",
        source_sha256=digest(asset),
        source_version="v1",
        part_count=1,
        status="ready",
        assembled_sha256=digest(derived),
        assembled_path=str(derived),
    )
    receipt = folder / "index.json"
    write(
        receipt,
        dict(
            schema_version=SCHEMA,
            run_id=run.name,
            decomposition_id=did,
            source_index=str(index),
            items=[item],
        ),
    )
    scene = run / "applied.blend"
    engine._run(
        None,
        run / "build",
        r"""
import sys
sys.path.insert(0,spec['base'])
from native3d.host_build import tag_instance,import_assets,apply_ready_decompositions
bpy.ops.wm.read_factory_settings(use_empty=True)
placements=[dict(asset_id='unit',instance_id=i,position_xyz=[x,0,0],yaw_deg=30) for x,i in enumerate(['active','edited','reused'])]
import_assets(spec['index'],placements,decomposition_index=spec['receipt'])
root=bpy.data.objects['active']
prev=root.matrix_world.copy()
bpy.data.objects['edited'].children[0].location.z+=.1
bpy.data.objects['reused'].location.x+=2
states={i['instance_id']:i['status'] for i in apply_ready_decompositions(spec['receipt'])}
assert states=={'active':'applied','edited':'edited','reused':'applied'},states
assert root.matrix_world==prev,(root.matrix_world,prev)
assert list(root['native3d_front_local'])==[0.,1.,0.]
assert len(root.children)==2 and all(o['native3d_instance_id']=='active' for o in root.children)
assert all(r['status'] in ('already_applied','edited') for r in apply_ready_decompositions(spec['receipt']))
for name in ['edited','reused']:
    for o in list(bpy.data.objects[name].children)+[bpy.data.objects[name]]:
        bpy.data.objects.remove(o,do_unlink=True)
def cube(position,dims):
    bpy.ops.mesh.primitive_cube_add(size=1,location=position)
    o=bpy.context.object
    o.dimensions=dims
    return o
other=[cube((-2,0,.5),(1,1,1)),cube((-2,0,1.6),(.5,.5,.5))]
tag_instance(other,'ordinary')
other[0]['native3d_segmented_assembly']=True
tag_instance(cube((.44,0,.55),(.4,.4,.4)),'outside')
tag_instance(cube((0,0,-.1),(8,6,.2)),'surface',structural_role='floor')
bpy.context.scene.render.engine='BLENDER_WORKBENCH'
bpy.ops.wm.save_as_mainfile(filepath=spec['scene'])
""",
        dict(
            index=str(index),
            receipt=str(receipt),
            base=str(Path(__file__).resolve().parents[1]),
            scene=str(scene),
        ),
    )
    manifest = engine.inspect_fast(scene)
    graph = dict(
        inventory=[],
        relations=[dict(subject="active", target="surface", relation="on")],
    )
    bindings, warnings = bindings_from_tags(manifest, graph)
    assert not warnings
    rows = {r["instance_id"]: r for r in bindings}
    assert set(rows) == {"active", "ordinary", "surface", "embedded", "outside"}
    assert rows["embedded"]["represented_by"] == "active"
    assert rows["active"]["measurement_scope"] == "assembly"
    manifest.update(
        active_camera="test",
        cameras={
            "test": dict(
                projection="perspective",
                position=[0, -7, 3],
                look_at=[-1, 0, 1],
                up=[0, 0, 1],
            )
        },
    )
    task = dict(
        run_root=str(run), manifest=manifest, asset_bindings=bindings, target=str(scene)
    )
    assert list(approved_instances(task)) == ["active"]
    enabled = dict(resolution=160, decomposition_enabled=True)
    result = official_image(task, engine, run / "enabled", enabled)
    checks = read(run / "enabled/component_checks.json")
    assert checks["active"]["state"] == "assembly_parts_exempt"
    assert (
        "ordinary" in result["component_gaps"]
        and "active" not in result["component_gaps"]
    )
    assert "active" in read(run / "enabled/render_bounds.json")
    baseline = official_image(task, engine, run / "disabled", dict(resolution=160))
    assert not baseline["cache_hit"]
    assert {"active", "ordinary"} <= set(baseline["component_gaps"])
    assert official_image(task, engine, run / "again", enabled)["cache_hit"]
    measured = probe(engine, scene, run / "physical", bindings, graph)
    assert len(measured["assets"]["active"]["parts"]) == 2
    assert all(p["a"] != p["b"] for p in measured["pairs"])
    assert any(
        {p["a"], p["b"]} == {"active", "outside"} and p["triangle_hits"]
        for p in measured["pairs"]
    )
    assert any(
        s["subject"] == "active" and s["target"] == "surface"
        for s in measured["supports"]
    )


def test_refinement_helpers_guard_the_original(tmp_path):
    engine = BlenderEngine(BLENDER)
    engine._run(
        None,
        tmp_path / "edit",
        r"""
import sys
sys.path.insert(0,spec["base"])
from native3d.host_build import (
    inspect_asset_geometry, extract_asset_components,
    repair_asset_surface, cut_asset_region, apply_ready_decompositions
)
bpy.ops.wm.read_factory_settings(use_empty=True)
root=bpy.data.objects.new("unit",None)
bpy.context.scene.collection.objects.link(root)
bpy.ops.mesh.primitive_cube_add(size=1)
base=bpy.context.object
base.data.materials.append(bpy.data.materials.new('Original'))
bpy.ops.mesh.primitive_cube_add(size=.25,location=(1,0,0))
loose=bpy.context.object
loose.data.materials.append(base.data.materials[0])
base.select_set(True)
bpy.context.view_layer.objects.active=base
bpy.ops.object.join()
base.parent=root
original=base.data
a=inspect_asset_geometry(root)
assert a['uv'] and a['materials']==1 and not a["open_edges"] and a["component_count"]==2, a
small=min(a["components"], key=lambda q: q["hi"][0]-q["lo"][0])
ids=[small["component_id"]]
audit=extract_asset_components(root,ids)
assert audit["component_count"]==1 and abs(audit["volume"]-1)<1e-5
assert len(original.vertices)==16 and base.data!=original
try:
    extract_asset_components(root,ids)
except ValueError:
    pass
else:
    raise AssertionError("Stale component accepted")
assert repair_asset_surface(root)["open_edges"]==0
bpy.ops.mesh.primitive_cube_add(size=1,location=(.75,0,0))
cutter=bpy.context.object
bpy.context.view_layer.update()
result=cut_asset_region(root,cutter)
assert abs(result["volume"]-.75)<1e-4 and result["uv"],result
assert apply_ready_decompositions(spec["missing"])[0]["status"]=="retained"
assert abs(inspect_asset_geometry(root)["volume"]-.75)<1e-4
""",
        dict(
            base=str(Path(__file__).resolve().parents[1]),
            missing=str(tmp_path / "missing.json"),
        ),
    )
