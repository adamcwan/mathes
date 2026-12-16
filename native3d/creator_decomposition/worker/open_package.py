"""Load only the asset collection, including revision-only library files."""

import bpy


def load_asset(d):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(str(d / "original.blend"), link=False) as (src, dst):
        if "N3D_ASSET" not in src.collections:
            raise ValueError("Missing asset")
        dst.collections = ["N3D_ASSET"]
    bpy.context.scene.collection.children.link(dst.collections[0])
    bpy.context.view_layer.update()
