"""Local shell tools. The caller supplies the footprint, height and visible context."""
import math
from pathlib import Path

from .host_primitives import mesh_object


def _turn(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _crosses(a, b, c, d):
    if any(max(a[i], b[i]) < min(c[i], d[i]) or max(c[i], d[i]) < min(a[i], b[i])
           for i in (0, 1)):
        return False
    return _turn(a, b, c)*_turn(a, b, d) <= 0 and _turn(c, d, a)*_turn(c, d, b) <= 0


def build_building_mass(name, footprint, *, base_z, eave_z, roof='flat', rise=0.0,
                        material=None, roof_material=None, collection=None):
    """Extrude a caller-validated XY footprint. Check adjacency separately. Pitched roofs use edge 0 as the front."""
    xy = [(float(x), float(y)) for x, y in footprint]
    if xy and xy[0] == xy[-1]:
        xy.pop()
    n = len(xy)
    if n < 3 or not all(math.isfinite(x) and math.isfinite(y) for x, y in xy):
        raise ValueError('Supply a simple finite footprint')
    if not all(map(math.isfinite, (base_z, eave_z, rise))) or eave_z <= base_z:
        raise ValueError('Eave must be above the base')
    if roof not in ('flat', 'gable', 'hip') or (rise != 0 if roof == 'flat' else rise <= 0):
        raise ValueError('Use flat with zero rise, or gable/hip with positive rise')
    if roof_material is not None and material is None:
        raise ValueError('Specify a wall material with a roof material')
    edges = list(zip(xy, xy[1:] + xy[:1]))
    for i, (a, b) in enumerate(edges):
        if abs(_turn(xy[i-1], a, b)) < 1e-9:
            raise ValueError('Remove coincident or collinear corners')
        for j in range(i+2, n):
            if (i, j) != (0, n-1) and _crosses(a, b, *edges[j]):
                raise ValueError('Footprint crosses itself')
    if sum(x*y1-y*x1 for (x, y), (x1, y1) in edges) < 0:
        xy = [xy[1], xy[0], *reversed(xy[2:])]
    vertices = [(x, y, z) for z in (base_z, eave_z) for x, y in xy]
    faces = [tuple(reversed(range(n)))]
    for i in range(n):
        j = (i+1) % n
        faces.append((i, j, j+n, i+n))
    indices = [0]*len(faces)
    top = int(roof_material is not None)
    if roof == 'flat':
        faces.append(tuple(range(n, n*2)))
        indices.append(top)
    else:
        if n != 4 or any(_turn(xy[i-2], xy[i-1], xy[i]) <= 0 for i in range(n)):
            raise ValueError('Use a convex quadrilateral for a pitched roof')
        left, right = [tuple((a+b)/2 for a, b in zip(xy[i], xy[j])) for i, j in ((0, 3), (1, 2))]
        inset = .25 if roof == 'hip' else 0
        for t in (inset, 1-inset):
            vertices.append((*((1-t)*a+t*b for a, b in zip(left, right)), eave_z+rise))
        faces.extend([(4, 5, 9, 8), (5, 6, 9), (6, 7, 8, 9), (7, 4, 8)])
        end = top if roof == 'hip' else 0
        indices.extend((top, end, top, end))
    materials = [m for m in (material, roof_material) if m is not None]
    return mesh_object(name, vertices, faces, materials=materials,
                       material_indices=indices, collection=collection)


def render_structure_overview(output_path, *, objects=None, view_dir=(.48, -1, .85), resolution=512):
    """Render a temporary oblique Workbench view of scene meshes or selected hierarchies."""
    import bpy
    from mathutils import Vector
    direction = Vector(view_dir)
    if len(direction) != 3 or not all(map(math.isfinite, direction)) or direction.length < 1e-8:
        raise ValueError('Use a finite nonzero direction from target to camera')
    direction.normalize()
    source = bpy.context.scene
    bpy.context.view_layer.update()
    roots = set(objects) if objects is not None else None
    def included(obj):
        while obj is not None:
            if obj in roots:
                return True
            obj = obj.parent
        return False

    meshes = [obj for obj in bpy.context.view_layer.objects if obj.type == 'MESH'
              and not obj.hide_render and (roots is None or included(obj))]
    if not meshes:
        raise ValueError('No renderable meshes in selection')
    rot = (-direction).to_track_quat('-Z', 'Y')
    inv = rot.inverted()
    graph = bpy.context.evaluated_depsgraph_get()
    def corners():
        for obj in meshes:
            ev = obj.evaluated_get(graph)
            for corner in ev.bound_box:
                yield inv @ (ev.matrix_world @ Vector(corner))
    bounds = list(zip(*corners()))
    center = Vector([(min(v)+max(v))/2 for v in bounds])
    size = max(.01, *(max(v)-min(v) for v in bounds))
    path = Path(output_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = bpy.data.scenes.new('Structure overview')
    camera = data = None
    try:
        tmp.frame_set(source.frame_current)
        for obj in meshes:
            tmp.collection.objects.link(obj)
        data = bpy.data.cameras.new('Overview')
        camera = bpy.data.objects.new('Overview', data)
        tmp.collection.objects.link(camera)
        tmp.camera = camera
        camera.rotation_euler = rot.to_euler()
        camera.location = (rot @ center) + direction*(size*2)
        data.type = 'ORTHO'
        data.ortho_scale = size*1.1
        data.clip_start, data.clip_end = .001, size*4
        tmp.render.engine = 'BLENDER_WORKBENCH'
        tmp.display.shading.color_type = 'RANDOM'
        tmp.display.shading.show_cavity = True
        tmp.display.render_aa = 'FXAA'
        tmp.render.resolution_x = tmp.render.resolution_y = int(resolution)
        tmp.render.resolution_percentage = 100
        tmp.render.image_settings.file_format = 'PNG'
        tmp.render.filepath = str(path)
        tmp.render.use_file_extension = False
        if 'FINISHED' not in bpy.ops.render.render(scene=tmp.name, write_still=True):
            raise RuntimeError('Could not render structure overview')
        return str(path)
    finally:
        bpy.data.scenes.remove(tmp)
        if camera is not None:
            bpy.data.objects.remove(camera, do_unlink=True)
        if data is not None:
            bpy.data.cameras.remove(data)
