"""Operator-free native geometry and explicit root placement for Blender builds.

No scene reset, guessed orientation, automatic layout, service or model calls.
"""
from contextlib import contextmanager
from pathlib import Path
import json
import math
import time


def mesh_object(name, vertices, faces, *, materials=(), material=None, material_indices=None, collection=None):
    import bpy
    vertices, faces = list(vertices), list(faces)
    materials = list(materials) if materials else ([material] if material is not None else [])
    if not vertices or not faces:
        raise ValueError('Mesh needs vertices and faces')
    if any(len(v)!=3 or any(not math.isfinite(float(x)) for x in v) for v in vertices):
        raise ValueError('Finite XYZ vertices required')
    if any(len(f)<3 or any(type(i) is not int or not 0<=i<len(vertices) for i in f) for f in faces):
        raise ValueError('Invalid face indices')
    indices = list(material_indices) if material_indices is not None else [0]*len(faces)
    if len(indices)!=len(faces) or any(type(i) is not int or not 0<=i<max(1,len(materials)) for i in indices):
        raise ValueError('One valid material index per face required')
    mesh = bpy.data.meshes.new(name)
    obj = None
    try:
        mesh.from_pydata(vertices, [], faces)
        for mat in materials:
            mesh.materials.append(mat)
        for face, index in zip(mesh.polygons, indices):
            face.material_index = index
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        (collection if collection is not None else bpy.context.scene.collection).objects.link(obj)
        return obj
    except BaseException:
        # Remove an unlinked object too if collection linking failed.
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        raise


def box(name, center_xyz, size_xyz, *, material=None, collection=None):
    """One box with baked local dimensions and unit scale; no bpy.ops/update."""
    if len(center_xyz)!=3 or len(size_xyz)!=3 or any(not math.isfinite(float(x)) for x in (*center_xyz,*size_xyz)) or min(size_xyz)<=0:
        raise ValueError('Finite center and positive XYZ size required')
    x,y,z = [float(v)/2 for v in size_xyz]
    verts = [(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),
             (-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
    faces = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    obj = mesh_object(name,verts,faces,materials=[material] if material is not None else (),collection=collection)
    obj.location = center_xyz
    return obj


def quad_batch(name, rectangles, *, materials=(), collection=None):
    """Single mesh of horizontal quads: each row is [cx,cy,z,width,depth,mat_id].

    Suitable for a visible floor pattern; these faces have no solid thickness.
    Use actual solid boxes/geometry when thickness/contact is meaningful.
    """
    vertices, faces, indices = [], [], []
    for row in rectangles:
        if len(row)!=6:
            raise ValueError('Rectangle needs cx,cy,z,width,depth,material_index')
        x,y,z,w,d,index = row
        if any(not math.isfinite(float(v)) for v in row[:5]) or w<=0 or d<=0:
            raise ValueError('Finite rectangle and positive width/depth required')
        k=len(vertices)
        vertices.extend([(x-w/2,y-d/2,z),(x+w/2,y-d/2,z),(x+w/2,y+d/2,z),(x-w/2,y+d/2,z)])
        faces.append((k,k+1,k+2,k+3));indices.append(index)
    return mesh_object(name,vertices,faces,materials=materials,material_indices=indices,collection=collection)


def world_bounds(root):
    """Bounds after caller-chosen pose; no assumption about semantic front."""
    import bpy
    from mathutils import Vector
    bpy.context.view_layer.update()
    meshes = [o for o in (root,*root.children_recursive) if o.type=='MESH']
    if not meshes:
        raise ValueError('Root has no mesh geometry')
    points = [o.matrix_world@Vector(v) for o in meshes for v in o.bound_box]
    return (Vector([min(v[i] for v in points) for i in range(3)]),
            Vector([max(v[i] for v in points) for i in range(3)]))


def place_root(root, bottom_center_xyz, *, width=None, depth=None, height=None, yaw_deg=None):
    """Set root pose and optionally one uniform size basis; preserve hierarchy.

    yaw_deg, when provided, sets root-local Z rotation. Caller owns any pitch/
    roll correction from explicit evidence. Assembly bounds are not host height.
    """
    from mathutils import Vector
    import bpy
    if len(bottom_center_xyz)!=3 or any(not math.isfinite(float(x)) for x in bottom_center_xyz):
        raise ValueError('Finite bottom-center XYZ required')
    sizes = [(i,x) for i,x in enumerate((width,depth,height)) if x is not None]
    if len(sizes)>1 or any(not math.isfinite(float(x)) or x<=0 for _,x in sizes):
        raise ValueError('Choose at most one positive uniform size basis')
    if yaw_deg is not None:
        if not math.isfinite(float(yaw_deg)):
            raise ValueError('Finite yaw required')
        root.rotation_euler.z = math.radians(yaw_deg)
    lo,hi = world_bounds(root)
    if sizes:
        axis,length = sizes[0]
        if hi[axis]-lo[axis]<=1e-8:
            raise ValueError('Chosen size axis has zero extent')
        root.scale *= length/(hi[axis]-lo[axis])
        lo,hi = world_bounds(root)
    current = Vector(((lo.x+hi.x)/2,(lo.y+hi.y)/2,lo.z))
    matrix = root.matrix_world.copy()
    matrix.translation += Vector(bottom_center_xyz)-current
    root.matrix_world = matrix
    bpy.context.view_layer.update()
    return root


@contextmanager
def build_stage(name, path='build_progress.jsonl'):
    """Explicit phase markers, not a liveness gate or automatic retry."""
    started = time.monotonic()
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    def record(state, **values):
        row={'stage':name,'state':state,'epoch':time.time(),**values}
        with path.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(json.dumps(row,ensure_ascii=False),flush=True)
    record('started')
    try:
        yield
    except BaseException as exc:
        record('failed',seconds=time.monotonic()-started,error_type=type(exc).__name__)
        raise
    else:
        record('completed',seconds=time.monotonic()-started)
