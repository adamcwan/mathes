"""Native Blender modeling helpers (zero model/service calls). Quick reference:
- replace_instance_package(asset_index, instance_id, new_asset_id, *, position_xyz=None, yaw_deg=None, facing_xyz=None, target_size_wdh=None, fit_mode='uniform_width', anchor='assembly_bottom_center') -> dict
- retag_hierarchy(root, instance_id, *, source_asset_id=None, structural_role=None, skip_other_instances=True) -> root
- detach_independent_instance(child_root) -> child_root  # parent=None, preserves matrix_world
- mesh_world_bounds(root, *, z_range=None, include_other_instances=False) -> (Vector lo, Vector hi)  # raw MESH vertices only, including owned supports
- transform_about(root, *, pivot='bounds_center', rotation_deg=None, scale=None, translation=None, space='WORLD') -> root
- plane_frame(point, normal, up=None) -> dict
- build_building_mass(...) -> obj, render_structure_overview(...) -> str  # see host_structure
- project_uv_to_plane(camera, uv, plane) -> Vector or None  # normalized top-left UV, infinite plane, no visibility test
- snap_to_plane(root, plane, *, side='back', align_rotation=False, clearance=0.001) -> float  # check finite host fit separately
- snap_bottom_to_z(root, target_z, *, clearance=0.001) -> float  # returns applied delta_z
- snap_onto_host(child_root, host_root, *, clearance=0.001, xy_margin=0.02) -> float  # returns applied delta_z
- probe_pair_clearance(root_a, root_b, *, z_range=None) -> dict  # world AABB gaps/overlaps only, in metres
- make_group(instance_id, parts, *, name=None, structural_role=None, collection=None) -> root
- cylinder_mesh(name, center, radius, depth, *, axis=(0,0,1), segments=32, material=None, collection=None) -> obj
- tube_between(name, start_xyz, end_xyz, radius, *, segments=12, material=None, collection=None) -> obj
- ring_mesh(name, center, major_r, minor_r, *, axis=(0,0,1), major_segments=36, minor_segments=10, material=None, collection=None) -> obj
- make_pbr_material(name, base_color, *, roughness=0.6, metallic=0.0, transmission=0.0, ior=1.45) -> mat
- make_wood_material(name, color_a, color_b, *, scale=6.0, distortion=3.0, roughness=0.45, axis='X') -> mat
- setup_cycles_scene(*, samples=48, resolution=(1024,1024), world_color=(0.7,0.75,0.85), world_strength=0.35) -> scene
- add_aimed_area_light(name, location, target, energy, *, size=1.0, shape='DISK', color=(1.0,1.0,1.0)) -> obj
- render_isolated_ortho(root, output_path, *, view_dir=(0,1,0), resolution=512, samples=16) -> str
- instance_root(instance_id) -> obj  # top-level root (parent=None) matching native3d_instance_id
- audit_bindings(*, include_hidden=False) -> dict  # find unmapped meshes, empty roots & nested instance conflicts
- sync_and_clean_bindings(*, inherit_parent_tags=True, remove_empty_roots=True, remove_orphan_names=()) -> dict
"""
import math
from pathlib import Path
from .host_build import import_assets, tag_instance
from .host_primitives import mesh_object
from .host_structure import build_building_mass, render_structure_overview


def instance_root(instance_id):
    """Find top-level Blender object (parent=None) tagged with native3d_instance_id."""
    import bpy
    roots = [o for o in bpy.data.objects if o.get('native3d_instance_id') == instance_id and o.parent is None]
    if roots:
        preferred = [o for o in roots if o.get('native3d_is_root')]
        return preferred[0] if preferred else roots[0]
    if instance_id in bpy.data.objects and bpy.data.objects[instance_id].parent is None:
        return bpy.data.objects[instance_id]
    raise KeyError(f'No top-level instance root found for {instance_id!r}')


def _owned_objects(root, *, include_other_instances=False):
    owner = root.get('native3d_instance_id')
    result = [root]
    stack = list(root.children)
    while stack:
        obj = stack.pop()
        other = obj.get('native3d_instance_id')
        if not include_other_instances and owner and other and other != owner:
            continue
        result.append(obj)
        stack.extend(obj.children)
    return result


def detach_independent_instance(child_root):
    """Clear parent while preserving exact world transform."""
    import bpy
    bpy.context.view_layer.update()
    world = child_root.matrix_world.copy()
    child_root.parent = None
    child_root.matrix_world = world
    bpy.context.view_layer.update()
    return child_root


def retag_hierarchy(root, instance_id, *, source_asset_id=None, structural_role=None, skip_other_instances=True):
    """Retag root and owned descendants while skipping separately bound child instances."""
    objects = [root]
    stack = list(root.children)
    while stack:
        obj = stack.pop()
        existing = obj.get('native3d_instance_id')
        if skip_other_instances and existing and existing != instance_id:
            continue
        objects.append(obj)
        stack.extend(obj.children)
    return tag_instance(objects, instance_id, source_asset_id=source_asset_id, structural_role=structural_role)


def mesh_world_bounds(root, *, z_range=None, include_other_instances=False):
    """World AABB of raw mesh vertices, optionally filtered by Z. Excludes FONT and modifier output."""
    import bpy
    from mathutils import Vector
    bpy.context.view_layer.update()
    meshes = [o for o in _owned_objects(root, include_other_instances=include_other_instances) if o.type == 'MESH']
    if not meshes:
        raise ValueError('Root has no mesh geometry')
    pts = []
    for obj in meshes:
        mw = obj.matrix_world
        for v in obj.data.vertices:
            p = mw @ v.co
            if z_range is None or z_range[0] <= p.z <= z_range[1]:
                pts.append(p)
    if not pts:
        raise ValueError('No mesh vertices in requested z_range')
    return (Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
            Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))))


def _finite_vector(values, label):
    from mathutils import Vector
    if len(values) != 3 or not all(math.isfinite(float(x)) for x in values):
        raise ValueError(label + ' requires three finite components')
    return Vector(values)


def _owned_vertices(root):
    """Evaluated mesh vertices of one instance in world space."""
    import bpy
    deps = bpy.context.evaluated_depsgraph_get()
    for obj in _owned_objects(root):
        if obj.type != 'MESH' or obj.hide_render:
            continue
        ev = obj.evaluated_get(deps)
        world = ev.matrix_world.copy()
        for v in ev.data.vertices:
            yield world @ v.co


def _apply_root_world(root, matrix):
    """Preserve independently tagged descendants when moving a host."""
    import bpy
    owned = set(_owned_objects(root))
    independent = [(o, o.matrix_world.copy()) for p in owned for o in p.children if o not in owned]
    root.matrix_world = matrix
    bpy.context.view_layer.update()
    for child, before in independent:
        child.matrix_world = before
    if independent:
        bpy.context.view_layer.update()


def _pivot_xyz(root, pivot, local):
    from mathutils import Vector
    if not isinstance(pivot, str):
        point = _finite_vector(pivot, 'pivot')
        return root.matrix_world @ point if local else point
    if pivot == 'origin':
        return root.matrix_world.translation.copy()
    if pivot not in ('bounds_center', 'bottom_center'):
        raise ValueError('Unknown pivot')
    lo = Vector((math.inf,) * 3)
    hi = Vector((-math.inf,) * 3)
    for point in _owned_vertices(root):
        for axis in range(3):
            lo[axis] = min(lo[axis], point[axis])
            hi[axis] = max(hi[axis], point[axis])
    if not math.isfinite(lo.x):
        raise ValueError('Pivot requires visible mesh geometry')
    center = (lo + hi) / 2
    if pivot == 'bottom_center':
        center.z = lo.z
    return center


def transform_about(root, *, pivot='bounds_center', rotation_deg=None, scale=None,
                    translation=None, space='WORLD'):
    """Apply a uniform scale and XYZ rotation around a pivot, then a metre offset."""
    import bpy
    from mathutils import Euler, Matrix
    if space not in ('WORLD', 'LOCAL'):
        raise ValueError('Expected WORLD or LOCAL space')
    factor = 1.0 if scale is None else float(scale)
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError('Expected a finite positive scale factor')
    angles = _finite_vector((0, 0, 0) if rotation_deg is None else rotation_deg, 'rotation_deg')
    delta = _finite_vector((0, 0, 0) if translation is None else translation, 'translation')
    bpy.context.view_layer.update()
    old = root.matrix_world.copy()
    point = _pivot_xyz(root, pivot, space == 'LOCAL')
    rotation = Euler(tuple(math.radians(v) for v in angles), 'XYZ').to_matrix()
    if space == 'LOCAL':
        axes = old.to_quaternion().to_matrix()
        rotation = axes @ rotation @ axes.transposed()
        delta = axes @ delta
    edit = rotation.to_4x4() @ Matrix.Scale(factor, 4)
    _apply_root_world(root, Matrix.Translation(point + delta) @ edit @ Matrix.Translation(-point) @ old)
    return root


def plane_frame(point, normal, up=None):
    """Orthonormal world frame. The normal points away from the support."""
    n = _finite_vector(normal, 'normal')
    if n.length < 1e-8:
        raise ValueError('Plane requires a nonzero normal')
    n.normalize()
    if up is None:
        up = (0, 0, 1) if abs(n.z) < .999 else (0, 1, 0)
    vertical = _finite_vector(up, 'up')
    right = vertical.cross(n)
    if right.length < 1e-8:
        raise ValueError('Choose an up direction independent of the plane normal')
    right.normalize()
    return dict(point=_finite_vector(point, 'point'), normal=n, right=right, up=n.cross(right))


def project_uv_to_plane(camera, uv, plane):
    """Intersect a normalized top-left image coordinate with an infinite plane."""
    import bpy
    from mathutils import Vector
    if len(uv) != 2 or not all(math.isfinite(float(x)) for x in uv):
        raise ValueError('Expected finite image coordinates')
    if camera.data.type not in ('PERSP', 'ORTHO'):
        raise ValueError('Only perspective and orthographic cameras are supported')
    frame = camera.data.view_frame(scene=bpy.context.scene)
    x0, x1 = min(v.x for v in frame), max(v.x for v in frame)
    y0, y1 = min(v.y for v in frame), max(v.y for v in frame)
    x, y = x0 + uv[0] * (x1 - x0), y1 - uv[1] * (y1 - y0)
    pose = camera.matrix_world.normalized()
    origin = pose.translation
    if camera.data.type == 'ORTHO':
        origin = pose @ Vector((x, y, 0))
        ray = pose.to_3x3() @ Vector((0, 0, -1))
    else:
        ray = pose.to_3x3() @ Vector((x, y, frame[0].z))
    ray.normalize()
    normal = plane['normal']
    denom = ray.dot(normal)
    if abs(denom) < 1e-7:
        return None
    distance = (plane['point'] - origin).dot(normal) / denom
    return origin + distance * ray if distance > 0 else None


def snap_to_plane(root, plane, *, side='back', align_rotation=False, clearance=0.001):
    """Place the nearest evaluated support point at the requested signed offset.

    Without rotation the caller has already oriented the intended contact side.
    Alignment requires an evidence-backed asset front for horizontal sides.
    """
    import bpy
    from mathutils import Matrix, Vector
    if not math.isfinite(clearance) or clearance < 0:
        raise ValueError('Expected a finite nonnegative clearance')
    if side not in ('back', 'front', 'left', 'right', 'bottom', 'top'):
        raise ValueError('Unknown mounting side')
    bpy.context.view_layer.update()
    normal = plane['normal'].normalized()
    before = root.matrix_world.copy()
    if align_rotation:
        up = Vector((0, 0, 1))
        if side in ('bottom', 'top'):
            contact = up if side == 'top' else -up
        else:
            front = root.get('native3d_front_local')
            if front is None or not root.get('native3d_front_evidence'):
                raise ValueError('Alignment requires a verified local front and evidence')
            front = _finite_vector(front, 'front')
            right = front.cross(up)
            if right.length < 1e-8:
                raise ValueError('No horizontal front available')
            contact = {'front': front, 'back': -front, 'right': right, 'left': -right}[side]
        source = (before.to_3x3().inverted().transposed() @ contact).normalized()
        target = -normal
        if source.dot(target) < -.999999:
            axis = plane['up'] if abs(plane['up'].dot(source)) < .999 else source.orthogonal()
            rotation = Matrix.Rotation(math.pi, 4, axis)
        else:
            rotation = source.rotation_difference(target).to_matrix().to_4x4()
        center = _pivot_xyz(root, 'bounds_center', False)
        _apply_root_world(root, Matrix.Translation(center) @ rotation @ Matrix.Translation(-center) @ before)
    try:
        minimum = min((v - plane['point']).dot(normal) for v in _owned_vertices(root))
        offset = float(clearance) - minimum
        _apply_root_world(root, Matrix.Translation(normal * offset) @ root.matrix_world)
        return offset
    except Exception:
        if align_rotation:
            _apply_root_world(root, before)
        raise


def snap_bottom_to_z(root, target_z, *, clearance=0.001):
    """Translate root along Z so its lowest real mesh vertex sits at target_z + clearance."""
    import bpy
    lo, _ = mesh_world_bounds(root)
    dz = float(target_z) + float(clearance) - lo.z
    mw = root.matrix_world.copy()
    mw.translation.z += dz
    root.matrix_world = mw
    bpy.context.view_layer.update()
    return dz


def snap_onto_host(child_root, host_root, *, clearance=0.001, xy_margin=0.02):
    """Place child_root onto the actual top surface of host_root within child's XY footprint."""
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    bpy.context.view_layer.update()
    c_lo, c_hi = mesh_world_bounds(child_root)
    h_lo, h_hi = mesh_world_bounds(host_root)
    x0, x1 = c_lo.x - xy_margin, c_hi.x + xy_margin
    y0, y1 = c_lo.y - xy_margin, c_hi.y + xy_margin
    deps = bpy.context.evaluated_depsgraph_get()
    host_meshes = [o for o in _owned_objects(host_root) if o.type == 'MESH']
    top_z = None
    xs = [c_lo.x + (c_hi.x - c_lo.x) * t for t in (0.15, 0.5, 0.85)]
    ys = [c_lo.y + (c_hi.y - c_lo.y) * t for t in (0.15, 0.5, 0.85)]
    ray_start_z = h_hi.z + 1.0
    for obj in host_meshes:
        inv = obj.matrix_world.inverted()
        tree = BVHTree.FromObject(obj, deps)
        for x in xs:
            for y in ys:
                origin = inv @ Vector((x, y, ray_start_z))
                dest = inv @ Vector((x, y, h_lo.z - 1.0))
                direction = (dest - origin).normalized()
                hit = tree.ray_cast(origin, direction)
                if hit and hit[0] is not None:
                    world_hit = obj.matrix_world @ hit[0]
                    top_z = world_hit.z if top_z is None else max(top_z, world_hit.z)
        mw = obj.matrix_world
        for v in obj.data.vertices:
            p = mw @ v.co
            if x0 <= p.x <= x1 and y0 <= p.y <= y1:
                top_z = p.z if top_z is None else max(top_z, p.z)
    if top_z is None:
        top_z = h_hi.z
    return snap_bottom_to_z(child_root, top_z, clearance=clearance)


def probe_pair_clearance(root_a, root_b, *, z_range=None):
    """Exact vertex-based axis clearances (positive=gap, negative=overlap) in metres."""
    lo_a, hi_a = mesh_world_bounds(root_a, z_range=z_range)
    lo_b, hi_b = mesh_world_bounds(root_b, z_range=z_range)
    gaps = [max(lo_a[i] - hi_b[i], lo_b[i] - hi_a[i]) for i in range(3)]
    return {
        'gap_xyz_m': [round(g, 5) for g in gaps],
        'max_axis_separation_m': round(max(gaps), 5),
        'aabb_overlaps': all(g < 0 for g in gaps),
        'bounds_a': [[round(v, 5) for v in lo_a], [round(v, 5) for v in hi_a]],
        'bounds_b': [[round(v, 5) for v in lo_b], [round(v, 5) for v in hi_b]],
    }


def replace_instance_package(
    asset_index,
    instance_id,
    new_asset_id,
    *,
    position_xyz=None,
    yaw_deg=None,
    facing_xyz=None,
    target_size_wdh=None,
    fit_mode='uniform_width',
    anchor='assembly_bottom_center',
):
    """Replace an existing instance with a new Creator package while preserving independent children."""
    import bpy
    bpy.context.view_layer.update()
    existing_roots = [o for o in bpy.context.scene.objects
                      if o.get('native3d_instance_id') == instance_id and o.get('native3d_is_root')]
    before_bounds = None
    inferred_pos = None
    inferred_yaw = 0.0
    detached = []
    if existing_roots:
        old_root = existing_roots[0]
        try:
            lo, hi = mesh_world_bounds(old_root)
            before_bounds = [[round(v, 5) for v in lo], [round(v, 5) for v in hi]]
            inferred_pos = [(lo.x + hi.x) / 2.0, (lo.y + hi.y) / 2.0, lo.z]
        except ValueError:
            inferred_pos = list(old_root.matrix_world.translation)
        inferred_yaw = math.degrees(old_root.matrix_world.to_euler('XYZ').z)
        for child in list(old_root.children_recursive):
            cid = child.get('native3d_instance_id')
            if cid and cid != instance_id and child.get('native3d_is_root'):
                detach_independent_instance(child)
                detached.append(cid)
        to_remove = [o for o in bpy.context.scene.objects if o.get('native3d_instance_id') == instance_id]
        for obj in to_remove:
            bpy.data.objects.remove(obj, do_unlink=True)
        col = bpy.data.collections.get('ASSET__' + instance_id)
        if col is not None and not col.objects and not col.children:
            bpy.data.collections.remove(col)
    spec = {
        'asset_id': new_asset_id,
        'instance_id': instance_id,
        'position_xyz': list(position_xyz) if position_xyz is not None else (inferred_pos or [0.0, 0.0, 0.0]),
        'fit_mode': fit_mode,
        'anchor': anchor,
    }
    if facing_xyz is not None:
        spec['facing_xyz'] = list(facing_xyz)
    else:
        spec['yaw_deg'] = float(inferred_yaw if yaw_deg is None else yaw_deg)
    if target_size_wdh is not None:
        spec['target_size_wdh'] = list(target_size_wdh)
    imported = import_assets(asset_index, [spec])
    new_root = bpy.data.objects[imported[0]['root_object']]
    lo, hi = mesh_world_bounds(new_root)
    return {
        'instance_id': instance_id,
        'root_object': new_root.name,
        'before_bounds': before_bounds,
        'after_bounds': [[round(v, 5) for v in lo], [round(v, 5) for v in hi]],
        'detached_independent': detached,
    }


def make_group(instance_id, parts, *, name=None, structural_role=None, collection=None):
    """Create an Empty root, parent parts to it, and tag the whole instance."""
    import bpy
    root = bpy.data.objects.new(name or (instance_id + '_root'), None)
    (collection if collection is not None else bpy.context.scene.collection).objects.link(root)
    parts = list(parts)
    for part in parts:
        part.parent = root
    tag_instance([root, *parts], instance_id, structural_role=structural_role)
    return root


def cylinder_mesh(name, center, radius, depth, *, axis=(0, 0, 1), segments=32, material=None, collection=None):
    """Operator-free closed cylinder mesh oriented along axis."""
    from mathutils import Vector
    r, d, n = float(radius), float(depth), max(6, int(segments))
    if r <= 0 or d <= 0:
        raise ValueError('Positive radius and depth required')
    verts = []
    for z in (-d / 2.0, d / 2.0):
        for i in range(n):
            a = 2.0 * math.pi * i / n
            verts.append((r * math.cos(a), r * math.sin(a), z))
    faces = [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    faces.extend((i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n))
    obj = mesh_object(name, verts, faces, materials=[material] if material is not None else (), collection=collection)
    obj.location = tuple(float(x) for x in center)
    vec = Vector(axis)
    if vec.length > 1e-8:
        obj.rotation_euler = vec.to_track_quat('Z', 'Y').to_euler()
    return obj


def tube_between(name, start_xyz, end_xyz, radius, *, segments=12, material=None, collection=None):
    """Operator-free cylindrical tube connecting two 3D points."""
    from mathutils import Vector
    a, b = Vector(start_xyz), Vector(end_xyz)
    delta = b - a
    if delta.length <= 1e-8:
        raise ValueError('tube_between requires distinct endpoints')
    return cylinder_mesh(name, (a + b) / 2.0, radius, delta.length, axis=delta, segments=segments, material=material, collection=collection)


def ring_mesh(name, center, major_r, minor_r, *, axis=(0, 0, 1), major_segments=36, minor_segments=10, material=None, collection=None):
    """Operator-free torus ring mesh oriented along axis."""
    from mathutils import Vector
    R, r = float(major_r), float(minor_r)
    n, k = max(8, int(major_segments)), max(6, int(minor_segments))
    if R <= 0 or r <= 0:
        raise ValueError('Positive major_r and minor_r required')
    verts, faces = [], []
    for i in range(n):
        theta = 2.0 * math.pi * i / n
        ct, st = math.cos(theta), math.sin(theta)
        for j in range(k):
            phi = 2.0 * math.pi * j / k
            rad = R + r * math.cos(phi)
            verts.append((rad * ct, rad * st, r * math.sin(phi)))
    for i in range(n):
        ni = (i + 1) % n
        for j in range(k):
            nj = (j + 1) % k
            faces.append((i * k + j, ni * k + j, ni * k + nj, i * k + nj))
    obj = mesh_object(name, verts, faces, materials=[material] if material is not None else (), collection=collection)
    obj.location = tuple(float(x) for x in center)
    vec = Vector(axis)
    if vec.length > 1e-8:
        obj.rotation_euler = vec.to_track_quat('Z', 'Y').to_euler()
    return obj


def make_pbr_material(name, base_color, *, roughness=0.6, metallic=0.0, transmission=0.0, ior=1.45):
    """Create a clean Principled BSDF material."""
    import bpy
    mat = bpy.data.materials.new(name)
    rgba = (*[float(c) for c in base_color[:3]], 1.0)
    mat.diffuse_color = rgba
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Base Color'].default_value = rgba
        bsdf.inputs['Roughness'].default_value = float(roughness)
        bsdf.inputs['Metallic'].default_value = float(metallic)
        bsdf.inputs['IOR'].default_value = float(ior)
        for key in ('Transmission Weight', 'Transmission'):
            if key in bsdf.inputs:
                bsdf.inputs[key].default_value = float(transmission)
                break
    return mat


def make_wood_material(name, color_a, color_b, *, scale=6.0, distortion=3.0, roughness=0.45, axis='X'):
    """Create a procedural wood-grain PBR material without external textures."""
    import bpy
    mat = bpy.data.materials.new(name)
    rgba_a = (*[float(c) for c in color_a[:3]], 1.0)
    rgba_b = (*[float(c) for c in color_b[:3]], 1.0)
    mat.diffuse_color = rgba_a
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    tex = nt.nodes.new('ShaderNodeTexCoord')
    mapping = nt.nodes.new('ShaderNodeMapping')
    stretch = {'X': (1.0, 8.0, 8.0), 'Y': (8.0, 1.0, 8.0), 'Z': (8.0, 8.0, 1.0)}.get(str(axis).upper(), (1.0, 8.0, 8.0))
    mapping.inputs['Scale'].default_value = stretch
    wave = nt.nodes.new('ShaderNodeTexWave')
    wave.wave_type = 'BANDS'
    wave.bands_direction = str(axis).upper() if str(axis).upper() in ('X', 'Y', 'Z') else 'X'
    wave.inputs['Scale'].default_value = float(scale)
    wave.inputs['Distortion'].default_value = float(distortion)
    wave.inputs['Detail'].default_value = 3.0
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = rgba_a
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = rgba_b
    nt.links.new(tex.outputs['Object'], mapping.inputs['Vector'])
    nt.links.new(mapping.outputs['Vector'], wave.inputs['Vector'])
    nt.links.new(wave.outputs['Fac'], ramp.inputs['Fac'])
    if bsdf:
        nt.links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])
        bsdf.inputs['Roughness'].default_value = float(roughness)
    return mat


def setup_cycles_scene(*, samples=48, resolution=(1024, 1024), world_color=(0.7, 0.75, 0.85), world_strength=0.35):
    """Standardize Cycles + AgX render settings and neutral world background."""
    import bpy
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.samples = int(samples)
    sc.cycles.use_denoising = True
    sc.render.resolution_x = int(resolution[0])
    sc.render.resolution_y = int(resolution[1])
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'PNG'
    sc.view_settings.view_transform = 'AgX'
    if sc.world is None:
        sc.world = bpy.data.worlds.new('World')
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes.get('Background')
    if bg:
        bg.inputs[0].default_value = (*[float(c) for c in world_color[:3]], 1.0)
        bg.inputs[1].default_value = float(world_strength)
    return sc


def add_aimed_area_light(name, location, target, energy, *, size=1.0, shape='DISK', color=(1.0, 1.0, 1.0)):
    """Create an area light at location aimed toward target."""
    import bpy
    from mathutils import Vector
    data = bpy.data.lights.new(name, 'AREA')
    data.energy = float(energy)
    data.shape = shape
    data.size = float(size)
    data.color = tuple(float(c) for c in color[:3])
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = tuple(float(x) for x in location)
    direction = Vector(target) - Vector(location)
    if direction.length > 1e-8:
        obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    return obj


def render_isolated_ortho(root, output_path, *, view_dir=(0, 1, 0), resolution=512, samples=16):
    """Render one asset isolated with an orthographic camera without mutating scene state."""
    import bpy
    from mathutils import Vector
    sc = bpy.context.scene
    lo, hi = mesh_world_bounds(root)
    center = (lo + hi) / 2.0
    extent = max((hi - lo).length, 0.2)
    keep = set(_owned_objects(root))
    saved_hidden = {o.name: o.hide_render for o in sc.objects if o.type in ('MESH', 'CURVE', 'SURFACE', 'FONT')}
    old_cam = sc.camera
    old_res = (sc.render.resolution_x, sc.render.resolution_y)
    old_path = sc.render.filepath
    old_samples = getattr(sc.cycles, 'samples', None)
    cam_data = bpy.data.cameras.new('__HelperOrthoCam')
    cam_data.type = 'ORTHO'
    cam_data.ortho_scale = extent * 1.25
    cam = bpy.data.objects.new('__HelperOrthoCam', cam_data)
    sc.collection.objects.link(cam)
    vdir = Vector(view_dir)
    if vdir.length <= 1e-8:
        vdir = Vector((0.0, 1.0, 0.0))
    vdir.normalize()
    cam.location = center + vdir * max(3.0, extent * 3.0)
    cam.rotation_euler = (center - cam.location).to_track_quat('-Z', 'Y').to_euler()
    try:
        for obj in sc.objects:
            if obj.name in saved_hidden:
                obj.hide_render = obj not in keep
        sc.camera = cam
        sc.render.resolution_x = int(resolution)
        sc.render.resolution_y = int(resolution)
        if old_samples is not None:
            sc.cycles.samples = int(samples)
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        sc.render.filepath = str(out)
        bpy.ops.render.render(write_still=True)
        return str(out)
    finally:
        for name, val in saved_hidden.items():
            if name in bpy.data.objects:
                bpy.data.objects[name].hide_render = val
        sc.camera = old_cam
        sc.render.resolution_x, sc.render.resolution_y = old_res
        sc.render.filepath = old_path
        if old_samples is not None:
            sc.cycles.samples = old_samples
        bpy.data.objects.remove(cam, do_unlink=True)
        bpy.data.cameras.remove(cam_data)


_GEOM_OBJECT_TYPES = ('MESH', 'CURVE', 'SURFACE', 'FONT')


def _nearest_tagged_ancestor(obj):
    seen = {id(obj)}
    cur = getattr(obj, 'parent', None)
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        iid = cur.get('native3d_instance_id')
        if iid:
            return cur, str(iid)
        cur = getattr(cur, 'parent', None)
    return None, None


def audit_bindings(*, include_hidden=False, objects=None):
    """Lightweight in-memory check for unmapped meshes, empty tagged roots and nested instance conflicts."""
    if objects is None:
        import bpy
        objects = list(bpy.context.scene.objects)
    else:
        objects = list(objects)

    unmapped_with_tagged_parent = []
    unmapped_orphan_meshes = []
    empty_instance_roots = []
    nested_instance_conflicts = []
    seen_conflicts = set()

    # Precompute which tagged EMPTY objects own at least one geometry descendant (same id or untagged child)
    active_ids_with_geom = set()
    for obj in objects:
        if obj.type not in _GEOM_OBJECT_TYPES:
            continue
        if not include_hidden and (getattr(obj, 'hide_render', False) or getattr(obj, 'hide_viewport', False)):
            continue
        iid = obj.get('native3d_instance_id')
        if iid:
            active_ids_with_geom.add(str(iid))
            anc, anc_iid = _nearest_tagged_ancestor(obj)
            if anc is not None and anc_iid != str(iid):
                key = (obj.name, str(iid), anc.name, anc_iid)
                if key not in seen_conflicts:
                    seen_conflicts.add(key)
                    nested_instance_conflicts.append({
                        'child': obj.name, 'child_id': str(iid),
                        'parent': anc.name, 'parent_id': anc_iid,
                    })
        else:
            anc, anc_iid = _nearest_tagged_ancestor(obj)
            if anc is not None and anc_iid:
                unmapped_with_tagged_parent.append({
                    'object': obj.name,
                    'suggested_instance_id': anc_iid,
                    'parent': anc.name,
                })
            else:
                unmapped_orphan_meshes.append(obj.name)

    for obj in objects:
        if obj.type != 'EMPTY':
            continue
        iid = obj.get('native3d_instance_id')
        if not iid:
            continue
        iid = str(iid)
        anc, anc_iid = _nearest_tagged_ancestor(obj)
        if anc is not None and anc_iid != iid:
            key = (obj.name, iid, anc.name, anc_iid)
            if key not in seen_conflicts:
                seen_conflicts.add(key)
                nested_instance_conflicts.append({
                    'child': obj.name, 'child_id': iid,
                    'parent': anc.name, 'parent_id': anc_iid,
                })
        has_geom_child = False
        stack = list(getattr(obj, 'children', ()))
        while stack:
            ch = stack.pop()
            ch_iid = ch.get('native3d_instance_id')
            if ch_iid and str(ch_iid) != iid:
                continue
            if ch.type in _GEOM_OBJECT_TYPES:
                has_geom_child = True
                break
            stack.extend(getattr(ch, 'children', ()))
        if not has_geom_child and iid not in active_ids_with_geom:
            empty_instance_roots.append({'object': obj.name, 'instance_id': iid})

    unmapped_with_tagged_parent.sort(key=lambda r: (r['suggested_instance_id'], r['object']))
    unmapped_orphan_meshes.sort()
    empty_instance_roots.sort(key=lambda r: (r['instance_id'], r['object']))
    nested_instance_conflicts.sort(key=lambda r: (r['child_id'], r['child']))

    unmapped_count = len(unmapped_with_tagged_parent) + len(unmapped_orphan_meshes)
    summary = {
        'ok': (
            unmapped_count == 0
            and len(empty_instance_roots) == 0
            and len(nested_instance_conflicts) == 0
        ),
        'unmapped_count': unmapped_count,
        'parent_inheritable_count': len(unmapped_with_tagged_parent),
        'orphan_mesh_count': len(unmapped_orphan_meshes),
        'empty_roots_count': len(empty_instance_roots),
        'nested_conflicts_count': len(nested_instance_conflicts),
    }
    return {
        'unmapped_with_tagged_parent': unmapped_with_tagged_parent,
        'unmapped_orphan_meshes': unmapped_orphan_meshes,
        'empty_instance_roots': empty_instance_roots,
        'nested_instance_conflicts': nested_instance_conflicts,
        'summary': summary,
    }


def sync_and_clean_bindings(*, inherit_parent_tags=True, remove_empty_roots=True, remove_orphan_names=()):
    """Inherit parent instance tags onto untagged child meshes and remove stale empty roots/orphans."""
    import bpy
    before = audit_bindings(include_hidden=False)
    inherited = []
    removed_orphans = []
    removed_empty_roots = []

    if inherit_parent_tags:
        for item in before['unmapped_with_tagged_parent']:
            obj = bpy.data.objects.get(item['object'])
            parent = bpy.data.objects.get(item['parent'])
            if obj is None or obj.get('native3d_instance_id'):
                continue
            iid = item['suggested_instance_id']
            obj['native3d_instance_id'] = iid
            obj['native3d_is_root'] = False
            if parent is not None:
                obj['native3d_source_asset_id'] = parent.get('native3d_source_asset_id') or ''
                if parent.get('ca3d_structural_role'):
                    obj['ca3d_structural_role'] = parent['ca3d_structural_role']
            inherited.append({'object': obj.name, 'instance_id': iid})

    explicit_orphans = set(remove_orphan_names or ())
    if explicit_orphans:
        for name in sorted(explicit_orphans):
            obj = bpy.data.objects.get(name)
            if obj is None or obj.get('native3d_instance_id'):
                continue
            bpy.data.objects.remove(obj, do_unlink=True)
            removed_orphans.append(name)

    if remove_empty_roots:
        mid = audit_bindings(include_hidden=False)
        for item in mid['empty_instance_roots']:
            obj = bpy.data.objects.get(item['object'])
            if obj is None or list(getattr(obj, 'children', ())):
                continue
            bpy.data.objects.remove(obj, do_unlink=True)
            removed_empty_roots.append(item['object'])

    after = audit_bindings(include_hidden=False)
    return {
        'inherited': inherited,
        'removed_orphans': removed_orphans,
        'removed_empty_roots': removed_empty_roots,
        **after,
    }
