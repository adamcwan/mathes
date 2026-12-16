"""Conservative component-separation evidence from complete evaluated vertices."""
import numpy as np


def surface_distance_bounds(vertices,triangles,nearest_distance,divisions=4):
    """Certified lower bound using a covering grid on EVERY triangle.

    Distance to a fixed surface is 1-Lipschitz. Subdivision samples cover each
    triangle within max_edge/divisions; subtracting that radius from the minimum
    sampled distance is conservative, unlike treating a sample gap as a lower bound.
    """
    vertices=np.asarray(vertices,float);triangles=np.asarray(triangles,int)
    if not len(triangles):return None
    xyz=vertices[triangles]
    edges=np.concatenate([xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,1],xyz[:,0]-xyz[:,2]])
    radius=float(np.linalg.norm(edges,axis=1).max())/divisions
    weights=np.asarray([(i/divisions,j/divisions,1-(i+j)/divisions)
                        for i in range(divisions+1) for j in range(divisions+1-i)])
    points=np.einsum('sj,tjk->tsk',weights,xyz).reshape(-1,3)
    minimum=min(float(nearest_distance(p)) for p in points)
    return {'gap_lower_bound_m':max(0.,minimum-radius),'gap_upper_bound_m':minimum,
            'covering_radius_m':radius,'surface_samples':len(points)}


def component_gaps(parts,threshold=.03):
    parts=[(str(name),np.asarray(points,float)) for name,points in parts if len(points)]
    if len(parts)<2:return None
    sampled=np.concatenate([p[::max(1,len(p)//500)] for _,p in parts])
    _,basis=np.linalg.eigh(np.cov(sampled,rowvar=False))
    axes=np.concatenate([np.eye(3),basis.T],axis=0)
    # Every interval uses ALL vertices. PCA selects directions only; sampling
    # must never shrink intervals and manufacture a separation lower bound.
    intervals=[(np.min(p@axes.T,axis=0),np.max(p@axes.T,axis=0)) for _,p in parts]
    largest=max(range(len(parts)),key=lambda i:len(parts[i][1]));nearest=None
    for i in range(len(parts)):
        if i==largest:continue
        lo,hi=intervals[largest];blo,bhi=intervals[i]
        gaps=np.maximum(np.maximum(lo-bhi,blo-hi),0);axis=int(np.argmax(gaps));gap=float(gaps[axis])
        if nearest is None or gap<nearest['component_gap_lower_bound_m']:
            nearest={'component_gap_lower_bound_m':gap,'part_a':parts[largest][0],'part_b':parts[i][0],
                     'separation_axis':axes[axis].tolist(),'part_count':len(parts)}
    if nearest['component_gap_lower_bound_m']<=threshold:return None
    return {**nearest,'measurement_basis':'complete_evaluated_vertex_projection_intervals',
            'interpretation':'Largest mesh part is separated from every other registered part by at least this bound. Whether unintended requires semantic review.'}


def _face_axes(vertices, triangles, limit=6):
    """Probe a few large, distinct face directions. All extents use all vertices."""
    if not len(triangles):
        return np.empty((0, 3))
    # Sampling only chooses directions. Missing an axis cannot create a gap.
    tri = vertices[triangles[::max(1, len(triangles) // 2048)]]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    axes = []
    for idx in np.argsort(-lengths)[:64]:
        if lengths[idx] <= 1e-12:
            break
        normal = normals[idx] / lengths[idx]
        if any(abs(normal @ axis) > .9999 for axis in axes):
            continue
        axes.append(normal)
        if len(axes) >= limit:
            break
    return np.asarray(axes).reshape(-1, 3)


def _axis_gap(a, b, axes):
    if not len(axes):
        return 0.
    pa, pb = a @ axes.T, b @ axes.T
    return float(max(0., (pa.min(0) - pb.max(0)).max(), (pb.min(0) - pa.max(0)).max()))


def inspect_components(meshes, *, threshold=.03, nearest_factory=None, connectors=(), assembly_members=()):
    """Return a conservative proximity graph for one bound instance.

    A missing separation proof always permits a connection. Only report a
    detached group if every possible path to the core is ruled out. Distances
    describe surfaces, not a semantic requirement that the pieces touch.
    """
    count = len(meshes)
    if count < 2 or count > 256:
        return {'state': 'single_mesh' if count < 2 else 'budget_limited', 'part_count': count}
    names = [m[0] for m in meshes]
    points = [np.asarray(m[1], dtype=float) for m in meshes]
    faces = [np.asarray(m[2], dtype=int).reshape(-1, 3) for m in meshes]
    if any(not len(p) or not np.isfinite(p).all() for p in points):
        return {'state': 'unmeasured', 'part_count': count}
    lo = np.stack([p.min(0) for p in points])
    hi = np.stack([p.max(0) for p in points])
    extent = hi - lo
    solid = [j for j, n in enumerate(names) if n not in connectors]
    if len(solid) < 2:
        return {'state': 'single_mesh', 'part_count': count}
    # Outlying tessellation density (e.g. a screw) must not choose the core.
    assembly = [j for j in solid if names[j] in assembly_members]
    core = max(assembly or solid, key=lambda j: (float(np.prod(extent[j])), float(extent[j] @ extent[j]), names[j]))
    sampled = np.concatenate([p[::max(1, len(p) // 256)] for p in points])
    basis = np.linalg.eigh(np.cov(sampled, rowvar=False))[1].T if len(sampled) > 2 else np.eye(3)
    lower = np.linalg.norm(np.maximum(np.maximum(lo[:, None] - hi, lo - hi[:, None]), 0.), axis=2)
    parent = list(range(count))
    confirmed = list(range(count))
    # Treat all published pieces as one node. Any of their surfaces can
    # support a new mesh, without testing the published pieces against one another.
    for j in assembly:
        parent[j] = confirmed[j] = core
    def root(tree, i):
        while i != tree[i]:
            tree[i] = tree[tree[i]]
            i = tree[i]
        return i

    axes, trees = {}, {}
    tri_budget = 3000
    projection_budget = 2000000
    # Far AABBs already provide a lower bound. The bounded matrix avoids a
    # Python all-pairs mesh walk, even for highly subdivided assemblies.
    pairs = np.argwhere(np.triu(lower <= threshold, k=1))
    for i, j in pairs:
        if root(confirmed, i) == root(confirmed, j):
            continue
        if root(parent, i) != root(parent, j) and projection_budget >= len(points[i]) + len(points[j]):
            projection_budget -= len(points[i]) + len(points[j])
            for idx in (i, j):
                if idx not in axes:
                    axes[idx] = _face_axes(points[idx], faces[idx])
            gap = _axis_gap(points[i], points[j], np.vstack([basis, axes[i], axes[j]]))
            if gap > threshold:
                lower[i, j] = lower[j, i] = gap
                continue
        big, small = sorted((i, j), key=lambda x: -len(faces[x]))
        size = len(faces[small])
        if nearest_factory and 0 < size <= tri_budget and len(faces[big]) <= 200000:
            if big not in trees and len(trees) < 12:
                trees[big] = nearest_factory(points[big], faces[big])
            if big in trees:
                tri_budget -= size
                bound = surface_distance_bounds(points[small], faces[small], trees[big])
                if bound['gap_upper_bound_m'] <= threshold:
                    confirmed[root(confirmed, i)] = root(confirmed, j)
                elif bound['gap_lower_bound_m'] > threshold:
                    lower[i, j] = lower[j, i] = bound['gap_lower_bound_m']
                    continue
        parent[root(parent, i)] = root(parent, j)

    groups = {}
    for i in range(count):
        groups.setdefault(root(parent, i), []).append(i)
    detached = []
    for key, idxs in groups.items():
        if key == root(parent, core) or not any(i in solid for i in idxs):
            continue
        outside = [i for i in range(count) if i not in idxs]
        # Tighten the weakest cross-group bounds. AABB distance alone may
        # understate the clearance of inclined parts substantially.
        for i in idxs:
            for j in outside:
                cost = len(points[i]) + len(points[j])
                if cost <= projection_budget and lower[i, j] <= .5:
                    projection_budget -= cost
                    for idx in (i, j):
                        if idx not in axes:
                            axes[idx] = _face_axes(points[idx], faces[idx])
                    gap = _axis_gap(points[i], points[j], np.vstack([basis, axes[i], axes[j]]))
                    lower[i, j] = lower[j, i] = max(gap, lower[i, j])
        gap = float(lower[np.ix_(idxs, outside)].min())
        if gap <= threshold:
            continue
        detached.append({'members': sorted(names[i] for i in idxs),
                         'gap_lower_bound_m': gap})
    detached.sort(key=lambda x: (-x['gap_lower_bound_m'], x['members']))
    near = sorted(names[i] for i in solid if root(confirmed, i) == root(confirmed, core))
    return {'state': 'separated' if detached else 'near' if len(near) == len(solid) else 'inconclusive',
            'part_count': count, 'core': names[core], 'threshold_m': threshold,
            'verified_near': near, 'detached_groups': detached}


def component_summary(check, limit=4):
    """Bound the model payload. Keep all members in component_checks.json."""
    groups = check.get('detached_groups', [])
    if not groups:
        return None
    return {'part_a': check['core'], 'part_b': groups[0]['members'][0],
            'part_count': check['part_count'], 'threshold_m': check['threshold_m'],
            'component_gap_lower_bound_m': min(g['gap_lower_bound_m'] for g in groups),
            'detached_count': len(groups),
            'detached_groups': [{'members': g['members'][:3], 'member_count': len(g['members']),
                                 'gap_lower_bound_m': g['gap_lower_bound_m']} for g in groups[:limit]],
            'measurement_basis': 'evaluated_mesh_proximity_graph',
            'interpretation': 'Measured separation only. Check whether these components require a physical connection.'}
