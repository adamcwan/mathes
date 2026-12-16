"""Synthetic byte inputs for content-addressed geometry signature tests."""


def task(tmp_path):
    target, reference, geometry = (tmp_path / name for name in ('target.blend', 'reference.png', 'depth.npz'))
    for path in (target, reference, geometry):
        path.write_bytes(path.name.encode('ascii'))
    return dict(target=str(target), reference_image=str(reference),
                geometry3d_request={'reference': {'geometry_path': str(geometry)}})
