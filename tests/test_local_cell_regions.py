"""Local cavities preserve spanning bays and reject incomplete evidence."""
from types import SimpleNamespace

import numpy as np
import pytest

from native3d.creator_decomposition.worker import cell_regions


@pytest.mark.parametrize("scale", [0.07, 1.0, 15.0])
def test_partial_deck_only_divides_one_bay(scale):
    triangles, normals = [], []

    def face(a, b, sign, axis):
        c = list(a)
        c[1] = b[1]
        triangles.append([a, b, c])
        normals.append(np.eye(3)[axis] * sign)

    for z, right in ((0, 1), (.49, .49), (.98, 1)):
        for side, h in ((-1, z), (1, z+.02)):
            face([0, 0, h], [right, .3, h], side, 2)
    for x, side in ((0, 1), (.49, -1), (.51, 1), (1, -1)):
        for floor, roof in ((.02, .49), (.51, .98)):
            face([x, 0, floor], [x, .3, roof], side, 0)
    # A shallow upright object inside one bay must not become a divider.
    face([.22, 0, .03], [.22, .12, .49], -1, 0)
    t = np.array(triangles) * scale
    s = SimpleNamespace(lo=np.zeros(3), hi=np.array([1, .3, 1]) * scale,
                        r=scale, t=t, c=t.mean(axis=1), n=np.array(normals))

    def peaks(axis, side, region=None, minimum=0):
        selected = s.n[:, axis] == side
        if region is not None:
            selected &= region
        return [(x, 1) for x in np.unique(s.c[selected, axis])]

    s.peaks = peaks
    layers = cell_regions.decks(s)
    assert len(layers) == 3
    found = cell_regions.openings(s, layers)
    np.testing.assert_allclose(np.array(found) / scale,
                               [(0, .49, .02, .49), (0, .49, .51, .98), (.51, 1, .02, .98)])
    assert len(cell_regions.openings(s, layers[1:])) == 1
    s.n[s.n[:, 2] < 0] = 0
    assert not cell_regions.decks(s)


@pytest.mark.parametrize("raises", [True, False])
def test_failed_local_cut_leaves_prior_loose_solids_intact(monkeypatch, raises):
    state = SimpleNamespace(children=["existing"], decide=lambda *a, **kw: None)

    def fail(s, host):
        s.children.append("temporary")
        if raises:
            raise RuntimeError("invalid boolean")
        return None

    monkeypatch.setattr(cell_regions, "_partition", fail)
    assert cell_regions.local_cells(state, None) is None
    assert state.children == ["existing"]
