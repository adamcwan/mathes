"""Geometry and review policies use anonymous, scale-independent fixtures."""
import numpy as np
import pytest

from native3d.creator_decomposition.worker.reuse_checks import assess, disconnected_support
from native3d.creator_decomposition.worker.support_selection import primary_deck, repeated_decks


def deck(k, z, dx, strength):
    return dict(id=k, lo=[0, 0, z], hi=[dx, dx, z], end=z, strength=strength)


def test_platform_plan_is_used_with_geometric_fallback():
    a, b = deck("main", .5, 1, .5), deck("upper", .8, .2, .07)
    points = [(np.array([x, x]), h) for x, h in ((.1, .95), (.5, .6), (.7, .58))]
    assert primary_deck([a, b], ["main"], points, [1, 1, 1]) == a
    assert primary_deck([a, b], ["missing"], points, [1, 1, 1]) == a
    assert primary_deck([a, b], ["upper"], points, [1, 1, 1]) == a
    assert primary_deck([a, b], [], [], [1, 1, 1]) is None
    other = deck("other", .55, 1, .4)
    assert primary_deck([a, other], ["other"], points, [1, 1, 1]) == other


@pytest.mark.parametrize("scale", [.05, 1, 8])
def test_tangent_span_requires_distinct_paired_levels(scale):
    def pair(z, name, width=.21):
        return [dict(id=name, sign=sign, axis=2, center=h*scale, area=.017,
                     lo=[0, 0, h*scale], hi=[width*scale, .20*scale, h*scale])
                for sign, h in ((1, z), (-1, z-.01))]

    span = np.array([.24, .22, 1]) * scale
    single = pair(.25, "a")
    assert not repeated_decks(single, span)
    assert not repeated_decks(single+pair(.5, "small", .05), span)
    assert not repeated_decks(single+pair(.26, "close"), span)
    assert [p["id"] for p in repeated_decks(single+pair(.5, "b"), span)] == ["a", "b"]


def test_reuse_checks_separate_warnings_from_destructive_changes():
    v = np.array([[0,0,0],[1,0,0],[0,1,1]], float)
    f = np.array([[0,1,2],[3,4,5]])
    assert not disconnected_support(np.vstack([v, v*.2]), f)
    islands = disconnected_support(np.vstack([v, v*.2+2]), f)
    assert len(islands) == 1
    a = dict(parts={"0": {}, "1": {"area_fill": .5}}, coverage=dict(proposed=8,matched=2))
    q = dict(large_fill=[1], review_views=0, appearance=dict(iou=1, changed=0))
    flags, severe = assess(a, q, islands)
    assert {"low_coverage","large_inferred_surfaces","detached_support_geometry"} <= set(flags)
    assert not severe
    q["appearance"]["changed"] = .2
    assert assess(a, q, islands)[1]
    q["appearance"]["changed"] = 0
    a["parts"]["1"]["area_fill"] = .9
    a["coverage"]["matched"] = 8
    assert not assess(a, q, [])[1]
    q["appearance"]["changed"] = .2
    assert assess(a, q, [])[1]
