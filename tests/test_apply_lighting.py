from types import SimpleNamespace as NS

import pytest

from native3d import fitting_apply_blender as helper


@pytest.mark.parametrize("mode", ["constant", "strength_only", "fixed"])
def test_apply_only_adjustable_controls(monkeypatch, mode):
    data = NS(energy=2., color=(1., 1., 1.))
    bg = NS(inputs={"Color": NS(default_value=(1., 1., 1., 1.)), "Strength": NS(default_value=1.)})
    monkeypatch.setattr(helper, "lighting_controls", lambda _: ([NS(data=data, name="L")], bg, mode))
    before = {} if mode == "fixed" else {"strength": 1.}
    after = {} if mode == "fixed" else {"strength": .4}
    if mode == "constant":
        before["color"] = (1., 1., 1., 1.)
        after["color"] = (.75, .8, 1., 1.)
    spec = dict(lights=[dict(name="L", energy=5., color=[.8, .7, .6])],
                original_lights=[dict(name="L", energy=2., color=[1., 1., 1.])],
                world_mode=mode, original_world=before, world=after)
    helper._apply(None, spec)
    assert data.energy == 5 and data.color == (.8, .7, .6)
    assert bg.inputs["Strength"].default_value == after.get("strength", 1.)
    assert bg.inputs["Color"].default_value == after.get("color", (1., 1., 1., 1.))
    with pytest.raises(ValueError, match="changed"):
        helper._apply(None, spec)


def test_validate_all_lights_before_mutation(monkeypatch):
    data = [NS(energy=1., color=(1., 1., 1.)) for _ in range(2)]
    lights = [NS(name=str(i), data=d) for i, d in enumerate(data)]
    monkeypatch.setattr(helper, "lighting_controls", lambda _: (lights, None, "fixed"))
    rows = [dict(name=o.name, energy=1., color=o.data.color) for o in lights]
    new = [dict(row, energy=3.) for row in rows]
    new[-1]["energy"] = float("nan")
    with pytest.raises(ValueError, match="Invalid"):
        helper._apply(None, dict(lights=new, original_lights=rows, world_mode="fixed", world={}))
    assert all(light.energy == 1 for light in data)
