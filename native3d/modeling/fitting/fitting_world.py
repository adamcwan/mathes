"""Identify directly adjustable lighting inputs without changing the shader graph."""


def _background(world):
    tree = getattr(world, 'node_tree', None)
    if not tree or not getattr(world, 'use_nodes', True):
        return None
    # Follow the output, since a named Background can be inactive or renamed.
    output = tree.get_output_node('CYCLES')
    if output is None or output.type != 'OUTPUT_WORLD':
        return None
    links = output.inputs['Surface'].links
    if links:
        node = links[0].from_node
        if node.type == 'BACKGROUND' and not node.mute:
            return node
    return None


def lighting_controls(scene):
    lights = {o.data.as_pointer(): o for o in scene.objects
              if o.type == 'LIGHT' and not o.hide_render and o.data.energy > 0
              and getattr(o.data, 'is_editable', True)}
    bg = _background(scene.world)
    mode = 'fixed'
    if (bg is not None and getattr(bg.id_data, 'is_editable', True)
            and not bg.inputs['Strength'].is_linked and bg.inputs['Strength'].default_value > 0):
        mode = 'strength_only' if bg.inputs['Color'].is_linked else 'constant'
    return list(lights.values()), bg, mode


def lighting_preflight(scene):
    lights, _, mode = lighting_controls(scene)
    if not lights and mode == 'fixed':
        return {'status': 'skipped', 'world_mode': mode, 'model_calls': 0,
                'reason': 'No active adjustable lights or unlinked positive World strength. The shader graph was preserved.'}
    return None
