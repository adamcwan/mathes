"""Small construction preferences and provenance-based verification scope."""
from copy import deepcopy


def construction_policy(config):
    cfg = config.get('construction_policy', {})
    return {'repair_scope': config.get('verification',{}).get('compact',{}).get('repair_scope','legacy'),
            'asset_strategy': cfg.get('asset_strategy', 'agent_choice'),
            'prefer_composite_generation': cfg.get('prefer_composite_generation', False),
            'allow_generated_shape_edits': cfg.get('allow_generated_shape_edits', False),
            'revision_policy': cfg.get('revision_policy','legacy'),
            'generated_edit_preference': cfg.get('generated_edit_preference','legacy'),
            'report_generated_asset_appearance': config.get('verification', {}).get('compact', {}).get(
                'report_generated_asset_appearance', True)}


def generated_instances(task, assets=None):
    """Read source tags/bindings, never infer provenance from asset names."""
    objects = task.get('manifest', {}).get('objects', {})
    bindings = list(task.get('asset_bindings', []))
    bindings += list((assets or {}).values())
    generated = set()
    for row in bindings:
        iid = row.get('instance_id')
        tagged = [objects.get(name, {}) for name in row.get('objects', [])]
        if iid and (row.get('source_asset_id') or any(
                o.get('native3d_source_asset_id') or o.get('creator_job_id') or
                (o.get('native3d_import_signature') and o.get('native3d_asset_sha256')) for o in tagged)):
            generated.add(iid)
    # Fused members inherit the host's scope, not an independent pose/contact.
    for _ in range(len(bindings)):
        added = {r['instance_id'] for r in bindings if r.get('instance_id') and
                 r.get('representation') == 'embedded' and r.get('represented_by') in generated}
        if added <= generated:
            break
        generated.update(added)
    return generated


def protected_instances(task, verification_config, assets=None):
    if verification_config.get('compact', {}).get('report_generated_asset_appearance', True):
        return set()
    return generated_instances(task, assets)


def appearance_excluded(row, protected):
    from .issue_groups import classify
    category, aspect = classify(row, {})
    # Missing/wrong-count identities are not mere surface/shape differences.
    return (category == 'asset_appearance' and aspect != 'presence' and
            bool(set(row.get('objects', [])) & protected))


def filter_observation(result, protected):
    out = deepcopy(result)
    out['findings'] = [r for r in out.get('findings', []) if not appearance_excluded(r, protected)]
    return out


def observer_instruction(protected):
    if not protected:
        return ''
    return (' Configured verification scope: supplied generated_asset_pose_only IDs are generated '
            'assets or their fused members. Do not report their shape, dimensions, upholstery, '
            'material, color or texture differences. Still check position, orientation, external '
            'contact, missing/count identity, camera and room structure. Do not relabel a shape '
            'difference as a pose/global issue. Describe this excluded scope as unassessed, not passed.')
