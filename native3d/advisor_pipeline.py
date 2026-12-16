"""Allowed repair operations for the parallel Advisor."""
from . import advisor_bank as policy
from .advisor_taxonomy import KINDS


def constraints(task, prepared, protected, row, ledger):
    from .construction_policy import generated_instances
    from .quality_policy import enabled, CONSTRUCTION
    if enabled(task):
        # These are capabilities, not model-independent approval of a replacement.
        # The same semantic eligibility applies to generated and procedural assets.
        return KINDS, CONSTRUCTION
    ids=set(row.get('objects',[]))
    if ids & set(protected):return ['root_pose'], 'Generated asset: root placement/orientation only.'
    if ids & generated_instances(task,prepared.get('assets',{})):
        allowed=['root_pose','uniform_scale']
        # Replacement requires a confirmed shape defect, and one per instance/defect.
        b=policy.bank(ledger)
        replaced=any(c['executed'] and c['issue_instance_id']==row['issue_instance_id'] and
            (c.get('parameters',{}).get('operation_kind')=='quality_replacement' or
             b['strategy_types'].get(c.get('strategy_type_id'),{}).get('operation_kind') in ('quality_replacement','combined','unknown') or
             c.get('strategy_type_id') is None) for c in b['attempts'].values())
        if row.get('category')=='asset_appearance' and row.get('impact_score',0)>=40 and not replaced:
            allowed.append('quality_replacement')
        return allowed, 'Root pose/uniform scale only; listed quality_replacement at most once for this defect. No procedural reshaping. Unclassified past edits conservatively exclude replacement.'
    return KINDS, 'Respect supplied geometry uncertainty and object/host ownership.'
