"""Portable explicit identity preflight; no adapter or placement dependency."""
def mapping_preflight(report,manifest,bindings=None,saved_specs=None):
    """Coverage warning only. Never guess correspondence from prototype/name text."""
    expected={n['instance_id'] for n in report.get('inventory',[])}
    groups={}
    for obj in manifest.get('objects',{}).values():
        if obj.get('instance_id'):groups.setdefault(obj['instance_id'],[]).append(obj)
    tagged={iid for iid,parts in groups.items() if sum(bool(o.get('native3d_is_root')) for o in parts)==1
            and any(o.get('type') in ('MESH','CURVE','SURFACE','FONT') for o in parts)}
    explicit={b.get('instance_id') for b in (bindings or []) if not b.get('remove')}
    explicit.update((saved_specs or {}).keys())
    known=tagged|explicit
    main={n['instance_id'] for n in report.get('inventory',[]) if n.get('role') in ('host','shell') or not n.get('parent_id')}
    return {'expected_count':len(expected),'identified_count':len(expected&known),
        'unmapped_main_ids':sorted(main-known),'unexpected_tag_ids':sorted(set(groups)-expected),
        'conflicting_root_ids':sorted(iid for iid,parts in groups.items() if sum(bool(o.get('native3d_is_root')) for o in parts)!=1),
        'matching':'explicit tags/bindings only; names are not inferred',
        'semantic_limited':bool(main-known)}
