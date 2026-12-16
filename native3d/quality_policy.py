"""Shared semantic guidance; deliberately no prose/keyword approval gates."""
VERSION = 'evidence_revision_v1'

CONSTRUCTION = '''Local geometry/material edits on generated assets are allowed, while avoiding tedious piecemeal sculpting—weigh actual cost among local editing, regeneration, and procedural rebuild. Cheap effective local fixes may run directly.
Composite generation requires sharing a real host/support structure with fixed relative layout: a full bookcase with books on its shelves may merge, while an independent upper shelf must never absorb props resting on a separate lower shelf. Keep independently adjustable major nodes separate.
Choose local edit, coupled-object adjustment, regeneration, or procedural rebuild based on reference evidence, cost, and scope. Whole-body warping, unreadable textures, major structural mismatch, or missing attached props often favor whole replacement—not a permission gate keyed by family, hero flag, or formula.
State real evidence normally without approval codes, forms, or extra permission fields. New evidence-backed correction replacements are allowed without a "once-only" ban; never reroll unchanged with identical image, prompt, and provider. Recover technical pending/unknown jobs instead of opening duplicates.
Changing provider, view, or reference constraints produces a variant of the same whole-asset regeneration strategy rather than a new strategy type. Preserving a part marks only this intervention scope, not that it is already correct.'''

CHECKLIST = '''Inspect in balance without printing a checkbox list:
1 orientation of directed assets (vehicles, cabinets, chairs, etc.); 2 position and relative relations (sofa facing TV rather than off to the side, table end meeting corner, wall spacing); 3 W/D/H proportions and endpoint/edge alignment; 4 support, connectivity, floating, and host/attached composition; 5 primary geometry/function, large-area textures, and major missing/misplaced props; 6 background spatial structure, camera, and brightness/color-temp/distribution.
Both crops and global review prioritize "visual_subject & clear_error", then "clear_error", then moderate hero deviations—not category quotas and no filler. Clear evidence must state both the reference anchor and current discrepancy (e.g., "Reference table reaches rear corner; current table stops mid-bookcase with gap"), never vague "inconsistent".
Clear appearance errors involve large-area geometry, impaired function, large-area patterns, or major missing/misplaced props; tiny handle styling is not a clear major error. Pose issues must explain the background/neighbor mismatch. Global structure/camera/lighting requires concrete object anchors or sourced measurements—never invent angles or luminance. Keep uncertain observations tentative when evidence is lacking.
Judge against the reference's actual target rather than assuming the latest edit direction was right. Zero finite samples does not prove no penetration, AABB overlap does not prove penetration, and a grounded fused mesh bottom does not prove all its attached props are supported.'''

def enabled(config):
    return config.get('construction_policy', {}).get('revision_policy') == VERSION
