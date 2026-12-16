"""Binary Creator quality policy; technical incompleteness is not a quality verdict."""
from copy import deepcopy
import math

POLICY = 'binary_v1'
STRUCTURAL_KINDS = ['duplicate_main_body', 'wrong_identity', 'missing_major_part',
                    'incorrect_major_assembly', 'unusable_geometry']
SCORES = ['sofa_identity', 'part_completeness', 'proportion_and_layout',
          'reference_similarity', 'material_and_style', 'multi_view_consistency', 'render_legibility']

SYSTEM = """You are the independent Creator asset-quality examiner. You cannot edit Blender.
Call exactly one tool: submit_asset_verdict. Compare the ORIGINAL requested target with actual mesh renders.
Make the final asset acceptance decision here; do not ask the main agent to accept/reject.
There are ONLY TWO completed quality outcomes:
KEEP (verdict=pass): preserve a usable recognizable asset unless a rejection condition below is evidenced.
REJECT (verdict=fail): a clear major structural error, wrong identity, wrong number of requested MAIN
objects (e.g. two joined machines instead of one), missing major structure, unusable geometry,
or clearly low reference similarity. Do not use revise as a third quality outcome.

Score identity (sofa_identity, also for non-sofa objects), part completeness, proportions/layout,
reference similarity, material/style, multi-view consistency and render legibility from0 to5;
confidence is0 to1. Reference similarity below2.5/5 or identity below3/5 is clearly low and rejects.
Do not let a high average hide poor reference similarity. Judge generated and procedural assets equally.
Record ONLY evidenced major structural errors in critical_structure_errors. Cite the actual view and
explain the mismatch. Main objects are independent requested subjects, not mesh components.
Attached contents requested as one assembly are intentional; do not flag them as duplicate main bodies.
Do not invent invisible parts or exact counts from occlusion. Uncertainty is not proof of an error.

Other differences (fine graphics, shade, small proportions, small decorative/rigging details,
minor bottle arrangement differences) are non_blocking_differences, not reasons to reject.
Do not require replacing complex generated shape/texture with cruder procedural primitives.
For KEEP, disclose the remaining differences as INFORMATION ONLY: no must-fix instruction,
no request for approval, no automatic regeneration. The later scene Verifier decides whether
they matter in context. For REJECT give concrete evidence and a concise reason.
If images are unusable or evidence insufficient, report low confidence/legibility; never invent a pass.
"""


def tool_schema(base):
    tool = deepcopy(base)
    schema = tool['function']['parameters']
    schema['properties']['verdict']['enum'] = ['pass', 'fail']
    schema['properties'].update({
        'delivery_decision': {'type':'string', 'enum':['keep','reject']},
        'critical_structure_errors': {'type':'array','items':{'type':'object',
            'properties':{'kind':{'type':'string','enum':STRUCTURAL_KINDS},
                          'evidence':{'type':'string','minLength':1}},
            'required':['kind','evidence'], 'additionalProperties':False}},
        'non_blocking_differences': {'type':'array','items':{'type':'string'}},
    })
    schema['required'] = list(dict.fromkeys([*schema['required'], 'delivery_decision',
                          'critical_structure_errors', 'non_blocking_differences', 'blocking_findings']))
    return tool


def classify(arguments, *, confidence_min=.55, reference_min=2.5, identity_min=3.0):
    """Require complete evidence fields; scores and structural facts decide, not an average."""
    a = arguments or {}
    incomplete = None
    for name in SCORES + ['confidence']:
        value = a.get(name)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0 <= value <= (1 if name=='confidence' else 5):
            incomplete = 'Missing or invalid quality score: '+name
            break
    errors = a.get('critical_structure_errors')
    differences = a.get('non_blocking_differences')
    if not isinstance(errors,list) or any(not isinstance(x,dict) or x.get('kind') not in STRUCTURAL_KINDS
            or not isinstance(x.get('evidence'),str) or not x['evidence'].strip() for x in errors):
        incomplete = 'Missing or invalid structural evidence'
    if not isinstance(differences,list) or not all(isinstance(x,str) for x in differences):
        incomplete = 'Missing or invalid difference disclosure'
    if a.get('delivery_decision') not in {'keep','reject'}:
        incomplete = 'Missing binary delivery decision'
    if not incomplete and (a['confidence'] < confidence_min or a['render_legibility'] < 2):
        incomplete = 'Quality evidence is not sufficiently reliable or legible'
    if incomplete:
        return {'delivery_policy':POLICY, 'assessment_status':'incomplete','delivery_decision':None,
                'verdict':'revise','accepted_variations':[], 'blocking_findings':[],
                'critical_structure_errors':[], 'edit_suggestions':incomplete}
    reasons = [x['evidence'] for x in errors]
    if a['reference_similarity'] < reference_min:
        reasons.append(f"Reference similarity {a['reference_similarity']:g}/5 is below rejection floor {reference_min:g}/5")
    if a['sofa_identity'] < identity_min:
        reasons.append(f"Identity {a['sofa_identity']:g}/5 is below rejection floor {identity_min:g}/5")
    reject = bool(reasons)
    # Preserve raw model notes externally; the host receives differences without repair orders.
    disclosed = list(dict.fromkeys([*differences,*[x for x in (a.get('blocking_findings') or []) if isinstance(x,str)]]))
    return {'delivery_policy':POLICY, 'assessment_status':'complete',
            'delivery_decision':'reject' if reject else 'keep', 'verdict':'fail' if reject else 'pass',
            'critical_structure_errors':deepcopy(errors),
            'accepted_variations':[] if reject else disclosed,
            'blocking_findings':reasons if reject else [],
            'edit_suggestions':a.get('edit_suggestions','') if reject else ''}
