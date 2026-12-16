"""Binary issue disposition. Evidence uncertainty is a score/limitation, not a veto."""
from copy import deepcopy

VERSION = 'repair_or_dismiss_v1'
PROMPT = ''' Issue disposition is ONLY repair or dismiss; never review.
Preserve local visual discoveries even when the full view does not reveal them.
Missing evidence, ambiguity, low confidence, conditional registration, unknown
cause/correction and absent numerical support do not justify dismissing a finding.
Use support_score and impact_score honestly, retain uncertainty in the reason, and
recommend a bounded correction or targeted test without claiming exact world motion.
Dismiss ONLY with concrete counter-evidence: cite supplied counter_evidence_ids and
explain the contradiction. Not noticing a local detail is not counter-evidence.
Invalidating a supporting 3D measurement does not refute an independent visual
claim; it removes that measurement's support, not the visual finding.
3D anomalies need not be visible in RGB: report valid measured residuals as issue,
without blaming a specific asset when mixed contributors do not identify it.
Reject invalid semantic-front arrows with their supplied image/measurement evidence.
Unavailable measurements and broadphase-only collision hints are not established
defects. They stay measurement diagnostics, not invented repair findings.
Keep repair outcomes independent; do not call a dismissed observation resolved.'''

def enabled(config):
    return config.get('compact', {}).get('binary_decisions', False)

def system(text):
    """Remove conflicting legacy instructions without changing identifier names."""
    text=text.replace('Unknown evidence stays review.', 'Missing evidence does not cancel a finding.')
    text=text.replace('entry per shortlisted measurement: issue, false_positive, or uncertain.',
        'entry per shortlisted measurement: issue or false_positive with counter-evidence.')
    text=text.replace('An unexplained residual stays uncertain, not automatically issue.',
        'A valid unexplained residual remains an issue with uncertain cause and attribution.')
    text=text.replace('Use review when\nthe visual discrepancy itself is ambiguous or contradicted.',
        'Ambiguity alone cannot dismiss an observation; require concrete counter-evidence.')
    text=text.replace('repair for a\nconcrete visible discrepancy, review when ambiguity prevents a justified edit.',
        'repair unless cited counter-evidence establishes dismissal.')
    return text+'\n'+PROMPT

def wire_schema(base, evidence_ids=()):
    out=deepcopy(base)
    ids=list(dict.fromkeys(['visual_reference','visual_current',*evidence_ids]))
    def visit(node):
        if isinstance(node,list):
            for x in node:visit(x)
        if not isinstance(node,dict):return
        props=node.get('properties',{})
        if props.get('status',{}).get('enum')==['issue','uncertain','no_issue','unavailable']:
            props['status']={'enum':['issue','no_issue','unavailable']}
        if 'actionability' in props:
            props['actionability']={'enum':['repair','dismiss']}
            props['counter_evidence_ids']={'type':'array','maxItems':3,'items':{'enum':ids}}
            node.setdefault('required',[])
            if 'counter_evidence_ids' not in node['required']:node['required'].append('counter_evidence_ids')
        if 'decision' in props and props['decision'].get('enum')==['issue','false_positive','uncertain']:
            props['decision']={'enum':['issue','false_positive']}
            props['counter_evidence_ids']={'type':'array','maxItems':3,'items':{'enum':ids}}
            node['required'].append('counter_evidence_ids')
        for x in list(node.values()):visit(x)
    visit(out)
    return out

def refuted(decision, allowed):
    refs=decision.get('counter_evidence_ids',[])
    reason=decision.get('reason') or decision.get('current_observation')
    return bool(refs and reason and str(reason).strip() and set(refs)<=set(allowed))

def observers(value, branches):
    from .issue_groups import registry
    out=deepcopy(value);allowed={'visual_reference','visual_current',*registry(branches)}
    for result in out.values():
        result['_binary_decisions']=True
        for f in result.get('findings',[]):
            dismissed=f.get('actionability')=='dismiss' and refuted(f,allowed)
            f['actionability']='dismiss' if dismissed else 'repair'
        for d in result.get('evidence_review',[]):
            d['_binary_decisions']=True
            d['actionability']='dismiss' if d.get('actionability')=='dismiss' and refuted(d,allowed) else 'repair'
        for r in result.get('geometry_module_reports',[]):
            if r.get('status')=='uncertain':r.update(status='issue',actionability='repair')
            elif r.get('status')=='no_issue':
                proof = refuted(r,allowed) or bool(set(r.get('rejected_evidence_ids',[])) &
                    set(result.get('_binary_refuted_ids',[])))
                r.update(status='no_issue' if proof else 'issue',actionability='dismiss' if proof else 'repair')
            elif r.get('status')=='unavailable':r['actionability']='dismiss'
    return out

def geometry(result, selected):
    out=deepcopy(result)
    allowed={'visual_reference','visual_current',*(r['observation_id'] for r in selected)}
    for d in out.get('geometry_decisions',[]):
        if d.get('decision')!='false_positive' or not refuted(d,allowed):d['decision']='issue'
    out['_binary_refuted_ids']=[d['evidence_id'] for d in out.get('geometry_decisions',[]) if d['decision']=='false_positive']
    return out
