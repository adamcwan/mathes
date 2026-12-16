"""Reference-based repair targets and scope decisions."""

from copy import deepcopy
import hashlib
import json


PROTOCOL='repair_goal_v1'
DOMAINS=('image_projection','scene_relation','mesh_contact','shape','appearance','unknown')
POLICY='''Repair-goal identity is independent of the observation ID, predicate,
wording, observer, proposed cause and repair method. Reuse a supplied goal_ref
when the same reference-relative condition on the same subject(s) remains wrong,
even if the latest description says relative_position instead of camera_projection.
An image-projection discrepancy does NOT establish a world-space relation error.
Do not equate all camera or lighting defects, all errors on one object, different
chair instances, or facing and penetration. These have distinct target conditions.
Use new only for a genuinely distinct target condition; changing category, wording,
direction of error or intervention is not novelty. Use uncertain when identity
cannot be established. Consistent audits use uncertain rather than inventing a goal.
The catalog supplies neutral reference targets, not assertions of current defects.
Discover independent current discrepancies as usual. Do not see attempt counts,
method success claims or historical recommendation scores as visual evidence.
For a new target also identify its budget_root_ref: independent only for a truly
distinct acceptance condition; use an existing root for equivalent descriptions
or facets/subsets of the same target. A fresh subtarget must not reset a budget.
If independence from an existing target cannot be established, use uncertain.
'''


def active(state):
    return state.get('repair_goal_index',{}).get('enabled') is True


def index(value):
    return value.get('repair_goal_index',value if 'goals' in value else {})


def goal_id(value,row):
    ix=index(value)
    if not ix.get('enabled'):return None
    # An established observation identity cannot be reset by a new model label.
    known=ix.get('issue_to_goal',{}).get(row.get('issue_id'))
    if known in ix.get('goals',{}):return known
    refs={ix.get('issue_to_goal',{}).get(i) for i in row.get('aliases',[])}-{None}
    if len(refs)==1:return next(iter(refs))
    ref=row.get('repair_goal_id') or (row.get('measurement')or{}).get('repair_goal_ref')
    return ref if ref in ix.get('goals',{}) else None


def members(value,row):
    ix=index(value);gid=budget_root(ix,goal_id(ix,row))
    if not gid:return set()
    return {iid for iid,g in ix.get('issue_to_goal',{}).items() if budget_root(ix,g)==gid}|{row['issue_id']}


def budget_root(value,gid):
    ix=index(value);seen=set()
    while gid in ix.get('goals',{}) and gid not in seen:
        seen.add(gid);parent=ix['goals'][gid].get('budget_root_ref',gid)
        if parent==gid:return gid
        if parent=='uncertain':return None
        gid=parent
    return None


def catalog(value):
    ix=index(value)
    return [{'goal_ref':gid,'budget_root_ref':budget_root(ix,gid) or 'uncertain',
             **{k:g[k] for k in ('domain','subjects','target_condition')}}
            for gid,g in sorted(ix.get('goals',{}).items())]


def install(state,document):
    """Idempotent derived-index migration; never rewrite old reports or votes."""
    if not document.get('enabled'):return
    ref=state.get('reference_sha256') or state.get('recommendation_closure',{}).get('reference_sha256')
    if not ref or document.get('reference_sha256')!=ref:raise ValueError('E_GOAL_REFERENCE_MISMATCH')
    if document.get('max_attempts')!=3:raise ValueError('E_GOAL_ATTEMPT_LIMIT')
    old=state.setdefault('repair_goal_index',deepcopy(document))
    if old.get('reference_sha256')!=ref:raise ValueError('E_GOAL_REFERENCE_MISMATCH')
    for gid,g in document.get('goals',{}).items():
        if gid in old['goals'] and old['goals'][gid]!=g:raise ValueError('E_GOAL_DEFINITION_CHANGED')
        old['goals'].setdefault(gid,deepcopy(g))
    for iid,gid in document.get('issue_to_goal',{}).items():
        prior=old['issue_to_goal'].get(iid)
        if prior and prior!=gid:raise ValueError('E_GOAL_MAPPING_CHANGED')
        old['issue_to_goal'].setdefault(iid,gid)
    old.update(enabled=True,max_attempts=3)


def task_context(state):
    from native3d.advisor.recommendation.budget import counts
    ix=state.get('repair_goal_index',{})
    goals={}
    for gid in ix.get('goals',{}):
        rep=next((i for i,g in ix.get('issue_to_goal',{}).items() if g==gid),'unbound')
        t,f=counts(state,{'issue_id':rep,'repair_goal_id':gid})
        goals[gid]={'t':t,'f':f}
    return {'index':deepcopy(ix),'goal_counts':goals,'catalog':catalog(ix),
            'visual_catalog':[g for g in catalog(ix) if g['domain']!='mesh_contact']}


def review_context(ctx,rows):
    """Bounded neutral definitions, not previous methods or outcomes."""
    out=deepcopy(ctx);ix=ctx.get('index',{});wanted={goal_id(ix,r) for r in rows}-{None}
    for row in rows:
        subjects=set(row.get('objects',[]))
        matches=[g for g in ctx.get('catalog',[]) if subjects.intersection(g['subjects'])]
        matches.sort(key=lambda g:(-len(subjects.intersection(g['subjects'])),g['goal_ref']))
        wanted.update(g['goal_ref'] for g in matches[:2])
    out['catalog']=[g for g in ctx.get('catalog',[]) if g['goal_ref'] in wanted]
    return out


def related_attempts(state,row,limit=5):
    """Related scope is disclosed, never treated as proof of same identity."""
    own=members(state,row);subjects=set(row.get('objects',[]));result=[];seen=set()
    for aid,a in reversed(list(state.get('repair_attempt_ledger',{}).items())):
        if a.get('issue_id') in own or a.get('duplicate_of') or not a.get('methods'):continue
        if not subjects.intersection(a.get('issue',state.get('issues',{}).get(a.get('issue_id'),{})).get('objects',[])):continue
        key=json.dumps([a['before_sha256'],a['after_sha256'],sorted(a['event_ids'])]) if a.get('before_sha256') and a.get('after_sha256') and a.get('event_ids') else aid
        if key in seen:continue
        seen.add(key);result.append({'attempt_id':aid,'issue_id':a.get('issue_id'),
            'methods':[m.get('method','') for m in a['methods']], 'outcome':a.get('effect_status','unknown'),
            'identity':'related_scope_only_not_same_goal'})
        if len(result)>=limit:break
    return result


def retained_candidates(state,accepted_report):
    """A reject cannot trap the host on its cached, now-exhausted single card."""
    from native3d.advisor.recommendation.selection import recommendations
    from native3d.advisor.recommendation.budget import counts
    shadow=deepcopy(state)
    shadow['version']=accepted_report['verified_version']
    shadow['scene_sha256']=accepted_report.get('external_scene_sha256',shadow.get('scene_sha256'))
    shadow['priority_impacts']={r['issue_id']:{**r,'version':shadow['version']}
        for r in accepted_report.get('repair_experience',{}).get('priority_assessments',[])}
    rows=[{**r,'evidence_currency':'current'} for r in accepted_report.get('issues',[])]
    selected=recommendations(shadow,rows,lambda r:counts(shadow,r)[0],limit=1)
    return selected,shadow


def annotate(rows,context):
    ix=(context or {}).get('index',{})
    result=[]
    for row in rows:
        r=deepcopy(row);gid=goal_id(ix,r)
        if gid:r['repair_goal_id']=gid
        result.append(r)
    return result


def coalesce(rows,context,key):
    """Only an explicitly assigned existing goal shares one review position."""
    rows=annotate(rows,context);groups={}
    for row in rows:
        gid=row.get('repair_goal_id');root=budget_root((context or {}).get('index',{}),gid)
        if gid and not root:
            row['goal_identity_status']='independence_pending'
        token=('goal',root) if root else ('observation',row['issue_id'])
        groups.setdefault(token,[]).append(row)
    result=[]
    for group in groups.values():
        group.sort(key=key);best=deepcopy(group[0])
        if best.get('repair_goal_id'):
            best['goal_observation_ids']=[g['issue_id'] for g in group]
            best['goal_observations']=[{k:g.get(k) for k in ('issue_id','kind','objects','description','measurement','evidence_ids')} for g in group]
            best['evidence_ids']=sorted({e for g in group for e in g.get('evidence_ids',[])})
        result.append(best)
    return result


def add_schema(schema,rows,ctx):
    refs=[g['goal_ref'] for g in (ctx or {}).get('catalog',[])]+['new','uncertain']
    props={'candidate_index':{'type':'integer','minimum':0,'maximum':max(0,len(rows)-1)},
           'goal_ref':{'enum':refs},'budget_root_ref':{'enum':refs+['independent']},'domain':{'enum':list(DOMAINS)},
           'subjects':{'type':'array','items':{'type':'string'},'uniqueItems':True},
           'target_condition':{'type':'string','maxLength':180},
           'reason':{'type':'string','minLength':1,'maxLength':200}}
    schema['properties']['repair_goal_assignments']={'type':'array','minItems':len(rows),'maxItems':len(rows),
        'items':{'type':'object','properties':props,'required':list(props),'additionalProperties':False}}
    schema['required'].append('repair_goal_assignments')
    return schema


def apply(state,report,rows,assignments):
    if not active(state) or report.get('stale'):return
    ix=state['repair_goal_index'];warnings=[];seen=set();by_id={r['issue_id']:r for r in report.get('issues',[])}
    for a in assignments if isinstance(assignments,list) else []:
        pos=a.get('candidate_index')
        if type(pos) is not int or not 0<=pos<len(rows) or pos in seen:
            warnings.append('invalid_or_duplicate_index');continue
        seen.add(pos);row=rows[pos];iid=row['issue_id'];ref=a.get('goal_ref')
        prior=goal_id(ix,row)
        # Reuse the existing explicit continuity decision too. A model cannot
        # simultaneously declare same_problem and create a fresh attempt budget.
        rx=report.get('repair_experience',{})
        offered={(x.get('issue_id'),x.get('prior_issue_id')) for x in rx.get('continuity_candidates',[]) if isinstance(x,dict)}
        links={goal_id(ix,{'issue_id':x.get('prior_issue_id')}) for x in rx.get('issue_continuity',[])
               if isinstance(x,dict) and x.get('same_problem') is True and x.get('issue_id')==iid
               and (iid,x.get('prior_issue_id')) in offered}-{None}
        if not prior and len(links)==1:
            prior=next(iter(links));ix['issue_to_goal'][iid]=prior
        if ref=='uncertain':continue
        if prior and ref!=prior:
            warnings.append('cannot_reset_established_goal');continue
        if ref=='new':
            if a.get('domain') not in DOMAINS[:-1] or not a.get('subjects') or not a.get('target_condition','').strip():
                warnings.append('incomplete_new_goal');continue
            definition={k:deepcopy(a[k]) for k in ('domain','subjects','target_condition')}
            ref='G'+hashlib.sha256(json.dumps([ix['reference_sha256'],definition],sort_keys=True).encode()).hexdigest()[:14]
            parent=a.get('budget_root_ref','uncertain')
            if parent=='independent':definition['budget_root_ref']=ref
            elif parent in ix['goals']:
                definition['budget_root_ref']=budget_root(ix,parent) or 'uncertain'
            else:definition['budget_root_ref']='uncertain'
            ix['goals'].setdefault(ref,definition)
        if ref not in ix['goals']:warnings.append('unknown_goal');continue
        for member in [iid]+row.get('goal_observation_ids',[]):
            old=ix['issue_to_goal'].get(member)
            if old and old!=ref:warnings.append('incompatible_group_goal');continue
            ix['issue_to_goal'][member]=ref
            if member in by_id:by_id[member]['repair_goal_id']=ref
            if member in state.get('issues',{}):state['issues'][member]['repair_goal_id']=ref
    # A brand-new identity without adjudication cannot bypass the attempt cap.
    for row in rows:
        iid=row['issue_id'];gid=goal_id(ix,row)
        if gid and iid in by_id:by_id[iid]['repair_goal_id']=gid
        elif iid in by_id and by_id[iid].get('status')=='open':
            by_id[iid].update(status='needs_review',actionability='review',goal_identity_status='pending')
    report['repair_goal_status']={'protocol':PROTOCOL,'goal_count':len(ix['goals']),
        'assignment_count':len(seen),'warnings':warnings,'max_attempts':3}


VERSION = 'major_errors_only_v4'
CLASSES = ('structural_error', 'major_appearance_error', 'cosmetic_detail')
PROMPT = ''' Repair scope is major_errors_only. Report structural_error for clear
major geometry, pose, facing, missing/count/identity, shell or evidenced projection
errors; major_appearance_error for a wrong overall material/color or defining
pattern (e.g. absent blackboard equations, wrong rug color blocks, opaque glass).
Omit cosmetic_detail: finer wood grain, weathering, plaster relief, scratches,
roughness, minor color/reflection tweaks, individual formulas or stochastic leaves.
Regular versus irregular stone/brick joints, paving randomness, small chips and
surface relief are cosmetic even when implemented as mesh geometry. Do not label
them structural_error. Wrong floor material category or defining pattern identity
can be major; "stone paving should look less regular" cannot. Missing a tiny
attached accessory or slight internal prop rearrangement alone is not a major
identity/count error. Fused small props cannot be independently pose-repaired.
Judge recognizable form/function/layout/defining content, not a fixed area ratio;
Check principal hosts' relative size, tabletop extents and corner/wall junctions,
important support continuity and conspicuous missing prop groups before surface
details. Do not assume an empty corner is correct because all host IDs exist.
Report blackboard content on the blackboard, not bundled into a wall finding.
enlarged crops do not make a detail important. Never append polish to a real defect.
Unknown evidence stays review. No quota must be filled.'''

def enabled(config):
    return config.get('compact', {}).get('repair_scope') == 'major_errors_only'

def tier(row):
    return 1 if row.get('repair_class') == 'major_appearance_error' else 0

def schema(base):
    out = deepcopy(base)
    f = out['properties']['findings']['items']
    f['properties']['repair_class'] = {'enum': list(CLASSES)}
    if 'repair_class' not in f['required']: f['required'].append('repair_class')
    return out

def filter_result(result):
    out = deepcopy(result)
    out['findings'] = [f for f in out.get('findings', []) if f.get('repair_class') != 'cosmetic_detail']
    return out

def review_schema(ids):
    fields = {'candidate_id': {'enum': ids or ['none']}, 'repair_class': {'enum': list(CLASSES)},
              'repair_target': {'type': ['string', 'null'], 'maxLength': 180}}
    return {'type': 'array', 'maxItems': len(ids), 'items': {'type': 'object',
        'properties': fields, 'required': list(fields), 'additionalProperties': False}}

def adjudicate(observers, graph, *, binary=False):
    """Use existing global review, then filter BEFORE grouping or quota truncation."""
    from native3d.verifier.ranking.issue_groups import classify
    out = deepcopy(observers)
    decisions = out.get('visual_global', {}).get('repair_scope_review', [])
    counts = {}
    for d in decisions: counts[d['candidate_id']] = counts.get(d['candidate_id'], 0) + 1
    by_id = {d['candidate_id']: d for d in decisions if counts[d['candidate_id']] == 1}
    for role, result in out.items():
        kept = []
        for f in result.get('findings', []):
            cat, aspect = classify(f, graph)
            subject = 'global' if cat == 'global' else next(iter(f.get('objects', [])), '')
            key = subject + ':' + cat + (':' + aspect if cat == 'global' else '')
            decision = by_id.get(key) if role != 'visual_global' else None
            if decision:
                f['repair_class'] = decision['repair_class']
                if decision.get('repair_target'):
                    f['reference_observation'] = 'Reference/current major discrepancy'
                    f['current_observation'] = decision['repair_target']
            elif role != 'visual_global':
                # Missing/duplicated scope review is uncertainty, never permission
                # to repair an unreviewed local claim.
                f['actionability'] = 'repair' if binary else 'review'
            if f.get('repair_class') in CLASSES[:2]: kept.append(f)
        result['findings'] = kept
    return out
