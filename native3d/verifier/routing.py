"""Scoped verification. Partial evidence never enters the full-review ledger."""
from copy import deepcopy
from pathlib import Path
import re

from native3d.runtime.chain_plan import Decision, InvalidRoute, require, route_record, compile_steps, suggest, publish
from native3d.runtime.storage import locked, read, write, digest

FULL = ('geometry3d','physics','semantic','visual')
CHECKS = FULL + ('collision','floating')
PAPER_CHECKS = dict(visual_check='visual', check_collision='collision',
                    check_floating='floating', check_semantic='semantic')
TYPES = ('initial','appearance','contact','layout','final')
PROMPT = """[Core Objective & Principles]
Choose checks once for this run. Preserve complete initial and final coverage.
Include visual for appearance, physics for contact, geometry3d and semantic for
spatial changes. Retain extra modules when a change has wider consequences.
[Format & Explicit Prohibitions]
Return a JSON object mapping each supplied phase to a non-empty list of allowed
checks. Physics includes collision and floating. Do not issue tools or edit the scene.
[Examples]
An isolated appearance change can use {"appearance":["visual"]}. Contact with a
changed support can use {"contact":["physics","semantic"]}."""


def enabled(cfg):
    return bool(cfg.get('expert_chains',{}).get('verifier',{}).get('enabled'))


def normalize(values):
    if isinstance(values,(list,tuple)) and all(isinstance(v,str) for v in values):
        values = [PAPER_CHECKS.get(v,v) for v in values]
    if not isinstance(values,(list,tuple)) or not values or any(v not in CHECKS for v in values):
        raise InvalidRoute('Invalid requested checks')
    checks = set(values)
    if {'collision','floating'} <= checks:
        checks.add('physics')
    if 'physics' in checks:
        checks.difference_update(('collision','floating'))
    return [c for c in CHECKS if c in checks]


def phases(events,has_baseline):
    if not has_baseline:
        return ['initial']
    changes = set()
    for event in events:
        text = str(event.get('intent') or event.get('action') or '').lower()
        hits = {k for k,pattern in (
            ('appearance',r'material|texture|color|light|材质|颜色|光照'),
            ('contact',r'collision|support|float|contact|接触|悬空|碰撞'),
            ('layout',r'rotate|move|size|layout|place|scale|旋转|大小|移动|布局'))
                if re.search(pattern,text)}
        if not hits:
            return ['final']
        changes.update(hits)
    return sorted(changes) or ['final']


def begin(root,config,checks):
    """Start in parallel with scene ingest. Persist the once-only reservation first."""
    cfg = config['expert_chains']['verifier']
    if config['verification'].get('pipeline')!='parallel_v1':
        raise InvalidRoute('Scoped verifier requires parallel_v1')
    if checks is not None or cfg.get('checks') is not None:
        requested = normalize(checks if checks is not None else cfg['checks'])
        return lambda events,baseline: (requested,'explicit',{})
    mode = require(cfg.get('selection','recommended'),('recommended','explicit','auto'),'selection')
    if mode!='auto':
        return lambda events,baseline: (list(FULL),'recommended',{})
    folder = Path(root)/'verifications'/'scope_policy'
    path = folder/'policy.json'
    def prepare():
        # A late table is eligible for *later* snapshots only. The current route is immutable.
        try:
            raw=suggest(config['verification'].get('api',{}),'verifier_plan',PROMPT,
                        dict(phases=list(TYPES),allowed=list(CHECKS)),[],folder/'api')
            table={k:normalize(raw[k]) for k in TYPES}
            for k,minimum in dict(initial=FULL,final=FULL,appearance=['visual'],
                                  contact=['physics'],layout=['geometry3d','semantic']).items():
                if not set(minimum)<=set(table[k]):
                    raise InvalidRoute('Incomplete coverage')
            policy=dict(status='model',table=table)
        except Exception as exc:
            policy=dict(status='recommended_fallback',error=type(exc).__name__)
        write(path,policy)
        return policy

    with locked(folder/'policy.lock'):
        future=None
        if not path.exists():
            write(path,dict(status='reserved'))
            future=Decision(prepare)

    def select(events,baseline):
        policy,diag=(future.consume(cfg.get('wait_seconds',0)) if future else (read(path,{}),{}))
        if not policy or policy.get('status')=='reserved':
            policy=dict(status='recommended_fallback')
        kinds = phases(events,baseline)
        table = policy.get('table',{})
        requested = normalize([v for k in kinds for v in table.get(k,FULL)])
        return requested,policy.get('status','recommended_fallback'),dict(phases=kinds,policy=str(path),decision=diag)
    return select


def compile_scope(checks, graph, targets=(), source='explicit', detail=None):
    checks = normalize(checks)
    support_relations = {'on','on_top_of','supported_by','inside','hang','mounted_on','against','hangs_on','hangs_from'}
    support = any(str(e.get('relation','')).lower().replace(' ','_') in support_relations
                  for e in graph.get('relations',[]) if isinstance(e,dict))
    dependencies = dict(mesh=(),collision=('mesh',),floating=('contact','stability'),
                        contact=('mesh',),stability=('mesh',),physics=('collision','floating'),
                        semantic=('contact',) if support else ('mesh',),geometry3d=('reference3d',),
                        visual=('render','visual_roles'),reference3d=(),render=(),visual_roles=())
    steps = compile_steps(checks,dependencies)
    coarse = [k for k in FULL if k in checks or
              (k=='physics' and set(checks).intersection(('collision','floating')))]
    facts = dict(version=1,collision='collision' in steps,support='contact' in steps,
                 stability='stability' in steps,targets=sorted(set(targets)))
    if support and 'semantic' in checks:
        facts['contact_pairs'] = [[e['subject'],e['target']] for e in graph.get('relations',[])
             if e.get('relation') in ('on','on_top_of','supported_by')]
    route = route_record('verifier',source,dict(checks=checks),
                         dict(modules=coarse,steps=steps,facts=facts,diagnostic=set(checks)!=set(FULL)))
    route['bricks'] = [name for name,step in PAPER_CHECKS.items() if step in steps]
    route['decision']=detail or {}
    route['skipped'] = [x for x in dependencies if x not in steps]
    return route


def diagnostic(task,numeric,*,visual=None,failures=(),modules=None,render=None):
    scope = task['verification_route']
    folder = Path(task['folder'])
    targets = set(scope['resolved']['facts']['targets'])
    branches = deepcopy(numeric)
    evidence = []
    if visual is not None:
        branches['visual'] = dict(status='partial' if failures else 'completed',issues=visual)
        evidence.append(dict(evidence_id='visual_current',path=render['path']))
    limitations = ['Diagnostic subset only. Full assessment, previous issues and repair history are unchanged.',*failures]
    findings = []
    from native3d.specialists import Finding
    for name,row in branches.items():
        row['issues'] = [r for r in row.get('issues',[]) if not targets or targets.intersection(r.get('objects',()))]
        for r in row['issues']:
            allowed = {k:v for k,v in r.items() if k in Finding.model_fields}
            allowed.setdefault('description', r.get('summary') or r.get('kind') or name)
            allowed['actionability']='diagnostic'
            allowed['status']='needs_review'
            findings.append(allowed)
        limitations.extend(row.get('limitations',[]))
    bad = [name for name in scope['resolved']['modules'] if branches.get(name,{}).get('status')!='completed']
    scope['executed'] = [dict(module=k,status=v.get('status')) for k,v in branches.items()]
    scope['consumed'] = list(modules or {})
    publish(folder,scope)
    report = dict(status='partial' if bad else 'completed',execution_status='partial' if bad else 'completed',
                  coverage_status='partial',scene_quality='undetermined',issues=findings,
                  summary='Scoped diagnostic: '+', '.join(scope['requested']['checks']),
                  branches=branches,evidence=evidence,limitations=limitations,usage=dict(modules=modules or {}),
                  coverage=dict(expert_chain=scope,unavailable=bad))
    write(folder/'fixed_report.json',report)
    return report


def commit(service, paths, report, task, folder):
    with locked(paths.lock):
        state = service._load(paths)
        report['diagnostic'] = True
        report['coverage_status'] = 'partial'
        report['stale'] = (state['version']!=report['verified_version'] or
                           digest(paths.scene)!=state['scene_sha256'])
        report['diagnostic_path'] = str(folder/'report.json')
        write(folder/'report.json',report)
        return service._card(paths,state,ok=report['status']=='completed' and not report['stale'],
                             report=report,artifacts=[])
