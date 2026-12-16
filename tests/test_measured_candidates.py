"""Regression coverage for the measured verification path. No models or external assets."""
import itertools
import numpy as np

from native3d.fixed_geometry import inspect_components, component_summary
from native3d.measured_candidates import prepare_relations, refresh_measured
from native3d.quality_candidates import Candidates
from native3d import report_groups


def box(name, center, size, angle=0):
    vertices = np.array(list(itertools.product((-.5, .5), repeat=3))) * size
    c, s = np.cos(angle), np.sin(angle)
    vertices = vertices @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) + center
    faces = np.array([(0, 4, 6), (0, 2, 3), (0, 4, 5), (1, 5, 7)])
    return name, vertices, faces


def fixture():
    return [box('base', (0, 0, 0), (1, 1, 1)), box('trim', (0, -.502, 0), (.8, .002, .6)),
            box('left', (-.7, 0, .69), (.52, .9, .016), .64),
            box('right', (.7, 0, .69), (.52, .9, .016), -.64)]


def item(iid, kind, ids, **measurement):
    return dict(issue_id=iid, kind=kind, objects=ids, severity='major', status='open',
                actionability='review', description='Observation '+iid, measurement=measurement)


def gap_issue(check):
    r = item('component:unit', 'component_geometry', ['unit'], **component_summary(check))
    return dict(r, family='appearance_geometry', subtype='structure')


def run(raw, backlog=None):
    api = Candidates(['unit', 'a', 'b'], backlog or [], autonomous=True)
    pk, audit, res = api.candidate_pool(raw, 3, 6)
    report_groups.source_provenance(pk+res, raw)
    return pk, audit['_dedup'], res, api.packet(pk, [])


def direction(target='b'):
    return item('orient'+target, 'semantic_relation', [target, 'a'],
                subject='a', relation='faces', target=target, threshold_deg=60., facing_angle_deg=68.)


def test_floating_components_have_one_owner_and_two_witnesses():
    check = inspect_components(fixture())
    assert check['state'] == 'separated'
    summary = component_summary(check)
    assert summary['detached_count'] == 2 and summary['component_gap_lower_bound_m'] > .03
    rows, _, _, packet = run({'geometry3d': [gap_issue(check)]})
    assert len(rows) == 1 and rows[0]['subtype'] == 'structure'
    groups = packet[0]['facets'][-1]['measurement']['detached_groups']
    assert {n for g in groups for n in g['members']} == {'left', 'right'}


def test_tilted_plate_with_overlapping_bounds():
    meshes = [box('a', (0, 0, 0), (1, .8, .01), .75),
              box('b', (-.11, 0, .12), (1, .8, .01), .75)]
    assert component_summary(inspect_components(meshes))['component_gap_lower_bound_m'] > .1


def test_contact_chain_and_connectors_are_not_detachment():
    chain = [box(str(i), (i, 0, 0), (1, .8, .5)) for i in range(3)]
    assert component_summary(inspect_components(chain)) is None
    assert component_summary(inspect_components(chain, connectors=['1'])) is None
    assert component_summary(inspect_components(chain[::2]))['detached_count'] == 1
    assert inspect_components(chain * 90)['state'] == 'budget_limited'
    assert inspect_components(chain[:1])['state'] == 'single_mesh'


def test_evidence_tracks_the_current_snapshot():
    one = inspect_components(fixture()[:-1])
    old, _, _, _ = run({'geometry3d': [gap_issue(inspect_components(fixture()))]})
    old[0].update(severity_score=68, priority_score=68)
    backlog, audit = refresh_measured(old, {'unit': one}, [])
    assert audit[0]['state'] == 'remeasured'
    pk, _, _, packet = run({'geometry3d': [gap_issue(one)]}, backlog)
    assert len(pk) == 1 and pk[0]['structure_check']['detached_count'] == 1
    assert 'right' not in str(packet)
    for status in ['unmeasured', 'single_mesh', 'inconclusive', 'near']:
        unresolved, hist = refresh_measured(old, {'unit': {'state': status, 'core':'base',
            'verified_near': ['base','left']}}, [])
        assert hist[0]['state'] == 'unverified' and unresolved
        assert not run({}, unresolved)[0]
    refreshed, audit = refresh_measured(old, {'unit': dict(state='near', core='base',
                                             verified_near=['base','left','right'])}, [])
    assert not refreshed and audit[0]['state'] == 'verified_near'


def test_relation_owner_and_repeated_targets_are_preserved():
    raw = {'semantic': [direction(), direction('c')]}
    pk, _, _, packet = run(raw)
    assert pk[0]['objects'] == ['a'] and pk[0]['context_objects'] == ['b', 'c']
    assert len(pk) == 1 and pk[0]['subtype'] == 'orientation'
    assert len(packet[0]['facets'][0]['measurement']['relation_checks']) == 2
    satisfied = [dict(subject='a', target=t, measurement={'relation':'faces'}, satisfied=True) for t in ('b','c')]
    assert not refresh_measured(pk, {}, satisfied)[0]
    assert refresh_measured(pk, {}, satisfied[:1])[0]
    assert raw['semantic'][0]['objects'] == ['b','a']


def test_corroborated_gap_not_counted_twice():
    m = dict(subject='a', target='b', relation='on', gap_m=.08)
    semantic = item('s', 'semantic_relation', ['a','b'], **m)
    physical = item('p', 'physics_support_gap', ['a','b'], **m)
    stability = dict(physical, issue_id='stability', kind='physics_support_stability')
    raw = {'physics':[physical, stability], 'semantic':[semantic]}
    assert prepare_relations(raw)['physics'] == [stability]
    pk, _, _, _ = run({'physics':[physical], 'semantic':[semantic]})
    assert len(pk) == 1 and set(pk[0]['source_issue_ids']) == {'s','p'}
    assert pk[0]['report_source_modules'] == ['physics','semantic']
    physical['measurement']['gap_m'] = .04
    assert len(prepare_relations(raw)['physics']) == 2


def test_preselection_is_bounded_and_does_not_override_global_review():
    pool = [dict(item('p'+str(i),'physics_penetration',[str(i)],status='confirmed',
                      penetration_lower_bound_m=.05), family='collision') for i in range(12)]
    raw = {'physics':pool,'geometry3d':[gap_issue(inspect_components(fixture()))], 'semantic':[direction()]}
    pk, audit, reserve, packet = run(raw)
    assert len(pk)==len(packet)==12 and len(reserve)==2
    assert {s['reason'] for s in audit['coverage_swaps']} == {'semantic','internal_structure'}
    assert not any('global_decision' in row for row in pk)
    assert all(i['subtype']=='collision' for i in reserve)
    for x in pool: x['clear_error']=True
    assert not run(raw)[1]['coverage_swaps']


def test_identity_uncertain_or_shared_scope_cannot_force_review():
    for key, value in [('identity_uncertain',True),('measurement_scope','whole_host_centres')]:
        s = direction()
        s['measurement'][key] = value
        pool = [item(str(i), 'visual_pose', [str(i)], current_impact_score=74) for i in range(12)]
        _, audit, _, _ = run({'semantic':[s], 'visual_region_1':pool})
        assert not audit['coverage_swaps']


def test_wall_angle_uses_only_pinned_estimates_and_reliable_matching_geometry(tmp_path):
    import hashlib
    import json
    from native3d.measured_candidates import add_wall_cues

    path = tmp_path / 'reference.json'
    path.write_text(json.dumps(dict(frame_convention='camera0_zup',
                                   layout={'a':dict(yaw_deg=135), 'wall':dict(yaw_deg=-45)})))
    source = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    edge = dict(subject='a', relation='against', target='wall', confidence=.9)
    task = dict(target_graph=dict(relations=[edge]), external_scene=dict(reference_hypothesis=source))
    plane = dict(normal=[0,1,0], p95_residual=.01)
    probe = dict(assets=dict(a=dict(front_world=[1,0,0], front_evidence='manual'),
                             wall=dict(structural_role='wall', target_status='matched', plane=plane)))

    def measure():
        row = direction()
        add_wall_cues(dict(issues=[row]), task, probe)
        check = row['measurement']
        assert check['threshold_deg'] == 60 and check['facing_angle_deg'] == 68
        return check.get('wall_axis_comparison')

    assert measure()['reference_estimate_deg'] == 0 and measure()['current_mesh_deg'] == 90
    plane['p95_residual'] = .09
    assert measure() is None
    plane['p95_residual'] = .01
    edge['confidence'] = .25
    assert measure() is None
    edge['confidence'] = .95
    path.write_bytes(path.read_bytes() + b' ')
    assert measure() is None


def test_compact_receipt_reports_actual_advice_status_without_changing_rank():
    from native3d.verifier_wire import receipt

    methods = [{'status': 'proposed', 'mechanism': 'test local support'},
               {'status': 'proposed', 'plan_status': 'deferred'}, {}]
    rows = [dict(issue_id=str(i), recommended_method=m) for i, m in enumerate(methods)]
    result = dict(report=dict(compact_verifier=dict(recommendations=rows, learning={})))
    card = receipt(result, dict(full_receipt_artifact_id='A', full_receipt_path='report.json'))
    assert [(r[0],r[6]) for r in card['top']] == [('0','proposed'), ('1','deferred'), ('2','unavailable')]
