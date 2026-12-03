"""2026-11-17: Visual proximity changes reporting, never physical corrections."""

import copy
from dataclasses import replace

import numpy as np
import pytest
from test_jbeam_structures import NODE_HEADER, context_for

from beamxp import hand_drive_core as core
from beamxp.build_report import (
    format_structure_html,
    format_structure_text,
    structure_mesh_sections,
)
from beamxp.jbeam_preview import ACCEPTED, PROPOSED, from_plan
from beamxp.jbeam_preview_status import coverage_text, outcomes_for
from beamxp.jbeam_structure_assessment import visual_only_meshes
from beamxp.jbeam_structure_report import structure_concerns
from beamxp.jbeam_structures import RIDES_ON_MOVED_REASON, StructurePlan, _read_graph
from beamxp.jbeam_visual_support import assess


def fixture():
    documents = {
        'frame': {'slotType': 'main', 'nodes': [NODE_HEADER, {'group': 'support'},
                   ['a', -1, 0, 0], ['b', 1, 0, 0], ['c', 0, 1, 0]]},
        'trim': {'slotType': 'trim', 'flexbodies': [['mesh', '[group]:'], ['panel', ['support']]]},
    }
    context, selected = context_for(documents)
    positions = core.selected_node_positions_for_config(context, 'config')
    nodes, rows, *_ = _read_graph(core, context, selected, positions)
    final = {name: (p[0] + 2, *p[1:]) for name, p in positions.items()}
    plan = StructurePlan(positions=final, before_positions=positions, decisions=[
        {'meshes': ['panel'], 'status': 'visual-only', 'reason': RIDES_ON_MOVED_REASON}])
    cloud = lambda row: np.array([[-.8, 0, .1], [.6, 0, .1]])
    return context, nodes, rows, plan, cloud


def evaluate(nodes, rows, plan, cloud, transform=(1., 2.1), attempts=(), excluded=()):
    return assess(core, nodes, rows, plan, lambda mesh: transform, set(excluded), cloud, attempts)


def test_near_corrected_support_clears_only_the_reported_warning(tmp_path):
    context, nodes, rows, plan, cloud = fixture()
    before = copy.deepcopy(plan)
    bodies = {p: plan.rewrite(p, text) for p, (text, _) in context.part_body_index.items()}
    support = evaluate(nodes, rows, plan, cloud)
    assert plan == before
    evidence = support['panel']
    assert evidence['basis'] == 'accepted'
    assert evidence['instances'][0]['supportReach'] < evidence['instances'][0]['sourceReach']
    plan.visual_support = support
    assert visual_only_meshes(plan) == {'panel'}
    assert plan.decisions == before.decisions and plan.positions == before.positions and plan.edits == before.edits
    assert bodies == {p: plan.rewrite(p, text) for p, (text, _) in context.part_body_index.items()}
    outcome = outcomes_for(plan, [])['panel']
    assert outcome['status'] == 'flex-visual'
    old_attempt = {'targets': {n: (p[0] + 3, *p[1:]) for n, p in plan.before_positions.items()},
                   'meshes': ['panel'], 'nodes': ['a'], 'rows': [], 'reason': 'Old shared-node move'}
    model = from_plan(core, nodes, rows, plan, [old_attempt], modes={'panel': core.MODE_TRANSLATE})
    assert not model.proposals and not model.drawing(['panel'])['reasons']
    np.testing.assert_allclose(model.drawing(['panel'])['points'][:, 3:], [ACCEPTED]*3)
    assert '0 visual-only' in coverage_text(model)
    assert 'Selected mesh: Visual support acceptable.' in coverage_text(model, ['panel'])
    concerns = structure_concerns({'configs': {'trim': plan.report()}})
    assert not concerns['visualOnly'] and concerns['visualSupported'][0]['mesh'] == 'panel'
    [section] = structure_mesh_sections(concerns)
    assert not section['unverifiedConfigs'] and section['findings'][0]['level'] == 'info'
    for formatter in (format_structure_text, format_structure_html):
        options = {'context': {}, 'report_path': tmp_path/'report.json', 'text_path': tmp_path/'report.txt'}
        text = formatter(concerns, vehicle='test', tolerance_percent=5, trim_count=1,
                         **(options if formatter is format_structure_html else {}))
        assert 'Flexbody visual support acceptable' in text
        assert 'Original / final nearest-node reach' in text


@pytest.mark.parametrize('problem', ['far', 'missing_group', 'missing_cloud', 'nan', 'collinear', 'one_near_node',
                                   'prop', 'excluded', 'graph_error', 'physical_failure'])
def test_incomplete_or_inappropriate_support_keeps_its_warning(problem):
    _, nodes, rows, plan, cloud = fixture()
    transform, excluded = (1., 2.1), ()
    if problem == 'far':
        transform = (1., 5.)
    elif problem == 'missing_group':
        rows[-1].effective['[group]:'] = ['absent']
    elif problem == 'missing_cloud':
        cloud = lambda row: None
    elif problem == 'nan':
        cloud = lambda row: np.array([[float('nan'), 0, 0]])
    elif problem == 'collinear':
        nodes['c'].position = (0, 0, 0)
    elif problem == 'one_near_node':
        plan.positions['b'] = (100, 0, 0)
        plan.positions['c'] = (0, 100, 0)
    elif problem == 'prop':
        rows[-1].section = 'props'
    elif problem == 'excluded':
        excluded = ('trim',)
    elif problem == 'graph_error':
        plan.graph_errors = [{'missingNodes': ['bad']}]
    else:
        plan.decisions[0]['reason'] = 'Unsupported actuator frame.'
    assert not evaluate(nodes, rows, plan, cloud, transform, excluded=excluded)


def test_every_instance_passes_its_own_authored_reach():
    _, nodes, rows, plan, cloud = fixture()
    other = replace(rows[-1], index=2)
    rows.append(other)
    assert not evaluate(nodes, rows, plan, lambda row: np.array([[0, 1, .1]]) if row is other else cloud(row))


def test_coincident_nodes_cannot_supply_three_node_coverage():
    _, nodes, rows, plan, cloud = fixture()
    for name, source, target in [('d', (0., -1., 0.), (100., 0., 0.)), ('e', (0., 0., 1.), (0., 100., 0.))]:
        nodes[name] = replace(nodes['a'], position=source)
        plan.positions[name] = target
    for name in ('a', 'b', 'c'):
        plan.positions[name] = (2., 0., 0.)
    assert not evaluate(nodes, rows, plan, cloud)


def test_final_group_membership_edits_are_respected():
    _, nodes, rows, plan, cloud = fixture()
    panel = rows[-1]
    plan.edits[panel.key] = {1: ['new_support']}
    for row in rows:
        if row.section == 'nodes':
            plan.edits[row.key] = {len(row.header): {'group': ['new_support']}}
    assert evaluate(nodes, rows, plan, cloud)['panel']['basis'] == 'accepted'
    del plan.edits[rows[0].key]
    assert not evaluate(nodes, rows, plan, cloud)


def test_other_transforms_proposed_support_is_conditional_and_preserves_the_host_blocker():
    _, nodes, rows, plan, cloud = fixture()
    targets = plan.positions
    plan.positions = {}
    plan.decisions.append({'meshes': ['host'], 'status': 'visual-only', 'reason': 'Mount constraint failed.'})
    assert not evaluate(nodes, rows, plan, cloud)
    attempt = {'meshes': ['host'], 'targets': targets, 'nodes': ['a'], 'rows': [], 'reason': 'Mount constraint failed.'}
    plan.visual_support = evaluate(nodes, rows, plan, cloud, attempts=[attempt])
    assert plan.visual_support['panel']['basis'] == 'proposed'
    assert plan.visual_support['panel']['dependencies'] == ['host']
    outcomes = outcomes_for(plan, [])
    assert outcomes['host']['status'] == 'visual-only'
    assert 'pending for: host' in outcomes['panel']['reason']
    assert visual_only_meshes(plan) == {'host', 'panel'}
    concerns = structure_concerns({'configs': {'trim': plan.report()}})
    assert [v['mesh'] for v in concerns['visualOnly']] == ['host']
    rows.append(replace(rows[-1], index=2, effective={**rows[-1].effective, 'mesh': 'host'}))
    model = from_plan(core, nodes, rows, plan, [attempt], modes={'panel': core.MODE_TRANSLATE, 'host': core.MODE_MIRROR})
    assert not model.drawing(['panel'])['reasons']
    assert model.drawing(['host'])['reasons']
    physical = model.drawing(['panel'])
    for name, point in zip(physical['names'], physical['points']):
        np.testing.assert_allclose(point[:3], model.source[name])
    drawing = model.drawing(['panel'], show_proposals=True)
    for name, point in zip(drawing['names'], drawing['points']):
        np.testing.assert_allclose(point[:3], targets[name])
        np.testing.assert_allclose(point[3:], PROPOSED)
    text = coverage_text(model, ['panel'])
    assert 'pending for: host' in text and 'Visual-only transformed meshes:\nhost' in text


@pytest.mark.parametrize('problem', ['own_attempt', 'conflict', 'cycle', 'unknown_node', 'partial_attempts'])
def test_proposals_cannot_fabricate_or_override_support(problem):
    _, nodes, rows, plan, cloud = fixture()
    targets = plan.positions
    plan.positions = {}
    plan.decisions.append({'meshes': ['host'], 'status': 'visual-only', 'reason': 'Mount constraint failed.'})
    attempts = [{'meshes': ['host'], 'targets': targets}]
    if problem == 'own_attempt':
        attempts[0]['meshes'] = ['panel']
    elif problem == 'conflict':
        plan.positions['a'] = (-1, 0, 0)
    elif problem == 'cycle':
        plan.decisions[-1]['reason'] = RIDES_ON_MOVED_REASON
        host = replace(rows[-1], index=2, effective={**rows[-1].effective, 'mesh': 'host'})
        rows.append(host)
        attempts.append({'meshes': ['panel'], 'targets': targets})
    elif problem == 'unknown_node':
        targets['missing'] = (3, 3, 3)
    else:
        attempts = [{'meshes': ['host'], 'targets': {name: point}} for name, point in targets.items()]
    assert not evaluate(nodes, rows, plan, cloud, attempts=attempts)


def test_changed_configuration_does_not_reuse_another_trims_visual_assessment():
    _, nodes, rows, plan, cloud = fixture()
    supported = copy.deepcopy(plan)
    supported.visual_support = evaluate(nodes, rows, supported, cloud)
    concerns = structure_concerns({'configs': {'supported': supported.report(), 'unsupported': plan.report()}})
    assert concerns['visualOnly'][0]['configs'] == ['unsupported']
    assert concerns['visualSupported'][0]['configs'] == ['supported']
