"""2026-11-17: Diagnostic coverage follows selected bindings, not node ownership."""

import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_jbeam_structures import NODE_HEADER, context_for

from beamxp import hand_drive_core as core
from beamxp.jbeam_preview import from_plan
from beamxp.jbeam_preview_bindings import describe
from beamxp.jbeam_preview_scope import scope_to_scene
from beamxp.jbeam_preview_status import coverage_text
from beamxp.jbeam_structures import StructurePlan, _read_graph


def fixture(*, axle=False, wheel=None):
    documents = {
        'frame': {'slotType': 'main', 'nodes': [NODE_HEADER, {'group': 'body'},
            ['a', 0, 0, 0], ['b', 1, 0, 0], ['c', 0, 1, 0]],
            'flexbodies': [['mesh', '[group]:'], ['body', ['body']], ['tierod', ['live_axle']]]},
        'gauges': {'slotType': 'gauges', 'props': [
            ['func', 'mesh', 'idRef:', 'idX:', 'idY:', 'baseRotation', 'rotation', 'translation', 'min', 'max', 'offset', 'multiplier'],
            ['rpm', 'needle', 'a', 'b', 'c', {}, {'z': 1}, {}, 0, 3000, 0, 1]]},
    }
    if axle:
        documents['axle'] = {'slotType': 'axle', 'nodes': [NODE_HEADER, {'group': 'live_axle'},
            ['t1', -1, 0, 0], ['t2', -1, 1, 0], ['t3', -1, 0, 1]]}
    if wheel is not None:
        documents['frame']['pressureWheels'] = [['name', 'node1:', 'node2:'],
            ['wheel', 'a', 'b', {'numRays': 10, 'radius': .5, 'pressurePSI': 30,
                                'group': ['tyre'], 'hubGroup': ['rim'], 'hubcapGroup': ['cap'], **wheel}]]
        documents['frame']['flexbodies'] += [[name, [name]] for name in ('tyre', 'rim', 'cap')]
    context, selected = context_for(documents)
    positions = core.selected_node_positions_for_config(context, 'config')
    nodes, rows, *_ = _read_graph(core, context, selected, positions)
    plan = StructurePlan(before_positions=positions)
    return context, nodes, rows, plan


def test_props_referencing_another_part_and_unchanged_flexbodies_have_support():
    context, nodes, rows, plan = fixture()
    before = copy.deepcopy(plan)
    bodies = {part: plan.rewrite(part, source) for part, (source, _) in context.part_body_index.items()}
    model = from_plan(core, nodes, rows, plan, [], modes={'needle': core.MODE_TRANSLATE})
    assert model.outcomes['needle']['status'] == 'jbeam-bound'
    assert model.outcomes['body']['status'] == 'jbeam-bound'
    assert model.bindings['needle'] == {'a', 'b', 'c'}
    assert 'valid three-node' in coverage_text(model, ['needle'])
    assert '2 JBeam-bound' in coverage_text(model, ['needle', 'body'])
    assert plan == before
    assert bodies == {part: plan.rewrite(part, source) for part, (source, _) in context.part_body_index.items()}


@pytest.mark.parametrize('axle', [False, True])
def test_tie_rod_is_supported_only_when_its_axle_is_fitted(axle):
    _, nodes, rows, plan = fixture(axle=axle)
    model = from_plan(core, nodes, rows, plan, [])
    assert model.outcomes['tierod']['status'] == ('jbeam-bound' if axle else 'jbeam-inactive')
    text = coverage_text(model, ['tierod'])
    assert ('JBeam support present' if axle else 'Not active in this configuration') in text
    assert not model.proposals


@pytest.mark.parametrize('problem', ['missing', 'collinear', 'unsupported', 'final_collinear', 'bad_group'])
def test_unresolved_bindings_are_not_promoted(problem):
    _, nodes, rows, plan = fixture()
    mesh = 'needle'
    if problem == 'missing':
        rows[-1].effective['idRef:'] = 'absent'
    elif problem == 'collinear':
        nodes['c'].position = (2, 0, 0)
    elif problem == 'unsupported':
        rows[-1].effective['translationOffset'] = {}
    elif problem == 'final_collinear':
        plan.positions['c'] = (2, 0, 0)
    else:
        mesh = 'body'
        next(row for row in rows if row.effective.get('mesh') == mesh).effective['[group]:'] = ['$unknown']
    result, _ = describe(core, nodes, rows, plan)
    assert result[mesh]['status'] == 'jbeam-unresolved'


def test_final_group_membership_and_row_edits_are_used():
    _, nodes, rows, plan = fixture()
    for row in rows:
        if row.section == 'nodes':
            plan.edits[row.key] = {len(row.header): {'group': ['replacement']}}
        if row.effective.get('mesh') == 'body':
            plan.edits[row.key] = {1: ['replacement']}
    result, _ = describe(core, nodes, rows, plan)
    assert result['body']['status'] == 'jbeam-bound'
    assert '3 JBeam' in result['body']['reason']


def test_converted_overlay_follows_rebound_groups_and_prop_frames():
    _, nodes, rows, plan = fixture(axle=True)
    for row in rows:
        if row.effective.get('mesh') == 'body':
            plan.edits[row.key] = {1: ['live_axle']}
        elif row.effective.get('mesh') == 'needle':
            plan.edits[row.key] = {2: 't1', 3: 't2', 4: 't3'}
        elif row.section == 'nodes' and row.effective.get('id') == 't3':
            plan.edits[row.key] = {len(row.header): {'group': 'separate'}}
    model = from_plan(core, nodes, rows, plan, [], modes={'body': core.MODE_TRANSLATE, 'needle': core.MODE_TRANSLATE})
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    scene = SimpleNamespace(verts_stock=vertices, verts_converted=vertices, triangles=np.array([[0, 1, 2]]),
                            groups={name: [(0, 1, 0, 3)] for name in ('body', 'needle')})
    for preview in (model, scope_to_scene(model, scene)):
        assert set(preview.drawing(['body'])['names']) == {'t1', 't2'}
        assert set(preview.drawing(['needle'])['names']) == {'t1', 't2', 't3'}
        assert set(preview.drawing(['body'], original=True)['names']) == {'a', 'b', 'c'}
        assert set(preview.drawing(['needle'], original=True)['names']) == {'a', 'b', 'c'}


@pytest.mark.parametrize('status', ['visual-only', 'separate', 'existing', 'prop-visual'])
def test_binding_presence_never_overrides_an_existing_assessment(status):
    _, nodes, rows, plan = fixture()
    plan.decisions = [{'meshes': ['needle'], 'status': status, 'reason': 'Original result'}]
    model = from_plan(core, nodes, rows, plan, [])
    assert model.outcomes['needle']['status'] == status
    assert model.outcomes['needle']['reason'] == 'Original result'


@pytest.mark.parametrize('setting,tyre,rim,cap', [
    ({}, 'generated', 'generated', 'inactive'),
    ({'hasTire': False}, 'inactive', 'generated', 'inactive'),
    ({'pressurePSI': None}, 'inactive', 'generated', 'inactive'),
    ({'enableHubcaps': True}, 'generated', 'generated', 'generated'),
    ({'enableHubcaps': True, 'numRays': 9}, 'generated', 'generated', 'inactive'),
    ({'numRays': 0}, 'inactive', 'inactive', 'inactive'),
    ({'numRays': '$unknown'}, 'unresolved', 'unresolved', 'unresolved'),
    ({'radius': '$unknown'}, 'unresolved', 'unresolved', 'unresolved'),
])
def test_engine_generated_wheel_groups_follow_enable_conditions(setting, tyre, rim, cap):
    _, nodes, rows, plan = fixture(wheel=setting)
    result, _ = describe(core, nodes, rows, plan)
    for mesh, status in [('tyre', tyre), ('rim', rim), ('cap', cap)]:
        assert result[mesh]['status'] == 'jbeam-' + status


def test_invalid_wheel_axis_cannot_supply_procedural_support():
    _, nodes, rows, plan = fixture(wheel={})
    nodes['b'].position = nodes['a'].position
    result, _ = describe(core, nodes, rows, plan)
    assert result['tyre']['status'] == 'jbeam-unresolved'


def test_conditional_mesh_names_inherit_the_declared_binding():
    _, nodes, rows, plan = fixture()
    row = next(row for row in rows if row.effective.get('mesh') == 'body')
    row.effective['mesh'] = "$=round(random()) == 0 and 'panel' or 'storage'"
    model = from_plan(core, nodes, rows, plan, [])
    assert model.outcomes['panel']['status'] == model.outcomes['storage']['status'] == 'jbeam-bound'
    assert model.bindings['panel'] == model.bindings['storage'] == {'a', 'b', 'c'}


def test_every_active_instance_must_have_a_resolvable_binding():
    _, nodes, rows, plan = fixture()
    prop = rows[-1]
    rows.append(replace(prop, index=2, effective={**prop.effective, 'idRef:': 'missing'}))
    result, _ = describe(core, nodes, rows, plan)
    assert result['needle']['status'] == 'jbeam-unresolved'


def test_empty_optional_instance_does_not_hide_a_fitted_instance():
    _, nodes, rows, plan = fixture()
    row = next(row for row in rows if row.effective.get('mesh') == 'body')
    rows.append(replace(row, index=99, effective={**row.effective, '[group]:': ['unfitted_variant']}))
    result, _ = describe(core, nodes, rows, plan)
    assert result['body']['status'] == 'jbeam-bound'


def test_optional_prop_mounting_requires_a_literal_missing_link_to_be_inactive():
    _, nodes, rows, plan = fixture()
    fitted = rows[-1]
    optional = {**fitted.effective, 'optional': True, 'idRef:': 'other_mount'}
    rows[-1] = replace(fitted, effective=optional)
    result, _ = describe(core, nodes, rows, plan)
    assert result['needle']['status'] == 'jbeam-inactive'
    rows.append(fitted)
    result, _ = describe(core, nodes, rows, plan)
    assert result['needle']['status'] == 'jbeam-bound'
    for ref in ('$unknown', 'b'):
        optional['idRef:'] = ref
        result, _ = describe(core, nodes, rows, plan)
        assert result['needle']['status'] == 'jbeam-unresolved'


def test_break_group_is_not_procedural_node_support():
    _, nodes, rows, plan = fixture(wheel={'hubcapBreakGroup': ['cap']})
    result, _ = describe(core, nodes, rows, plan)
    assert result['cap']['status'] == 'jbeam-inactive'


def test_incomplete_graph_stays_unassessed():
    _, nodes, rows, plan = fixture()
    plan.graph_errors = [{'parts': ['unknown']}]
    assert describe(core, nodes, rows, plan) == ({}, {})
