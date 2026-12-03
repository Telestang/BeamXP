"""2026-11-17: Display completed pipe corrections without editing build plans."""

import copy
import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_jbeam_structures import planned, window_net

from beamxp import hand_drive_core as core
from beamxp.exhaust.pipes import PipePlans
from beamxp.jbeam_preview import ACCEPTED, UNCHANGED, from_plan, prepare
from beamxp.jbeam_preview_status import coverage_text
from beamxp.source_structure_cache import source_graph_for_config


def fixture():
    documents = window_net()
    documents['pipe'] = {
        'slotType': 'pipe',
        'nodes': [['id', 'posX', 'posY', 'posZ'], {'group': 'pipe'},
                  ['p1', 1, 0, 0], ['p2', .5, 0, .2], ['p3', -.1, 0, .3]],
        'flexbodies': [['mesh', '[group]:'], ['pipe_mesh', ['pipe']]],
        'beams': [['id1:', 'id2:'], ['p1', 'p2'], ['p2', 'p3'], ['p3', 'n1']],
    }
    modes = {'pipe_mesh': core.MODE_SKIP, 'net_mesh': core.MODE_MIRROR}
    ordinary, context = planned(documents, modes=modes, excluded_parts={'net', 'pipe'})
    context.selected_parts_cache['config']['parts'] = list(documents)
    _, (nodes, rows, _, _, _) = source_graph_for_config(core, context, 'config')
    routed, _ = planned(window_net())
    routed.positions.update(p1=(1, 0, 0), p2=(-.25, .2, .2), p3=(.1, 0, .3))
    for row in rows:
        if row.part == 'pipe' and row.section == 'nodes':
            name = row.effective['id']
            routed.edits[row.key] = dict(enumerate(routed.positions[name], 1))
            routed.before_positions[name] = nodes[name].position
    routed.visual_parts.add('pipe')
    pipe = SimpleNamespace(mesh='pipe_mesh', owner='pipe', structure=routed, errors=[])
    return context, nodes, rows, ordinary, pipe, modes


@pytest.mark.parametrize('listed', [False, True])
def test_final_pipe_and_downstream_positions_beams_and_status_are_display_only(listed):
    _, nodes, rows, ordinary, pipe, modes = fixture()
    exhaust = PipePlans([pipe], pipe.structure, None, {}) if listed else pipe
    before = copy.deepcopy((ordinary, pipe.structure))
    model = from_plan(core, nodes, rows, ordinary, [], modes=modes, exhaust_plan=exhaust)
    assert (ordinary, pipe.structure) == before
    assert model.accepted['p2'] == (-.25, .2, .2)
    assert model.accepted['n1'] == (-1, .1, .1)
    assert ('n1', 'a_target') in model.accepted_beams
    assert ('n1', 'a') in model.beams
    for mesh, names in [('pipe_mesh', {'p1', 'p2', 'p3'}), ('net_mesh', {'n1', 'n2', 'n3', 'n4'})]:
        assert model.outcomes[mesh]['status'] == 'fixed'
        assert 'pipe rerouting' in coverage_text(model, [mesh])
        drawing = model.drawing([mesh])
        assert set(drawing['names']) == names
        for original in (False, True):
            drawing = model.drawing([mesh], original=original)
            for name, point in zip(drawing['names'], drawing['points']):
                np.testing.assert_allclose(point[:3], (model.source if original else model.accepted)[name])
                np.testing.assert_allclose(point[3:], UNCHANGED if name == 'p1' else ACCEPTED)
        assert not model.drawing([mesh], visible=set())['names']
    assert model.outcomes['frame_mesh']['status'] != 'fixed'
    assert not model.proposals


@pytest.mark.parametrize('combined', [False, True])
def test_prepare_reuses_support_and_preserves_cached_plans(tmp_path, monkeypatch, combined):
    from beamxp import prepared_build, prepared_support

    context, _, _, ordinary, pipe, modes = fixture()
    context.project_dir = tmp_path
    inputs = SimpleNamespace(variant_targets={'config': core.HAND_RHD}, authored_groups={}, slot_pair_plans={},
                             object_modes=modes, structural_sources={}, node_mirror_map={}, translate_magnitudes={})
    prepared = SimpleNamespace(plan=ordinary) if combined else None
    exhaust = PipePlans([pipe], pipe.structure, prepared, {})
    support = Mock(return_value=(set(), exhaust, {}))
    monkeypatch.setattr(prepared_build, 'prepare_inputs', lambda *args: (inputs, None))
    monkeypatch.setattr(prepared_support, 'prepare_support', support)
    recipe = {'fixJbeamStructures': True, 'exhaustReroute': {'enabled': True, 'pipes': [{'mesh': 'pipe_mesh'}]}}
    before = copy.deepcopy((ordinary, pipe.structure, recipe, inputs.object_modes))
    model = prepare(core, context, recipe, 'config')
    assert model.accepted['p2'] == (-.25, .2, .2)
    assert model.accepted['n1'] == (-1, .1, .1)
    assert model.outcomes['pipe_mesh']['status'] == model.outcomes['net_mesh']['status'] == 'fixed'
    assert not any('retain their source nodes' in note for note in model.notes)
    assert (ordinary, pipe.structure, recipe, inputs.object_modes) == before
    support.assert_called_once()
    repeated = prepare(core, context, recipe, 'config')
    assert repeated.accepted == model.accepted
    if not combined:
        assert repeated is model
    pipe.structure.positions['p2'] = (-.4, .2, .2)
    changed = prepare(core, context, recipe, 'config')
    assert changed.accepted['p2'] == (-.4, .2, .2)
    assert model.accepted['p2'] == (-.25, .2, .2)


def test_failed_route_cannot_reuse_a_completed_pipe_overlay(tmp_path, monkeypatch):
    from beamxp import prepared_build, prepared_support

    context, _, _, _, pipe, modes = fixture()
    context.project_dir = tmp_path
    inputs = SimpleNamespace(variant_targets={'config': core.HAND_RHD}, authored_groups={}, slot_pair_plans={},
                             object_modes=modes, structural_sources={}, node_mirror_map={}, translate_magnitudes={})
    support = Mock(return_value=(set(), pipe, {}))
    monkeypatch.setattr(prepared_build, 'prepare_inputs', lambda *args: (inputs, None))
    monkeypatch.setattr(prepared_support, 'prepare_support', support)
    recipe = {'fixJbeamStructures': True, 'exhaustReroute': {'enabled': True, 'mesh': 'pipe_mesh'}}
    completed = prepare(core, context, recipe, 'config')
    support.side_effect = ValueError('Route failed')
    failed = prepare(core, context, recipe, 'config')
    assert failed.accepted['p2'] != completed.accepted['p2']
    assert failed.notes[0] == 'Pipe correction failed. Route failed'
    assert not any('Showing final rerouted-pipe' in note for note in failed.notes)
    assert 'pipe rerouting' not in failed.outcomes['pipe_mesh']['reason']


def test_completed_route_supersedes_provisional_visual_support():
    _, nodes, rows, ordinary, pipe, modes = fixture()
    ordinary.visual_support['net_mesh'] = {'basis': 'proposed', 'proposalIndex': 0}
    attempts = [{'meshes': ['net_mesh'], 'targets': {'n1': (-5, 0, 0)}, 'nodes': ['n1'],
                 'rows': [], 'reason': 'Rejected provisional support'}]
    model = from_plan(core, nodes, rows, ordinary, attempts, modes=modes, exhaust_plan=pipe)
    assert not model.proposals
    assert model.accepted['n1'] == (-1, .1, .1)
    assert model.outcomes['net_mesh']['status'] == 'fixed'
    assert ordinary.visual_support['net_mesh']['basis'] == 'proposed'


def test_downstream_status_requires_all_instances_to_be_covered():
    _, nodes, rows, ordinary, pipe, modes = fixture()
    other = copy.deepcopy(next(row for row in rows if row.effective.get('mesh') == 'frame_mesh'))
    other.effective['mesh'] = 'net_mesh'
    # 2026-11-17: A partial node correction must not replace an unrelated
    # instance's warning merely because the two rows share a mesh name.
    pipe.structure.decisions = []
    model = from_plan(core, nodes, [*rows, other], ordinary, [], modes=modes, exhaust_plan=pipe)
    assert model.outcomes['net_mesh']['status'] == 'separate'


@pytest.mark.parametrize('listed', [False, True])
def test_old_cached_pipe_plans_work_without_new_reporting_fields(tmp_path, monkeypatch, listed):
    from beamxp import prepared_build, prepared_support
    from beamxp.exhaust import service

    context, _, _, _, pipe, modes = fixture()
    context.project_dir = tmp_path
    del pipe.structure.visual_support
    del pipe.structure.visual_support_revision
    exhaust = PipePlans([pipe], pipe.structure, None, {}) if listed else pipe
    saved = pickle.dumps(exhaust, protocol=5)
    inputs = SimpleNamespace(variant_targets={'config': core.HAND_RHD}, authored_groups={}, slot_pair_plans={},
                             object_modes=modes, structural_sources={}, node_mirror_map={}, translate_magnitudes={})
    monkeypatch.setattr(prepared_build, 'prepare_inputs', lambda *args: (inputs, None))
    monkeypatch.setattr(prepared_support, 'prepare_support', lambda *args, **kwargs: (set(), pickle.loads(saved), {}))
    recompute = Mock(side_effect=AssertionError('The completed pipe correction must be reused'))
    monkeypatch.setattr(service, 'prepare', recompute)
    recipe = {'fixJbeamStructures': True, 'exhaustReroute': {'enabled': True, 'mesh': 'pipe_mesh'}}
    model = prepare(core, context, recipe, 'config')
    assert model.accepted['p2'] == (-.25, .2, .2)
    assert model.accepted['n1'] == (-1, .1, .1)
    assert model.outcomes['net_mesh']['status'] == model.outcomes['pipe_mesh']['status'] == 'fixed'
    assert prepare(core, context, recipe, 'config') is model
    assert pickle.dumps(exhaust, protocol=5) == saved
    recompute.assert_not_called()
