"""2026-11-14: Rejected proposals are inspectable without changing build decisions."""

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_jbeam_structures import planned, window_net

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.jbeam_preview import JbeamPreviewMixin
from beamxp.hand_drive_ui.workflow_tasks import Request
from beamxp.jbeam_preview import ACCEPTED, REJECTED, StructurePreview, from_plan
from beamxp.jbeam_structure_diagnostics import collect, reject
from beamxp.source_structure_cache import source_graph_for_config


def rejected_model():
    docs = window_net()
    docs['frame']['nodes'] = [row for row in docs['frame']['nodes'] if not isinstance(row, list) or row[0] != 'a_target']
    with collect() as attempts:
        plan, context = planned(docs)
    _, (nodes, rows, _, _, _) = source_graph_for_config(core, context, 'config')
    return from_plan(core, nodes, rows, plan, attempts), plan, attempts, docs


def test_rejection_retains_target_and_precise_mount_evidence():
    model, plan, attempts, docs = rejected_model()
    ordinary, context = planned(docs)
    assert plan.positions == ordinary.positions == {}
    assert plan.edits == ordinary.edits
    assert plan.decisions == ordinary.decisions
    assert attempts
    assert model.proposals[0]['targets']['n1'] == (-1, .1, .1)
    assert set(model.proposals[0]['nodes']) == {'a', 'n1'}
    assert plan.rewrite('net', context.part_body_index['net'][0]) == context.part_body_index['net'][0]


def test_rejected_move_preserves_exported_nodes_and_beams_until_proposals_are_requested():
    model, *_ = rejected_model()
    before = model.drawing(['net_mesh'], original=True)
    converted = model.drawing(['net_mesh'])
    after = model.drawing(['net_mesh'], show_proposals=True)
    assert before['reasons'] == after['reasons']
    np.testing.assert_array_equal(before['points'], converted['points'])
    np.testing.assert_array_equal(before['lines'], converted['lines'])
    assert not np.array_equal(converted['lines'], after['lines'])
    for drawing, expected_x in [(before, 1), (converted, 1), (after, -1)]:
        index = drawing['names'].index('n1')
        assert drawing['points'][index, 0] == expected_x
        np.testing.assert_allclose(drawing['points'][index, 3:], REJECTED)
    assert all(n not in after['reasons'] for n in ['n2', 'n3', 'n4'])


def test_accepted_structure_uses_rewritten_beam_endpoints():
    with collect() as attempts:
        plan, context = planned(window_net())
    _, (nodes, rows, _, _, _) = source_graph_for_config(core, context, 'config')
    model = from_plan(core, nodes, rows, plan, attempts)
    assert not model.proposals
    assert ('n1', 'a_target') in model.accepted_beams
    assert ('n1', 'a') in model.beams
    drawn = model.drawing(['net_mesh'])
    np.testing.assert_allclose(drawn['points'][drawn['names'].index('n1'), 3:], ACCEPTED)


def test_disabled_fixes_draw_source_positions_but_can_inspect_the_plan(tmp_path, monkeypatch):
    from test_jbeam_structures import context_for

    from beamxp import jbeam_preview, prepared_build, prepared_support

    context, selected = context_for(window_net())
    selected['parts'] = ['frame', 'net']
    context.project_dir = tmp_path
    inputs = SimpleNamespace(variant_targets={'config': core.HAND_RHD}, authored_groups={}, slot_pair_plans={},
                             object_modes={'net_mesh': core.MODE_MIRROR}, structural_sources={},
                             node_mirror_map={}, translate_magnitudes={})
    monkeypatch.setattr(prepared_build, 'prepare_inputs', lambda *args: (inputs, None))
    monkeypatch.setattr(prepared_support, 'prepare_support', lambda *args, **kwargs: (set(), None, {}))
    for enabled in (False, True, False):
        model = jbeam_preview.prepare(core, context, {'fixJbeamStructures': enabled}, 'config')
        built = model.drawing(['net_mesh'])
        diagnostic = model.drawing(['net_mesh'], show_proposals=True)
        assert built['points'][built['names'].index('n1'), 0] == (-1 if enabled else 1)
        assert diagnostic['points'][diagnostic['names'].index('n1'), 0] == -1
        if not enabled:
            np.testing.assert_array_equal(built['lines'], model.drawing(['net_mesh'], original=True)['lines'])


def test_collector_is_thread_local_and_does_not_change_plain_reasons():
    with collect():
        reason = reject('blocked', nodes=['a'])
        assert reason.nodes == ('a',)
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert type(pool.submit(reject, 'blocked').result()) is str
    assert type(reject('blocked', nodes=['a'])) is str


def test_cancelled_diagnostic_stops_candidate_work():
    def cancelled():
        raise CancelledError()
    with collect(cancelled), pytest.raises(CancelledError):
        planned(window_net())


def test_shared_binding_records_conflicting_nodes():
    docs = window_net()
    docs['net']['flexbodies'].append(['stationary_cover', ['net']])
    with collect() as attempts:
        plan, _context = planned(docs)
    assert not plan.positions
    assert any(set(a['nodes']) == {'n1', 'n2', 'n3', 'n4'} for a in attempts)


def test_conflicting_proposals_remain_visible_at_both_destinations():
    source = {'a': (1, 0, 1), 'anchor': (0, 0, 0)}
    proposals = [{'targets': {'a': (x, 0, 1)}, 'nodes': ['a'], 'reason': 'conflict', 'meshes': [mesh]}
                 for x, mesh in [(-1, 'one'), (-2, 'two')]]
    model = StructurePreview(source, source, [('a', 'anchor')], [('a', 'anchor')],
                             {'one': {'a'}, 'two': {'a'}}, proposals)
    built = model.drawing()
    assert built['names'] == ['a']
    np.testing.assert_allclose(built['points'][0, :3], source['a'])
    assert 'different positions' in built['reasons']['a']
    drawn = model.drawing(show_proposals=True)
    assert set(drawn['points'][[i for i, n in enumerate(drawn['names']) if n == 'a'], 0]) == {-1, -2}
    assert 'different positions' in drawn['reasons']['a']
    assert 'different positions' not in model.drawing(['one'])['reasons']['a']


@pytest.mark.parametrize('outdated', ['request', 'revision', 'context', 'hidden'])
def test_late_completion_cannot_replace_current_structure(outdated):
    viewer = SimpleNamespace(show_structures=True, set_structure_preview=Mock())
    context = object()
    request = Request((id(context), 'latest'))
    future = Future()
    future.set_result(object())
    request.future = future
    app = SimpleNamespace(context=context, viewer=viewer, _mesh_scene_snapshot=lambda: 'latest',
                          _workflow_requests={'jbeam_preview_done': request})
    if outdated == 'request':
        app._workflow_requests.clear()
    elif outdated == 'revision':
        request.key = (id(context), 'old')
    elif outdated == 'context':
        app.context = object()
    else:
        viewer.show_structures = False
    JbeamPreviewMixin._handle_jbeam_preview_done(app, (request, future))
    viewer.set_structure_preview.assert_not_called()


def test_unchanged_mesh_refresh_does_not_cancel_pending_structure():
    context = object()
    request = Request((id(context), 'same'))
    app = SimpleNamespace(context=context, viewer=SimpleNamespace(show_structures=True, _structure_snapshot=None,
                          set_structure_preview=Mock()), _workflow_requests={'jbeam_preview_done': request},
                          _mesh_scene_snapshot=lambda: 'same', _cancel_jbeam_preview=Mock())
    JbeamPreviewMixin._invalidate_jbeam_preview(app)
    app._cancel_jbeam_preview.assert_not_called()
    app.viewer.set_structure_preview.assert_not_called()


def test_changed_revision_clears_stale_overlay_before_new_mesh_is_ready():
    app = SimpleNamespace(context=object(), viewer=SimpleNamespace(show_structures=True, _structure_snapshot='old',
                          set_structure_preview=Mock()), _workflow_requests={},
                          _mesh_scene_snapshot=lambda: 'new', _cancel_jbeam_preview=Mock())
    JbeamPreviewMixin._invalidate_jbeam_preview(app)
    app._cancel_jbeam_preview.assert_called_once()
    app.viewer.set_structure_preview.assert_called_once_with(None, 'Updating JBeam overlay…', state='working')


@pytest.mark.parametrize('failure', [False, True])
def test_current_completion_reports_ready_or_failed(failure):
    context, model = object(), object()
    request = Request((id(context), 'latest'))
    future = request.future = Future()
    if failure:
        future.set_exception(ValueError('invalid reference frame'))
    else:
        future.set_result(model)
    viewer = SimpleNamespace(show_structures=True, set_structure_preview=Mock())
    app = SimpleNamespace(context=context, viewer=viewer, _mesh_scene_snapshot=lambda: 'latest',
                          _workflow_requests={'jbeam_preview_done': request})
    JbeamPreviewMixin._handle_jbeam_preview_done(app, (request, future))
    if failure:
        viewer.set_structure_preview.assert_called_once_with(
            None, 'JBeam preview failed: invalid reference frame', state='failed')
        assert not hasattr(viewer, '_structure_snapshot')
    else:
        viewer.set_structure_preview.assert_called_once_with(model)
        assert viewer._structure_snapshot == 'latest'


def pipe_failure_fixture(tmp_path, monkeypatch, error):
    from test_jbeam_structures import context_for

    from beamxp import prepared_build, prepared_support

    context, selected = context_for(window_net())
    selected['parts'] = ['frame', 'net']
    context.project_dir = tmp_path
    inputs = SimpleNamespace(variant_targets={'config': core.HAND_RHD}, authored_groups={}, slot_pair_plans={},
                             object_modes={'net_mesh': core.MODE_SKIP}, structural_sources={},
                             node_mirror_map={}, translate_magnitudes={})
    monkeypatch.setattr(prepared_build, 'prepare_inputs', lambda *args: (inputs, None))
    monkeypatch.setattr(prepared_support, 'prepare_support', Mock(side_effect=error))
    recipe = {'fixJbeamStructures': True, 'exhaustReroute': {'enabled': True, 'pipes': [{'mesh': 'net_mesh'}]}}
    return context, inputs, recipe


def test_failed_pipe_keeps_real_support_diagnostics_without_changing_recipe_or_cache(tmp_path, monkeypatch):
    import copy

    from beamxp.jbeam_preview import prepare

    context, inputs, recipe = pipe_failure_fixture(tmp_path, monkeypatch, ValueError('no accepted moving attachment'))
    original = copy.deepcopy(recipe)
    result = prepare(core, context, recipe, 'config')
    assert len(result.drawing()['points']) > 0
    assert result.accepted['n1'] == (-1, .1, .1)
    assert 'Pipe correction failed.' in result.notes[0]
    for inspect, expected in [(False, result.source), (True, result.accepted)]:
        drawn = result.drawing(['net_mesh'], show_proposals=inspect)
        np.testing.assert_allclose(drawn['points'][drawn['names'].index('n1'), :3], expected['n1'])
    assert 'no accepted moving attachment' in result.notes[0]
    assert all(not model.notes for model in context._jbeam_preview_cache.values())
    assert recipe == original and inputs.object_modes == {'net_mesh': core.MODE_SKIP}
    replay = prepare(core, context, recipe, 'config')
    assert replay.notes == result.notes
    assert not any('splice' in path.name for path in tmp_path.rglob('*'))


@pytest.mark.parametrize('enabled,error', [(False, ValueError('ordinary failure')), (True, CancelledError())])
def test_pipe_diagnostic_does_not_swallow_unrelated_failures_or_cancellation(tmp_path, monkeypatch, enabled, error):
    from beamxp.jbeam_preview import prepare

    context, _, recipe = pipe_failure_fixture(tmp_path, monkeypatch, error)
    recipe['exhaustReroute']['enabled'] = enabled
    with pytest.raises(type(error)):
        prepare(core, context, recipe, 'config')


def test_gl_overlay_toggles_and_hover_without_changing_normal_render():
    from beamxp import mesh_preview
    model, *_ = rejected_model()
    renderer = mesh_preview.create_renderer()
    try:
        camera = {'target': (0, .2, .3), 'yaw': 0, 'pitch': .1, 'distance': 4}
        initial = np.asarray(renderer.render(320, 240, **camera))
        renderer.structures.set_model(model)
        built = np.asarray(renderer.render(320, 240, show_structures=True, **camera))
        proposed = np.asarray(renderer.render(320, 240, show_structures=True, show_proposals=True, **camera))
        i = renderer.structures.drawing['names'].index('n1')
        assert renderer.structures.hover(*renderer.structures.screen[i]).startswith('n1:')
        original = np.asarray(renderer.render(320, 240, show_stock=True, show_structures=True, **camera))
        assert not np.array_equal(initial, built)
        assert not np.array_equal(built, proposed)
        assert not np.array_equal(original, proposed)
        np.testing.assert_array_equal(built, np.asarray(renderer.render(320, 240, show_structures=True, **camera)))
        np.testing.assert_array_equal(initial, np.asarray(renderer.render(320, 240, **camera)))
        renderer.structures.set_model(None)
        assert not renderer.structures.buffers
    finally:
        renderer.structures.release()
        renderer.ctx.release()


def test_unknown_location_does_not_turn_whole_part_red():
    plan, context = planned(window_net(), excluded_parts={'net'})
    _, (nodes, rows, _, _, _) = source_graph_for_config(core, context, 'config')
    plan.decisions = [{'meshes': ['net_mesh'], 'status': 'visual-only', 'reason': 'unknown'}]
    attempt = {'targets': {'n1': (-1, .1, .1)}, 'nodes': [], 'rows': [], 'meshes': ['net_mesh'], 'reason': 'unknown'}
    model = from_plan(core, nodes, rows, plan, [attempt])
    assert model.drawing()['reasons'] == {}
    assert any('no precise node location' in note for note in model.notes)


def test_larger_assembly_supersedes_shared_mesh_from_earlier_rejection():
    from dataclasses import replace

    from beamxp.jbeam_structures import StructureRow

    plan, context = planned(window_net())
    _, (nodes, rows, _, _, _) = source_graph_for_config(core, context, 'config')
    rows = [row for row in rows if row.section != 'flexbodies'] + [
        StructureRow('net', 'flexbodies', i, ['mesh', '[group]:'], [mesh, ['net']],
                     {'mesh': mesh, '[group]:': ['net']}, ()) for i, mesh in enumerate(('cab', 'seat', 'trim'), 1)]
    plan = replace(plan, decisions=[{'meshes': ['cab', 'seat', 'trim'], 'status': 'visual-only', 'reason': 'blocked'}])
    attempts = [
        {'targets': {'n1': (-1, .1, .1)}, 'nodes': ['n1'], 'rows': [], 'meshes': ['cab', 'trim'], 'reason': 'old seat guard'},
        {'targets': {'n1': (-1, .1, .1), 'n2': (-1, .3, .1)}, 'nodes': [], 'rows': [],
         'meshes': ['cab', 'seat'], 'reason': 'new occupant boundary'}]
    model = from_plan(core, nodes, rows, plan, attempts)
    cab = [p for p in model.proposals if 'cab' in p['meshes']]
    assert len(cab) == 1 and cab[0]['reason'] == 'new occupant boundary'
    assert model.drawing(['cab'])['reasons'] == {}
    assert model.drawing(['trim'])['reasons'] == {'n1': 'old seat guard'}
