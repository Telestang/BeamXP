"""2026-11-09: User tolerance and net improvement retain per-mesh warnings."""
import copy

import pytest
from test_jbeam_structure_assemblies import anchored_rail, geometry
from test_jbeam_structures import mock_surface_cloud, planned, rewritten, window_net

from beamxp import hand_drive_core as core
from beamxp.jbeam_structure_assessment import visual_only_meshes
from beamxp.jbeam_structure_report import structure_concerns


@pytest.mark.parametrize(('difference', 'tolerance', 'accepted'), [
    (2e-7, 0, False), (2e-7, .05, True), (.005, .01, True), (.015, .01, False),
])
@pytest.mark.parametrize('reverse', [False, True])
def test_shared_move_uses_user_tolerance_without_changing_requested_art(monkeypatch, difference, tolerance, accepted, reverse):
    documents = window_net()
    documents['net']['flexbodies'].append(['second_mesh', ['net']])
    if reverse:
        documents['net']['flexbodies'][1:] = reversed(documents['net']['flexbodies'][1:])
    original = copy.deepcopy(documents)
    geometry(monkeypatch)
    plan, context = planned(documents, modes={'net_mesh': core.MODE_TRANSLATE, 'second_mesh': core.MODE_TRANSLATE},
                            magnitudes={'net_mesh': 2, 'second_mesh': 2 + difference}, symmetry_tolerance=tolerance)
    assert bool(plan.positions) == accepted
    assert documents == original
    if accepted:
        assert plan.positions['n1'][0] == pytest.approx(-1 - difference)
        assert not visual_only_meshes(plan)
        assert rewritten(plan, context)['flexbodies'] == documents['net']['flexbodies']


def test_recovery_accepts_fewer_warnings_and_reports_the_losing_mesh(monkeypatch):
    geometry(monkeypatch)
    documents = anchored_rail()
    documents['net']['flexbodies'].extend([['second_mesh', ['net']], ['stationary_cover', ['net']]])
    plan, context = planned(documents, modes={'net_mesh': core.MODE_MIRROR, 'second_mesh': core.MODE_MIRROR})
    assert plan.positions
    assert visual_only_meshes(plan) == {'stationary_cover'}
    concerns = structure_concerns({'configs': {'trim': plan.report()}})
    assert [entry['mesh'] for entry in concerns['visualOnly']] == ['stationary_cover']
    fixed = next(d for d in plan.decisions if d['status'] == 'fixed')
    assert fixed['attachments']['visualOnlyImprovement'] == {
        'before': 2, 'after': 1, 'resolved': ['net_mesh', 'second_mesh'], 'introduced': ['stationary_cover']}
    assert rewritten(plan, context)['rails']['guide']['links:'] == ['n1', 'a_target']


@pytest.mark.parametrize('covers', [1, 2])
def test_tied_or_worse_warning_count_keeps_original_plan_even_with_duplicate_rows(monkeypatch, covers):
    geometry(monkeypatch)
    documents = anchored_rail()
    documents['net']['flexbodies'].extend([['net_mesh', ['net']]] * 4)
    documents['net']['flexbodies'].extend([[f'cover{i}', ['net']] for i in range(covers)])
    plan, context = planned(documents)
    assert not plan.positions
    assert rewritten(plan, context) == documents['net']
    assert visual_only_meshes(plan) == {'net_mesh'}


def test_net_improvement_cannot_override_unknown_physical_dependencies(monkeypatch):
    geometry(monkeypatch)
    documents = anchored_rail()
    documents['net']['flexbodies'].extend([['second_mesh', ['net']], ['stationary_cover', ['net']]])
    documents['net']['unknownController'] = {'node': 'n3'}
    plan, _ = planned(documents, modes={'net_mesh': core.MODE_MIRROR, 'second_mesh': core.MODE_MIRROR})
    assert not plan.positions


@pytest.mark.parametrize('tolerance, expected', [(.01, {'cover'}), (.03, set())])
def test_recovered_surface_uses_same_user_tolerance(monkeypatch, tolerance, expected):
    documents = anchored_rail()
    documents['net']['flexbodies'].extend([['second_mesh', ['net']], ['cover', ['net']]])
    geometry(monkeypatch)
    plan, _ = planned(documents,
        modes={'net_mesh': core.MODE_MIRROR, 'second_mesh': core.MODE_MIRROR, 'cover': core.MODE_TRANSLATE},
        magnitudes={'cover': 1.98}, symmetry_tolerance=tolerance)
    assert plan.positions
    assert visual_only_meshes(plan) == expected


def test_every_instance_of_a_mesh_is_assessed_before_counting_it_supported(monkeypatch):
    documents = anchored_rail()
    documents['net']['flexbodies'].extend([['second_mesh', ['net']], ['cover', ['net']]])
    for row in documents['frame']['nodes'][2:]:
        if row[0] in {'a', 'b', 'c'}:
            row.append({'group': ['frame', 'left_frame']})
    documents['frame']['flexbodies'].append(['cover', ['left_frame']])
    mock_surface_cloud(monkeypatch, lambda context, mesh, *args, **kwargs:
                       [(1, .1, .1), (1, .3, .1), (1, .3, .3), (1, .1, .3)])
    plan, _ = planned(documents,
        modes={'net_mesh': core.MODE_MIRROR, 'second_mesh': core.MODE_MIRROR, 'cover': core.MODE_TRANSLATE},
        magnitudes={'cover': 2})
    assert plan.positions
    assert 'cover' in visual_only_meshes(plan)
