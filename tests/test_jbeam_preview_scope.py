"""2026-11-14: Broad support groups must not make remote geometry red."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from beamxp.jbeam_preview import (
    BEAM_COLOR,
    PROPOSED,
    REJECTED,
    UNCHANGED,
    StructurePreview,
)
from beamxp.jbeam_preview_scope import near_surface, scope_to_scene


def fixture():
    source = {'on': (1, .2, .2), 'on2': (1, .3, .2), 'remote': (4, .2, .2),
              'outside': (1, 6, 6), 'stationary': (1, .4, .2)}
    targets = {name: (-p[0], p[1], p[2]) for name, p in source.items() if name != 'stationary'}
    bindings = {'panel': set(source), 'skip': {'stationary'}}
    beams = [('on', 'on2'), ('on', 'remote'), ('on', 'outside'), ('on', 'stationary')]
    model = StructurePreview(source, source, beams, beams, bindings,
        [{'targets': targets, 'nodes': ['on', 'remote', 'outside', 'stationary'], 'reason': 'blocked', 'meshes': ['panel']}],
        inspected_meshes={'panel'})
    stock = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1], [100, 100, 100]], dtype=np.float32)
    converted = stock.copy()
    converted[:, 0] *= -1
    scene = SimpleNamespace(verts_stock=stock, verts_converted=converted,
                            triangles=np.array([[0, 1, 2]], dtype=np.int32), groups={'panel': [(0, 1, 0, 4)]})
    return model, scene


@pytest.mark.parametrize('original', [False, True])
def test_only_offending_transformed_surface_nodes_are_red(original):
    model, scene = fixture()
    scoped = scope_to_scene(model, scene)
    physical = scoped.drawing(original=original)
    np.testing.assert_allclose(physical['points'][physical['names'].index('remote'), :3], model.source['remote'])
    np.testing.assert_allclose(physical['points'][physical['names'].index('remote'), 3:], UNCHANGED)
    assert physical['reasons'] == {'on': 'blocked'}
    drawing = scoped.drawing(original=original, show_proposals=True)
    assert set(drawing['names']) == set(model.source)
    assert drawing['reasons'] == {'on': 'blocked'}
    assert scoped.proposal_nodes[0]['panel'] == {'on', 'on2'}
    np.testing.assert_allclose(drawing['points'][drawing['names'].index('remote'), 3:], PROPOSED)
    np.testing.assert_allclose(drawing['points'][drawing['names'].index('stationary'), 3:], UNCHANGED)
    assert len(drawing['lines']) == len(model.beams) * 2
    np.testing.assert_allclose(drawing['lines'][:, 3:], [BEAM_COLOR] * len(drawing['lines']))
    np.testing.assert_allclose(drawing['points'][drawing['names'].index('on'), 3:], REJECTED)
    assert drawing['points'][drawing['names'].index('on'), 0] == (1 if original else -1)
    assert scoped.proposals[0]['nodes'] == model.proposals[0]['nodes']
    assert scoped.source == model.source and scoped.accepted == model.accepted


def test_filled_surface_not_nearest_vertex_or_whole_bounding_box():
    triangle = [[[1, 0, 0], [1, 10, 0], [1, 0, 10]]]
    assert near_surface([(1, 3, 3), (1, 9, 9), (1.1, 3, 3)], triangle, .02).tolist() == [True, False, False]


def test_degenerate_surface_uses_real_edges_without_admitting_distant_points():
    assert near_surface([(0, 0, 0), (0, 0, .2)], [[[0, 0, 0]] * 3], .01).tolist() == [True, False]


def test_target_off_transformed_mesh_is_not_painted_red():
    model, scene = fixture()
    model.proposals[0]['targets']['on'] = (-2, .2, .2)
    drawing = scope_to_scene(model, scene).drawing(show_proposals=True)
    assert 'on' in drawing['names']
    np.testing.assert_allclose(drawing['points'][drawing['names'].index('on'), 3:], PROPOSED)
    assert not drawing['reasons']


@pytest.mark.parametrize('selection,visible', [(['skip'], None), ([], set()), (['panel'], {'skip'})])
def test_selection_and_visibility_never_fall_back_to_whole_vehicle(selection, visible):
    model, scene = fixture()
    drawing = scope_to_scene(model, scene).drawing(selection, visible=visible)
    assert not drawing['names'] and not len(drawing['lines']) and not drawing['reasons']


def test_unknown_or_unindexed_surface_does_not_admit_remote_nodes():
    model, scene = fixture()
    scene.triangles = np.empty((0, 3), dtype=np.int32)
    scene.groups['panel'] = [(0, 0, 0, 4)]
    assert not scope_to_scene(model, scene).drawing()['names']


def test_context_structure_stays_with_declared_bindings():
    model, scene = fixture()
    model = replace(model, source={**model.source, 'unbound_chassis': (12, 13, 14)},
                    accepted={**model.accepted, 'unbound_chassis': (12, 13, 14)})
    drawing = scope_to_scene(model, scene).drawing()
    assert 'remote' in drawing['names']
    assert 'unbound_chassis' not in drawing['names']
    assert drawing['reasons'] == {'on': 'blocked'}


@pytest.mark.parametrize('present', ['stock', 'converted'])
def test_single_layout_mesh_keeps_its_structure_without_using_collapsed_placeholders(present):
    model, scene = fixture()
    model = replace(model, accepted={**model.source, **model.proposals[0]['targets']}, proposals=[])
    absent = 'converted' if present == 'stock' else 'stock'
    vertices = getattr(scene, 'verts_' + absent)
    vertices[:] = (model.source if absent == 'stock' else model.accepted)['on']
    scoped = scope_to_scene(model, scene)
    drawing = scoped.drawing(original=present == 'stock')
    assert {'on', 'on2'} <= set(drawing['names'])
    assert len(drawing['lines']) > 0
    assert not drawing['reasons']
    if absent == 'converted':
        assert not scoped.drawing()['names']
    else:
        assert set(scoped.drawing(original=True)['names']) == set(model.bindings['panel'])
        assert not scoped.local_nodes['panel']
    assert not scoped.drawing(visible=set())['names']


def test_converted_binding_does_not_require_a_node_on_the_replaced_source_surface():
    model, scene = fixture()
    targets = {**model.source, **model.proposals[0]['targets']}
    model = replace(model, accepted=targets, proposals=[])
    scene.verts_stock[:3, 1] += 2
    scoped = scope_to_scene(model, scene)
    assert {'on', 'on2'} <= set(scoped.drawing()['names'])
    assert scoped.drawing(original=True)['names']
    assert not scoped.drawing()['reasons']


def test_alternative_proposals_without_rejection_evidence_are_not_red():
    model, _ = fixture()
    first = {**model.proposals[0], 'nodes': []}
    second = {**first, 'targets': {**first['targets'], 'on': (-1.01, .2, .2)}, 'meshes': ['other']}
    model = replace(model, proposals=[first, second], bindings={**model.bindings, 'other': {'on'}},
                    inspected_meshes={'panel', 'other'})
    assert not model.drawing()['reasons']
