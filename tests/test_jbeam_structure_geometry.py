"""2026-10-30: Surface correspondence preserves topology and placement error."""
from types import SimpleNamespace

import numpy as np
import pytest

from beamxp.jbeam_structure_geometry import surface_vertices, symmetric_surface_order


def panel():
    p = np.array([[.2, 0, 0], [.6, 0, 0], [.6, 0, .3], [.2, 0, .3]])
    return p[[[0, 1, 2], [0, 2, 3]]]


def test_planar_panel_allows_the_other_diagonal():
    triangles = panel()
    points = surface_vertices(triangles)
    order, centre = symmetric_surface_order(triangles, points)
    assert centre == pytest.approx(.4)
    reflected = points.copy()
    reflected[:, 0] = 2 * centre - reflected[:, 0]
    np.testing.assert_allclose(points[order], reflected)


def test_same_vertices_do_not_establish_the_same_surface():
    triangles = panel()
    triangles[1, 2] = triangles[0, 0]  # Missing half the panel, repeated triangle.
    assert symmetric_surface_order(triangles, surface_vertices(triangles)) is None


def test_indexed_cloud_contains_only_rendered_vertices():
    triangles = panel()
    assert len(surface_vertices(np.concatenate([triangles, triangles]))) == 4
    assert surface_vertices(None) is None


def test_warped_quad_with_opposite_diagonal_is_not_a_symmetric_surface():
    triangles = panel()
    triangles[0, 1, 1] = .02
    assert symmetric_surface_order(triangles, surface_vertices(triangles)) is None


@pytest.mark.parametrize('move,tolerance,accepted', [(.8, 0, True), (.804, 0, False), (.804, .005, True)])
def test_support_uses_surface_correspondence_but_retains_placement_error(move, tolerance, accepted):
    from beamxp import hand_drive_core as core
    from beamxp.jbeam_structure_bindings import vertex_support_bindings

    points = surface_vertices(panel())
    order, centre = symmetric_surface_order(panel(), points)
    xyz = [(.1, .03, 0), (.55, .2, .3), (.7, .2, 0)]
    nodes = {str(i): SimpleNamespace(position=p, groups=('body',), part='body') for i, p in enumerate(xyz)}
    after = {n: (-v.position[0], *v.position[1:]) for n, v in nodes.items()}
    row = SimpleNamespace(section='flexbodies', effective={'mesh': 'panel', '[group]:': ['body']},
                          part='panel', header=['mesh', '[group]:'], key=('panel', 'flexbodies', 1))
    arguments = (core, nodes, [row], after, lambda _: (1, -move), {'panel'}, set(), set(), lambda _: points)
    _, identity = vertex_support_bindings(*arguments, tolerance=tolerance)
    assert not identity
    _, decisions = vertex_support_bindings(*arguments, tolerance=tolerance,
                                          row_correspondence=lambda *_: (order, abs(move - 2 * centre)))
    assert bool(decisions) == accepted
    if accepted and move != .8:
        assert decisions[0]['supportChange'] == pytest.approx(.004)
