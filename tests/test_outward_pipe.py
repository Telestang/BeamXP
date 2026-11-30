"""2026-11-15: Geometric outward turns, matching cuts and preservation of authored ends."""

from concurrent.futures import CancelledError
from itertools import pairwise

import numpy as np
import pytest

from beamxp.exhaust.outward import construct_outward, ordered_loops, outward_turn
from beamxp.exhaust.splice import Mesh, join_rings, validation
from beamxp.exhaust.sweep import rotation_minimising_frames


def source_pipe(scale=1., side=-1, center=False):
    path = np.array([[-.3, 0, 0], [-.3, 0, .1], [-.3, 0, .2], [-.3, 0, .3],
                     [-.314645, 0, .335355], [-.35, 0, .35], [-.5, 0, .35],
                     [-.55, .05, .35], [-.55, .3, .35], [-.55, .6, .35]])
    if center:
        path[:, 0] += .3
    path[:, 0] *= -side
    path *= scale
    segments = np.diff(path, axis=0)
    segments /= np.linalg.norm(segments, axis=1)[:, None]
    tangent = np.vstack([segments[0], segments[:-1]+segments[1:], segments[-1]])
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    frames = rotation_minimising_frames(tangent, np.array([0., 1., 0.]))
    theta = np.linspace(0, 2*np.pi, 12, endpoint=False)
    rings = []
    for i, (point, frame) in enumerate(zip(path, frames)):
        ring = np.zeros((12, 10))
        normal = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(12)]) @ frame
        ring[:, :3] = point+.02*scale*normal
        ring[:, 3:6] = normal
        ring[:, 6:8] = np.column_stack([theta/(2*np.pi), np.full(12, i/len(path))])
        ring[:, 8:] = ring[:, 6:8]*.5
        rings.append(ring)
    triangles = np.concatenate([join_rings(a, b) for a, b in pairwise(rings)])
    return Mesh(triangles, np.full(len(triangles), 'authored_material'), np.zeros(len(triangles), int)), path


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('scale', [.1, 1., 10.])
def test_last_nearest_point_not_first_point_of_plateau(side, scale):
    _, path = source_pipe(side=side, scale=scale)
    path[:4, 0] += np.array([0., 1e-9, -1e-9, 0.])*scale
    turn = outward_turn(path, np.full(len(path), .02*scale))
    assert (turn.nearest, turn.finish, turn.side) == (3, 5, side)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('scale', [.1, 1., 10.])
def test_shape_construction_scales_and_retains_both_authored_ends(side, scale):
    source, path = source_pipe(scale, side)
    original = source.corners.copy()
    result, report = construct_outward(source, path[0], path[-1])
    np.testing.assert_array_equal(source.corners, original)
    np.testing.assert_allclose(report['nearest_point'], path[3], atol=scale*1e-7)
    np.testing.assert_allclose(report['exit_loop'], path[5], atol=scale*1e-7)
    assert report['retained_attributes_unchanged']
    assert report['bridge_length'] == pytest.approx(.6*scale)
    assert report['geometry_only'] and not report['obstacles_checked']
    assert report['result']['boundary_edges'] == validation(source)['boundary_edges']
    assert not report['result']['nonmanifold_edges']
    assert not report['result']['degenerate_faces']
    assert not report['result']['inconsistent_winding_edges']
    connector = result.corners[result.regions == 2, :, :3]
    assert len(connector) == 24
    points = np.unique(np.round(connector.reshape(-1, 3), 10), axis=0)
    middle = points[:, 0].mean()
    low = np.array(sorted(points[points[:, 0] < middle], key=lambda p: tuple(p[1:])))
    high = np.array(sorted(points[points[:, 0] > middle], key=lambda p: tuple(p[1:])))
    np.testing.assert_allclose(high-low, np.tile([.6*scale, 0, 0], (12, 1)), atol=1e-9)


@pytest.mark.parametrize('side', [-1, 1])
def test_touching_yz_plane_joins_without_a_zero_length_strip(side):
    source, path = source_pipe(side=side, center=True)
    result, report = construct_outward(source, path[0], path[-1])
    assert report['reflection_plane_x'] == 0.
    assert report['bridge_length'] == 0.
    assert not np.any(result.regions == 2)
    assert len(result.corners) == len(source.corners)


def test_near_plane_roundoff_uses_the_center_plane_consistently():
    source, path = source_pipe(center=True)
    source.corners[:, :, 0] += 1e-9
    path[:, 0] += 1e-9
    _, report = construct_outward(source, path[0], path[-1])
    assert report['reflection_plane_x'] == report['bridge_length'] == 0.


def test_elbow_approach_can_be_rotated_within_the_yz_plane():
    source, path = source_pipe()
    angle = np.deg2rad(37)
    rotation = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)],
                         [0, np.sin(angle), np.cos(angle)]])
    source.corners[:, :, :3] = source.corners[:, :, :3] @ rotation.T
    source.corners[:, :, 3:6] = source.corners[:, :, 3:6] @ rotation.T
    path = path @ rotation.T
    _, report = construct_outward(source, path[0], path[-1])
    np.testing.assert_allclose(report['nearest_point'], path[3], atol=1e-8)
    assert report['bridge_length'] == pytest.approx(.6)


def test_existing_crossing_case_is_identified_explicitly():
    _, path = source_pipe()
    path[:, 0] += .4
    with pytest.raises(ValueError, match='crosses the vehicle centre plane'):
        outward_turn(path, np.full(len(path), .02))


def test_reversed_attachment_order_does_not_invent_an_outward_turn():
    _, path = source_pipe()
    with pytest.raises(ValueError, match='No outward elbow'):
        outward_turn(path[::-1], np.full(len(path), .02))


def test_parallel_run_and_tiny_lateral_noise_are_not_elbows():
    path = np.column_stack([np.full(8, -.3), np.linspace(0, 1, 8), np.zeros(8)])
    path[:, 0] += np.linspace(0, -1e-8, 8)
    with pytest.raises(ValueError, match='No outward elbow'):
        outward_turn(path, np.full(len(path), .02))


def test_same_attachment_does_not_supply_a_flow_direction():
    mesh, path = source_pipe()
    with pytest.raises(ValueError, match='do not distinguish'):
        ordered_loops(mesh, path[0], path[0])


def test_scene_obstacle_blocks_an_otherwise_valid_join():
    source, path = source_pipe()
    attrs = np.zeros((2, 3, 10))
    attrs[:, :, :3] = [[[0, -.1, .25], [0, .1, .25], [0, .1, .45]],
                       [[0, -.1, .25], [0, .1, .45], [0, -.1, .45]]]
    blocker = Mesh(attrs, np.full(2, 'engine'), np.zeros(2, int))
    with pytest.raises(ValueError, match='surrounding vehicle'):
        construct_outward(source, path[0], path[-1], obstacles=blocker)


def test_cancel_propagates_without_constructing_an_output():
    source, path = source_pipe()
    def cancel():
        raise CancelledError()
    with pytest.raises(CancelledError):
        construct_outward(source, path[0], path[-1], check=cancel)
