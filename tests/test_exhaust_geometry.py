"""2026-11-01: Whole-face deletion, transported frames and fixed-angle sweeps."""

import numpy as np

from beamxp.exhaust.splice import (
    Mesh,
    combine,
    cut_loop,
    intersection_pairs,
    join_rings,
    rotate,
    validation,
)
from beamxp.exhaust.sweep import (
    FaceGraph,
    authored_loops,
    face_to_face_distance,
    pair_geometry,
    rotation_minimising_frames,
    selection_key,
    sweep,
)


def ring(z, count=8):
    angles = np.arange(count)*2*np.pi/count
    result = np.zeros((count, 10))
    result[:, :3] = np.column_stack([np.cos(angles), np.sin(angles), np.full(count, z)])
    result[:, 3:6] = result[:, :3]*[1, 1, 0]
    result[:, 6] = np.arange(count)/count
    result[:, 7] = z
    result[:, 8:] = result[:, 6:8]*.5
    return result


def tube(z0, z1, count=8):
    triangles = join_rings(ring(z0, count), ring(z1, count))
    return Mesh(triangles, np.full(len(triangles), 'pipe'), np.zeros(len(triangles), dtype=int))





def test_delete_faces_leaves_every_retained_corner_unchanged():
    source = combine(tube(0, 1), tube(1, 2), tube(2, 3))
    source.corners[:, :, :3] *= .03
    candidates = authored_loops(source, np.array([[0, 0, .03]]))
    ring = next(loop for loop in candidates if abs(loop.center[2]-.03) < 1e-8)
    kept, boundary, indices = FaceGraph(source).delete_beyond(ring, [0, 0, 0])
    assert len(kept.corners) == len(tube(0, 1).corners)
    np.testing.assert_array_equal(kept.corners, source.corners[indices])
    assert set(map(tuple, boundary[:, :3])) <= set(map(tuple, source.corners[:, :, :3].reshape(-1, 3)))


def test_rotation_minimising_frames_have_no_extra_spin_at_each_step():
    t = np.linspace(0, 3, 80)
    tangents = np.column_stack([np.cos(t), np.sin(t), np.full(len(t), .4)])
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    frames = rotation_minimising_frames(tangents, [0, 0, 1])
    for i in range(1, len(frames)):
        np.testing.assert_allclose(frames[i, 0], rotate(frames[i-1, :1], tangents[i-1], tangents[i])[0], atol=1e-12)
        np.testing.assert_allclose(frames[i] @ frames[i].T, np.eye(3), atol=1e-12)
        assert np.linalg.det(frames[i]) > .999999


def test_phase_mismatch_changes_boundary_triangulation_not_sweep_angles():
    first, second = tube(0, 1, 12), tube(3, 4, 12)
    theta = np.deg2rad(13)
    rotation = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    second.corners[:, :, :3] = second.corners[:, :, :3] @ rotation.T
    second.corners[:, :, 3:6] = second.corners[:, :, 3:6] @ rotation.T
    a, b = cut_loop(first, [0, 0, 1], [0, 0, 1]), cut_loop(second, [0, 0, 3], [0, 0, 1])
    middle, centers, metrics = sweep(a, b, 'pipe')
    assert metrics['phase_adjustment_degrees'] == 0
    assert metrics['sweep_vertices_per_ring'] == 24
    positions = np.unique(middle.corners[:, :, :3].reshape(-1, 3), axis=0)
    angle_sets = []
    for center in centers[1:-1]:
        section = positions[np.abs(positions[:, 2]-center[2]) < 1e-8]-center
        assert np.linalg.norm(section[:, :2], axis=1).min() > .96
        angle_sets.append(np.sort(np.arctan2(section[:, 1], section[:, 0])))
    for angles in angle_sets[1:]:
        np.testing.assert_allclose(angles, angle_sets[0], atol=1e-12)
    checks = validation(combine(first, middle, second))
    assert checks['boundary_edges'] == 24
    assert checks['nonmanifold_edges'] == checks['inconsistent_winding_edges'] == checks['degenerate_faces'] == 0
    assert not intersection_pairs(middle, middle, same=True)
    assert not intersection_pairs(middle, combine(first, second))


def test_face_distance_measures_filled_faces_not_centres_or_vertices():
    first = np.zeros((4, 10))
    first[:, :3] = [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]
    second = first.copy()
    second[:, :3] += [.5, .5, 2]
    np.testing.assert_allclose(face_to_face_distance(first, second), 2, atol=1e-12)
    second[:, :3] = first[:, :3]+[3, 0, 2]
    np.testing.assert_allclose(face_to_face_distance(first, second), np.sqrt(5), atol=1e-12)
    second[:, :3] = first[:, [0, 2, 1]]
    assert face_to_face_distance(first, second) == 0


def test_normal_angle_is_signed_and_strictly_less_than_ninety():
    a = ring(0)[::-1]
    for degrees, eligible in [(0, True), (89, True), (90, False), (91, False), (180, False)]:
        angle = np.deg2rad(degrees)
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        b = ring(0)
        b[:, :3] = b[:, :3] @ rotation.T+[0, 0, 2]
        result = pair_geometry(a, b)
        assert result['angle_eligible'] == eligible
        np.testing.assert_allclose(result['normal_angle_degrees'], degrees, atol=1e-6)


def test_shorter_face_gap_wins_even_if_longer_sweep_is_smoother():
    short = {'face_distance': .08, 'shape_score': 3}
    long = {'face_distance': .25, 'shape_score': .1}
    assert selection_key(short) < selection_key(long)


def test_endpoints_are_inferred_then_oriented_by_engine_attachment():
    from beamxp.exhaust.geometry import oriented_seeds
    source = combine(tube(0, 1), tube(1, 2), tube(2, 3))
    source.corners[:, :, :2] *= .03
    a, b = oriented_seeds(source, np.array([0, 0, 0]), np.array([0, 0, 3]))
    assert a[2] < b[2]
    reverse = oriented_seeds(source, np.array([0, 0, 3]), np.array([0, 0, 0]))
    np.testing.assert_array_equal(reverse, [b, a])


def test_cancelled_geometry_never_publishes_a_complete_cache(tmp_path, monkeypatch):
    import zipfile
    from concurrent.futures import CancelledError
    from types import SimpleNamespace

    import pytest

    from beamxp.exhaust import geometry
    archive = tmp_path/'source.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('source.dae', '<COLLADA/>')
    obj = SimpleNamespace(dae_source_zip=archive, dae_path='source.dae', id='pipe')
    context = SimpleNamespace(objects={'pipe': obj}, source_zip=archive, project_dir=tmp_path)
    monkeypatch.setattr(geometry, 'load', lambda *args: tube(0, 3))
    monkeypatch.setattr(geometry, 'oriented_seeds', lambda *args: np.array([[0, 0, 0], [0, 0, 3]]))
    def cancelled(*args, **kwargs):
        raise CancelledError()
    monkeypatch.setattr(geometry, 'select_splice', cancelled)
    with pytest.raises(CancelledError):
        geometry.prepare_geometry(context, 'pipe', [0, 0, 0], [0, 0, 3])
    assert not list(tmp_path.rglob('report.json'))
    assert not list(tmp_path.rglob('splice.dae'))
