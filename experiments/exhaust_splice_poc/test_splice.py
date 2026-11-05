"""2026-11-01: Standalone topology/attribute checks, outside production tests."""

import numpy as np
from splice import (
    Mesh,
    bridge,
    clip,
    combine,
    cut_loop,
    intersection_pairs,
    join_rings,
    validation,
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


def test_clip_interpolates_both_uv_sets_and_normal():
    source = tube(0, 2)
    result, _ = clip(source, [0, 0, .7], [0, 0, -1], [1, 0, 0])
    boundary = cut_loop(result, [0, 0, .7], [0, 0, 1])
    np.testing.assert_allclose(boundary[:, 7], .7)
    np.testing.assert_allclose(boundary[:, 9], .35)
    np.testing.assert_allclose(np.linalg.norm(boundary[:, 3:6], axis=1), 1)
    np.testing.assert_allclose(source.corners[:, :, 2].max(), 2)


def test_unequal_rings_join_without_new_holes_or_inverted_edges():
    first, second = tube(0, 1, 8), tube(3, 4, 12)
    a = cut_loop(first, [0, 0, 1], [0, 0, 1])
    b = cut_loop(second, [0, 0, 3], [0, 0, 1])
    middle, _ = bridge(a, b, [0, 0, 1], [0, 0, 1], 'pipe')
    result = combine(first, second, middle)
    report = validation(result)
    assert report['boundary_edges'] == 20
    assert report['components'] == 1
    assert report['nonmanifold_edges'] == report['inconsistent_winding_edges'] == report['degenerate_faces'] == 0
    assert not intersection_pairs(middle, middle, same=True)
    assert not intersection_pairs(middle, combine(first, second))


def test_mirror_preserves_normal_winding_and_uvs():
    source = tube(0, 1)
    mirrored = source.mirrored()
    np.testing.assert_allclose(mirrored.mirrored().corners, source.corners)
    np.testing.assert_allclose(mirrored.corners[:, :, 6:], source.corners[:, [0, 2, 1], 6:])
    assert validation(source) == validation(mirrored)


def test_intersection_check_detects_a_crossing():
    def mesh(points):
        attrs = np.zeros((1, 3, 10))
        attrs[:, :, :3] = points
        return Mesh(attrs, np.array(['pipe']), np.zeros(1, dtype=int))
    a = mesh([[0, 0, 0], [2, 0, 0], [0, 2, 0]])
    b = mesh([[.5, .5, -1], [.5, .5, 1], [1, .5, .5]])
    assert intersection_pairs(a, b) == [(0, 0)]
    b.corners[:, :, 0] += 10
    assert not intersection_pairs(a, b)
