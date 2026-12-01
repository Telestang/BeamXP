"""2026-11-13: Faster UV preparation preserves wrapping, pixels and topology."""

import math
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import numpy as np
import pytest

from mesh_segmentation_transform import extract_uv_island_paths as paths
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform.uv_topology import (
    cache_triangle_groups,
    shared_uv_topology,
)


def scalar_extent(triangles, width, height):
    # 2026-11-13: The pre-optimisation tile walk is the reference, including
    # degenerate polygons on integer boundaries and Python's half-even round.
    points = []
    for triangle in triangles:
        for u in range(math.floor(min(p[0] for p in triangle)),
                       math.floor(max(p[0] for p in triangle)) + 1):
            for v in range(math.floor(min(p[1] for p in triangle)),
                           math.floor(max(p[1] for p in triangle)) + 1):
                clipped = paths._clip_to_unit_tile([(x - u, y - v) for x, y in triangle])
                if len(clipped) >= 3:
                    points.extend(paths._uv_polygon_to_pixels(clipped, width, height))
    if not points:
        return 0.0
    bounds = np.ptp(points, axis=0) + 1
    return float(math.sqrt(bounds[0] * bounds[1]))


@pytest.mark.parametrize("size", [(1, 1), (3, 5), (4096, 2048), (1024, 1024)])
def test_extent_matches_tile_walk_at_wrap_boundaries_and_rounding_ties(size):
    rng = np.random.default_rng(20261113)
    charts = [[], np.full((1, 3, 2), .5), [[[0., 0.], [1., 0.], [1., 1.]]],
              [[[.25, .125], [.75, .625], [.25, .625]]],
              [[[-1., 0.], [0., 1.], [1., -1.]]]]
    charts += [rng.uniform(0, np.nextafter(1., 0.), (7, 3, 2)) for _ in range(10)]
    charts += [rng.uniform(-1, 2, (3, 3, 2)) for _ in range(10)]
    for triangles in charts:
        assert paths._island_extent_px(triangles, *size) == scalar_extent(triangles, *size)


def test_extent_clips_only_faces_spanning_tiles_in_a_wrapped_chart():
    faces = [
        [(-2.75, .125), (-2.25, .625), (-2.75, .625)],
        [(3.5, -2.), (3.5, -2.), (3.5, -2.)],
    ]
    crossing = [(3.75, -.75), (4.125, -.5), (3.875, -.5)]
    expected = scalar_extent(faces + [crossing], 65, 33)
    with patch.object(paths, "_clip_to_unit_tile", wraps=paths._clip_to_unit_tile) as clip:
        assert paths._island_extent_px(faces + [crossing], 65, 33) == expected
        assert clip.call_count == 2


def test_wrapped_extent_respects_input_precision_at_a_half_pixel():
    faces = np.array([[(1., .75), (1.5004884, .75), (1., .25)]], dtype=np.float32)
    assert paths._island_extent_px(faces, 4096, 8) == scalar_extent(faces, 4096, 8)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int32])
def test_in_tile_clip_preserves_values_dtype_and_output_ownership(dtype):
    polygon = np.array([[0., 0.], [1., 0.], [.5, 1.]], dtype=dtype)
    result = rhd.clip_to_unit_tile(polygon)
    np.testing.assert_array_equal(result, polygon)
    assert result.dtype == np.dtype(float)
    assert not np.shares_memory(result, polygon)


def test_clip_matches_independent_list_clipper_for_crossing_and_degenerate_polygons():
    rng = np.random.default_rng(20261113)
    polygons = [rng.uniform(-.5, 1.5, (3, 2)) for _ in range(100)]
    polygons += [np.full((3, 2), .5), np.empty((0, 2))]
    for polygon in polygons:
        expected = np.asarray(paths._clip_to_unit_tile(list(map(tuple, polygon)))).reshape(-1, 2)
        np.testing.assert_array_equal(rhd.clip_to_unit_tile(polygon), expected)


def geometry():
    uv = np.array([[[.1, .1], [.4, .1], [.1, .4]],
                   [[.4, .1], [.4, .4], [.1, .4]]])
    xyz = np.concatenate((uv, np.zeros((2, 3, 1))), axis=2)
    return tuple(uv), tuple(xyz)


def test_shared_groups_reuse_identical_geometry_across_resolutions_with_exact_crops():
    uv, xyz = geometry()

    def masks(size):
        mirror = rhd.rasterise_uv_triangles(list(uv), *size)
        return rhd.DomainMasks(mirror, np.zeros_like(mirror), 0., 2, 0, 1,
                               mirrored_uv=tuple(t.copy() for t in uv),
                               mirrored_xyz=tuple(t.copy() for t in xyz))

    sizes = [(33, 17), (17, 9), (65, 33)]
    expected = [rhd.domain_uv_islands(masks(size), 2) for size in sizes]
    compute = Mock(wraps=rhd.uv_island_triangle_groups.__wrapped__)
    with patch.object(rhd, "uv_island_triangle_groups", cache_triangle_groups(compute)):
        with shared_uv_topology():
            actual = [rhd.domain_uv_islands(masks(size), 2) for size in sizes]
        assert compute.call_count == 1
        rhd.domain_uv_islands(masks(sizes[0]), 2)
        assert compute.call_count == 2
    for left, right in zip(expected, actual):
        assert len(left) == len(right)
        for before, after in zip(left, right):
            assert before.bounds == after.bounds
            np.testing.assert_array_equal(before.mask, after.mask)


def test_changed_positions_faces_uv_order_and_mutated_inputs_are_never_reused():
    uv, xyz = geometry()
    compute = Mock(wraps=rhd.uv_island_triangle_groups.__wrapped__)
    grouped = cache_triangle_groups(compute)
    separate = tuple(t.copy() for t in xyz)
    separate[1][:, 2] += 1.
    with shared_uv_topology():
        assert len(grouped(uv, xyz)) == 1
        assert len(grouped(uv, separate)) == 2
        grouped(uv[:1], xyz[:1])
        grouped(uv[::-1], xyz[::-1])
        grouped(uv, ())
        uv[0][0, 0] += .01
        grouped(uv, xyz)
        assert compute.call_count == 6


def test_topology_scope_releases_on_exception_and_does_not_cross_threads():
    uv, xyz = geometry()
    compute = Mock(wraps=rhd.uv_island_triangle_groups.__wrapped__)
    grouped = cache_triangle_groups(compute)
    with pytest.raises(RuntimeError), shared_uv_topology():
        grouped(uv, xyz)
        raise RuntimeError("cancelled")
    with shared_uv_topology():
        grouped(uv, xyz)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(grouped, uv, xyz).result()
        grouped(uv, xyz)
    assert compute.call_count == 3
