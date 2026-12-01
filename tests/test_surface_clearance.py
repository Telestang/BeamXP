"""2026-11-12: Batched clearance retains scalar-cell distances, ties and signs."""

from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from mesh_segmentation_transform import surface_clearance as clearance
from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
    _nearest_triangle_distances,
)
from mesh_segmentation_transform.surface_clearance import signed_clearances


def assert_matches_exhaustive(points, triangles):
    # 2026-12-01: Each short point block runs the exhaustive kernel over
    # every authored face, including squared-distance ties before the sqrt.
    expected = np.empty(len(points))
    expected_index = np.empty(len(points), dtype=np.int64)
    for start in range(0, len(points), 17):
        batch = slice(start, start + 17)
        expected[batch] = _nearest_triangle_distances(
            points[batch], triangles, nearest=expected_index[batch])
    actual_index = np.empty_like(expected_index)
    actual = _nearest_triangle_distances(points, triangles, chunk=89, nearest=actual_index)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    np.testing.assert_array_equal(actual_index, expected_index)
    return actual_index


@pytest.mark.parametrize(("scale", "offset"), [(1e-70, 0.), (1e-8, 0.), (1., 0.), (1., 1e13), (1e42, 0.)])
def test_spatial_pruning_matches_exhaustive_distances_and_first_triangle(scale, offset):
    rng = np.random.default_rng(20261201)
    short = rng.normal(size=(80, 1, 3)) + .04 * rng.normal(size=(80, 3, 3))
    long = np.array([[[-10., -10, 0], [10, -10, 0], [0, 10, 0]]])
    almost_collinear = np.array([[[0., 0, 0], [1, 1, 1], [2, 2, 2 + 1e-14]]])
    triangles = offset + scale * np.concatenate((long, short, almost_collinear, long[:, [0, 2, 1]], short))
    points = offset + scale * np.concatenate(([[0, 0, -.003]], rng.normal(size=(631, 3)), short[:, 0]))
    winners = assert_matches_exhaustive(points, triangles)
    assert winners[0] == 0  # the authored winding determines the clearance sign


@pytest.mark.parametrize("case", ["float32", "nonfinite", "point_faces"])
def test_distance_fallbacks_and_duplicate_degenerate_faces(case):
    rng = np.random.default_rng(419)
    points = rng.normal(size=(516, 3))
    triangles = rng.normal(size=(74, 3, 3))
    if case == "float32":
        points, triangles = points.astype(np.float32), triangles.astype(np.float32)
    elif case == "nonfinite":
        triangles[31, 0, 1] = np.nan
        points[15, 2] = np.inf
    else:
        triangles = np.broadcast_to(triangles[0, 0], triangles.shape)
    with np.errstate(invalid="ignore"):
        assert_matches_exhaustive(points, triangles)


def scalar_cells(points, triangles, normals, low, high, band, memo, nearest_distances):
    # 2026-11-12: Reference the original one-cell-at-a-time calculation,
    # including its per-block bounds and nearest-triangle tie ordering.
    cells = np.floor(points / band).astype(np.int64)
    order = np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0]))
    ordered, ordered_cells = points[order], cells[order]
    boundaries = np.r_[0, np.flatnonzero(np.any(np.diff(ordered_cells, axis=0), axis=1)) + 1, len(points)]
    values = np.full(len(points), np.nan, dtype=float)
    for start, stop in pairwise(boundaries):
        block = ordered[start:stop]
        key = tuple(ordered_cells[start])
        candidates = memo.get(key)
        if candidates is None:
            candidates = np.flatnonzero(np.all(
                (high >= np.asarray(key) * band - band)
                & (low <= (np.asarray(key) + 1) * band + band), axis=1))
            memo[key] = candidates
        if len(candidates) == 0:
            continue
        candidates = candidates[np.all(
            (high[candidates] >= block.min(axis=0) - band)
            & (low[candidates] <= block.max(axis=0) + band), axis=1)]
        if len(candidates) == 0:
            continue
        nearest = np.zeros(len(block), dtype=np.int64)
        chunk = max(256, min(8192, 65536 // len(candidates)))
        distance = nearest_distances(block, triangles[candidates], chunk=chunk, nearest=nearest)
        nearest = candidates[nearest]
        side = np.einsum("ij,ij->i", block - triangles[nearest, 0], normals[nearest])
        values[order[start:stop]] = np.where(
            distance <= band, np.where(side < 0.0, -distance, distance), np.nan)
    return values


@pytest.mark.parametrize("band", [.01, .1, 1.])
def test_exact_random_surfaces_boundaries_and_shared_reflection_cells(band):
    rng = np.random.default_rng(3201)
    triangles = rng.normal(size=(29, 3, 3))
    triangles = np.concatenate((triangles, triangles[:1, [0, 2, 1]], np.zeros((1, 3, 3))))
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    points = np.concatenate((rng.normal(size=(211, 3)), triangles.reshape(-1, 3),
                             [[0, 0, band], [0, 0, np.nextafter(band, np.inf)], [0, 0, -band]]))
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    old_memo, new_memo = {}, {}
    for samples in (points, points * [-1, 1, 1]):
        expected = scalar_cells(samples, triangles, normals, low, high, band, old_memo, _nearest_triangle_distances)
        actual = signed_clearances(samples, triangles, normals, low, high, band, new_memo, _nearest_triangle_distances)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    assert old_memo.keys() == new_memo.keys()
    for key, value in old_memo.items():
        np.testing.assert_array_equal(value, new_memo[key])


def test_shared_plane_batches_calls_without_changing_opposite_winding_ties():
    triangle = np.array([[-2., -2, 0], [2, -2, 0], [0, 2, 0]])
    triangles = np.array([triangle, triangle[[0, 2, 1]]])
    normals = np.array([[0., 0, 1], [0, 0, -1]])
    x, y = np.meshgrid(np.linspace(-.25, .25, 50), np.linspace(-.25, .25, 50))
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -.001)))
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    old, new = Mock(wraps=_nearest_triangle_distances), Mock(wraps=_nearest_triangle_distances)
    expected = scalar_cells(points, triangles, normals, low, high, .005, {}, old)
    actual = signed_clearances(points, triangles, normals, low, high, .005, {}, new)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    assert np.all(actual < 0)
    assert old.call_count == len(points) and new.call_count == 1


@pytest.mark.parametrize("count", [99_999, 100_000, 100_003])
@pytest.mark.parametrize("chunk", [256, 8192])
def test_parallel_chunks_keep_distance_bits_and_ties_at_threshold_and_remainder(count, chunk):
    rng = np.random.default_rng(20261113)
    points = rng.uniform(-.5, .5, size=(count, 3))
    triangle = np.array([[-2., -2, 0], [2, -2, 0], [0, 2, 0]])
    triangles = np.array([triangle, triangle[[0, 2, 1]], np.zeros((3, 3))])
    before_index, after_index = np.zeros(count, np.int64), np.zeros(count, np.int64)
    expected = _nearest_triangle_distances(points, triangles, chunk=chunk, nearest=before_index)
    with clearance.clearance_query_workers():
        actual = clearance._parallel_distances(_nearest_triangle_distances, points, triangles, chunk, after_index)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    np.testing.assert_array_equal(after_index, before_index)


def test_parallel_clearances_preserve_reflection_cells_signs_and_nan_bits(monkeypatch):
    monkeypatch.setenv("BEAMXP_CLEARANCE_COMPUTE", "cpu")
    monkeypatch.setattr(clearance.os, "cpu_count", lambda: 4)
    factory = Mock(wraps=ThreadPoolExecutor)
    monkeypatch.setattr(clearance, "ThreadPoolExecutor", factory)
    rng = np.random.default_rng(20261113)
    points = rng.uniform(-.05, .05, size=(100_003, 3))
    points[:, 2] *= 2
    triangle = np.array([[-.02, -.02, 0], [.02, -.02, 0], [0, .02, 0]])
    triangles = np.array([triangle, triangle[[0, 2, 1]]])
    normals = np.array([[0., 0, 1], [0, 0, -1]])
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    serial_memo, parallel_memo = {}, {}
    for samples in (points, points * [-1, 1, 1]):
        expected = signed_clearances(samples, triangles, normals, low, high, .1,
                                     serial_memo, _nearest_triangle_distances)
        with clearance.clearance_query_workers():
            actual = signed_clearances(samples, triangles, normals, low, high, .1,
                                       parallel_memo, _nearest_triangle_distances)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        assert np.isnan(actual).any() and (actual < 0).any() and (actual > 0).any()
    assert factory.call_count == 2
    assert serial_memo.keys() == parallel_memo.keys()
    for key, value in serial_memo.items():
        np.testing.assert_array_equal(value, parallel_memo[key])


def test_query_pool_is_lazy_reused_by_nested_sweeps_and_closed_after_failure(monkeypatch):
    made = []
    def create(**kwargs):
        executor = ThreadPoolExecutor(**kwargs)
        made.append(executor)
        return executor
    monkeypatch.setattr(clearance, "ThreadPoolExecutor", create)
    monkeypatch.setattr(clearance.os, "cpu_count", lambda: 4)
    def distance(points, triangles, *, chunk, nearest):
        return np.zeros(len(points))
    points = np.zeros((100_003, 3))
    indices = np.zeros(len(points), np.int64)
    with pytest.raises(RuntimeError, match="cancelled"), clearance.clearance_query_workers():
        assert not made
        clearance._parallel_distances(distance, points, None, 8192, indices)
        with clearance.clearance_query_workers():
            clearance._parallel_distances(distance, points, None, 8192, indices)
        assert len(made) == 1
        assert made[0].submit(lambda: 7).result() == 7
        raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError):
        made[0].submit(lambda: 7)
    with clearance.clearance_query_workers():
        clearance._parallel_distances(distance, points, None, 8192, indices)
    assert len(made) == 2


def test_cached_sweep_and_small_queries_do_not_start_workers(monkeypatch):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    monkeypatch.setattr(clearance, "ThreadPoolExecutor", Mock(side_effect=AssertionError("unneeded pool")))
    cached = object()
    assert rhd.sweep_part(None, SimpleNamespace(key="mesh"), None, {"mesh": cached}) is cached
    function = Mock(return_value=np.zeros(3))
    with clearance.clearance_query_workers():
        clearance._parallel_distances(function, np.zeros((3, 3)), None, 256, np.zeros(3, np.int64))
    assert function.call_count == 1
