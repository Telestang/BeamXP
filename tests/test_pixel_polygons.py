"""2026-11-14: Preserve UV boundaries, overlap precedence and cropped masks."""

from unittest.mock import Mock

import numpy as np
import pytest

from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform.pixel_polygons import prepare_pixel_polygons


@pytest.mark.parametrize("size", [(1, 1), (3, 5), (37, 29), (4096, 2048)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_prepared_polygons_match_tile_walk_for_rounding_wraps_and_degeneracy(size, dtype):
    rng = np.random.default_rng(20261114)
    triangles = list(rng.uniform(0, .999, (100, 3, 2)).astype(dtype))
    triangles += list(rng.uniform(-1.2, 2.2, (20, 3, 2)).astype(dtype))
    triangles += [np.array(t, dtype=dtype) for t in [
        [[0, 0], [1, 0], [1, 1]], [[.25, .125], [.75, .625], [.25, .625]],
        [[.5, .5], [.5, .5], [.5, .5]], [[0, 0], [.25, .25], [.75, .75]],
        [[-0., .1], [.5, .1], [.5, np.nextafter(1., 0.)]],
    ]]
    saved = [triangle.copy() for triangle in triangles]
    actual = prepare_pixel_polygons(triangles, *size, rhd._uv_pixel_polygons)
    expected = tuple(tuple(rhd._uv_pixel_polygons(t, *size)) for t in triangles)
    for before, source, aa, bb in zip(saved, triangles, actual, expected):
        np.testing.assert_array_equal(before, source)
        assert len(aa) == len(bb)
        for a, b in zip(aa, bb):
            np.testing.assert_array_equal(a, b)
            assert a.dtype == np.int32
            assert not np.shares_memory(a, source)


def test_in_tile_batch_only_visits_fallback_for_boundary_and_wrapped_polygons():
    ordinary = np.array([[.1, .1], [.9, .1], [.1, .9]])
    crossing = ordinary + [1, 0]
    boundary = ordinary.copy()
    boundary[1, 0] = 1
    fallback = Mock(wraps=rhd._uv_pixel_polygons)
    actual = prepare_pixel_polygons([ordinary, crossing, boundary, ordinary], 64, 64, fallback)
    assert fallback.call_count == 2
    np.testing.assert_array_equal(actual[0], actual[3])
    assert prepare_pixel_polygons([], 64, 64, fallback) == ()


def test_non_triangle_and_mixed_length_polygons_retain_scalar_path():
    quad = np.array([[.1, .1], [.5, .1], [.9, .1], [.9, .9]])
    triangle = quad[[0, 2, 3]]
    for polygons in [[quad], [quad, triangle]]:
        actual = prepare_pixel_polygons(polygons, 64, 64, rhd._uv_pixel_polygons)
        for a, source in zip(actual, polygons):
            np.testing.assert_array_equal(a, tuple(rhd._uv_pixel_polygons(source, 64, 64)))


def test_coverage_and_axes_retain_overlap_order_and_ignore_unknown_axes():
    triangles = [np.array([[.1, .1], [.9, .1], [.1, .9]]),
                 np.array([[.2, .2], [.8, .2], [.2, .8]]),
                 np.array([[.3, .3], [.7, .3], [.3, .7]])]
    axes = [rhd.AXIS_HORIZONTAL, rhd.AXIS_VERTICAL, rhd.AXIS_UNKNOWN]
    polygons = tuple(tuple(rhd._uv_pixel_polygons(t, 64, 32)) for t in triangles)
    np.testing.assert_array_equal(rhd.rasterise_uv_triangles(triangles, 64, 32),
                                  rhd.rasterise_uv_triangles(triangles, 64, 32, polygons=polygons))
    expected = rhd.rasterise_axis_map(triangles, axes, 64, 32, polygons=polygons)
    np.testing.assert_array_equal(rhd.rasterise_axis_map(triangles, axes, 64, 32), expected)
    triangles[-1] = np.full((3, 2), np.nan)
    np.testing.assert_array_equal(rhd.rasterise_axis_map(triangles, axes, 64, 32), expected)


@pytest.mark.parametrize("padding", [0, 3, 100])
def test_cropped_raster_matches_visible_full_canvas_with_wrapping_and_padding(padding):
    triangles = [np.array([[.1, .1], [.7, .1], [.1, .7]]),
                 np.array([[.9, .3], [1.2, .3], [.9, .8]])]
    width, height = 39, 31
    polygons = tuple(tuple(rhd._uv_pixel_polygons(t, width, height)) for t in triangles)
    mask = np.ones((height, width), bool)
    mask[:5] = False
    mask[:, :3] = False
    visible = rhd.rasterise_uv_triangles(triangles, width, height, polygons=polygons) & mask
    yy, xx = np.nonzero(visible)
    bounds = (max(int(xx.min()) - padding, 0), max(int(yy.min()) - padding, 0),
              min(int(xx.max()) + padding + 1, width), min(int(yy.max()) + padding + 1, height))
    actual = rhd.rasterise_uv_triangles_crop(triangles, mask, padding)
    assert actual.bounds == bounds
    x0, y0, x1, y1 = bounds
    np.testing.assert_array_equal(actual.mask, visible[y0:y1, x0:x1])
    assert rhd.rasterise_uv_triangles_crop(triangles, np.zeros_like(mask), padding) is None


def test_prepared_polygon_arguments_preserve_source_list_limits():
    triangle = np.array([[.1, .1], [.9, .1], [.1, .9]])
    extra = np.array([[.6, .6], [.9, .6], [.9, .9]])
    polygons = tuple(tuple(rhd._uv_pixel_polygons(t, 32, 32)) for t in [triangle, extra])
    np.testing.assert_array_equal(rhd.rasterise_uv_triangles([triangle], 32, 32, polygons=polygons),
                                  rhd.rasterise_uv_triangles([triangle], 32, 32, polygons=polygons[:1]))
    np.testing.assert_array_equal(rhd.rasterise_axis_map([triangle], [1, 2], 32, 32, polygons=polygons),
                                  rhd.rasterise_axis_map([triangle], [1], 32, 32, polygons=polygons[:1]))
