"""2026-11-14: Preserve source indexing, weld identities and wrapped frames."""

import math
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from mesh_segmentation_transform import extract_uv_island_paths as paths
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd


def dae(namespace="", positions=True):
    vertex = '<input semantic="VERTEX" source="#v" offset="2"/>' if positions else ''
    mesh = f'''<mesh>
      <source id="uv"><float_array>0.1 0.2 99 0.8 0.2 99 0.1 0.9 99</float_array>
        <technique_common><accessor stride="3"/></technique_common></source>
      <source id="xyz"><float_array>0.0005 0.0015 -0.0005 99 1 0 0 99 0 1 0 99</float_array>
        <technique_common><accessor stride="4"/></technique_common></source>
      <vertices id="v"><input semantic="POSITION" source="#xyz"/></vertices>
      <triangles material="m"><input semantic="TEXCOORD" source="#uv" offset="1"/>
        <input semantic="NORMAL" source="#ignored" offset="2"/>{vertex}
        <p>7 0 0 7 1 1 7 2 2</p></triangles>
      <triangles material="m"><input semantic="TEXCOORD" source="#uv" offset="1"/>
        <input semantic="NORMAL" source="#ignored" offset="2"/>{vertex}
        <p>7 2 2 7 1 1 7 0 0</p></triangles>
      <triangles material="other"><p>malformed but outside requested material</p></triangles>
    </mesh>'''
    attr = f' xmlns="{namespace}"' if namespace else ''
    return ET.fromstring(f'<COLLADA{attr}><library_geometries>'
                         f'<geometry id="a">{mesh}</geometry><geometry id="b">{mesh}</geometry>'
                         '</library_geometries></COLLADA>')


@pytest.mark.parametrize("namespace", ["", "http://www.collada.org/2005/11/COLLADASchema"])
@pytest.mark.parametrize("positions", [True, False])
def test_material_gathers_preserve_scope_strides_order_and_missing_positions(namespace, positions):
    root = dae(namespace, positions)
    with patch.object(paths, "_find_source", wraps=paths._find_source) as decode:
        triangles, surfaces, stats = paths._triangles_for_material(root, "m", frozenset({"a"}))
    first = [(0.1, 0.2), (0.8, 0.2), (0.1, 0.9)]
    points = [(0, 2, 0), (1000, 0, 0), (0, 1000, 0)] if positions else [None] * 3
    assert triangles == [first, first[::-1]]
    assert surfaces == [points, points[::-1]]
    assert stats == {"geometries": 1, "triangles": 2, "uv_min": [0.1, 0.2], "uv_max": [0.8, 0.9]}
    assert decode.call_count == (2 if positions else 1)
    packed, keys, packed_stats = paths._triangles_for_material(root, "m", frozenset({"a"}), _packed=True)
    np.testing.assert_array_equal(packed, triangles)
    assert packed_stats == stats
    assert paths._corner_ids(packed, keys) == paths._corner_ids(triangles, surfaces)
    prepared = paths.prepare_discontinuous_edges(root, "m", geometry_ids=frozenset({"a"}))
    assert prepared.stats["unique_triangles"] == 1
    assert prepared.stats["discontinuous_edges"] == 3


def test_missing_material_and_malformed_referenced_values_still_fail():
    root = dae()
    with pytest.raises(ValueError, match="No triangles"):
        paths._triangles_for_material(root, "missing")
    root.find(".//source/float_array").text = "0 1 invalid"
    with pytest.raises(ValueError):
        paths._triangles_for_material(root, "m")


@pytest.mark.parametrize("magnitude", [1.0, 1e20])
def test_corner_id_equality_matches_scalar_keys_with_missing_positions_and_large_integers(magnitude):
    uv = [[(0.000000005, -0.000000015), (magnitude, 1.), (0., 0.)]] * 3
    surfaces = [[None, (round(magnitude * 1000), 0, 0), (0, 0, 0)],
                [(0, 0, 0), (round(magnitude * 1000), 0, 0), None],
                [None, (0, 0, 0), (0, 0, 0)]]
    actual = np.asarray(paths._corner_ids(uv, surfaces)).ravel()
    expected = [paths._corner_key(*p, s) for tri, row in zip(uv, surfaces) for p, s in zip(tri, row)]
    for i, key in enumerate(expected):
        assert [key == other for other in expected] == (actual == actual[i]).tolist()


def scalar_frames(triangles, surfaces, width, height):
    # 2026-11-14: Reference from the pre-batch implementation; retain its
    # scalar clipping and float32 bound construction, including zero-pixel faces.
    frames = []
    for triangle, surface in zip(triangles, surfaces):
        image_x, image_y, _, usable = rhd._surface_pixel_frame(
            np.asarray([triangle], dtype=float), np.asarray([surface], dtype=float), width, height)
        if not usable[0]:
            continue
        low, high = triangle.min(axis=0), triangle.max(axis=0)
        for u in range(math.floor(low[0]), math.floor(high[0]) + 1):
            for v in range(math.floor(low[1]), math.floor(high[1]) + 1):
                clipped = rhd.clip_to_unit_tile(triangle - (u, v))
                if len(clipped) < 3:
                    continue
                points = rhd._triangle_pixel_points(clipped, width, height)
                box = (float(points[:, 0].min()), float(points[:, 1].min()),
                       float(points[:, 0].max() + 1.0), float(points[:, 1].max() + 1.0))
                frames.append((box, image_x[0].copy(), image_y[0].copy()))
    return frames


@pytest.mark.parametrize("size", [(1, 1), (257, 129), (4096, 2048)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_frames_preserve_wrapping_degeneracy_order_and_float32_bounds(size, dtype):
    rng = np.random.default_rng(20261114)
    uv = np.concatenate((rng.uniform(0, 1, (40, 3, 2)), rng.uniform(-1, 2, (30, 3, 2)),
                         [[[0, 0], [1, 0], [0, 1]], [[0.5, 0.5]] * 3,
                          [[0.4, 0.4], [0.40001, 0.4], [0.4, 0.40001]]]))
    uv = uv.astype(dtype)
    xyz = rng.normal(size=(len(uv), 3, 3))
    expected = scalar_frames(uv, xyz, *size)
    with patch.object(rhd, "_surface_pixel_frame", wraps=rhd._surface_pixel_frame) as frame:
        actual = rhd.skew_triangle_frames(tuple(uv), tuple(xyz), *size)
    assert frame.call_count == 1
    assert len(actual) == len(expected)
    for found, reference in zip(actual, expected):
        assert found[0] == reference[0]
        np.testing.assert_array_equal(found[1], reference[1])
        np.testing.assert_array_equal(found[2], reference[2])


def test_frames_keep_empty_and_unequal_sequence_behavior():
    uv = tuple(np.array([[0., 0.], [.5, 0.], [0., .5]]) for _ in range(2))
    xyz = (np.column_stack((uv[0], np.zeros(3))),)
    assert rhd.skew_triangle_frames((), xyz, 32, 32) == ()
    assert len(rhd.skew_triangle_frames(uv, xyz, 32, 32)) == 1
