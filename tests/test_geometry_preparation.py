"""2026-11-13: Shared preparation preserves seams, UV coverage and paint order."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from mesh_segmentation_transform import extract_uv_island_paths as paths
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform.production_texture_detection import (
    ProductionDetectionSession,
)


def geometry_data():
    triangles = [
        [(0., 0.), (.5, 0.), (0., .5)],
        [(.5, 0.), (.5, .5), (0., .5)],
        [(0., .5), (.5, 0.), (0., 0.)],
        [(0., 0.), (.5, 0.), (0., .5)],
        [(-.2, .3), (.4, .3), (.4, 1.2)],
        [(1., 0.), (1., 1.), (.75, 1.)],
        [(.25, .25)] * 3,
    ]
    surfaces = [[(round(u * 1000), round(v * 1000), 1000 if i == 3 else 0)
                 for u, v in triangle] for i, triangle in enumerate(triangles)]
    stats = {"geometries": 3, "triangles": len(triangles), "uv_min": [-.2, 0.], "uv_max": [1., 1.2]}
    return triangles, surfaces, stats


def result_digest(result):
    def serialise(value):
        if isinstance(value, np.ndarray):
            return {"shape": value.shape, "dtype": value.dtype.str,
                    "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
        raise TypeError(type(value))
    return hashlib.sha256(json.dumps(result, default=serialise, sort_keys=True).encode()).hexdigest()


# 2026-11-13: Generated from the pre-refactor implementation on this fixture.
# Include collect_regions to preserve all existing return values, not just pixels.
SEAM_REFERENCE = {
    ((17, 11), False): '1f8812a8802bd3c64c52e6f54759d07dda58cb716f9e1bc1867209328ce1a03c',
    ((17, 11), True): '24058c72a9e0278e40ef143b53a07e2045b8c59f4568062d29a90e6dbec913c1',
    ((64, 32), False): '3c3ce6236e52baa9793f2407499db01c3fe4a9dcd0fc715139ea2f8eb4504f30',
    ((64, 32), True): 'd0a768e7f4ff2bada4192273e0227885464b7657696fdc8e65a590f641a39062',
    ((257, 257), False): '52dad3e5489c283295505fa0999782f0398b08a56b6fedce5d5d157301100d0c',
    ((257, 257), True): '2ff1a47872e4ca0756e842eef238a71bccf71ade0f9bb592bbcbdcdac7001057',
}


@pytest.mark.parametrize("size", [(17, 11), (64, 32), (257, 257)])
@pytest.mark.parametrize("collect_regions", [False, True])
def test_seams_match_pre_refactor_pixels_stats_and_region_outputs(size, collect_regions):
    with patch.object(paths, "_triangles_for_material", return_value=geometry_data()):
        prepared = paths.prepare_discontinuous_edges(None, "m", collect_regions)
        direct = paths.discontinuous_edge_extents(None, "m", size, collect_regions)
    reused = paths.discontinuous_edge_extents(None, "m", size, collect_regions, prepared=prepared)
    expected = SEAM_REFERENCE[(size, collect_regions)]
    assert result_digest(direct) == expected
    assert result_digest(reused) == expected
    reused[1]["uv_min"][0] = 999
    assert prepared.stats["uv_min"] == [-.2, 0.]


def test_seam_session_shares_geometry_across_sizes_but_scopes_sources_symbols_and_geometry_ids():
    root = ET.Element("COLLADA")
    loaded = SimpleNamespace(tree=ET.ElementTree(root))
    other = SimpleNamespace(tree=ET.ElementTree(ET.Element("COLLADA")))
    session = ProductionDetectionSession()
    with patch.object(paths, "_triangles_for_material", return_value=geometry_data()) as extract:
        for size in ((17, 11), (64, 32), (257, 257)):
            expected = rhd.material_mesh_seam_extents(loaded, {"a"}, size)
            actual = rhd.material_mesh_seam_extents(loaded, {"a"}, size, detection_session=session)
            np.testing.assert_array_equal(actual, expected)
        assert extract.call_count == 4
        for source, symbols, ids in ((other, {"a"}, None), (loaded, {"b"}, None),
                                     (loaded, {"a"}, frozenset({"mesh"}))):
            rhd.material_mesh_seam_extents(source, symbols, (17, 11), ids, detection_session=session)
        assert extract.call_count == 7


def test_seam_session_joins_concurrent_work_and_retries_failure():
    session = ProductionDetectionSession()
    started, release = Event(), Event()
    def produce():
        started.set()
        assert release.wait(5)
        return object()
    work = Mock(side_effect=produce)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(session.mesh_seam_geometry, "mesh", work)
        assert started.wait(5)
        second = pool.submit(session.mesh_seam_geometry, "mesh", work)
        release.set()
        assert first.result() is second.result()
    assert work.call_count == 1
    attempt = Mock(side_effect=[ValueError("bad source"), "recovered"])
    with pytest.raises(ValueError, match="bad source"):
        session.mesh_seam_geometry("retry", attempt)
    assert session.mesh_seam_geometry("retry", attempt) == "recovered"


def test_seam_rasters_survive_session_and_respect_all_source_inputs(monkeypatch, tmp_path):
    from beamxp.core import constants
    from mesh_segmentation_transform.correction_work_cache import SweepCache

    monkeypatch.setattr(constants, "USER_DATA_DIR", tmp_path)
    loaded = SimpleNamespace(tree=ET.ElementTree(ET.Element("COLLADA")))

    def run(symbol="a", size=(17, 11), ids=None):
        session = ProductionDetectionSession(seam_source=(loaded, SweepCache(loaded).source_digest))
        return rhd.material_mesh_seam_extents(loaded, {symbol}, size, ids, detection_session=session)

    with patch.object(paths, "_triangles_for_material", return_value=geometry_data()) as extract:
        first = run()
        np.testing.assert_array_equal(run(), first)
        assert extract.call_count == 1
        run(symbol="b")
        run(size=(11, 17))
        run(ids=frozenset({"panel"}))
        loaded.tree.getroot().set("revision", "2")
        run()
        assert extract.call_count == 5
        extract.side_effect = ValueError("incomplete mesh")
        assert run("bad") is None
        extract.side_effect = None
        np.testing.assert_array_equal(run("bad"), first)
        assert extract.call_count == 7


@pytest.mark.parametrize("size", [(17, 11), (64, 32), (1, 1)])
def test_shared_polygons_preserve_wraps_degenerates_conflicts_and_axis_overwrites(size):
    triangles = [np.asarray(t) for t in geometry_data()[0]]
    axes = np.asarray([rhd.AXIS_HORIZONTAL, rhd.AXIS_VERTICAL, rhd.AXIS_UNKNOWN,
                       rhd.AXIS_VERTICAL, rhd.AXIS_HORIZONTAL, rhd.AXIS_VERTICAL, rhd.AXIS_HORIZONTAL])
    # 2026-11-13: Independent pre-existing rasteriser supplies coverage; the
    # last known axis wins overlaps and unknown axes never erase a prior one.
    expected, _ = paths._rasterise_triangles(triangles, *size)
    axis_expected = np.zeros(expected.shape, np.uint8)
    for triangle, axis in zip(triangles, axes):
        if axis != rhd.AXIS_UNKNOWN:
            mask, _ = paths._rasterise_triangles([triangle], *size)
            axis_expected[mask > 0] = axis
    polygons = tuple(tuple(rhd._uv_pixel_polygons(t, *size)) for t in triangles)
    with patch.object(rhd, "clip_to_unit_tile", side_effect=AssertionError("clipped twice")):
        actual = rhd.rasterise_uv_triangles(triangles, *size, polygons=polygons)
        axis_actual = rhd.rasterise_axis_map(triangles, axes, *size, polygons=polygons)
    np.testing.assert_array_equal(actual, expected > 0)
    np.testing.assert_array_equal(axis_actual, axis_expected)


def test_production_mask_build_prepares_mirrored_polygons_only_once():
    triangles = [np.asarray(t) for t in geometry_data()[0]]
    surfaces = [np.column_stack((t, np.zeros(3))) for t in triangles]
    part = SimpleNamespace(key="part", node_id="part", node_name="part", label="part")
    with patch.object(rhd, "split_mirrored_and_rigid", return_value=(triangles, [], surfaces)), \
            patch.object(rhd, "prepare_pixel_polygons", wraps=rhd.prepare_pixel_polygons) as prepare:
        masks = rhd.build_domain_masks(None, [part], {"m"}, (32, 16), rhd.DEFAULT_RHD_CONFIG,
                                       log=lambda _: None)
    assert masks.axis_map is not None
    # 2026-11-14: Both rasterisers consume one nonempty polygon preparation;
    # the separate rigid-mask request is empty in this fixture.
    nonempty = [call for call in prepare.call_args_list if len(call.args[0])]
    assert len(nonempty) == 1
    assert nonempty[0].args[0] == triangles
