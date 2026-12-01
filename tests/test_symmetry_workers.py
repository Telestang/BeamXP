"""2026-11-12: Parallel sweeps retain effective source art and serial decisions."""

import pickle
from concurrent.futures import Future
from dataclasses import fields, is_dataclass, replace
from unittest.mock import Mock

import numpy as np
import pytest

from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as geometry
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform import symmetry_workers as workers
from mesh_segmentation_transform.correction_work_cache import SweepCache


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source.dae"
    path.write_text('''<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema">
    <asset><unit meter="1"/></asset><library_geometries><geometry id="quad"><mesh>
    <source id="positions"><float_array id="array" count="12">0 0 0 1 0 0 1 1 0 0 1 0</float_array>
    <technique_common><accessor source="#array" count="4" stride="3"/></technique_common></source>
    <vertices id="vertices"><input semantic="POSITION" source="#positions"/></vertices>
    <triangles count="2"><input semantic="VERTEX" source="#vertices" offset="0"/><p>0 1 2 0 2 3</p></triangles>
    </mesh></geometry></library_geometries><library_visual_scenes><visual_scene id="scene">
    <node id="left"><instance_geometry url="#quad"/></node>
    <node id="right"><translate>2 0 0</translate><instance_geometry url="#quad"/></node>
    </visual_scene></library_visual_scenes><scene><instance_visual_scene url="#scene"/></scene></COLLADA>''')
    return geometry.load_dae(path)


def assert_exact(left, right):
    if is_dataclass(left):
        for field in fields(left):
            if not field.name.endswith("_seconds"):
                assert_exact(getattr(left, field.name), getattr(right, field.name))
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_exact(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for before, after in zip(left, right, strict=True):
            assert_exact(before, after)
    else:
        assert left == right


def test_spawned_sweeps_match_serial_and_preserve_unsaved_geometry(source):
    # 2026-11-12: The path still contains the original quad. Reopening it in
    # each worker would silently lose this caller-owned parsed-geometry edit.
    geometry.parse_geometry(source, "quad").vertices[:, 0] += .25
    config = replace(rhd.DEFAULT_RHD_CONFIG, enable_correction_work_cache=False, texture_job_workers=2)
    expected = {part.key: rhd.sweep_part(source, part, config) for part in source.parts}
    cache = SweepCache(source)
    progress = []
    workers.prepare_sweeps(source, source.parts, config, cache, lambda _: None, progress.append)
    assert list(cache) == [part.key for part in source.parts]
    for key, result in expected.items():
        assert_exact(result, cache[key])
    assert [event["current"] for event in progress if event["event"] == "end"] == [1, 2]


def test_warm_sweeps_do_not_start_workers(source, monkeypatch):
    cache = SweepCache(source)
    cache.update({part.key: object() for part in source.parts})
    def forbidden(*_args, **_kwargs):
        raise AssertionError("warm sweeps started a pool")
    monkeypatch.setattr(workers, "texture_executor", forbidden)
    monkeypatch.setattr(rhd, "sweep_part", forbidden)
    workers.prepare_sweeps(source, source.parts, rhd.DEFAULT_RHD_CONFIG, cache, lambda _: None, None)


def test_persisted_sweeps_match_without_starting_workers(source, tmp_path, monkeypatch):
    from beamxp.core import constants

    monkeypatch.setattr(constants, "USER_DATA_DIR", tmp_path / "data")
    config = replace(rhd.DEFAULT_RHD_CONFIG, texture_job_workers=2)
    expected = {part.key: rhd.sweep_part(source, part, config) for part in source.parts}
    def forbidden(*_args, **_kwargs):
        raise AssertionError("persisted sweeps started work")
    monkeypatch.setattr(workers, "texture_executor", forbidden)
    monkeypatch.setattr(rhd, "sweep_part", forbidden)
    cache = SweepCache(source)
    workers.prepare_sweeps(source, source.parts, config, cache, lambda _: None, None)
    assert_exact(expected, cache)


def test_failed_worker_retries_only_its_mesh_after_pool_closes(source, monkeypatch):
    cache = SweepCache(source)
    closed = []
    results = {part.key: object() for part in source.parts}
    class Pool:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            closed.append(True)
        def submit(self, _function, part):
            future = Future()
            if part.key == source.parts[0].key:
                future.set_exception(RuntimeError("test failure"))
            else:
                future.set_result((results[part.key], ({}, {})))
            return future
    retried = []
    def retry(_loaded, part, _config, target):
        assert closed
        retried.append(part.key)
        target[part.key] = results[part.key]
    monkeypatch.setattr(workers, "texture_executor", lambda *_args, **_kwargs: Pool())
    monkeypatch.setattr(rhd, "sweep_part", retry)
    config = replace(rhd.DEFAULT_RHD_CONFIG, enable_correction_work_cache=False, texture_job_workers=2)
    progress = []
    workers.prepare_sweeps(source, source.parts, config, cache, lambda _: None, progress.append)
    assert retried == [source.parts[0].key]
    assert cache == results
    assert [event["current"] for event in progress if event["event"] == "end"] == [1, 2]


def test_mixed_initializer_shares_the_effective_dae_with_detection(source, tmp_path, monkeypatch):
    from mesh_segmentation_transform import correction_work_cache as caching
    from mesh_segmentation_transform.surgery_glyphs import _mixed_init

    geometry.parse_geometry(source, "quad").vertices[:, 0] += .25
    snapshot = tmp_path / "source.pickle"
    snapshot.write_bytes(pickle.dumps(source, protocol=5))
    seen = []
    monkeypatch.setattr(rhd, "_texture_worker_init", lambda *_args, **kwargs: seen.append(kwargs["loaded"]))
    digest = caching.xml_cache_digest(source.tree.getroot())
    monkeypatch.setattr(caching, "xml_cache_digest", Mock(side_effect=AssertionError("snapshot rehashed")))
    _mixed_init(snapshot, None, rhd.DEFAULT_RHD_CONFIG, None, None, tmp_path, digest)
    assert seen[0] is workers._SOURCE[0]
    assert workers._SOURCE[2].source_digest() == digest
    np.testing.assert_array_equal(seen[0].geometry_cache["quad"].vertices, source.geometry_cache["quad"].vertices)


def test_pixel_groups_hash_reopened_xml_once_per_worker_source(source, tmp_path, monkeypatch):
    from mesh_segmentation_transform import correction_work_cache as caching
    from mesh_segmentation_transform.glyph_evidence_cache import EvidenceRecipe

    archive = rhd.VehicleArchive(tmp_path, (), {}, {}, (), (), tmp_path)
    digest = Mock(wraps=caching.xml_cache_digest)
    monkeypatch.setattr(caching, "xml_cache_digest", digest)
    monkeypatch.setattr(rhd, "_TEXTURE_WORKER", {})
    observed = []

    def collect(_tasks, _output, context):
        observed.append(EvidenceRecipe(context).base)
        return []

    monkeypatch.setattr(rhd, "_run_texture_correction_task_group", collect)
    for revision in range(2):
        source.tree.getroot().set("revision", str(revision))
        source.tree.write(source.path, encoding="utf-8")
        rhd._texture_worker_init(archive, str(source.path), rhd.DEFAULT_RHD_CONFIG, rhd.DEFAULT_CONFIG,
                                 rhd.DEFAULT_RELIEF_DETECTION_CONFIG, tmp_path)
        for _ in range(3):
            rhd._run_texture_correction_task_group_in_worker((), tmp_path, str(tmp_path))
    assert digest.call_count == 2
    assert observed == [observed[0]] * 3 + [observed[3]] * 3
    assert observed[0] != observed[3]


def test_spawned_dae_exports_match_serial_with_duplicate_names_and_unsaved_art(source, tmp_path, monkeypatch):
    from mesh_segmentation_transform import dae_workers

    geometry.parse_geometry(source, "quad").vertices[:, 0] += .25
    parts = [replace(part, node_name="same") for part in source.parts]
    parts.append(parts[0])
    monkeypatch.setattr(rhd, "_part_preview_base_colours", lambda *_: {})
    outputs = []
    for count in (1, 2):
        config = replace(rhd.DEFAULT_RHD_CONFIG, enable_correction_work_cache=False, texture_job_workers=count)
        directory = tmp_path / str(count)
        directory.mkdir()
        result = dae_workers.export_daes(None, source, parts, config, {}, directory, {}, set(),
                                         lambda _: None, None)
        assert all(error is None for _path, _info, error, _seconds in result.values())
        assert [result[i][0].name for i in range(3)] == ["same_rhd.dae", "same_2_rhd.dae", "same_3_rhd.dae"]
        outputs.append([result[i][0].read_bytes() for i in range(3)])
    assert outputs[0] == outputs[1]
