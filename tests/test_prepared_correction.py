"""2026-11-07: Build consumes the actual geometry/pixels prepared by the preview."""

import copy
import json
import shutil
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from beamxp.core.work_cache import WorkCache
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform import prepared_correction as preparation


@pytest.fixture
def prepared_case(tmp_path, monkeypatch):
    source = tmp_path / "vehicle.zip"
    original = np.full((16, 16, 4), 255, np.uint8)
    Image.fromarray(original).save(tmp_path / "colour.png")
    with zipfile.ZipFile(source, "w") as archive:
        archive.write(tmp_path / "colour.png", "vehicles/car/colour.png")
    members = ("vehicles/car/colour.png",)
    archive = rhd.VehicleArchive(source, members, {name: name for name in members},
                                {members[0]: (tmp_path / "colour.png").stat().st_size}, (), (), tmp_path / "source",
                                archive_paths=(source,))
    loaded = SimpleNamespace(tree=ET.ElementTree(ET.fromstring("<COLLADA><geometry/></COLLADA>")),
                             path=archive.workspace / "car.dae", unit_scale=1.)
    part = rhd.DaePart("dashboard", "dashboard", "dashboard", "dashboard", np.eye(4), ())
    config = replace(rhd.DEFAULT_RHD_CONFIG, write_debug_overlays=False, write_preview_png=False)
    cache = WorkCache(tmp_path / "cache")
    monkeypatch.setattr(preparation, "preparation_cache", lambda: cache)
    monkeypatch.setattr(rhd, "texture_bindings_for_parts", lambda *_: {members[0]: []})
    corrected = original.copy()
    corrected[2:4, 3:6, :3] = 0

    def compute(archive, _loaded, parts, output, _config, _mser, **kwargs):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        source_path = rhd.extract_archive_member(archive, members[0])
        scope = tuple(parts)
        layers = (("vehicles/car/main.materials.json", "dashboard"),)
        kwargs["pixel_sink"](members[0], scope, layers, corrected)
        dae = output / "dashboard_rhd.dae"
        local_image = output / "original.png"
        shutil.copyfile(source_path, local_image)
        dae.write_text(f"<COLLADA><image>{source_path.as_posix()}</image><geometry>prepared</geometry></COLLADA>")
        texture = rhd.RhdTextureResult(members[0], (16, 16), 1, 2, 0, 1., 0., 0., 1, 1,
            material_aliases=("dashboard",),
            report={"layer_kind": "colour", "texture": members[0], "changed_texels": 6,
                    "selected_parts": [{"key": part.key} for part in scope],
                    "part_scope": [part.key for part in scope], "material_layer_scope": layers,
                    "source_texture_path": str(source_path), "outputs": {"png": None, "dds": None}})
        report = {"config": {}, "outputs": {"dae_paths": [str(dae)]}, "dae_exports": [{"dae_path": str(dae),
                  "export_info": {"blender_texture": {"wired_materials": [
                      {"source_texture": str(source_path), "output_texture": str(local_image)}]}}}]}
        return rhd.PartPreview(dae, [texture], seconds=12.5, dae_paths=(dae,), report=report)

    compute_mock = Mock(side_effect=compute)
    monkeypatch.setattr(rhd, "export_parts_preview", compute_mock)

    def encode(_source, rgba, changed, output, stem, _kind, config, _log):
        path = output / f"{stem}_rhd.dds"
        path.write_bytes(rgba.tobytes())
        return None, path, None, {"codec": "test", "profile": config.bc7_profile}

    encode_mock = Mock(side_effect=encode)
    monkeypatch.setattr(rhd, "write_corrected_texture", encode_mock)
    return SimpleNamespace(archive=archive, loaded=loaded, part=part, config=config, cache=cache,
                           corrected=corrected, compute=compute_mock, encode=encode_mock, tmp=tmp_path)


def export(case, name, **kwargs):
    return preparation.export_prepared_parts(case.archive, case.loaded, [case.part], case.tmp / name,
                                             kwargs.pop("config", case.config), log=lambda *_: None, **kwargs)


def test_preview_result_builds_without_repeating_any_geometry_or_detection(prepared_case):
    case = prepared_case
    sink = Mock()
    preview = export(case, "preview", pixel_sink=sink)
    assert not preview.report["preparation"]["reused"]
    case.encode.assert_not_called()
    np.testing.assert_array_equal(sink.call_args.args[-1], case.corrected)
    preview.textures[0].report["changed_texels"] = -1
    old_workspace = case.archive.workspace
    shutil.rmtree(old_workspace)
    case.archive.workspace = case.tmp / "build-source"
    case.loaded.path = case.archive.workspace / "car.dae"
    result = export(case, "build", config=replace(case.config, bc7_profile="ultrafast", texture_job_workers=0))
    case.compute.assert_called_once()
    case.encode.assert_called_once()
    assert result.report["preparation"]["reused"]
    assert result.textures[0].report["changed_texels"] == 6
    assert result.textures[0].dds_path.is_file()
    assert result.textures[0].report["encoding"]["profile"] == "ultrafast"
    assert str(old_workspace.as_posix()) not in result.dae_path.read_text()
    assert case.archive.workspace.as_posix() in result.dae_path.read_text()
    assert Path(result.textures[0].report["source_texture_path"]).is_file()
    assert (case.tmp / "build/rhd_materials.json").is_file()
    assert (case.tmp / "build/original.png").read_bytes() == (case.tmp / "preview/original.png").read_bytes()
    assert json.loads(result.report_path.read_text())["preparation"]["reused"]
    np.testing.assert_array_equal(case.encode.call_args.args[1], case.corrected)


def test_background_preparation_defers_encoding_and_build_reuses_it(prepared_case):
    case = prepared_case
    export(case, "background", prepare_only=True)
    case.encode.assert_not_called()
    result = export(case, "build")
    assert result.report["preparation"]["reused"]
    assert case.compute.call_count == case.encode.call_count == 1


def test_identity_retains_sources_geometry_settings_material_and_part_scopes(prepared_case):
    case = prepared_case

    def key(**overrides):
        arguments = {"archive": case.archive, "loaded": case.loaded, "parts": [case.part],
                     "config": case.config, "mser_config": rhd.DEFAULT_CONFIG,
                     "relief_config": rhd.DEFAULT_RELIEF_DETECTION_CONFIG, "texture_member_scope": None,
                     "force_mirrored_part_keys": set(), "texture_parts": [case.part], "uv_flipped_materials": {}}
        return preparation.preparation_key(**{**arguments, **overrides})

    initial = key()
    assert key(config=replace(case.config, bc7_profile="ultrafast", texture_job_workers=0)) == initial
    assert key(texture_member_scope=set()) != initial
    assert key(texture_member_scope={"vehicles/car/colour.png"}) == initial
    assert key(force_mirrored_part_keys={case.part.key}) != initial
    assert key(uv_flipped_materials={"dashboard": frozenset({"baseColorMap"})}) != initial
    assert key(config=replace(case.config, steering_columns=(("dashboard", (0, 0, 0), (0, 1, 0), .1, ()),))) != initial
    assert key(parts=[replace(case.part, key="different")]) != initial
    assert key(texture_parts=[replace(case.part, key="different")]) != initial
    changed = copy.deepcopy(case.loaded)
    changed.tree.getroot().append(ET.Element("in-memory-edit"))
    assert key(loaded=changed) != initial
    archive = copy.deepcopy(case.archive)
    archive.material_switch_targets["dashboard"] = ("on",)
    assert key(archive=archive) != initial
    with zipfile.ZipFile(case.archive.path, "a") as source:
        source.writestr("source-changed", "new source")
    assert key() != initial


def test_concurrent_consumers_join_one_preparation(prepared_case):
    case = prepared_case
    compute = case.compute.side_effect

    def slow(*args, **kwargs):
        time.sleep(.1)
        return compute(*args, **kwargs)

    case.compute.side_effect = slow
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda name: export(case, name, prepare_only=True), ("first", "second")))
    case.compute.assert_called_once()
    assert sorted(result.report["preparation"]["reused"] for result in results) == [False, True]
    assert all(result.dae_path.is_file() for result in results)


def test_cancelled_preparation_cannot_publish_a_partial_result(prepared_case):
    case = prepared_case
    compute = case.compute.side_effect
    cancelled = False

    def cancel_after_compute(*args, **kwargs):
        nonlocal cancelled
        result = compute(*args, **kwargs)
        cancelled = True
        return result

    def check():
        if cancelled:
            raise CancelledError()

    case.compute.side_effect = cancel_after_compute
    with pytest.raises(CancelledError):
        export(case, "cancelled", check=check)
    assert not list(case.cache.directory.glob("*.npz"))
    case.compute.side_effect = compute
    result = export(case, "complete", prepare_only=True)
    assert not result.report["preparation"]["reused"]


def test_changed_source_during_preparation_is_rejected(prepared_case):
    case = prepared_case
    compute = case.compute.side_effect

    def replace_source(*args, **kwargs):
        result = compute(*args, **kwargs)
        with zipfile.ZipFile(case.archive.path, "a") as source:
            source.writestr("source-replaced", "replacement")
        return result

    case.compute.side_effect = replace_source
    with pytest.raises(RuntimeError, match="sources changed"):
        export(case, "cancelled")
    assert not list(case.cache.directory.glob("*.npz"))


def test_inline_pixels_migrate_without_repeating_preparation(prepared_case):
    from mesh_segmentation_transform.correction_work_cache import record_types

    case = prepared_case
    first = export(case, "first", prepare_only=True)
    key = first.report["preparation"]["key"]
    record = case.cache.load(key, record_types())
    pixel_store = preparation._pixel_cache(case.cache, key)
    record["pixels"] = [(member, parts, layers, pixel_store.load(pixel_key))
                        for member, parts, layers, pixel_key in record["pixels"]]
    record.pop("assets")
    case.cache.store(key, record)
    result = export(case, "built")
    case.compute.assert_called_once()
    assert result.report["preparation"]["reused"]
    stored = case.cache.load(key, record_types())
    assert all(isinstance(row[-1], str) for row in stored["pixels"])
    np.testing.assert_array_equal(case.encode.call_args.args[1], case.corrected)


def test_corrupt_referenced_pixels_reprepare_instead_of_shipping_missing_maps(prepared_case):
    from mesh_segmentation_transform.correction_work_cache import record_types

    case = prepared_case
    first = export(case, "first", prepare_only=True)
    key = first.report["preparation"]["key"]
    record = case.cache.load(key, record_types())
    pixel_store = preparation._pixel_cache(case.cache, key)
    pixel_store.path(record["pixels"][0][-1]).write_bytes(b"corrupt")
    result = export(case, "built")
    assert case.compute.call_count == 2
    assert not result.report["preparation"]["reused"]
    np.testing.assert_array_equal(case.encode.call_args.args[1], case.corrected)


def test_preparation_pruning_evicts_pixels_with_metadata_and_preserves_readers(tmp_path):
    cache = preparation._PreparationCache(tmp_path, max_bytes=0)
    for key in ("a" * 64, "b" * 64):
        cache.store(key, {"complete": True})
        preparation._pixel_cache(cache, key).store("c" * 64, np.zeros((4, 4, 4), np.uint8))
    with preparation.preparation_lock(tmp_path, "a" * 64):
        preparation._prune_preparations(cache, "keep")
    assert cache.path("a" * 64).is_file()
    assert (tmp_path / ("a" * 64)).is_dir()
    assert not cache.path("b" * 64).exists()
    assert not (tmp_path / ("b" * 64)).exists()


def test_failed_layer_does_not_publish_reusable_partial_preparation(prepared_case):
    case = prepared_case
    compute = case.compute.side_effect

    def partial(archive, loaded, parts, output, config, mser, **kwargs):
        result = compute(archive, loaded, parts, output, config, mser, **kwargs)
        kwargs["pixel_sink"]("failed-layer.png", tuple(parts), (("material", "failed"),), case.corrected)
        result.texture_failures = ({"texture": "failed-layer.png", "reason": "layer failed after pixels"},)
        return result

    case.compute.side_effect = partial
    first = export(case, "partial", prepare_only=True)
    assert first.texture_failures
    assert not list(case.cache.directory.glob("*.npz"))
    result = export(case, "retry", prepare_only=True)
    assert case.compute.call_count == 2
    assert not result.report["preparation"]["reused"]


def test_shared_preparation_preserves_order_sensitive_atlas_grouping(prepared_case):
    case = prepared_case
    # 2026-11-07: A path of four incompatible domain pairs packs into two
    # groups in source order, but sorting these names requires three groups.
    names = ("a", "c", "d", "b")
    parts = [replace(case.part, key=name) for name in names]
    masks = {}
    for index, name in enumerate(names):
        mirror, rigid = np.zeros(4, bool), np.zeros(4, bool)
        mirror[index] = True
        for neighbour in (index - 1, index + 1):
            if 0 <= neighbour < 4:
                rigid[neighbour] = True
        masks[name] = SimpleNamespace(mirror=mirror, rigid=rigid)
    compute = case.compute.side_effect

    def grouped(archive, loaded, supplied, output, config, mser, **kwargs):
        result = compute(archive, loaded, supplied, output, config, mser, **kwargs)
        jobs = [(SimpleNamespace(evidence_scope="material", part=part), masks[part.key])
                for part in kwargs["texture_part_scope"]]
        result.report["group_order"] = [[job.part.key for job, _mask in group]
                                         for group in rhd.group_shareable_jobs(jobs)]
        return result

    case.compute.side_effect = grouped
    result = preparation.export_prepared_parts(case.archive, case.loaded, parts, case.tmp / "source-order",
                                               case.config, prepare_only=True, log=lambda *_: None)
    assert result.report["group_order"] == [["a", "d"], ["c", "b"]]
    reordered = preparation.export_prepared_parts(case.archive, case.loaded, sorted(parts, key=lambda part: part.key),
        case.tmp / "different-order", case.config, prepare_only=True, log=lambda *_: None)
    assert reordered.report["group_order"] == [["a", "b"], ["c"], ["d"]]
    assert case.compute.call_count == 2
    assert result.report["preparation"]["key"] != reordered.report["preparation"]["key"]
