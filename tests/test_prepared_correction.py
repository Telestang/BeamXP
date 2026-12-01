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

REAL_WRITE_CORRECTED_TEXTURE = rhd.write_corrected_texture


def test_extracted_members_probe_only_the_local_workspace(tmp_path, monkeypatch):
    assets = tmp_path / "vehicles" / "car"
    assets.mkdir(parents=True)
    for name in ("a.dds", "b.dds", "foreign.png"):
        (assets / name).touch()
    members = ("vehicles/car/b.dds", "vehicles/car/missing.dds", "vehicles/car/a.dds")
    archive = SimpleNamespace(workspace=tmp_path, members=members)
    monkeypatch.setattr(Path, "is_file", Mock(side_effect=AssertionError("probed archive member")))
    assert preparation._extracted_members(archive, lambda: None) == [members[0], members[2]]


def test_geometry_edit_identity_keeps_all_pixel_inputs_and_forced_adoption_roles(prepared_case):
    case = prepared_case
    neighbour = replace(case.part, key='neighbour')
    case.loaded.parts = [case.part, neighbour]

    def keys(parts, pixels, props=(), forced=()):
        config = replace(case.config, adoptable_prop_meshes=props)
        return preparation.preparation_key(case.archive, case.loaded, parts, config, rhd.DEFAULT_CONFIG,
            rhd.DEFAULT_RELIEF_DETECTION_CONFIG, None, forced, pixels, {}, geometry_scope=True)

    old = keys([case.part], [case.part])
    added = keys(case.loaded.parts, [case.part], ('neighbour',))
    assert added[0] != old[0] and added[1] == old[1]
    assert keys(case.loaded.parts, case.loaded.parts)[1] != old[1]
    assert keys(case.loaded.parts, [case.part], ('neighbour',), ('neighbour',))[1] != keys(
        case.loaded.parts, [case.part], (), ('neighbour',))[1]


def test_new_unchecked_mesh_that_changes_adoption_requires_full_preparation(prepared_case, monkeypatch):
    from mesh_segmentation_transform import mesh_adoption
    from mesh_segmentation_transform.prepared_geometry_edits import adapt_geometry

    case = prepared_case
    panel = replace(case.part, key='panel', node_name='panel')
    case.loaded.parts = [case.part, panel]
    row = {'source_part': {'key': case.part.key}, 'dae_path': str(case.tmp / 'dashboard_rhd.dae')}
    result = SimpleNamespace(failed_parts=(), texture_failures=(), textures=[], report={
        'selected_parts': [row['source_part']], 'dae_exports': [row], 'runtime_display_uv_flip_aliases': []})

    def sweep(_loaded, part, _config, cache):
        cache[part.key] = part

    monkeypatch.setattr(rhd, 'sweep_part', sweep)
    owners = (('panel', ('body',)), ('dashboard', ('body',)))
    slots = (('panel', 'body_slot'), ('dashboard', 'body_slot'))

    def proposed(sweeps, *_, mesh_part_owners, mesh_owner_slots):
        assert mesh_part_owners == owners
        assert mesh_owner_slots == slots
        return {'panel': ('dashboard', SimpleNamespace(candidate_id=1), np.eye(4))} if 'panel' in sweeps else {}

    monkeypatch.setattr(mesh_adoption, 'propose', proposed)
    prepared = {'result': result, 'assets': [], 'output': str(case.tmp)}
    assert adapt_geometry(prepared, case.archive, case.loaded, case.loaded.parts, [case.part],
                          replace(case.config, mesh_part_owners=owners, mesh_owner_slots=slots),
                          (), lambda: None, lambda _msg: None) is None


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

    def encode(_source, rgba, changed, output, stem, _kind, config, _log, **kwargs):
        path = output / f"{stem}_rhd.dds"
        path.write_bytes(rgba.tobytes())
        return None, path, None, {"codec": "test", "profile": config.bc7_profile}

    encode_mock = Mock(side_effect=encode)
    monkeypatch.setattr(rhd, "write_corrected_texture", encode_mock)
    return SimpleNamespace(archive=archive, loaded=loaded, part=part, config=config, cache=cache,
                           corrected=corrected, compute=compute_mock, encode=encode_mock, tmp=tmp_path)


@pytest.fixture
def finished_case(prepared_case, monkeypatch):
    from mesh_segmentation_transform import correction_work_cache as caching

    case = prepared_case
    monkeypatch.setattr(caching, "work_cache", lambda name: WorkCache(case.tmp / name))
    monkeypatch.setattr(rhd, "write_corrected_texture", REAL_WRITE_CORRECTED_TEXTURE)

    def encode(path, rgba, codec, profile, **kwargs):
        data = b"DDS " + profile.encode() + rgba.tobytes()
        path.write_bytes(data)
        return {"codec": "bc7", "levels": 1, "bytes": len(data)}

    case.encoder = Mock(side_effect=encode)
    monkeypatch.setattr(rhd, "_timed_write_dds", case.encoder)
    return case


def test_finished_dds_replay_never_loads_pixels_or_opens_original_image(finished_case, monkeypatch):
    case = finished_case
    first = export(case, "first")
    expected = first.textures[0].dds_path.read_bytes()
    monkeypatch.setattr(preparation, "_load_pixels", Mock(side_effect=AssertionError("loaded RGBA")))
    monkeypatch.setattr(rhd, "open_cached_texture_image", Mock(side_effect=AssertionError("opened original")))
    result = export(case, "second")
    assert result.textures[0].dds_path.read_bytes() == expected
    assert result.textures[0].report["encoding"] == first.textures[0].report["encoding"]
    assert case.compute.call_count == case.encoder.call_count == 1


@pytest.mark.parametrize("setting,value", [("bc7_profile", "ultrafast"), ("reuse_unchanged_dds_blocks", False)])
def test_finished_dds_policy_changes_fall_back_to_pixels(finished_case, monkeypatch, setting, value):
    case = finished_case
    export(case, "first")
    load = Mock(wraps=preparation._load_pixels)
    monkeypatch.setattr(preparation, "_load_pixels", load)
    export(case, "second", config=replace(case.config, **{setting: value}))
    assert load.call_count > 0
    assert case.encoder.call_count == 2
    assert case.compute.call_count == 1


def test_evicted_dds_and_corrupt_pixels_recover_by_repreparing(finished_case):
    from mesh_segmentation_transform.correction_work_cache import record_types

    case = finished_case
    first = export(case, "first")
    key = first.report["preparation"]["key"]
    record = case.cache.load(key, record_types())
    preparation._pixel_cache(case.cache, key).path(record["pixels"][0][-1]).write_bytes(b"broken")
    # 2026-11-09: Finished bytes remain usable independently of the pixel store.
    assert export(case, "second").textures[0].dds_path.read_bytes() == first.textures[0].dds_path.read_bytes()
    for path in (case.tmp / "encoded_textures").glob("*.npz"):
        path.unlink()
    export(case, "third")
    assert case.compute.call_count == case.encoder.call_count == 2


def test_finished_dds_does_not_bypass_preview_pixels_or_inspection_pngs(finished_case):
    case = finished_case
    export(case, "first")
    sink = Mock()
    export(case, "preview", pixel_sink=sink)
    np.testing.assert_array_equal(sink.call_args.args[-1], case.corrected)
    result = export(case, "inspection", config=replace(case.config, write_preview_png=True))
    with Image.open(result.textures[0].png_path) as image:
        np.testing.assert_array_equal(np.asarray(image), case.corrected)
    assert case.compute.call_count == case.encoder.call_count == 1


def test_png_only_outputs_still_materialize_from_prepared_pixels(finished_case, monkeypatch):
    case = finished_case
    monkeypatch.setattr(rhd, "beamng_compressed_texture_size_supported", lambda *_: False)
    first = export(case, "first")
    second = export(case, "second")
    assert first.textures[0].dds_path is second.textures[0].dds_path is None
    assert first.textures[0].png_path.read_bytes() == second.textures[0].png_path.read_bytes()
    assert case.compute.call_count == 1
    case.encoder.assert_not_called()


def export(case, name, **kwargs):
    return preparation.export_prepared_parts(case.archive, case.loaded, [case.part], case.tmp / name,
                                             kwargs.pop("config", case.config), log=lambda *_: None, **kwargs)


def test_shared_atlas_keeps_pixel_and_dds_outputs_per_dae_slot(prepared_case):
    case = prepared_case
    original_compute = case.compute.side_effect
    expected = {slot: np.roll(case.corrected, shift, axis=1) for shift, slot in enumerate(("drive", "reverse"))}

    def compute(archive, loaded, parts, output, *args, **kwargs):
        sink = kwargs["pixel_sink"]
        result = original_compute(archive, loaded, parts, output, *args, **{**kwargs, "pixel_sink": lambda *_: None})
        template, = result.textures
        result.textures = []
        for index, slot in enumerate(("park", "reverse", "drive"), 1):
            texture = copy.deepcopy(template)
            member, key = texture.report["material_layer_scope"][0]
            texture.report.update(part_group=index, changed_texels=6 if slot in expected else 0, layer_bindings=[
                {"materials_member": member, "material_key": key, "dae_material": slot.upper() + "-material"}])
            result.textures.insert(0, texture)
            if slot in expected:
                sink(texture.texture_member, parts, rhd.pixel_layer_bindings(texture.report), expected[slot])
        return result

    case.compute.side_effect = compute
    delivered = {}

    def receive(_member, _parts, layers, pixels):
        delivered[layers[0][2]] = pixels

    for target in ("cold", "warm"):
        delivered.clear()
        result = export(case, target, pixel_sink=receive)
        assert result.report["preparation"]["reused"] == (target == "warm")
        assert delivered.keys() == expected.keys()
        for slot, pixels in expected.items():
            np.testing.assert_array_equal(delivered[slot], pixels)
    built = export(case, "build")
    for texture in built.textures:
        slot = rhd.pixel_layer_bindings(texture.report)[0][2]
        if slot == "park":
            assert texture.dds_path is None
        else:
            assert texture.dds_path.read_bytes() == expected[slot].tobytes()
    case.compute.assert_called_once()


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


def test_fresh_preparation_does_not_rewrite_geometry_or_local_images(prepared_case, monkeypatch):
    case = prepared_case
    original_text, original_bytes = Path.write_text, Path.write_bytes
    writes = []

    def text(path, *args, **kwargs):
        writes.append(path)
        return original_text(path, *args, **kwargs)

    def binary(path, *args, **kwargs):
        writes.append(path)
        return original_bytes(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", text)
    monkeypatch.setattr(Path, "write_bytes", binary)
    sink = Mock()
    first = export(case, "first", pixel_sink=sink)
    assert writes.count(first.dae_path) == 1
    assert case.tmp / "first/original.png" not in writes
    sink.assert_called_once()
    writes.clear()
    replay = export(case, "replay", pixel_sink=sink)
    assert writes.count(replay.dae_path) == 1
    assert writes.count(case.tmp / "replay/original.png") == 1
    assert (case.tmp / "first/original.png").read_bytes() == (case.tmp / "replay/original.png").read_bytes()
    assert case.compute.call_count == 1


def test_fresh_reference_delivery_skips_array_reloads_and_preserves_keys(prepared_case, monkeypatch):
    from beamxp.core.texture_cache import DecodedTextureCache, pixel_description
    from mesh_segmentation_transform.glyph_evidence_cache import _digest

    case = prepared_case
    sink, reference_sink = Mock(), Mock()
    monkeypatch.setattr(preparation, "_load_pixels", Mock(side_effect=AssertionError("fresh pixels reloaded")))
    result = export(case, "references", pixel_sink=sink, pixel_reference_sink=reference_sink)
    sink.assert_not_called()
    reference_sink.assert_called_once()
    member, parts, layers, reference, description = reference_sink.call_args.args
    assert member == case.archive.members[0]
    assert parts == (case.part,) and layers
    assert description == pixel_description(case.corrected)
    assert reference.path.stem == _digest(case.corrected)
    assert reference.key == DecodedTextureCache(case.tmp / "other").store_pixels(case.corrected)
    with np.load(reference.path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["rgba"], case.corrected)
    np.testing.assert_array_equal(WorkCache(reference.path.parent).load(reference.path.stem), case.corrected)
    assert not result.report["preparation"]["reused"]


def test_legacy_prepared_pixels_migrate_and_reference_metadata_is_verified(prepared_case):
    from beamxp.core.texture_cache import pixel_description
    from mesh_segmentation_transform.correction_work_cache import record_types

    case = prepared_case
    first = export(case, "first", pixel_sink=Mock())
    key = first.report["preparation"]["key"]
    record = case.cache.load(key, record_types())
    pixel_key = record["pixels"][0][-1]
    pixels = preparation._pixel_cache(case.cache, key)
    # 2026-11-12: Recreate the original a0+manifest container and stale
    # descriptor metadata; validation must derive the actual pixel identity.
    WorkCache(pixels.directory).store(pixel_key, case.corrected)
    record["pixel_descriptions"] = {pixel_key: {"key": "f" * 64, "sha256": "bad", "shape": (1, 1, 4)}}
    case.cache.store(key, record)
    sink = Mock()
    result = export(case, "references", pixel_sink=Mock(), pixel_reference_sink=sink)
    assert result.report["preparation"]["reused"]
    assert case.compute.call_count == 1
    assert sink.call_args.args[-1] == pixel_description(case.corrected)
    with np.load(sink.call_args.args[-2].path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["rgba"], case.corrected)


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
    assert key(config=replace(case.config, mesh_part_owners=((case.part.key, ("shared_dashboard",)),))) != initial
    assert key(parts=[replace(case.part, key="different")]) != initial
    assert key(texture_parts=[replace(case.part, key="different")]) != initial
    changed = copy.deepcopy(case.loaded)
    changed.tree.getroot().append(ET.Element("in-memory-edit"))
    assert key(loaded=changed) != initial
    archive = copy.deepcopy(case.archive)
    archive.preview_skin_exclusions[('dashboard',)] = frozenset({('paint.materials.json', 'paint.skin.red')})
    assert key(archive=archive) != initial
    archive.preview_skin_exclusions.clear()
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


@pytest.mark.parametrize("change_xml", [False, True], ids=["archive", "parsed-xml"])
def test_changed_source_during_preparation_is_rejected(prepared_case, change_xml):
    case = prepared_case
    compute = case.compute.side_effect

    def replace_source(*args, **kwargs):
        result = compute(*args, **kwargs)
        if change_xml:
            case.loaded.tree.getroot().set("source", "replacement")
        else:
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
