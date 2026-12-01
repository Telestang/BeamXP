"""2026-10-29: Completed preview work survives restarts and is safe for export."""

import copy
import hashlib
import xml.etree.ElementTree as ET
from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

from beamxp import preview_reuse
from beamxp.core.work_cache import WorkCache
from beamxp.core.xml_cache import COLLADA_NAMESPACE
from mesh_segmentation_transform import correction_work_cache as caching
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd


def test_finished_reference_tracks_exact_source_pixels_scope_and_encoding(monkeypatch):
    import ispc_texcomp

    config = rhd.DEFAULT_RHD_CONFIG
    reference = caching.encoded_reference("preparation", "pixels", ("texture", "part", "layer"), config)
    assert caching.encoded_reference("changed-source", "pixels", ("texture", "part", "layer"), config) != reference
    assert caching.encoded_reference("preparation", "changed-pixels", ("texture", "part", "layer"), config) != reference
    assert caching.encoded_reference("preparation", "pixels", ("texture", "other-part", "layer"), config) != reference
    assert caching.encoded_reference("preparation", "pixels", ("texture", "part", "other-layer"), config) != reference
    monkeypatch.setattr(ispc_texcomp, "__version__", "different-encoder")
    assert caching.encoded_reference("preparation", "pixels", ("texture", "part", "layer"), config) != reference


def test_atomic_records_preserve_arrays_and_failed_replace_keeps_previous(tmp_path, monkeypatch):
    cache = WorkCache(tmp_path)
    value = {("scope", 2): (np.arange(8, dtype=np.int32), {3, 4})}
    assert cache.store("a" * 64, value)
    monkeypatch.setattr("beamxp.core.work_cache.os.replace", Mock(side_effect=OSError("busy")))
    assert not cache.store("a" * 64, {})
    actual = WorkCache(tmp_path).load("a" * 64)
    np.testing.assert_array_equal(actual[("scope", 2)][0], value[("scope", 2)][0])
    assert actual[("scope", 2)][1] == {3, 4}
    assert not list(tmp_path.glob("*.pending"))
    cache.path("a" * 64).write_bytes(b"broken")
    assert cache.load("a" * 64) is None


def test_sweep_survives_reload_but_geometry_and_parameters_invalidate(tmp_path, monkeypatch):
    monkeypatch.setattr(caching, "work_cache", lambda _: WorkCache(tmp_path))
    monkeypatch.setattr(ET, '_namespace_map', dict(ET._namespace_map))
    ET.register_namespace('', COLLADA_NAMESPACE)
    loaded = SimpleNamespace(tree=ET.ElementTree(ET.fromstring(f'<COLLADA xmlns="{COLLADA_NAMESPACE}"/>')), unit_scale=1)
    part = rhd.DaePart("dash", "dash", "dash", "dash", np.eye(4), ())
    compute = Mock(return_value={"candidates": np.arange(4)})
    monkeypatch.setattr(rhd, "analyse_symmetry_sweep", compute)
    config = rhd.DEFAULT_RHD_CONFIG
    # 2026-11-01: Seed an actual legacy app entry, then reload after a different
    # module has registered a prefix. Reuse must not depend on import order.
    with monkeypatch.context() as legacy:
        legacy.setattr(caching, 'xml_cache_digest', lambda root: hashlib.sha256(ET.tostring(root)).hexdigest())
        first = rhd.sweep_part(loaded, part, config)
    first["candidates"][0] = 99
    ET.register_namespace('alternate', COLLADA_NAMESPACE)
    second = rhd.sweep_part(copy.deepcopy(loaded), copy.deepcopy(part), config)
    assert second["candidates"][0] == 0
    assert compute.call_count == 1
    rhd.sweep_part(loaded, part, replace(config, min_region_faces=config.min_region_faces + 1))
    loaded.tree.getroot().append(ET.Element("surrounding-surface"))
    rhd.sweep_part(loaded, part, config)
    assert compute.call_count == 3


def test_sweep_session_reuses_source_hash_but_next_export_observes_edits(tmp_path, monkeypatch):
    monkeypatch.setattr(caching, "work_cache", lambda _: WorkCache(tmp_path))
    parts = [rhd.DaePart(name, name, name, name, (), ()) for name in ("dash", "console")]
    loaded = SimpleNamespace(tree=ET.ElementTree(ET.Element("COLLADA")), unit_scale=1.)
    digest = Mock(wraps=caching.xml_cache_digest)
    compute = Mock(return_value={"candidates": np.arange(2)})
    monkeypatch.setattr(caching, "xml_cache_digest", digest)
    monkeypatch.setattr(rhd, "analyse_symmetry_sweep", compute)
    config = replace(rhd.DEFAULT_RHD_CONFIG, write_debug_overlays=False)
    for _ in range(2):
        session = caching.SweepCache(loaded)
        for part in parts:
            rhd.sweep_part(loaded, part, config, session)
    assert digest.call_count == 2
    assert compute.call_count == 2
    loaded.tree.getroot().append(ET.Element("changed-surroundings"))
    session = caching.SweepCache(loaded)
    for part in parts:
        rhd.sweep_part(loaded, part, config, session)
    assert digest.call_count == 3
    assert compute.call_count == 4


def test_preview_pixels_build_without_recorrection_and_keep_encoding_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(caching, "work_cache", lambda _: WorkCache(tmp_path / "cache"))
    monkeypatch.setattr(caching, "group_key", lambda *_: "b" * 64)
    source = tmp_path / "source.png"
    original = np.full((16, 16, 4), 255, np.uint8)
    Image.fromarray(original).save(source)
    corrected = original.copy()
    corrected[2:5, 2:4, :3] = 0
    monkeypatch.setattr(rhd, "extract_archive_member", lambda *_: source)
    task = SimpleNamespace(member="colour.png", part_scope=(), material_layer_scope=("materials.json", "dash"),
                           part_group_index=0)
    result = rhd.RhdTextureResult("colour.png", (16, 16), 1, 2, 0, 1., 0., 0., 1, 1,
                                  report={"layer_kind": "colour", "in_place_flips": [{"x": 2}], "layer_bindings": [
                                      {"materials_member": "materials.json", "material_key": "dash", "dae_material": "PRND"}]})
    bindings = (("materials.json", "dash", "prnd"),)

    def compute(_tasks, _output, context):
        context["pixel_sink"](task.member, (), bindings, corrected)
        return [rhd.TextureCorrectionTaskOutcome(copy.deepcopy(result), [], None)]

    config = replace(rhd.DEFAULT_RHD_CONFIG, write_debug_overlays=False, write_preview_png=False)
    sink = Mock()
    context = {"archive": object(), "config": config, "pixel_sink": sink}
    caching.run_group((task,), tmp_path / "preview", context, compute)
    assert sink.call_args.args[2] == bindings
    np.testing.assert_array_equal(sink.call_args.args[-1], corrected)
    encoded = []

    def encoder(path, pixels, codec, profile, **kwargs):
        encoded.append((pixels.copy(), profile, kwargs["changed"]))
        path.write_bytes(b"DDS test")
        return {"codec": "bc7", "levels": 1, "bytes": 8}

    monkeypatch.setattr(rhd, "_timed_write_dds", encoder)
    forbidden = Mock(side_effect=AssertionError("recomputed correction"))
    sink.reset_mock()
    caching.run_group((task,), tmp_path / "warm-preview", context, forbidden)
    assert sink.call_args.args[2] == bindings
    np.testing.assert_array_equal(sink.call_args.args[-1], corrected)
    built = caching.run_group((task,), tmp_path / "build",
                               {**context, "pixel_sink": None, "config": replace(config, bc7_profile="fast")}, forbidden)
    forbidden.assert_not_called()
    np.testing.assert_array_equal(encoded[0][0], corrected)
    np.testing.assert_array_equal(encoded[0][2], np.any(original != corrected, axis=2))
    assert encoded[0][1] == "fast"
    assert built[0].result.dds_path.read_bytes() == b"DDS test"
    assert built[0].result.report["in_place_flips"] == [{"x": 2}]
    assert str(tmp_path / "preview") not in str(built[0].result.report["outputs"])
    caching.run_group((task,), tmp_path / "build-again",
                      {**context, "pixel_sink": None, "config": replace(config, bc7_profile="fast")}, forbidden)
    assert len(encoded) == 1
    caching.run_group((task,), tmp_path / "build-quality",
                      {**context, "pixel_sink": None, "config": replace(config, bc7_profile="basic")}, forbidden)
    assert len(encoded) == 2 and encoded[-1][1] == "basic"


def test_failed_groups_are_not_published(tmp_path, monkeypatch):
    monkeypatch.setattr(caching, "work_cache", lambda _: WorkCache(tmp_path / "cache"))
    monkeypatch.setattr(caching, "group_key", lambda *_: "b" * 64)
    task = SimpleNamespace(member="bad.dds", part_scope=(), material_layer_scope=())
    compute = Mock(return_value=[rhd.TextureCorrectionTaskOutcome(None, [], "broken texture")])
    config = replace(rhd.DEFAULT_RHD_CONFIG, write_debug_overlays=False)
    caching.run_group((task,), tmp_path / "output", {"config": config}, compute)
    assert not list((tmp_path / "cache").glob("*.npz"))


def test_group_key_tracks_pixels_domains_and_evidence_but_not_encoder_quality(tmp_path, monkeypatch):
    monkeypatch.setattr(ET, '_namespace_map', dict(ET._namespace_map))
    ET.register_namespace('before', COLLADA_NAMESPACE)
    paths = {name: tmp_path / name for name in ("colour", "normal", "opacity")}
    for name, path in paths.items():
        path.write_bytes(name.encode())
    part = rhd.DaePart("panel", "panel", "panel", "panel", np.eye(4), ())
    binding = rhd.ArchiveTextureBinding("panel", "panel", "materials", "colour", "colour")
    masks = rhd.DomainMasks(np.ones((8, 8), bool), np.zeros((8, 8), bool), 0., 1, 0, 1)
    task = rhd.TextureCorrectionTask("colour", "panel", (part,), masks, 0, ("materials", "panel"))
    context = {"archive": SimpleNamespace(materials=[]),
               "loaded": SimpleNamespace(tree=ET.ElementTree(ET.fromstring(f'<COLLADA xmlns="{COLLADA_NAMESPACE}"/>')), unit_scale=1.),
               "config": rhd.DEFAULT_RHD_CONFIG, "mser_config": rhd.DEFAULT_CONFIG,
               "relief_mser_config": rhd.DEFAULT_RELIEF_DETECTION_CONFIG}
    monkeypatch.setattr(rhd, "extract_archive_member", lambda _, member: paths[member])
    monkeypatch.setattr(rhd, "scoped_parts_using_material", lambda *_: [(part, binding)])
    monkeypatch.setattr(rhd, "normal_maps_for_layer_bindings", lambda *_: (rhd.CompanionMap("normal", "normalMap", "normal"),))
    monkeypatch.setattr(rhd, "authoritative_visibility_masks_for_layer_bindings",
                        lambda *_: (rhd.CompanionMap("opacity", "opacityMap", "scalar"),))

    def key():
        return caching.group_key((task,), dict(context))

    original = key()
    ET.register_namespace('', COLLADA_NAMESPACE)
    assert key() == original
    context["config"] = replace(context["config"], bc7_profile="fast", texture_job_workers=4,
                                write_preview_png=False, write_debug_overlays=False,
                                mesh_part_owners=(("panel", ("trim",)),), mesh_owner_slots=(("panel", "dashboard"),))
    assert key() == original
    for path in paths.values():
        before = path.read_bytes()
        path.write_bytes(before + b"changed")
        assert key() != original
        path.write_bytes(before)
    masks.mirror[0, 0] = False
    assert key() != original
    masks.mirror[0, 0] = True
    task.prepared_evidence = rhd.SharedLayerRegionEvidence((8, 8), ((1, 1, 2, 2),), (None,))
    assert key() != original
    task.prepared_evidence = None
    context["config"] = replace(context["config"], min_region_mirror_overlap=.99)
    assert key() != original


def test_preview_metadata_retains_configs_and_survives_new_context(tmp_path, monkeypatch):
    from beamxp.texture_preparation import TextureSource

    monkeypatch.setattr(preview_reuse, "metadata_cache", lambda: WorkCache(tmp_path / "metadata"))
    monkeypatch.setattr(preview_reuse, "_READY", None)
    monkeypatch.setattr(preview_reuse, "_HISTORY", OrderedDict())
    source = tmp_path / "source.zip"
    source.write_bytes(b"source")
    context = SimpleNamespace(source_zip=source)
    scene = SimpleNamespace(texture_sources=(TextureSource(str(source), "car.dae", ("dash",), ()),),
                            texture_payload={"appearance": {"paints": [1, 0, 0]}}, texture_uv_scope={})
    prepared = {"errors": (), "render_materials": (), "part_textures": ()}
    stamps = preview_reuse.archive_stamps([source])
    preview_reuse.remember_preview(context, scene, stamps, prepared, prepared, [], [])
    other = copy.deepcopy(scene)
    other.texture_payload["appearance"]["paints"] = [0, 1, 0]
    preview_reuse.remember_preview(context, other, stamps, prepared, prepared, [], [])
    assert preview_reuse.ready_preview(context, scene) is not None
    monkeypatch.setattr(preview_reuse, "_READY", None)
    preview_reuse._HISTORY.clear()
    restarted = SimpleNamespace(source_zip=source)
    assert preview_reuse.ready_preview(restarted, scene) is not None
    assert preview_reuse.ready_preview(restarted, other) is not None
    source.write_bytes(b"changed source archive")
    assert preview_reuse.ready_preview(restarted, scene) is None


def test_source_preparation_is_retained_across_configs_and_memory_reset(tmp_path, monkeypatch):
    monkeypatch.setattr(preview_reuse, "metadata_cache", lambda: WorkCache(tmp_path))
    monkeypatch.setattr(preview_reuse, "_SOURCES", OrderedDict())
    a = {"render_materials": (), "errors": (), "config": "A"}
    b = {"render_materials": (), "errors": (), "config": "B"}
    preview_reuse.save_source_preparation(("source", "A"), a)
    preview_reuse.save_source_preparation(("source", "B"), b)
    preview_reuse._SOURCES.clear()
    assert preview_reuse.load_source_preparation(("source", "A")) == a
    assert preview_reuse.load_source_preparation(("source", "B")) == b
    assert preview_reuse.load_source_preparation(("changed source", "A")) is None
