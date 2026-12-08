"""2026-10-27: Placement changes must not decode, correct or repaint textures."""

import copy
import json
import os
import zipfile
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from beamxp import corrected_preview, preview_materials, preview_reuse
from beamxp.core.texture_cache import DecodedTextureCache
from beamxp.core.work_cache import WorkCache
from beamxp.hand_drive_ui.texture_preparation import TexturePreparationMixin
from beamxp.texture_preparation import TextureSource


def scene_for(path):
    return SimpleNamespace(
        texture_sources=(TextureSource(str(path), "car.dae", ("dash", "knob", "wheel"), ("dash",)),),
        texture_payload={"dae_files": [{"zip": str(path), "dae_path": "car.dae"}], "instances": [
            {"dae": 0, "node": name, "mode": "mirror", "kind": "flex"}
            for name in ("dash", "knob", "wheel")]}, texture_uv_scope={})


def prepared_for(path):
    return {"errors": (), "render_materials": (), "part_textures": [
        {"source_zip": str(path), "dae_member": "car.dae", "names": (name, name + "_id", name), "members": members}
        for name, members in [("dash", ["interior.dds"]), ("knob", ["interior.dds"]), ("wheel", ["wheel.dds"])]]}


@pytest.fixture
def ready(tmp_path, monkeypatch):
    path = tmp_path / "car.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("asset", "original")
    context, scene, prepared = object(), scene_for(path), prepared_for(path)
    jobs = corrected_preview.request_jobs(scene)
    bundle = {"geometry": [], "maps": [], "source": jobs[0]["source"]}
    result = {**prepared, "pending": False, "correction_status": "Texture corrections ready"}
    monkeypatch.setattr(preview_reuse, "_READY", None)
    preview_reuse.remember_preview(context, scene, preview_reuse.archive_stamps([path]), prepared, result, jobs, [bundle])
    return context, scene, path


def test_unrelated_transform_reuses_completed_textures_without_preparation(ready, monkeypatch):
    context, scene, _path = ready
    scene.texture_payload["instances"][-1]["mode"] = "move"
    scene.texture_payload["instances"][0]["matrix"] = ["new placement"]
    apply = Mock(side_effect=lambda scene, *_args, **_kw: (scene, ()))
    monkeypatch.setattr("beamxp.corrected_preview_scene.apply_corrections", apply)
    monkeypatch.setattr(corrected_preview, "prepare_preview_textures", Mock(side_effect=AssertionError("prepared again")))
    monkeypatch.setattr(corrected_preview, "archive_identity", Mock(side_effect=AssertionError("read ZIP again")))
    result = preview_reuse.reuse_textured_scene(context, scene)
    assert result.prepared_texture_result["pending"] is False
    assert apply.call_args.kwargs["prepared_materials"] == ()
    app = TexturePreparationMixin()
    app.context, app.worker_running, app.viewer = context, False, Mock()
    app._texture_preparer = Mock()
    app._schedule_texture_preparation(result)
    app._texture_preparer.submit.assert_not_called()
    app.viewer.show_scene.assert_not_called()
    app.viewer.set_texture_materials.assert_called_once_with((), pending=False)
    app._cancel_texture_preparation()
    app._schedule_texture_preparation(result)
    app._texture_preparer.submit.assert_called_once()


def test_transforms_with_no_corrections_need_no_texture_work(ready, monkeypatch):
    context, scene, path = ready
    scene.texture_sources = (replace(scene.texture_sources[0], glyph_nodes=()),)
    prepared = prepared_for(path)
    preview_reuse.remember_preview(context, scene, preview_reuse.archive_stamps([path]), prepared, prepared, [], [])
    scene.texture_payload["instances"][0]["mode"] = "move"
    monkeypatch.setattr("beamxp.corrected_preview_scene.apply_corrections", Mock(side_effect=AssertionError("no corrections needed")))
    assert preview_reuse.reuse_textured_scene(context, scene).prepared_texture_result == prepared


def test_ready_corrections_assemble_only_the_final_layout(ready, monkeypatch):
    context, source, _path = ready
    target = {"final corrected instances": True}
    corrected = Mock(return_value=target)
    monkeypatch.setattr("beamxp.corrected_preview_scene.corrected_payload", corrected)
    monkeypatch.setattr("beamxp.corrected_preview_scene.apply_corrections",
                        Mock(side_effect=AssertionError("assembled original geometry before corrections")))
    assembled = SimpleNamespace()
    assembler = Mock()
    assembler.build.return_value = assembled
    result = preview_reuse.build_preview_scene(
        context, source.texture_payload, source.texture_sources, source.texture_uv_scope, assembler=assembler,
    )
    corrected.assert_called_once()
    assembler.build.assert_called_once_with(target, None)
    assert result is assembled
    assert result.texture_payload is source.texture_payload
    assert result.prepared_texture_result["pending"] is False


def test_changed_correction_inputs_retain_completed_geometry_and_maps_but_stay_pending(ready, monkeypatch):
    context, source, _path = ready
    source.texture_sources = (replace(source.texture_sources[0], glyph_nodes=("dash", "knob")),)
    retained = {'corrected_geometry_meshes': ['dash']}
    corrected = Mock(return_value=retained)
    monkeypatch.setattr("beamxp.corrected_preview_scene.corrected_payload", corrected)
    assembler = Mock()
    assembler.build.return_value = SimpleNamespace()
    result = preview_reuse.build_preview_scene(
        context, source.texture_payload, source.texture_sources, source.texture_uv_scope, assembler=assembler,
    )
    assembler.build.assert_called_once_with(retained, None)
    assert not hasattr(result, "prepared_texture_result")
    assert result.retained_texture_materials == preview_reuse._READY.result['render_materials']
    assert result.corrected_geometry_meshes == ['dash']
    assert result.texture_payload is source.texture_payload
    corrected.assert_called_once()


def test_pending_work_identity_excludes_placement_but_retains_texture_inputs(ready):
    _context, scene, _path = ready
    before = preview_reuse.texture_work_identity(scene)
    scene.texture_payload["instances"][0]["matrix"] = ["new placement"]
    assert preview_reuse.texture_work_identity(scene) == before
    scene.texture_sources = (replace(scene.texture_sources[0], glyph_nodes=("dash", "knob")),)
    assert preview_reuse.texture_work_identity(scene) != before


@pytest.mark.parametrize("restart", [False, True])
def test_completed_correction_survives_off_move_skip_and_other_scene(tmp_path, monkeypatch, restart):
    path = tmp_path / "car.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("asset", "original")
    cache = WorkCache(tmp_path / "metadata")
    monkeypatch.setattr(preview_reuse, "metadata_cache", lambda: cache)
    monkeypatch.setattr(preview_reuse, "_READY", None)
    monkeypatch.setattr(preview_reuse, "_HISTORY", preview_reuse.OrderedDict())
    context = SimpleNamespace(source_zip=path)
    mirrored = scene_for(path)
    prepared = prepared_for(path)
    jobs = corrected_preview.request_jobs(mirrored)
    bundle = {"geometry": [], "maps": [], "source": jobs[0]["source"]}
    reflected_result = {**prepared, "pending": False, "tag": "completed correction"}
    stamps = preview_reuse.archive_stamps([path])
    preview_reuse.remember_preview(context, mirrored, stamps, prepared, reflected_result, jobs, [bundle])
    apply = Mock(side_effect=lambda scene, *_args, **_kw: (scene, ()))
    monkeypatch.setattr("beamxp.corrected_preview_scene.apply_corrections", apply)
    monkeypatch.setattr(corrected_preview, "correction_bundle", Mock(side_effect=AssertionError("recalculated")))

    for mode in ("mirror", "move", "skip"):
        off = copy.deepcopy(mirrored)
        off.texture_sources = (replace(off.texture_sources[0], glyph_nodes=()),)
        off.texture_payload["instances"][0]["mode"] = mode
        preview_reuse.remember_preview(context, off, stamps, prepared, {**prepared, "tag": "off"}, [], [])
        other = copy.deepcopy(off)
        other.texture_payload["appearance"] = {"different trim": True}
        preview_reuse.remember_preview(context, other, stamps, prepared, {**prepared, "tag": "other trim"}, [], [])
        if restart:
            preview_reuse._READY = None
            preview_reuse._HISTORY.clear()
            context = SimpleNamespace(source_zip=path)
        requested = copy.deepcopy(mirrored)
        # 2026-11-08: The wheel does not share the corrected dashboard atlas.
        # Its changed raw request must still find the completed recipe after
        # restarting with Off as the latest-source record.
        requested.texture_payload["instances"][-1]["mode"] = "move"
        assert corrected_preview.request_jobs(requested) != jobs
        restored = preview_reuse.reuse_textured_scene(context, requested)
        assert restored.prepared_texture_result["tag"] == "completed correction"
        assert apply.call_args.args[2] == [bundle]
    assert apply.call_count == 3
    # 2026-11-08: Off and Mirror each have a persisted recipe, plus the latest
    # source pointer; the large completed Mirror record is never overwritten.
    identity = preview_reuse._persistent_identity(context, preview_reuse.source_signature(mirrored))
    assert cache.load(preview_reuse._recipe_key(identity, mirrored))["result"]["tag"] == "completed correction"
    assert "ready_recipe" in cache.load(preview_reuse.metadata_key("ready", identity))


def test_legacy_ready_metadata_remains_readable(tmp_path, monkeypatch):
    path = tmp_path / "car.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("asset", "original")
    cache = WorkCache(tmp_path / "metadata")
    monkeypatch.setattr(preview_reuse, "metadata_cache", lambda: cache)
    monkeypatch.setattr(preview_reuse, "_READY", None)
    monkeypatch.setattr(preview_reuse, "_HISTORY", preview_reuse.OrderedDict())
    context, scene = SimpleNamespace(source_zip=path), scene_for(path)
    prepared = prepared_for(path)
    jobs = corrected_preview.request_jobs(scene)
    preview_reuse.remember_preview(context, scene, preview_reuse.archive_stamps([path]), prepared,
                                   prepared, jobs, [{"geometry": [], "maps": []}])
    identity = preview_reuse._persistent_identity(context, preview_reuse.source_signature(scene))
    legacy = {key: value for key, value in vars(preview_reuse._READY).items() if key != "context"}
    cache.store(preview_reuse.metadata_key("ready", identity), legacy)
    cache.path(preview_reuse._recipe_key(identity, scene)).unlink()
    preview_reuse._READY = None
    preview_reuse._HISTORY.clear()
    assert preview_reuse.ready_preview(context, scene).prepared == prepared
    off = copy.deepcopy(scene)
    off.texture_sources = (replace(off.texture_sources[0], glyph_nodes=()),)
    preview_reuse.remember_preview(context, off, preview_reuse.archive_stamps([path]), prepared,
                                   prepared, [], [])
    preview_reuse._READY = None
    preview_reuse._HISTORY.clear()
    restored = preview_reuse.ready_preview(SimpleNamespace(source_zip=path), scene)
    assert set(restored.bundles) == {preview_reuse.job_signature(job, prepared) for job in jobs}


def test_reopen_rejects_completed_materials_from_an_older_renderer(tmp_path, monkeypatch):
    from beamxp import preview_material_cache

    path = tmp_path / "car.zip"
    path.touch()
    context, scene = SimpleNamespace(source_zip=path), scene_for(path)
    cache = WorkCache(tmp_path / "metadata")
    monkeypatch.setattr(preview_reuse, "metadata_cache", lambda: cache)
    monkeypatch.setattr(preview_reuse, "_READY", None)
    monkeypatch.setattr(preview_reuse, "_HISTORY", preview_reuse.OrderedDict())
    prepared = prepared_for(path)
    jobs = corrected_preview.request_jobs(scene)
    with monkeypatch.context() as older:
        older.setattr(preview_material_cache, "MATERIAL_VERSION", preview_material_cache.MATERIAL_VERSION - 1)
        preview_reuse.remember_preview(context, scene, preview_reuse.archive_stamps([path]), prepared, prepared,
                                       jobs, [{"geometry": [], "maps": []}])
    preview_reuse._READY = None
    preview_reuse._HISTORY.clear()
    assert preview_reuse.ready_preview(context, scene) is None


@pytest.mark.parametrize("change", ["shared", "prop", "glyphs", "paint", "override", "uv", "steering", "source", "archive", "context", "settings"])
def test_actual_texture_inputs_invalidate_placement_reuse(ready, change, monkeypatch):
    context, scene, path = ready
    if change == "shared":
        scene.texture_payload["instances"][1]["mode"] = "move"
    elif change == "prop":
        scene.texture_payload["instances"][1]["kind"] = "prop"
    elif change == "glyphs":
        scene.texture_sources = (replace(scene.texture_sources[0], glyph_nodes=("dash", "knob")),)
    elif change == "paint":
        scene.texture_payload["appearance"] = {"paints": [1, 0, 0]}
    elif change == "override":
        scene.texture_payload["instances"][0]["material_overrides"] = {"dash": "leather"}
    elif change == "uv":
        scene.texture_uv_scope = {"dash": ["screen"]}
    elif change == "steering":
        scene.texture_payload["steering_columns"] = [["dash", [0.5, -1., 1.], [0., 0., 1.], 0.1, True]]
    elif change == "source":
        scene.texture_sources = (replace(scene.texture_sources[0], nodes=("dash",)),)
    elif change == "archive":
        timestamp = path.stat()
        replacement = path.with_suffix(".new")
        with zipfile.ZipFile(replacement, "w") as archive:
            archive.writestr("asset", "replaced")
        os.utime(replacement, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns))
        os.replace(replacement, path)
    elif change == "settings":
        monkeypatch.setattr(preview_reuse, "correction_settings", lambda: "changed detector settings")
    else:
        context = object()
    assert preview_reuse.reuse_textured_scene(context, scene) is scene
    assert not hasattr(scene, "prepared_texture_result")


def test_dependency_identity_uses_dae_aliases_and_retains_unknowns():
    scene, prepared = scene_for("car.zip"), prepared_for("car.zip")
    job, = corrected_preview.request_jobs(scene)
    alias_job = copy.deepcopy(job)
    alias_job["source"]["glyph_nodes"] = ("dash_id",)
    alias_job["dependencies"] = ["dash_id", "knob_id"]
    assert preview_reuse.job_signature(alias_job, prepared) == preview_reuse.job_signature(job, prepared)
    alias_job["dependencies"].append("unknown")
    assert preview_reuse.job_signature(alias_job, prepared) != preview_reuse.job_signature(job, prepared)
    assert "unknown" in preview_reuse.job_signature(alias_job, prepared)


def test_column_guidance_changes_corrected_geometry_identity():
    scene, prepared = scene_for("car.zip"), prepared_for("car.zip")
    job, = corrected_preview.request_jobs(scene)
    original = preview_reuse.job_signature(job, prepared)
    job["steering_columns"] = []
    assert preview_reuse.job_signature(job, prepared) == original
    job["steering_columns"] = [["dash", [0.5, -1., 1.], [0., 0., 1.], 0.1, True]]
    guided = preview_reuse.job_signature(job, prepared)
    assert guided != original
    job["source"]["glyph_nodes"] = ("dash_id",)
    assert preview_reuse.job_signature(job, prepared) == guided
    job["steering_columns"][0][1][0] = 0.6
    assert preview_reuse.job_signature(job, prepared) != guided


def test_modified_cached_geometry_requires_bundle_validation(ready, tmp_path):
    context, scene, path = ready
    geometry = tmp_path / "corrected.dae"
    geometry.write_text("original geometry")
    prepared = prepared_for(path)
    jobs = corrected_preview.request_jobs(scene)
    bundle = {"directory": str(tmp_path), "geometry": [{"path": geometry.name}]}
    preview_reuse.remember_preview(context, scene, preview_reuse.archive_stamps([path]), prepared, prepared, jobs, [bundle])
    geometry.write_text("changed geometry")
    assert preview_reuse.ready_preview(context, scene) is None


def test_correction_edit_keeps_current_materials_until_replacement_is_ready(ready, monkeypatch):
    from beamxp import hand_drive_core as core

    context, scene, path = ready
    scene.texture_payload["instances"][1]["mode"] = "skip"
    monkeypatch.setattr(core, "texture_correction_asset_archives", lambda _: [path])
    monkeypatch.setattr(corrected_preview, "prepare_preview_textures", Mock(side_effect=AssertionError("reprepared")))
    correction = Mock(return_value={"geometry": [], "maps": []})
    monkeypatch.setattr(corrected_preview, "correction_bundle", correction)
    monkeypatch.setattr("beamxp.corrected_preview_scene.apply_corrections", lambda *args: (scene, ()))
    published = []
    result = corrected_preview.prepare_textured_scene(context, scene, Event(), on_materials=published.append)
    correction.assert_called_once()
    assert all(message.get("progress_only") for message in published)
    assert result["pending"] is False


def test_disabling_last_correction_restores_source_geometry_with_source_maps(ready, monkeypatch):
    from beamxp import hand_drive_core as core

    context, scene, path = ready
    scene.texture_sources = (replace(scene.texture_sources[0], glyph_nodes=()),)
    scene.corrected_geometry_meshes = ['dash']
    clean = SimpleNamespace(corrected_geometry_meshes=[])
    apply = Mock(return_value=(clean, ()))
    monkeypatch.setattr('beamxp.corrected_preview_scene.apply_corrections', apply)
    monkeypatch.setattr(core, 'texture_correction_asset_archives', lambda _: [path])
    result = corrected_preview.prepare_textured_scene(context, scene, Event())
    apply.assert_called_once_with(scene, (), [])
    assert result['scene'] is clean
    assert result['pending'] is False


def test_changing_one_dae_reuses_the_other_correction_bundle(ready, monkeypatch):
    from beamxp import hand_drive_core as core

    context, scene, path = ready
    second = replace(scene.texture_sources[0], dae_member="other.dae")
    scene.texture_sources += (second,)
    scene.texture_payload["dae_files"].append({"zip": str(path), "dae_path": "other.dae"})
    scene.texture_payload["instances"].extend([{**row, "dae": 1} for row in list(scene.texture_payload["instances"])])
    prepared = prepared_for(path)
    prepared["part_textures"].extend([{**row, "dae_member": "other.dae"} for row in list(prepared["part_textures"])])
    jobs = corrected_preview.request_jobs(scene)
    bundles = [{"source": job["source"], "maps": [], "geometry": []} for job in jobs]
    preview_reuse.remember_preview(context, scene, preview_reuse.archive_stamps([path]), prepared, prepared, jobs, bundles)
    scene.texture_sources = (replace(scene.texture_sources[0], glyph_nodes=("dash", "knob")), second)
    monkeypatch.setattr(core, "texture_correction_asset_archives", lambda _: [path])
    replacement = {"maps": [], "geometry": []}
    correction = Mock(return_value=replacement)
    apply = Mock(return_value=(scene, ()))
    monkeypatch.setattr(corrected_preview, "correction_bundle", correction)
    monkeypatch.setattr("beamxp.corrected_preview_scene.apply_corrections", apply)
    corrected_preview.prepare_textured_scene(context, scene, Event())
    correction.assert_called_once()
    assert correction.call_args.args[0]["source"]["dae_member"] == "car.dae"
    assert apply.call_args.args[2] == [replacement, bundles[1]]


def test_only_changed_corrected_material_is_recomposed(tmp_path, monkeypatch):
    cache = DecodedTextureCache(tmp_path / "pixels")
    pixels = np.full((4, 4, 4), 255, np.uint8)
    original = cache.store_pixels(pixels)
    pixels[0, :, :3] = 0
    first = cache.store_pixels(pixels)
    pixels[1, :, :3] = 0
    second = cache.store_pixels(pixels)
    descriptors = [{"source_zip": "car.zip", "dae_member": "car.dae", "nodes": [name], "key": original,
                    "recipe": {"material": {"Stages": [{"baseColorMap": "base"}]}, "paints": [],
                               "maps": {"base": {"member": name + ".dds", "key": original}},
                               "materials_member": "materials.json", "material_key": name}} for name in ("dash", "door")]
    bundle = {"source": {"source_zip": "car.zip", "dae_member": "car.dae"}, "maps": [
        {"parts": [name], "layers": [["materials.json", name]], "member": name + ".dds", "key": first}
        for name in ("dash", "door")]}
    monkeypatch.setattr(preview_materials, "_CORRECTED_COMPOSITES", preview_materials.OrderedDict())
    compose = Mock(wraps=preview_materials.compose_material)
    monkeypatch.setattr(preview_materials, "compose_material", compose)
    before = preview_materials.corrected_materials(descriptors, [bundle], cache)
    assert compose.call_count == 2
    compose.reset_mock()
    bundle["maps"][0]["key"] = second
    after = preview_materials.corrected_materials(descriptors, [bundle], cache)
    compose.assert_called_once()
    assert before[0]["key"] != after[0]["key"]
    assert before[1]["key"] == after[1]["key"]
    json.dumps(after)

    preview_materials._CORRECTED_COMPOSITES.clear()
    compose.reset_mock()
    for descriptor in descriptors:
        descriptor['recipe'].update(paints=[[0, 1, 0, 1]] * 3, emission_scale=.5)
    returned = preview_materials.corrected_materials(descriptors, [bundle], cache)
    compose.assert_not_called()
    assert [m['key'] for m in returned] == [m['key'] for m in after]
    assert all(m['layers']['emission_scale'] == .5 and m['layers']['paints'][0] == [0, 1, 0, 1] for m in returned)


def test_cross_config_source_rasters_follow_resolved_materials_and_mount_contents(tmp_path, monkeypatch):
    from beamxp.core import constants
    from beamxp.preview_material_cache import SourceMaterialCache
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets

    monkeypatch.setattr(constants, 'USER_DATA_DIR', tmp_path)
    path = tmp_path / 'car.zip'
    def write_source(shade):
        with zipfile.ZipFile(path, 'w') as handle:
            handle.writestr('car.dae', '<COLLADA/>')
            handle.writestr('main.materials.json', json.dumps({
                'dash': {'Stages': [{'baseColorFactor': [shade, .5, .5, 1]}]},
                'body': {'Stages': [{'instanceDiffuse': True}]},
            }))
    write_source(.5)
    cache = DecodedTextureCache(tmp_path / 'pixels')
    compose = Mock(wraps=preview_materials.compose_material)
    monkeypatch.setattr(preview_materials, 'compose_material', compose)
    monkeypatch.setattr(assets, '_material_alias_groups_for_part', lambda loaded, part, *_: ((part.key,),))
    scan = Mock(side_effect=lambda: assets.scan_vehicle_archive(path, include_surface_materials=True,
                                                                workspace=tmp_path / 'index'))
    def visit(config, color):
        bank = SourceMaterialCache([corrected_preview.archive_identity(path)])
        workspace = tmp_path / config
        archive = bank.archive(workspace, scan)
        assert archive.workspace == workspace and not archive.unresolved_texture_references
        archive.unresolved_texture_references.add(config)
        parts = [SimpleNamespace(key=n, node_id=n, node_name=n) for n in ('dash', 'body')]
        source = TextureSource(str(path), config + '.dae', ('dash', 'body'))
        materials = preview_materials.prepare_materials(
            archive, object(), parts, source, cache, lambda: None, source_cache=bank,
            appearance={'converted': {'paints': [color] * 3}})
        bank.save()
        assert all(m['dae_member'] == source.dae_member and m['layers']['paints'][0] == tuple(color) for m in materials)
        return [m['key'] for m in materials]

    red, blue = [1, 0, 0, 1], [0, 0, 1, 1]
    dash, body = visit('lumiere', red)
    assert compose.call_count == 2
    reused, repainted = visit('pure', blue)
    assert compose.call_count == 3 and reused == dash and repainted != body
    scan.assert_called_once()

    cache.clear_memory()
    (cache.directory / (dash + '.npz')).unlink()
    assert visit('pure', blue) == [dash, repainted]
    assert compose.call_count == 4
    write_source(.8)
    assert visit('pure', blue)[0] != dash
    assert scan.call_count == 2 and compose.call_count == 6


def test_shared_bundle_restores_evicted_or_damaged_maps_and_revalidates_geometry(tmp_path, monkeypatch):
    import hashlib

    bank = tmp_path / 'bundle'
    bank.mkdir()
    cache = DecodedTextureCache(tmp_path / 'pixels')
    monkeypatch.setattr(corrected_preview, 'decoded_texture_cache', lambda: cache)
    pixels = np.full((2, 3, 4), 200, np.uint8)
    key = cache.store_pixels(pixels)
    np.savez(bank / f'{key}.npz', rgba=pixels)
    geometry = bank / 'panel.dae'
    geometry.write_bytes(b'original')
    (bank / 'manifest.json').write_text(json.dumps({
        'version': corrected_preview.PREVIEW_VERSION, 'materials': [], 'maps': [{'key': key}],
        'geometry': [{'path': geometry.name, 'sha256': hashlib.sha256(geometry.read_bytes()).hexdigest()}]}))
    loaded = Mock(wraps=corrected_preview._load_bundle)
    monkeypatch.setattr(corrected_preview, '_load_bundle', loaded)
    first = corrected_preview._validated_bundle(bank)
    assert corrected_preview._validated_bundle(bank) is first

    target = cache.directory / f'{key}.npz'
    for damage in ('missing', 'corrupt'):
        cache.clear_memory()
        if damage == 'missing':
            target.unlink()
        else:
            target.write_bytes(b'damaged map')
        assert corrected_preview._validated_bundle(bank) is first
        np.testing.assert_array_equal(cache.cached_pixels(key), pixels)
    loaded.assert_called_once()
    geometry.write_bytes(b'damaged geometry')
    with pytest.raises(ValueError, match='damaged corrected geometry'):
        corrected_preview._validated_bundle(bank)
