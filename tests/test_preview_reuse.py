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


@pytest.mark.parametrize("change", ["shared", "prop", "glyphs", "paint", "override", "uv", "source", "archive", "context", "settings"])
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
