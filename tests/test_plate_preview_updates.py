"""2026-10-28: Plate edits must not redo unrelated texture/correction work."""

import copy
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from beamxp import corrected_preview, preview_plate_updates, preview_reuse
from beamxp.core.texture_cache import DecodedTextureCache
from beamxp.plates import generator
from beamxp.preview_materials import compose_material
from beamxp.texture_preparation import TextureSource


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    path = tmp_path / "source.zip"
    path.write_bytes(b"must not be opened for a BeamXP plate edit")
    cache = DecodedTextureCache(tmp_path / "pixels")
    for module in (preview_reuse, preview_plate_updates):
        monkeypatch.setattr(module, "decoded_texture_cache", lambda: cache)
    monkeypatch.setattr(preview_reuse, "_READY", None)
    cfg = generator.default_plate_config()
    cfg["eu"]["rearColor"] = "#ffff00"
    definition = {"config": cfg, "registration": "AB12 CDE"}
    scene = SimpleNamespace(texture_sources=(TextureSource(str(path), "car.dae", ("plate", "dash"), ("dash",)),),
                            texture_uv_scope={}, texture_payload={"appearance": {"plates": copy.deepcopy(definition)},
                            "dae_files": [{"zip": str(path), "dae_path": "car.dae"}],
                            "instances": [{"dae": 0, "node": "dash", "mode": "mirror", "kind": "flex"}]})
    original = cache.store_pixels(np.full((2, 2, 4), 127, np.uint8))
    final = cache.store_pixels(np.full((2, 2, 4), 225, np.uint8))
    dash = {"key": original, "source_zip": str(path), "dae_member": "car.dae", "nodes": ["dash"], "material": "dash"}
    corrected_dash = {**dash, "key": final, "stock_key": original, "uncorrected_key": original}
    plates = []
    for side in ("front", "rear"):
        pixels = np.asarray(generator.render_plate_preview(cfg, definition["registration"], fmt="52-11", rear=side == "rear").convert("RGBA"))
        key = cache.store_pixels(pixels)
        plates.append({"source_zip": str(path), "dae_member": "car.dae", "nodes": ["plate"], "material": "plate",
                       "plate_side": side, "key": key, "stock_key": key,
                       "recipe": {"material": {"Stages": [{"baseColorMap": "@licenseplate-52-11"}]},
                                  "maps": {"@licenseplate-52-11": {"key": key, "member": "@licenseplate-52-11"}}}})
    source = {"errors": (), "render_materials": [dash, *plates]}
    result = {"errors": (), "render_materials": [corrected_dash, *plates], "pending": False}
    context = object()
    jobs = corrected_preview.request_jobs(scene)
    bundle = {"source": jobs[0]["source"], "maps": [], "geometry": []}
    preview_reuse.remember_preview(context, scene, preview_reuse.archive_stamps([path]), source, result, jobs, [bundle])
    return context, scene, cache, corrected_dash


def test_registration_and_design_updates_preserve_corrected_materials_without_full_resolve(prepared, monkeypatch):
    from beamxp import hand_drive_core as core

    context, scene, cache, dash = prepared
    forbidden = Mock(side_effect=AssertionError("Unrelated texture work"))
    monkeypatch.setattr(core, "texture_correction_asset_archives", forbidden)
    monkeypatch.setattr("beamxp.preview_appearance.resolve_appearance", forbidden)
    monkeypatch.setattr(corrected_preview, "archive_identity", forbidden)
    monkeypatch.setattr(corrected_preview, "prepare_preview_textures", forbidden)
    monkeypatch.setattr(corrected_preview, "correction_bundle", forbidden)
    monkeypatch.setattr(cache, "pixels", forbidden)
    apply = Mock(side_effect=lambda scene, *_args, **_kw: (scene, ()))
    monkeypatch.setattr("beamxp.corrected_preview_scene.apply_corrections", apply)

    def plate_compose(material, *args):
        assert "@licenseplate-" in str(material)
        return compose_material(material, *args)

    monkeypatch.setattr(preview_plate_updates, "compose_material", plate_compose)
    previous = preview_reuse._READY.result["render_materials"]
    for edit in ("registration", "rear_colour"):
        if edit == "registration":
            scene.texture_payload["appearance"]["plates"]["registration"] = "XY99 ZZZ"
        else:
            scene.texture_payload["appearance"]["plates"]["config"]["eu"]["rearColor"] = "#00ff00"
        messages = []
        result = corrected_preview.prepare_textured_scene(context, scene, Event(), on_materials=messages.append)
        current = result["render_materials"]
        assert current[0] is dash
        assert current[2]["key"] != previous[2]["key"]
        assert (current[1]["key"] != previous[1]["key"]) == (edit == "registration")
        assert all(message.get("progress_only") for message in messages)
        assert apply.call_args.kwargs["prepared_materials"][0] is dash
        assert preview_reuse.ready_preview(context, scene) is not None
        previous = current
    forbidden.assert_not_called()


@pytest.mark.parametrize("change", ["paint", "binding", "geometry", "correction", "archive", "cancel"])
def test_plate_shortcut_rejects_other_changes_and_cancellation(prepared, change):
    from concurrent.futures import CancelledError

    context, scene, _cache, _dash = prepared
    scene.texture_payload["appearance"]["plates"]["registration"] = "CHANGED"
    cancelled = Event()
    if change == "paint":
        scene.texture_payload["appearance"]["pc"] = {"paints": ["red"]}
    elif change == "binding":
        scene.texture_payload["instances"][0]["material_overrides"] = {"old": "new"}
    elif change == "geometry":
        scene.texture_sources = (replace(scene.texture_sources[0], nodes=("other_plate", "dash")),)
    elif change == "correction":
        scene.texture_sources = (replace(scene.texture_sources[0], glyph_nodes=()),)
    elif change == "archive":
        from pathlib import Path
        Path(scene.texture_sources[0].source_zip).write_bytes(b"changed")
    else:
        cancelled.set()
        with pytest.raises(CancelledError):
            preview_plate_updates.update_plate_preview(context, scene, cancelled)
        return
    assert preview_plate_updates.update_plate_preview(context, scene, cancelled) is None
