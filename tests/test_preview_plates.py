"""2026-10-28: Config registrations, sided materials and native plate layouts."""

import io
import json
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

from beamxp import hand_drive_core as core
from beamxp import preview_plates
from beamxp.core.texture_cache import DecodedTextureCache
from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.hand_drive_ui.plates_workflow import PlatesWorkflowMixin
from beamxp.native_plate_preview import native_plate_image
from beamxp.plates import generator
from beamxp.preview_materials import match_surface, prepare_materials
from beamxp.preview_reuse import source_signature
from beamxp.preview_surfaces import Surface
from beamxp.texture_preparation import TextureSource
from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets


def configuration():
    cfg = generator.default_plate_config()
    cfg["eu"]["rearColor"] = "#ffff00"
    return cfg


def test_config_registrations_override_design_defaults_and_source_pc(monkeypatch):
    cfg = configuration()
    monkeypatch.setattr(generator, "effective_plate_selection", lambda *_: (cfg, "test"))
    monkeypatch.setattr(generator, "effective_plate_binding", lambda *_: {"mode": "set"})
    monkeypatch.setattr(generator, "_plate_config_asset_fingerprints", lambda *_: [])
    context = SimpleNamespace(vehicle_id="car", part_body_index={})
    conversion = {"variants": {"A": {"registration": "ONE 123"}, "B": {"registration": "TWO 456"}}}
    pc = {"licenseName": "ORIGINAL"}
    first = preview_plates.plate_inputs(context, conversion, "A", {}, pc)
    second = preview_plates.plate_inputs(context, conversion, "B", {}, pc)
    assert (first["registration"], second["registration"]) == ("ONE 123", "TWO 456")
    conversion["variants"]["A"]["registration"] = ""
    sample = preview_plates.plate_inputs(context, conversion, "A", {}, pc)
    assert sample == preview_plates.plate_inputs(context, conversion, "A", {}, pc)
    assert sample["registration"] not in {"ORIGINAL", "ONE 123", ""}
    monkeypatch.setattr(generator, "effective_plate_selection", lambda *_: (None, None))
    assert preview_plates.plate_inputs(context, conversion, "A", {}, pc)["registration"] == "ORIGINAL"
    conversion["defaultRegistration"] = "NEW 123"
    assert preview_plates.plate_inputs(context, conversion, "A", {}, pc)["registration"] == "NEW 123"
    assert preview_plates.plate_inputs(context, conversion, "B", {}, pc)["registration"] == "TWO 456"
    assert pc == {"licenseName": "ORIGINAL"}
    scene = SimpleNamespace(texture_sources=(), texture_payload={"appearance": {"plates": first}})
    before = source_signature(scene)
    scene.texture_payload["appearance"]["plates"] = second
    assert source_signature(scene) != before


def test_native_design_follows_active_parts_and_explicit_override(monkeypatch):
    context = SimpleNamespace(vehicle_id="car", part_body_index={
        name: (f'"{name}": {{"slotType":"licenseplate_design_2_1","licenseplate_path":"{name}.json"}}', "plates.jbeam")
        for name in ("active", "inactive")})
    monkeypatch.setattr(generator, "effective_plate_selection", lambda *_: (None, None))
    monkeypatch.setattr(generator, "effective_plate_binding", lambda *_: {"mode": "off"})
    monkeypatch.setattr(core, "part_body_for_context", lambda ctx, key: ctx.part_body_index.get(key))
    selected = {"parts_order": ["active"]}
    pc = {"parts": {"unused": "inactive"}}
    assert preview_plates.plate_inputs(context, {}, "trim", selected, pc)["design"] == "active.json"
    monkeypatch.setattr(generator, "effective_plate_binding", lambda *_: {"mode": "native", "partId": "inactive"})
    assert preview_plates.plate_inputs(context, {}, "trim", selected, pc)["design"] == "inactive.json"


def test_shared_mesh_material_keeps_front_rear_and_registration_separate(tmp_path, monkeypatch):
    path = tmp_path / "car.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("vehicles/car/car.dae", "<COLLADA/>")
        archive.writestr("vehicles/car/main.materials.json", json.dumps({
            "plate": {"mapTo": "plate", "Stages": [{"baseColorMap": "@licenseplate-52-11"}]},
            "bracket": {"mapTo": "bracket", "Stages": [{"baseColorFactor": [.2, .2, .2, 1]}]}}))
    archive = assets.scan_vehicle_archive(path, tmp_path / "extract", include_surface_materials=True)
    monkeypatch.setattr(assets, "_material_alias_groups_for_part", lambda *_: (("plate",), ("bracket",)))
    monkeypatch.setattr(preview_plates, "_IMAGES", preview_plates.OrderedDict())
    cache = DecodedTextureCache(tmp_path / "pixels")
    source = TextureSource(str(path), "car.dae", ("shared_mesh",))
    part = SimpleNamespace(key="shared_mesh", node_id="shared_mesh", node_name="shared_mesh")
    definition = {"config": configuration(), "registration": "AB12 CDE"}
    appearance = {"converted": {"plates": definition}, "stock": {"plates": definition}}

    def prepare():
        errors = []
        result = prepare_materials(archive, None, [part], source, cache, lambda: None, errors, appearance=appearance)
        assert not errors
        return result

    result = prepare()
    surfaces = [Surface(str(path), "car.dae", "shared_mesh", "plate", "plate", 0, 2, "plate", side)
                for side in ("front", "rear")]
    front, rear = [match_surface(surface, result) for surface in surfaces]
    assert front["key"] != rear["key"]
    for side, material in zip((False, True), (front, rear)):
        expected = np.asarray(generator.render_plate_preview(definition["config"], "AB12 CDE", fmt="52-11", rear=side).convert("RGBA"))
        np.testing.assert_array_equal(cache.cached_pixels(material["key"]), expected)
        assert material["stock_key"] == material["key"]
    render = generator.render_plate_preview
    monkeypatch.setattr(generator, "render_plate_preview", Mock(side_effect=AssertionError("cache miss")))
    assert [m["key"] for m in prepare()] == [m["key"] for m in result]
    monkeypatch.setattr(generator, "render_plate_preview", render)
    definition["registration"] = "XY99 ZZZ"
    updated = prepare()
    assert all(match_surface(surface, updated)["key"] != old["key"] for surface, old in zip(surfaces, (front, rear)))
    assert next(m["key"] for m in result if m["material"] == "bracket") == next(m["key"] for m in updated if m["material"] == "bracket")


def test_plate_side_uses_export_side_rules_without_tinting_other_parts():
    for side, suffix in (("front", "F"), ("rear", "R")):
        assert preview_plates.plate_side("part", f'"part": {{"slotType":"car_licenseplate_{suffix}","licenseplateFormat":"52-11"}}') == side
    assert preview_plates.plate_side("cab", '"cab":{"slotType":"car_body"}') == ""
    assert preview_plates.plate_side("design", '"design":{"slotType":"licenseplate_design_2_1"}') == ""


def test_missing_plate_format_shows_warning_until_an_equipped_design_supplies_it(tmp_path, monkeypatch):
    from contextlib import ExitStack

    from beamxp import preview_warning_textures as warning
    from beamxp.native_plate_preview import DEFAULT_DESIGN
    from beamxp.preview_plate_updates import PlateArchive

    path = tmp_path / "plates.zip"
    fmt = "40-13_daciapack"
    block = {"size": [16, 8], "background": "green", "root": {}}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(DEFAULT_DESIGN, json.dumps({"format": {"30-15": block}}))
        z.writestr("vehicles/car/custom.sktemplate.json", json.dumps({"format": {fmt: block}}))
        z.writestr("vehicles/car/scripted.sktemplate.json", json.dumps({"format": {fmt: block}, "logic": "custom"}))
    monkeypatch.setattr(warning, "beamng_game_common_zips", list)
    expected = warning.warning_pixels([path])
    assert np.unique(expected.reshape(-1, 4), axis=0).shape[0] > 1
    cache = DecodedTextureCache(tmp_path / "pixels")
    with ExitStack() as stack:
        archive = PlateArchive([path], stack, lambda: None)
        def render(definition):
            return preview_plates.plate_pixels("@licenseplate-" + fmt, "rear", definition, archive, cache, lambda: None)
        np.testing.assert_array_equal(render({}), expected)
        np.testing.assert_array_equal(render({"design": "vehicles/car/scripted.json"}), expected)
        np.testing.assert_array_equal(render({"config": configuration(), "registration": "ABC"}), expected)
        present = render({"design": "vehicles/car/custom.json"})
        assert present.shape == (8, 16, 4)
        assert tuple(present[0, 0]) == (0, 128, 0, 255)


def test_driver_training_plate_previews_the_config_registration_in_its_native_row(tmp_path, monkeypatch):
    from contextlib import ExitStack

    from beamxp import native_plate_preview
    from beamxp.preview_plate_updates import PlateArchive

    path = tmp_path / "car.zip"
    row = {"name": "plateRow", "style": {"width": 14, "height": 6},
           "children": [{"name": "prefix", "font": "plateFE", "text": "{prefix}"},
                        {"name": "stickerStack"}, {"name": "suffix", "text": "{suffix}"}]}
    document = {"logic": "vehicles/common/licenseplates/driver_training/licensePlateGermany",
                "format": {"52-11": {"size": [16, 8], "background": "white", "root": {"children": [row]}}}}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("vehicles/car/design.sktemplate.json", json.dumps(document))
    ink = Mock(return_value=Image.new("RGBA", (6, 3), "black"))
    monkeypatch.setattr(native_plate_preview, "_text_image", ink)
    cache = DecodedTextureCache(tmp_path / "pixels")
    with ExitStack() as stack:
        archive = PlateArchive([path], stack, lambda: None)
        for side in ("front", "rear"):
            pixels = preview_plates.plate_pixels(
                "@licenseplate-52-11", side, {"design": "vehicles/car/design.json", "registration": "INSANE"},
                archive, cache, lambda: None,
            )
            assert pixels.shape == (8, 16, 4) and np.count_nonzero(pixels[:, :, 0] == 0) == 18
    ink.assert_called_once()
    assert ink.call_args.args[0]["font"] == "plateFE" and ink.call_args.args[1] == "INSANE"


def test_library_edit_invalidates_scene_snapshot_even_when_set_id_is_unchanged():
    app = SimpleNamespace(conversion={"plate": {"mode": "set", "setId": "same"}},
                          _mesh_scene_config=lambda: "trim", _selected_preview_output_name=lambda: "trim_rhd",
                          _selected_extra_preview_ids=list, _sync_plate_to_ui=Mock(), _refresh_variants=Mock(),
                          _update_detail=Mock(), plate_library_modal=None, status_var=Mock())
    before = BuildAndPreviewMixin._mesh_scene_snapshot(app)
    app.mesh_scene_hash = before
    PlatesWorkflowMixin._plate_settings_applied(app)
    assert app.mesh_scene_hash == before
    assert BuildAndPreviewMixin._mesh_scene_snapshot(app) != before
    assert app.conversion["plate"]["setId"] == "same"
    app._update_detail.assert_called_once()


def test_native_template_text_segments_and_missing_format_fallback(tmp_path):
    path = tmp_path / "car.zip"
    image = Image.new("RGBA", (4, 4), (255, 255, 255, 255))
    stream = io.BytesIO()
    image.save(stream, "PNG")
    font = {"common": {"lineHeight": 4, "base": 4}, "pages": [{"file": "font.png"}],
            "chars": {"char": [{"id": ord("A"), "x": 0, "y": 0, "width": 4, "height": 4, "xadvance": 4}]}}
    node = {"text": "{line1}", "font": "vehicles/car/font.json", "fontSize": 4, "color": "black",
            "style": {"position": "absolute", "left": 0, "top": 0, "width": 8, "height": 4}}
    design = {"version": 3, "format": {"30-15": {"size": [16, 8], "background": "white", "limit": 1, "limit2": 1,
                                                "root": {"children": [node]}}}}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("vehicles/car/car.dae", "<COLLADA/>")
        z.writestr("vehicles/car/font.json", json.dumps(font))
        z.writestr("vehicles/car/font.png", stream.getvalue())
        z.writestr("vehicles/car/design.sktemplate.json", json.dumps(design))
        z.writestr("vehicles/car/legacy.json", json.dumps({"version": 2, "data": {"format": {"30-15": {
            "size": [16, 8], "characterLayout": "vehicles/car/font.json",
            "diffuse": {"spriteImg": "vehicles/car/font.png", "fillStyle": "white"},
            "text": {"color": "black", "scale": 1, "x": .5, "y": .5}}}}}))
        z.writestr("vehicles/common/licenseplates/default/licensePlate-default.sktemplate.json",
                   json.dumps({"format": {"52-11": {"size": [16, 8], "background": "yellow", "root": {"children": [node]}}}}))
    archive = assets.scan_vehicle_archive(path, tmp_path / "extract", include_surface_materials=True)
    definition = {"design": "vehicles/car/design.json", "registration": "AA"}
    normal, _ = native_plate_image(definition, "30-15", archive, lambda: None)
    assert np.count_nonzero(np.asarray(normal)[:, :, 0] == 0) == 16
    fallback, _ = native_plate_image(definition, "52-11", archive, lambda: None)
    assert fallback.getpixel((15, 7)) == (255, 255, 0, 255)
    legacy, _ = native_plate_image({"design": "vehicles/car/legacy.json", "registration": "AA"},
                                   "30-15", archive, lambda: None)
    assert np.count_nonzero(np.asarray(legacy)[:, :, 0] == 0) == 32
