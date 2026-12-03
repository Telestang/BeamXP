"""2026-10-27: Paint precedence, active skin selection and cached recomposition."""

import json
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from beamxp import hand_drive_core as core
from beamxp.core.texture_cache import DecodedTextureCache
from beamxp.preview_appearance import appearance_inputs, resolve_appearance
from beamxp.preview_materials import (
    compose_material,
    corrected_materials,
    prepare_materials,
)
from beamxp.texture_preparation import TextureSource
from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets


def test_library_defaults_skin_defaults_then_saved_pc_paints(tmp_path):
    path = tmp_path / "car.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("vehicles/common/paints.paintLibrary.json", json.dumps({
            "paints": {"red": {"name": "Red", "baseColor": [1, 0, 0, 1.2]},
                       "green": {"name": "Green", "baseColor": [0, 1, 0, 1]},
                       "blue": {"name": "Blue", "baseColor": [0, 0, 1, 1]}},
            "multiPaintSetups": {"two": {"paint1": "red", "paint2": "blue"}}}))
    inputs = {"model": {"defaultPaintName1": "green"}, "config": {"defaultMultiPaintSetup": "two"},
              "skins": [], "pc": {}}
    assert resolve_appearance(inputs, [path])["converted"]["paints"] == [[1, 0, 0, 1.2], [0, 0, 1, 1], [1, 0, 0, 1.2]]
    inputs["skins"] = [{"slot": "", "name": "fleet", "paints": ["Green", None, None]}]
    assert resolve_appearance(inputs, [path])["converted"]["paints"][0] == [0, 1, 0, 1]
    inputs["pc"] = {"paints": [{"baseColor": [.2, .3, .4, 1.2]}]}
    result = resolve_appearance(inputs, [path])["converted"]
    assert result["paints"][0] == [.2, .3, .4, 1.2]
    assert result["skins"] == [".skin.fleet"]


def test_appearance_uses_only_reached_skin_parts_and_preserves_both_trees(monkeypatch):
    context = SimpleNamespace(vehicle_path="vehicles/car/", variants={"trim": SimpleNamespace(info_path=None)},
                              part_body_index={
                                  "chosen": ('"chosen": {"slotType":"skin_car","skinType":"paint_design","globalSkin":"fleet"}', "car.jbeam"),
                                  "inactive": ('"inactive": {"slotType":"skin_car","globalSkin":"wrong"}', "car.jbeam")})
    monkeypatch.setattr(core, "load_context_info", lambda *_: {})
    monkeypatch.setattr(core, "part_body_for_context", lambda ctx, key: ctx.part_body_index.get(key))
    inputs = appearance_inputs(context, "trim", {"parts_order": ["chosen"]}, {"parts_order": []},
                               {"parts": {"inactive_branch": "inactive"}})
    assert inputs["skins"] == [{"slot": "", "name": "fleet", "paints": [None, None, None]}]
    assert inputs["stock_skins"] == []


def test_palette_paint_only_layer_and_coverage_are_not_skipped():
    palette = np.array([[[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 0, 0, 0]]], np.uint8)
    colors = [[.25, .5, .75, 1.2], [1, 0, 0, 1], [0, 1, 0, 1]]
    material = {"version": 1.5, "activeLayers": 2, "Stages": [{"baseColorFactor": [1, 1, 1, 1]},
                                                                            {"colorPaletteMap": "palette"}]}
    pixels, _, _ = compose_material(material, {"palette": palette}.get, colors)
    np.testing.assert_allclose(pixels[0, 0, :3], [63, 127, 191], atol=1)
    np.testing.assert_allclose(pixels[0, 1, :3], [255, 0, 0], atol=1)
    np.testing.assert_allclose(pixels[0, 2, :3], [0, 255, 0], atol=1)
    np.testing.assert_allclose(pixels[0, 3, :3], [255, 255, 255], atol=1)
    material["Stages"][1]["paletteBaseColor"] = None
    defaulted, _, _ = compose_material(material, {"palette": palette}.get, colors)
    np.testing.assert_array_equal(defaulted, pixels)
    material["Stages"][1]["paletteBaseColor"] = False
    untinted, _, _ = compose_material(material, {"palette": palette}.get, colors)
    np.testing.assert_allclose(untinted[:, :, :3], 255, atol=1)


def test_selected_skin_replaces_declared_material_and_original_keeps_its_skin(tmp_path, monkeypatch):
    path = tmp_path / "car.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("vehicles/car/car.dae", "<COLLADA/>")
        archive.writestr("vehicles/car/main.materials.json", json.dumps({
            "body": {"mapTo": "body", "Stages": [{"baseColorFactor": [1, 0, 0, 1]}]},
            "body.skin.fleet": {"mapTo": "body.skin.fleet", "Stages": [{"baseColorFactor": [0, 1, 0, 1]}]},
            "body.skin.inactive": {"mapTo": "body.skin.inactive", "Stages": [{"baseColorFactor": [0, 0, 1, 1]}]},
        }))
    archive = assets.scan_vehicle_archive(path, tmp_path / "extract", include_surface_materials=True)
    monkeypatch.setattr(assets, "_material_alias_groups_for_part", lambda *_: (("body",),))
    cache = DecodedTextureCache(tmp_path / "pixels")
    appearance = {"converted": {"skins": [".skin.fleet"]}, "stock": {"skins": []}}
    material, = prepare_materials(archive, object(), [SimpleNamespace(key="cab", node_id="cab", node_name="cab")],
                                   TextureSource(str(path), "car.dae", ("cab",)), cache, lambda: None, appearance=appearance)
    np.testing.assert_array_equal(cache.cached_pixels(material["key"])[0, 0], [0, 255, 0, 255])
    np.testing.assert_array_equal(cache.cached_pixels(material["stock_key"])[0, 0], [255, 0, 0, 255])
    assert material["material"] == "body" and material["recipe"]["material_key"] == "body.skin.fleet"


def test_row_material_overrides_resolve_components_and_select_the_replacement_skin(tmp_path, monkeypatch):
    from beamxp.preview_bindings import resolved_material_rows

    rows = resolved_material_rows('''[["mesh", "group"],
        {"materialOverride":[["body","$=$components.tanker.material"]]},
        ["tank", []], ["trim", [], {"materialOverride":[["body","plastic"]]}], ["tank2", []]]''',
        {"$components.tanker.material": "stainless"})
    assert [overrides for _, overrides in rows[1:]] == [{"body": "stainless"}, {"body": "plastic"}, {"body": "stainless"}]
    path = tmp_path / "car.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("vehicles/car/car.dae", "<COLLADA/>")
        archive.writestr("vehicles/car/main.materials.json", json.dumps({
            "body": {"mapTo": "body", "Stages": [{"instanceDiffuse": True}]},
            "stainless": {"mapTo": "stainless", "Stages": [{"baseColorFactor": [.5, .5, .5, 1]}]},
            "stainless.skin_tank.fleet": {"mapTo": "stainless.skin_tank.fleet", "Stages": [{"baseColorFactor": [.7, .7, .7, 1]}]},
        }))
    archive = assets.scan_vehicle_archive(path, tmp_path / "extract", include_surface_materials=True)
    monkeypatch.setattr(assets, "_material_alias_groups_for_part", lambda *_: (("body",),))
    cache = DecodedTextureCache(tmp_path / "pixels")
    materials = prepare_materials(archive, object(), [SimpleNamespace(key="tank", node_id="tank", node_name="tank")],
                                   TextureSource(str(path), "car.dae", ("tank",)), cache, lambda: None,
                                   appearance={"converted": {"paints": [[0, 1, 0, 1]] * 3, "skins": [".skin_tank.fleet"]}},
                                   material_overrides=[("tank", "body", "stainless")])
    replacement = next(m for m in materials if m["material"] == "stainless")
    assert replacement["recipe"]["material_key"] == "stainless.skin_tank.fleet"
    np.testing.assert_array_equal(cache.cached_pixels(replacement["key"])[0, 0], [178, 178, 178, 255])


def test_corrected_maps_recompose_with_new_paint_without_running_export(tmp_path):
    cache = DecodedTextureCache(tmp_path / "pixels")
    source = np.full((4, 4, 4), (255, 255, 255, 255), np.uint8)
    changed = source.copy()
    changed[:, :2, :3] = 0
    source_key, changed_key = cache.store_pixels(source), cache.store_pixels(changed)
    recipe = {"material": {"Stages": [{"baseColorMap": "base", "instanceDiffuse": True}]},
              "maps": {"base": {"member": "base.png", "key": source_key}}, "paints": [[1, 0, 0, 1]] * 3,
              "materials_member": "materials.json", "material_key": "body"}
    descriptor = {"source_zip": "car.zip", "dae_member": "car.dae", "nodes": ["cab"], "recipe": recipe, "key": source_key}
    bundle = {"source": {"source_zip": "car.zip", "dae_member": "car.dae"},
              "maps": [{"parts": ["cab"], "layers": [["materials.json", "body"]], "member": "base.png", "key": changed_key}]}
    first, = corrected_materials([descriptor], [bundle], cache)
    recipe["paints"] = [[0, 1, 0, 1]] * 3
    second, = corrected_materials([descriptor], [bundle], cache)
    np.testing.assert_array_equal(cache.cached_pixels(first["key"])[0, -1], [255, 0, 0, 255])
    np.testing.assert_array_equal(cache.cached_pixels(second["key"])[0, -1], [0, 255, 0, 255])
    assert not cache.cached_pixels(second["key"])[:, :2, :3].any()
    assert second["stock_key"] == source_key


def test_preview_activity_never_changes_the_foreground_progress_bar():
    from beamxp.hand_drive_ui.texture_preparation import TexturePreparationMixin

    app = TexturePreparationMixin()
    app.worker_running = False
    app.busy_progress = Mock()
    app._reset_progress, app._advance_progress = Mock(), Mock()
    app._cancel_progress_ease, app._cancel_progress_hide = Mock(), Mock()
    app._set_texture_activity(True)
    app._set_texture_activity(True)
    app._reset_progress.assert_not_called()
    app._advance_progress.assert_not_called()
    assert not app.worker_running
    app._set_texture_activity(False)
    assert not app.busy_progress.mock_calls
    app.worker_running = True
    app._set_texture_activity(True)
    app._set_texture_activity(False)
    assert not app.busy_progress.mock_calls
    app._cancel_progress_ease.assert_not_called()
    app._cancel_progress_hide.assert_not_called()


def test_preview_ignores_partial_materials_and_progress_before_applying_final_result():
    from beamxp.hand_drive_ui.texture_preparation import TexturePreparationMixin

    app = TexturePreparationMixin()
    app.context, app.viewer, app.busy_progress = object(), Mock(), Mock()
    key = app._texture_preparation_key = (id(app.context), "current")
    for partial in ({"pending": True, "render_materials": ["partial"], "scene": "partial geometry"},
                    {"progress_only": True, "progress_fraction": 1.},
                    {"progress_only": True, "progress_fraction": .9, "correction_status": "old progress"}):
        app._handle_texture_preparation_done((key, partial, None))
    assert not app.viewer.mock_calls
    assert not app.busy_progress.mock_calls
    final = {"render_materials": ["finished"], "errors": (), "correction_status": "Ready"}
    app._handle_texture_preparation_done((key, final, None))
    app.viewer.set_texture_materials.assert_called_once_with(["finished"], pending=False)
    assert app.texture_preparation_result is final
