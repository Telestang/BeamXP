"""2026-11-12: Share corrected material composition only for identical map recipes."""

import io
import json
import zipfile
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from beamxp import preview_materials
from beamxp.core.texture_cache import DecodedTextureCache, PixelReference
from beamxp.texture_preparation import TextureSource
from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets


def test_shared_glow_material_routes_each_atlas_to_its_own_dae_slot(tmp_path):
    cache = DecodedTextureCache(tmp_path / "pixels")

    def solid(color):
        return cache.store_pixels(np.full((4, 4, 4), color, np.uint8))

    original = solid([255, 255, 255, 255])
    colors = {"drive": [255, 0, 0, 255], "reverse": [0, 255, 0, 255]}
    source = {"source_zip": "car.zip", "dae_member": "car.dae"}
    recipe = {"material": {"Stages": [{"baseColorMap": "atlas"}]}, "paints": [],
              "maps": {"atlas": {"member": "atlas.png", "key": original}},
              "materials_member": "materials.json", "material_key": "off"}
    materials = [{**source, "nodes": ["shifter"], "material": slot, "key": original,
                  "recipe": {**recipe, "material_key": state}} for state in ("off", "on")
                 for slot in ("reverse", "drive", "park")]
    maps = [{"parts": ["shifter"], "layers": [["materials.json", "off", slot]],
             "member": "atlas.png", "key": solid(color)} for slot, color in colors.items()]
    for order in (maps, maps[::-1]):
        corrected = preview_materials.corrected_materials(materials, [{"source": source, "maps": order}], cache)
        assert [(m["material"], m["recipe"]["material_key"]) for m in corrected] == [("reverse", "off"), ("drive", "off")]
        for m in corrected:
            np.testing.assert_array_equal(cache.cached_pixels(m["key"])[0, 0], colors[m["material"]])


def test_prepare_materials_composes_shared_off_state_per_slot(tmp_path, monkeypatch):
    member = "vehicles/car/atlas.png"
    material = "vehicles/car/main.materials.json"
    pixels = np.full((4, 4, 4), 255, np.uint8)
    png = io.BytesIO()
    Image.fromarray(pixels).save(png, format="PNG")
    path = tmp_path / "car.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("vehicles/car/car.dae", "<COLLADA/>")
        z.writestr(material, json.dumps({"off": {"mapTo": "off", "diffuseMap": "atlas.png"}}))
        z.writestr(member, png.getvalue())
    archive = assets.scan_vehicle_archive(path, tmp_path / "source", include_surface_materials=True)
    slots = ("drive", "neutral", "reverse")
    monkeypatch.setattr(assets, "_material_alias_groups_for_part", lambda *_: tuple((s,) for s in slots))
    archive.material_switch_states = {s: (SimpleNamespace(state="off", material="off"),) for s in slots}
    cache = DecodedTextureCache(tmp_path / "pixels")
    part = SimpleNamespace(key="shifter", node_id="shifter", node_name="shifter")
    overrides = {}
    colors = {"drive": [255, 0, 0, 255], "reverse": [0, 255, 0, 255]}
    for slot, color in colors.items():
        override = tmp_path / f"{slot}.npy"
        np.save(override, np.full_like(pixels, color))
        overrides[(part.key, material, "off", slot, member)] = override
    materials = preview_materials.prepare_materials(archive, None, [part],
        TextureSource(str(path), "vehicles/car/car.dae", (part.key,)), cache, lambda: None, pixel_overrides=overrides)
    assert {m["material"] for m in materials} == set(slots)
    for m in materials:
        np.testing.assert_array_equal(cache.cached_pixels(m["key"])[0, 0], colors.get(m["material"], pixels[0, 0]))


@pytest.mark.parametrize("second", ["shared", "different", "original"])
@pytest.mark.parametrize("handoff", ["file", "reference", "evicted_reference"])
@pytest.mark.parametrize("workers", [1, 3])
def test_composition_reuses_exact_corrected_maps_and_keeps_distinct_ones(tmp_path, monkeypatch, second, handoff, workers):
    archive_path = tmp_path / "source.zip"
    pixels = np.full((4, 4, 4), [255, 0, 0, 255], np.uint8)
    png = io.BytesIO()
    Image.fromarray(pixels).save(png, format="PNG")
    member = "vehicles/car/colour.png"
    materials = "vehicles/car/main.materials.json"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("vehicles/car/car.dae", '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema"/>')
        archive.writestr(member, png.getvalue())
        archive.writestr(materials, json.dumps({"body": {"mapTo": "body", "diffuseMap": "colour.png"}}))
    archive = assets.scan_vehicle_archive(archive_path, tmp_path / "source", include_surface_materials=True)
    monkeypatch.setattr(assets, "_material_alias_groups_for_part", lambda *_: (("body",),))
    original_compose = preview_materials.compose_material
    barrier = Barrier(2)
    def composing(*args, **kwargs):
        if workers > 1 and second != "shared":
            barrier.wait(timeout=5)
        return original_compose(*args, **kwargs)
    compose = Mock(side_effect=composing)
    monkeypatch.setattr(preview_materials, "compose_material", compose)
    green, blue = tmp_path / "green.npy", tmp_path / "blue.npy"
    np.save(green, np.full_like(pixels, [0, 255, 0, 255]))
    np.save(blue, np.full_like(pixels, [0, 0, 255, 255]))
    overrides = {("a", materials, "body", member): green}
    if second != "original":
        overrides[("b", materials, "body", member)] = green if second == "shared" else blue
    parts = [SimpleNamespace(key=name, node_id=name, node_name=name) for name in ("a", "b")]
    cache = DecodedTextureCache(tmp_path / "pixels")
    if handoff != "file":
        for scope, path in list(overrides.items()):
            rgba = np.load(path)
            key = cache.store_pixels(rgba)
            retained = tmp_path / f"{scope[0]}-{key}.npz"
            np.savez(retained, rgba=rgba)
            overrides[scope] = PixelReference(key, retained)
        if handoff == "evicted_reference":
            cache.clear_memory()
            for reference in overrides.values():
                (cache.directory / f"{reference.key}.npz").unlink(missing_ok=True)
    store = Mock(wraps=cache.store_pixels)
    monkeypatch.setattr(cache, "store_pixels", store)
    extract = Mock(wraps=assets.extract_archive_member)
    monkeypatch.setattr(assets, "extract_archive_member", extract)
    result = preview_materials.prepare_materials(archive, None, parts,
        TextureSource(str(archive_path), "car.dae", ("a", "b")), cache, lambda: None,
        pixel_overrides=overrides, workers=workers)
    first = next(row for row in result if "a" in row["nodes"])
    latter = next(row for row in result if "b" in row["nodes"])
    extract.assert_called_once()
    assert extract.call_args.args == (archive, member)
    np.testing.assert_array_equal(cache.cached_pixels(first["key"])[0, 0], [0, 255, 0, 255])
    expected = {"shared": [0, 255, 0, 255], "different": [0, 0, 255, 255], "original": [255, 0, 0, 255]}
    np.testing.assert_array_equal(cache.cached_pixels(latter["key"])[0, 0], expected[second])
    assert compose.call_count == (1 if second == "shared" else 2)
    if handoff != "file":
        # 2026-11-12: Only new compositions are hashed/stored; map identities
        # survive eviction and are shared even with distinct retained paths.
        assert store.call_count == compose.call_count
