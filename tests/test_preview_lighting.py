"""2026-10-28: Real GL lighting maps, normal packing, layering and state reuse."""

import struct
from copy import copy

import numpy as np
import pytest
from test_textured_preview import CAMERA
from test_textured_preview import textured_renderer as _textured_renderer

from beamxp.preview_layers import SAMPLERS, layer_plan
from beamxp.preview_map_specs import MAP_SPECS, normal_encoding
from beamxp.preview_materials import corrected_materials
from beamxp.preview_vehicle_state import switch_target

textured_renderer = _textured_renderer


def material(stage, images, **properties):
    from beamxp.preview_texture_renderer import decoded_texture_cache
    cache = decoded_texture_cache()
    maps = {}
    for name, color in images.items():
        pixels = np.full((16, 16, 4), color, np.uint8) if np.ndim(color) == 1 else color
        maps[name] = {"key": cache.store_pixels(pixels), "member": name, "size": (pixels.shape[1], pixels.shape[0])}
    recipe = {"material": {"version": 1.5, "Stages": [stage], **properties}, "maps": maps, "paints": [],
              "materials_member": "materials.json", "material_key": "paint"}
    plan = layer_plan(recipe)
    return {"source_zip": "car.zip", "dae_member": "car.dae", "nodes": ["panel"], "material": "paint",
            "key": cache.store_pixels(np.full((1, 1, 4), 255, np.uint8)), "recipe": recipe,
            "layers": plan, "stock_layers": plan, "cutoff": .5, "translucent": False}


def draw(renderer, materials, stock=True, *, show_dealership=True):
    for key in renderer.textures.set_materials(materials):
        assert renderer.textures.upload(key)
    renderer.textures.rebuild()
    assert renderer.textures.fallback_count == 0
    return np.asarray(renderer.render(200, 200, **CAMERA, show_stock=stock, show_textures=True,
                                      show_dealership=show_dealership)).astype(float)


def test_solid_pbr_colour_renders_like_its_native_baked_texture(textured_renderer):
    renderer, _ = textured_renderer
    # 2026-12-03: Measured with BeamNG 0.40.6 bakeShapeMaterialsPBR.
    solid = material({"baseColorFactor": [42 / 255, 43 / 255, 45 / 255, 1]}, {})
    baked = material({"baseColorMap": "swatch"}, {"swatch": [37, 39, 41, 255]})
    np.testing.assert_allclose(draw(renderer, [solid]), draw(renderer, [baked]), atol=2)


def test_display_reads_the_same_way_on_both_layouts(textured_renderer):
    renderer, _ = textured_renderer
    scene = renderer.textures.scene
    scene.normals_stock = scene.normals_converted = np.tile(np.array([0., -1., 0.], np.float32), (4, 1))
    scene.uvs1 = scene.uvs.copy()
    renderer.upload_scene(scene)
    pixels = np.zeros((16, 32, 4), np.uint8)
    pixels[:, :16, 0] = pixels[:, 16:, 1] = pixels[:, :, 3] = 255
    descriptor = material({"baseColorFactor": [0, 0, 0, 1], "emissiveMap": "@display",
                           "emissiveFactor": [1, 1, 1]}, {"@display": pixels})
    source = draw(renderer, [descriptor])
    reversed_view = draw(renderer, [descriptor], stock=False)
    assert abs(source[100, 70, 0] - reversed_view[100, 70, 0]) > 100
    descriptor["recipe"]["maps"]["@display"]["display"] = True
    descriptor["layers"] = descriptor["stock_layers"] = layer_plan(descriptor["recipe"])
    fixed = draw(renderer, [descriptor], stock=False)
    np.testing.assert_allclose(fixed[100, [70, 130], :3], source[100, [70, 130], :3], atol=4)

    relocated = copy(scene)
    relocated.verts_converted = scene.verts_stock.copy()
    assert renderer._update_scene_buffers(relocated)
    moved = draw(renderer, [descriptor], stock=False)
    np.testing.assert_allclose(moved[100, [70, 130], :3], source[100, [70, 130], :3], atol=4)


def test_pbr_spare_stages_do_not_cover_the_textured_engine(textured_renderer):
    renderer, _ = textured_renderer
    stage = {"baseColorMap": "engine", "roughnessFactor": .421}
    images = {"engine": [70, 35, 20, 255]}
    expected = draw(renderer, [material(stage, images)])
    spare = [stage, {"pixelSpecular": True, "roughnessFactor": .608}, {}, {}]
    actual = draw(renderer, [material(stage, images, Stages=spare)])
    np.testing.assert_allclose(actual, expected, atol=1)
    explicit = draw(renderer, [material(stage, images, Stages=spare, activeLayers=2)])
    assert np.abs(explicit - expected).mean() > 10


@pytest.mark.parametrize("properties,count", [({"version": 1.5}, 1),
                                             ({"version": 1.5, "activeLayers": 2}, 2),
                                             ({"version": 1}, 2)])
def test_layer_selection_agrees_for_cpu_gpu_and_texture_reads(properties, count):
    from beamxp.preview_map_specs import references
    from beamxp.preview_materials import compose_material

    definition = {**properties, "Stages": [{"baseColorMap": "base"}, {"baseColorMap": "spare"}]}
    pixels = {"base": np.full((2, 2, 4), [60, 80, 100, 255], np.uint8),
              "spare": np.full((2, 2, 4), [180, 160, 140, 255], np.uint8)}
    assert references(definition) == ("base", "spare")[:count]
    plan = layer_plan({"material": definition, "maps": {}})
    assert len(plan["layers"]) == count
    composite, _, _ = compose_material(definition, pixels.get)
    np.testing.assert_allclose(composite, pixels["base" if count == 1 else "spare"], atol=1)


def test_normal_map_and_authored_normal_change_lighting_without_changing_albedo(textured_renderer):
    renderer, _ = textured_renderer
    base = {"baseColorFactor": [.35, .35, .35, 1], "normalMap": "normal"}
    # 2026-12-07: This front-facing normal swatch needs the studio key.
    # The forecourt sun grazes this panel along its horizontal axis.
    flat = draw(renderer, [material(base, {"normal": [128, 128, 255, 255]})], show_dealership=False)
    tilted = draw(renderer, [material(base, {"normal": [240, 128, 188, 255]})], show_dealership=False)
    assert abs(flat[100, 100, :3].mean() - tilted[100, 100, :3].mean()) > 15
    scene = renderer.scene
    scene.normals_stock = np.tile(np.array([.8, -.6, 0], np.float32), (len(scene.color_ids), 1))
    renderer.upload_scene(scene)
    smooth = draw(renderer, [material(base, {"normal": [128, 128, 255, 255]})], show_dealership=False)
    assert np.abs(smooth[80:120, 80:120] - flat[80:120, 80:120]).mean() > 10


@pytest.mark.parametrize("field,color", [("metallicMap", [255]*4), ("roughnessMap", [10, 10, 10, 255]),
                                        ("ambientOcclusionMap", [0, 0, 0, 255]), ("emissiveMap", [200, 50, 10, 255]),
                                        ("clearCoatMap", [255]*4)])
def test_lighting_companions_affect_render(textured_renderer, field, color):
    renderer, _ = textured_renderer
    stage = {"baseColorFactor": [.2, .25, .3, 1], field: "map"}
    if field in ("metallicMap", "roughnessMap"):
        stage["metallicFactor"] = 1
    elif field == "clearCoatMap":
        stage.update(clearCoatFactor=1, clearCoatRoughnessFactor=.1)
    elif field == "emissiveMap":
        stage["emissiveFactor"] = [1, 1, 1]
    baseline = [255] * 4 if field in ("roughnessMap", "ambientOcclusionMap") else [0, 0, 0, 255]
    before = draw(renderer, [material(stage, {"map": baseline})])
    after = draw(renderer, [material(stage, {"map": color})])
    assert np.abs(before[70:130, 70:130] - after[70:130, 70:130]).mean() > 1


def test_corrected_normal_is_live_and_stock_remains_original(textured_renderer):
    from beamxp.preview_texture_renderer import decoded_texture_cache
    renderer, _ = textured_renderer
    cache = decoded_texture_cache()
    source = material({"baseColorFactor": [.3]*4, "normalMap": "normal"}, {"normal": [128, 128, 255, 255]})
    changed = cache.store_pixels(np.full((16, 16, 4), [240, 128, 188, 255], np.uint8))
    bundles = [{"source": {"source_zip": "car.zip", "dae_member": "car.dae"}, "maps": [
        {"member": "normal", "key": changed, "parts": ["panel"], "layers": [["materials.json", "paint"]]}]}]
    corrected = corrected_materials([source], bundles, cache)
    old = draw(renderer, [source])
    stock = draw(renderer, corrected)
    np.testing.assert_array_equal(old, stock)
    new = draw(renderer, corrected, stock=False)
    assert np.abs(new[80:120, 80:120] - old[80:120, 80:120]).mean() > 5
    renderer.scene.modes["panel"] = "skip"
    uncorrected = draw(renderer, corrected, stock=False)
    np.testing.assert_allclose(uncorrected, old, atol=3)


def test_wide_material_renders_and_picks_with_native_maps_or_an_overflow_array(textured_renderer):
    renderer, _ = textured_renderer
    images, stages = {}, []
    for i in range(4):
        stage = {"opacityFactor": .5, "baseColorFactor": [.3, .4, .5, 1]}
        for channel in (0, 1, 3, 4, 5, 6):
            reference = f"map{i}_{channel}"
            stage[MAP_SPECS[channel][0][0]] = reference
            images[reference] = [128 + i, 128 + channel, 255, 255] if channel == 3 else [170 + i * 3 + channel]*3 + [255]
        stages.append(stage)
    images["map0_0"] = np.full((32, 64, 4), images["map0_0"], np.uint8)
    descriptor = material(stages[0], images, Stages=stages, activeLayers=4)
    plan = descriptor["layers"]
    assert plan["array"]
    device_limit = renderer.material_samplers
    renderer.material_samplers = SAMPLERS
    fallback = draw(renderer, [descriptor])
    assert set(renderer.textures.resident) == {plan["array"]}
    fallback_bytes = renderer.textures.bytes
    assert fallback[100, 100, :3].mean() > 40
    assert renderer.pick(100, 100, width=200, height=200, **CAMERA, show_textures=True) == "panel"
    assert renderer.ctx.error == "GL_NO_ERROR"

    renderer.material_samplers = device_limit
    native = draw(renderer, [descriptor])
    if len(plan["keys"]) <= device_limit:
        assert set(renderer.textures.resident) == set(plan["keys"])
        assert all(renderer.textures.allocations[key].size == size for key, size in plan["sizes"].items())
        assert renderer.textures.bytes < fallback_bytes
    np.testing.assert_allclose(native[100, 100], fallback[100, 100], atol=2)
    assert renderer.pick(100, 100, width=200, height=200, **CAMERA, show_textures=True) == "panel"
    assert renderer.ctx.error == "GL_NO_ERROR"


def test_normal_encoding_comes_from_dds_format(tmp_path):
    header = bytearray(148)
    header[:4], header[84:88] = b"DDS ", b"DX10"
    path = tmp_path / "unrelated_name.dds"
    struct.pack_into("<I", header, 128, 83)
    path.write_bytes(header)
    assert normal_encoding(path) == 1
    struct.pack_into("<I", header, 128, 98)
    path.write_bytes(header)
    assert normal_encoding(path) == 0


def test_glow_thresholds_use_electrics_and_missing_controller_does_not_erase_known_inputs():
    row = {"simpleFunction": {"ignitionLevel": .1, "lowhighbeam": 1}, "off": "black", "on": "screen", "on_intense": "screen_dim"}
    assert switch_target(row, "Ignition off")[0] == "black"
    assert switch_target(row, "Ignition on")[0] == "screen"
    assert switch_target(row, "Headlights")[0] == "screen_dim"
    row = {"simpleFunction": {"lowbeam": .49, "signal_controller": 2}, "off": "black", "on": "lamp", "on_intense": "indicator"}
    target, warning = switch_target(row, "Headlights")
    assert target == "lamp" and "held at zero" in warning
    assert switch_target({"advancedFunction": {"cmd": "__import__('os').system('bad')"}, "off": "black"}, "Ignition on")[0] == "black"


def test_state_change_reuses_base_map_and_only_uploads_emissive_map(textured_renderer):
    renderer, _ = textured_renderer
    images = {"base": [50, 50, 50, 255], "glow": [0, 220, 0, 255]}
    off = material({"baseColorMap": "base"}, images)
    on = material({"baseColorMap": "base", "emissiveMap": "glow", "emissiveFactor": [1, 1, 1]}, images)
    off["states"], on["states"] = ["Ignition off"], ["Headlights"]
    before = draw(renderer, [off, on])
    residents = dict(renderer.textures.resident)
    renderer.textures.state = "Headlights"
    uploads = renderer.textures.set_materials([off, on])
    assert len(uploads) == 1
    assert all(renderer.textures.resident[key] is entry for key, entry in residents.items())
    after = draw(renderer, [off, on])
    assert after[100, 100, 1] > before[100, 100, 1] + 100


def test_lamp_presets_relight_the_forecourt_and_reflections_but_keep_emission(textured_renderer):
    renderer, _ = textured_renderer
    glow = np.zeros((16, 16, 4), "u1")
    glow[:, 8:, 1] = 220
    glow[..., 3] = 255
    panel = material({"baseColorFactor": [.53, .53, .53, 1], "emissiveMap": "glow",
                      "emissiveFactor": [1, 1, 1]}, {"glow": glow})
    renderer.textures.state = "Sidelights"
    overcast = draw(renderer, [panel])
    yard = renderer.dealership
    assert yard.shadows is None
    sky = yard.sky_vao

    def frame(state, camera=CAMERA, **options):
        renderer.textures.state = state
        return np.asarray(renderer.render(200, 200, **camera, show_stock=True, show_textures=True, **options)).astype(int)

    daylight = frame("Ignition on")
    moonlight = frame("Headlights")
    np.testing.assert_allclose(moonlight, frame("High beam"), rtol=0, atol=1)
    assert yard.sky_vao is sky
    # 2026-12-08: Sample the matte side of the panel and the emissive side
    # separately. A screen-wide exposure filter would dim both together.
    assert daylight[100, 75].mean() > overcast[100, 75].mean() > moonlight[100, 75].mean() + 25
    assert moonlight[100, 125, 1] > 200
    sky_camera = dict(CAMERA, target=(0, 0, 15), pitch=-1.)
    assert frame("Sidelights", sky_camera).mean() > frame("Headlights", sky_camera).mean() + 25
    np.testing.assert_allclose(frame("Sidelights"), overcast, rtol=0, atol=1)
    np.testing.assert_allclose(frame("Ignition off"), daylight, rtol=0, atol=1)
    np.testing.assert_array_equal(frame("High beam", show_dealership=False),
                                  frame("Ignition off", show_dealership=False))
    assert renderer.ctx.error == "GL_NO_ERROR"


def test_moon_stays_in_the_world_light_direction_as_camera_moves(textured_renderer):
    from beamxp.preview_daylight import WORLD_SUN

    renderer, _ = textured_renderer
    renderer.textures.state = "Headlights"
    azimuth = np.arctan2(-WORLD_SUN[0], WORLD_SUN[1])
    pitch = -np.arcsin(WORLD_SUN[2])

    def sky(yaw, target):
        frame = renderer.render(240, 240, target=target, yaw=yaw, pitch=pitch,
                                distance=2, show_textures=True)
        return np.asarray(frame)[40:200, 40:200].astype(int)

    centered = sky(azimuth, (0, 0, 75))
    assert centered[79:81, 79:81].mean() > 180
    assert centered[60, 60].mean() < 70
    np.testing.assert_allclose(centered, sky(azimuth, (12, 5, 82)), rtol=0, atol=1)
    assert sky(azimuth + .35, (0, 0, 75))[79:81, 79:81].mean() < 60


def test_ignition_skies_share_world_aligned_clouds_and_sun(textured_renderer):
    from beamxp.preview_daylight import WORLD_SUN

    renderer, _ = textured_renderer
    azimuth = np.arctan2(-WORLD_SUN[0], WORLD_SUN[1])
    pitch = -np.arcsin(WORLD_SUN[2])

    def frame(state, yaw=azimuth, target=(0, 0, 75)):
        renderer.textures.state = state
        return np.asarray(renderer.render(240, 160, target=target, yaw=yaw, pitch=pitch, distance=2, show_textures=True))

    sun = frame("Ignition off")
    panorama = renderer.dealership.daylight_sky
    assert sun[80, 120].min() > 245
    away = frame("Ignition on", azimuth + np.pi)
    assert np.median(away[..., 2]) > np.median(away[..., 0]) + 15
    assert np.ptp(away[..., 0]) > 35
    np.testing.assert_allclose(frame("Ignition on", target=(18, -5, 80)), sun, atol=1, rtol=0)
    assert renderer.dealership.daylight_sky is panorama
    assert renderer.ctx.error == "GL_NO_ERROR"


def test_normal_map_obeys_independent_uv_channel(textured_renderer):
    renderer, _ = textured_renderer
    renderer.scene.uvs1 = renderer.scene.uvs.copy()
    renderer.scene.uvs1[:, 0] = 1 - renderer.scene.uvs1[:, 0]
    renderer.upload_scene(renderer.scene)
    normals = np.full((32, 32, 4), [128, 128, 255, 255], np.uint8)
    normals[:, 16:] = [128, 240, 188, 255]
    stage = {"baseColorFactor": [.3]*4, "normalMap": "normal"}
    first = draw(renderer, [material(stage, {"normal": normals})], show_dealership=False)
    second = draw(renderer, [material({**stage, "normalMapUseUV": 1}, {"normal": normals})], show_dealership=False)
    assert abs(first[100, 70, :3].mean() - second[100, 70, :3].mean()) > 10
    np.testing.assert_allclose(first[100, 70], second[100, 130], atol=5)


def test_custom_filament_expressions_and_emissive_scaling_follow_source():
    from beamxp.preview_vehicle_state import emission_scale, resolved_state_values
    custom = [{"electricsName": "filament", "electricsFunction": "electrics.lowhighbeam * electrics.electricalLoadCoef", "electricsDefault": 0},
              {"electricsName": "screen", "electricsFunction": "case(electrics.ignitionLevel, 0, 0.2, 1)", "electricsDefault": 0}]
    values = resolved_state_values("Headlights", custom)
    assert values["filament"] == 1 and values["screen"] == .2
    row = {"simpleFunction": {"filament": .3}, "off": "off", "on": "on", "materialEmissiveScaling": {"on_max": .6}}
    assert switch_target(row, "Headlights", values) == ("on", None)
    assert emission_scale(row, "Headlights", values) == .5
    off = resolved_state_values("Ignition off", custom)
    assert switch_target(row, "Ignition off", off) == ("off", None)


def test_preparation_uses_active_config_glow_bindings_not_archive_alternatives(tmp_path, monkeypatch):
    import json
    import zipfile
    from types import SimpleNamespace

    from beamxp.core.texture_cache import DecodedTextureCache
    from beamxp.preview_materials import prepare_materials
    from beamxp.texture_preparation import TextureSource
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets

    path = tmp_path / "car.zip"
    definitions = {name: {"name": name, "mapTo": name, "version": 1.5, "Stages": [
        {"baseColorFactor": [.1]*4, "emissiveFactor": emission}]} for name, emission in
        (("off", [0]*3), ("on", [1]*3), ("intense", [2]*3), ("inactive_part", [5]*3))}
    definitions["on"]["Stages"][0]["emissiveMap"] = "@game_screen"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("vehicles/car/car.dae", "<COLLADA/>")
        z.writestr("vehicles/car/main.materials.json", json.dumps(definitions))
    archive = assets.scan_vehicle_archive(path, tmp_path / "assets", include_surface_materials=True)
    archive.material_switch_states = {"lamp": (assets.ArchiveMaterialSwitchState("off", "inactive_part"),)}
    monkeypatch.setattr(assets, "_material_alias_groups_for_part", lambda *_: (("lamp",),))
    appearance = {"converted": {"glow_maps": {"lamp": {"simpleFunction": {"lowbeam": .49, "highbeam": 1},
                                                                 "off": "off", "on": "on", "on_intense": "intense"}}}}
    cache, warnings = DecodedTextureCache(tmp_path / "cache"), []
    result = prepare_materials(archive, None, [SimpleNamespace(key="panel", node_id="panel", node_name="panel")],
                               TextureSource(str(path), "car.dae", ("panel",)), cache,
                               lambda: None, appearance=appearance, warnings=warnings)
    assert {item["recipe"]["material_key"] for item in result} == {"off", "on", "intense"}
    assert next(m["recipe"]["material_key"] for m in result if "Headlights" in m["states"]) == "on"
    assert next(m["recipe"]["material_key"] for m in result if "High beam" in m["states"]) == "intense"
    screen = next(m for m in result if "Headlights" in m["states"])["recipe"]["maps"]["@game_screen"]
    np.testing.assert_array_equal(cache.cached_pixels(screen["key"])[0, 0], [0, 0, 0, 255])
    assert any("game-generated texture unavailable" in warning for warning in warnings)


def test_authored_normal_seams_are_preserved_and_transformed(tmp_path):
    from beamxp.mesh_preview import build_scene, parse_dae_geometry
    path = tmp_path / "normals.dae"
    path.write_text('''<COLLADA><library_geometries><geometry id="g"><mesh>
    <source id="p"><float_array>0 0 0 1 0 0 0 1 0</float_array><technique_common><accessor count="3" stride="3"/></technique_common></source>
    <source id="n"><float_array>0 0 1 0 1 0</float_array><technique_common><accessor count="2" stride="3"/></technique_common></source>
    <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
    <triangles count="2"><input semantic="VERTEX" source="#v" offset="0"/><input semantic="NORMAL" source="#n" offset="1"/>
    <p>0 0 1 0 2 0 0 1 1 1 2 1</p></triangles></mesh></geometry></library_geometries>
    <library_visual_scenes><visual_scene><node id="panel"><instance_geometry url="#g"/></node></visual_scene></library_visual_scenes></COLLADA>''')
    geometry = parse_dae_geometry(path)
    assert len(geometry.geoms["g"][0]) == 6
    assert {tuple(n) for n in geometry.normals["g"]} == {(0, 0, 1), (0, 1, 0)}
    matrix = np.diag([2., -3., 4., 1.])
    scene = build_scene({"dae_files": [{"geometry": geometry}], "instances": [
        {"dae": 0, "node": "panel", "mesh": "panel", "matrix": matrix.reshape(-1).tolist()}]})
    assert {tuple(n) for n in scene.normals_converted} == {(0, 0, 1), (0, -1, 0)}


@pytest.mark.parametrize("version, expected", [(1, 0), (1.5, 1)])
def test_default_paint_surface_flags_follow_material_version(version, expected):
    recipe = {"material": {"version": version, "activeLayers": 2, "Stages": [
        {"colorPaletteMap": "mask", "paletteClearCoat": None},
        {"colorPaletteMap": "mask", "paletteRoughness": False, "paletteClearCoatRoughness": "0"},
    ]}, "maps": {}}
    base, override = layer_plan(recipe)["layers"]
    assert base["flags"] == [1, expected, expected, 0]
    assert base["flags2"] == [expected, expected, 0, 0]
    assert override["flags"] == [1, expected, 0, 0]
    assert override["flags2"] == [expected, 0, 0, 0]


@pytest.mark.parametrize("version, bare, mapped", [
    (1, (0, .5, 0, .1), (1, 1, 1, 1)),
    (1.5, (0, 1, 0, 1), (0, 1, 0, 1)),
])
def test_material_factors_with_and_without_maps(version, bare, mapped):
    maps = {name: "channel" for name in ("metallicMap", "roughnessMap", "clearCoatMap", "clearCoatRoughnessMap")}
    recipe = {"material": {"version": version, "activeLayers": 3, "Stages": [
        {"metallicFactor": None}, maps,
        {**maps, "metallicFactor": .7, "roughnessFactor": 0, "clearCoatFactor": 1, "clearCoatRoughnessFactor": .2},
    ]}, "maps": {"channel": {"key": "map"}}}
    layers = layer_plan(recipe)["layers"]
    assert [tuple(layer["surface"][:2] + layer["coat"][:2]) for layer in layers] == [
        bare, mapped, (.7, 0, 1, .2)]


def test_paint_surface_properties_only_affect_palette_coverage(textured_renderer):
    renderer, _ = textured_renderer
    stage = {"baseColorFactor": [.3]*4, "colorPaletteMap": "mask", "metallicFactor": 1}
    for alpha in (0, 255):
        source = material(stage, {"mask": [255, 0, 0, alpha]})
        source["recipe"]["paint_surface"] = [[.5, 0, 0, 0]] * 3
        first = layer_plan(source["recipe"])
        source.update(layers=first, stock_layers=first)
        nonmetal = draw(renderer, [source])
        source["recipe"]["paint_surface"] = [[.5, 1, 0, 0]] * 3
        second = layer_plan(source["recipe"])
        source.update(layers=second, stock_layers=second)
        metal = draw(renderer, [source])
        if alpha:
            assert np.abs(nonmetal[70:130, 70:130] - metal[70:130, 70:130]).mean() > 5
        else:
            np.testing.assert_array_equal(nonmetal, metal)
