"""2026-10-26: UV seams, material layers and actual GL texture/pick rendering."""

import numpy as np
import pytest

from beamxp import mesh_preview as preview
from beamxp.core.texture_cache import DecodedTextureCache
from beamxp.preview_materials import compose_material
from beamxp.preview_surfaces import Surface


def test_collada_uv_seams_polygons_and_instance_materials(tmp_path):
    path = tmp_path / "seams.dae"
    path.write_text('''<COLLADA><asset><unit meter="0.01"/></asset><library_geometries>
    <geometry id="g"><mesh>
    <source id="p"><float_array>0 0 0 9 100 0 0 9 100 100 0 9 0 100 0 9</float_array>
    <technique_common><accessor count="4" stride="4"/></technique_common></source>
    <source id="uv"><float_array>0 0 1 0 1 1 0 1 0.25 0.25</float_array>
    <technique_common><accessor count="5" stride="2"/></technique_common></source>
    <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
    <polygons material="paint"><input semantic="VERTEX" source="#v" offset="0"/>
    <input semantic="TEXCOORD" source="#uv" offset="1" set="0"/><p>0 0 1 1 2 2 3 3</p></polygons>
    <triangles material="decal"><input semantic="VERTEX" source="#v" offset="0"/>
    <input semantic="TEXCOORD" source="#uv" offset="1" set="0"/><p>0 4 2 2 3 3</p></triangles>
    </mesh></geometry></library_geometries><library_materials>
    <material id="a" name="body"/><material id="b" name="letters"/></library_materials>
    <library_visual_scenes><visual_scene><node id="panel"><instance_geometry url="#g">
    <bind_material><technique_common><instance_material symbol="paint" target="#a"/>
    <instance_material symbol="decal" target="#b"/></technique_common></bind_material>
    </instance_geometry></node></visual_scene></library_visual_scenes></COLLADA>''')
    geometry = preview.parse_dae_geometry(path)
    positions, triangles = geometry.geoms["g"]
    assert triangles.shape == (3, 3)
    origins = np.flatnonzero((positions == 0).all(axis=1))
    assert len(origins) == 2
    np.testing.assert_array_equal(geometry.uvs["g"][0][origins], [[0, 0], [.25, .25]])
    identity = np.eye(4).reshape(-1).tolist()
    scene = preview.build_scene({"dae_files": [{"path": str(path), "zip": "car.zip", "dae_path": "car.dae"}],
                                 "instances": [{"dae": 0, "node": "panel", "mesh": "door", "matrix": identity}]})
    assert scene.verts_stock[:, 0].max() == 1
    assert [surface.material for surface in scene.surfaces] == ["body", "letters"]
    assert [(surface.first, surface.end) for surface in scene.surfaces] == [(0, 2), (2, 3)]


def test_geometry_memory_cache_not_stale_after_source_replacement(tmp_path, monkeypatch):
    path = tmp_path / "source.dae"
    path.write_text("one")
    first, second = object(), object()
    results = iter((first, second))
    monkeypatch.setattr(preview, "parse_dae_geometry", lambda _: next(results))
    assert preview.load_dae_geometry(path) is first
    path.write_text("changed")
    assert preview.load_dae_geometry(path) is second


def test_material_layers_factors_and_alpha_channel():
    maps = {"base": np.full((2, 2, 4), (200, 0, 0, 255), np.uint8),
            "overlay": np.full((2, 2, 4), (0, 200, 0, 255), np.uint8),
            "opacity": np.full((2, 2, 4), (255, 0, 0, 255), np.uint8)}
    material = {"alphaTest": True, "alphaRef": 64, "Stages": [
        {"baseColorMap": "base", "baseColorFactor": [.5, 1, 1, 1], "opacityMap": "opacity"},
        {"baseColorMap": "overlay", "opacityMap": "opacity", "opacityFactor": .5},
    ]}
    pixels, cutoff, translucent = compose_material(material, maps.get)
    np.testing.assert_array_equal(pixels[0, 0], [50, 100, 0, 255])
    assert cutoff == 64 / 255 and not translucent
    assert (maps["base"][:, :, 0] == 200).all()


def test_opacity_only_pbr_material_keeps_mask_resolution_and_linear_factor():
    mask = np.full((16, 32, 4), (255, 0, 0, 255), np.uint8)
    mask[:, :8, 0] = 0
    pixels, _cutoff, _translucent = compose_material(
        {"version": 1.5, "alphaTest": True,
         "Stages": [{"baseColorFactor": [.214, .214, .214, .1], "opacityMap": "mask"}]},
        {"mask": mask}.get)
    assert pixels.shape == mask.shape
    np.testing.assert_allclose(pixels[0, 10, :3], [127, 127, 127], atol=1)
    assert not pixels[:, :8, 3].any()
    assert (pixels[:, 8:, 3] == 255).all()


def test_renderer_retains_solid_materials_and_uses_declared_glow_off(tmp_path, monkeypatch):
    import json
    import zipfile
    from types import SimpleNamespace

    from beamxp.preview_materials import prepare_materials
    from beamxp.texture_preparation import TextureSource
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets

    source = tmp_path / "car.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("vehicles/car/car.dae", "<COLLADA/>")
        archive.writestr("vehicles/car/main.materials.json", json.dumps({
            "a": {"mapTo": "bright", "version": 1.5, "Stages": [{"baseColorFactor": [1, 0, 0, 1]}]},
            "b": {"mapTo": "dark", "version": 1.5, "Stages": [{"baseColorFactor": [0, 1, 0, 1]}]},
        }))
    default = assets.scan_vehicle_archive(source, tmp_path / "default")
    archive = assets.scan_vehicle_archive(source, tmp_path / "render", include_surface_materials=True)
    assert archive.materials == default.materials == ()
    assert len(archive.surface_materials) == 2
    archive.material_switch_states = {"lamp": (assets.ArchiveMaterialSwitchState("off", "dark"),
                                                assets.ArchiveMaterialSwitchState("on", "bright"))}
    monkeypatch.setattr(assets, "_material_alias_groups_for_part", lambda *_: (("lamp",),))
    cache = DecodedTextureCache(tmp_path / "cache")
    result = prepare_materials(archive, object(), [SimpleNamespace(key="panel", node_id="panel", node_name="panel")],
                               TextureSource(str(source), "car.dae", ("panel",)), cache, lambda: None)
    np.testing.assert_allclose(cache.cached_pixels(result[0]["key"])[0, 0], [0, 255, 0, 255], atol=1)


@pytest.fixture
def textured_renderer(tmp_path, monkeypatch):
    from beamxp import preview_texture_renderer

    cache = DecodedTextureCache(tmp_path / "pixels")
    monkeypatch.setattr(preview_texture_renderer, "decoded_texture_cache", lambda: cache)
    renderer = preview.create_renderer()
    # 2026-10-26: A front-facing quad at z=1, safely above the floor grid.
    vertices = np.array([[-.5, 0, .5], [.5, 0, .5], [.5, 0, 1.5], [-.5, 0, 1.5]], np.float32)
    converted = vertices.copy()
    converted[:, 0] *= -1
    scene = preview.SceneData(converted, vertices, np.array([[0, 1, 2], [0, 2, 3]], np.int32),
                              np.zeros(4, np.float32), {"panel": [(0, 2, 0, 4)]}, {"panel": "mirror"},
                              uvs=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32),
                              surfaces=(Surface("car.zip", "car.dae", "panel", "paint", "paint", 0, 2, "panel"),))
    renderer.upload_scene(scene)
    renderer.set_visible(None)

    def upload(pixels):
        key = cache.store_pixels(pixels)
        renderer.textures.set_materials([{"source_zip": "car.zip", "dae_member": "car.dae", "nodes": ["panel"],
                                         "material": "paint", "key": key, "cutoff": .5, "translucent": False}])
        assert renderer.textures.upload(key)
        renderer.textures.rebuild()

    yield renderer, upload
    renderer.ctx.release()


CAMERA = {"target": (0, 0, 1), "yaw": 0, "pitch": 0, "distance": 2}


def test_gpu_texture_orientation_mirroring_visibility_and_selection(textured_renderer):
    renderer, upload = textured_renderer
    pixels = np.full((32, 32, 4), (0, 0, 255, 255), np.uint8)
    pixels[:16, :16] = [255, 0, 0, 255]
    pixels[:16, 16:] = [0, 255, 0, 255]
    upload(pixels)
    stock = np.asarray(renderer.render(200, 200, **CAMERA, show_stock=True, show_textures=True)).astype(int)
    converted = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    assert stock[75, 75, 0] > stock[75, 75, 1] + 150
    assert stock[75, 125, 1] > stock[75, 125, 0] + 150
    assert stock[125, 75, 2] > stock[125, 75, 0] + 150
    np.testing.assert_allclose(converted[75, 75], stock[75, 125], atol=2)
    renderer.set_selection({"panel"})
    selected = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    assert (np.abs(selected - converted).sum(axis=2) > 30).sum() > 100
    renderer.set_visible(set())
    assert renderer.pick(100, 100, width=200, height=200, **CAMERA, show_textures=True) is None


def test_gpu_alpha_holes_are_transparent_to_render_and_pick(textured_renderer):
    renderer, upload = textured_renderer
    pixels = np.full((32, 32, 4), (255, 0, 0, 255), np.uint8)
    pixels[8:24, 8:24, 3] = 0
    upload(pixels)
    image = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True))
    np.testing.assert_allclose(image[100, 100], np.array(preview.PREVIEW_BACKGROUND) * 255, atol=2)
    assert renderer.pick(100, 100, width=200, height=200, **CAMERA, show_textures=True) is None
    assert renderer.pick(60, 100, width=200, height=200, **CAMERA, show_textures=True) == "panel"


def test_plate_artwork_and_backing_render_and_pick_from_their_authored_sides(textured_renderer):
    from beamxp.preview_scene_cache import SceneAssemblyCache
    from beamxp.preview_texture_renderer import decoded_texture_cache

    renderer, _ = textured_renderer
    quad = renderer.scene.verts_stock
    triangles = renderer.scene.triangles
    front_uv = renderer.scene.uvs.copy()
    front_uv[:, 0] = .5 + .5 * front_uv[:, 0]
    geometry = preview.DaeGeometry(
        geoms={"g": (np.vstack((quad, quad)), np.vstack((triangles[:, ::-1], triangles + 4)))},
        nodes={"node": [(np.eye(4), "g")]}, node_matrices={"node": np.eye(4)},
        uvs={"g": {0: np.vstack((np.tile([.125, .5], (4, 1)), front_uv)).astype(np.float32)}},
        symbols={"g": [(0, 4, "paint")]})
    matrix = np.eye(4).ravel().tolist()
    panel = {"mesh": "panel", "node": "node", "dae": 0, "matrix": matrix}
    plate = {**panel, "mesh": "plate", "plate_side": "rear", "mode": "mirror", "stock_matrix": matrix,
             "matrix": np.diag([-1, 1, 1, 1]).ravel().tolist()}
    scene = SceneAssemblyCache().build({
        "instances": [panel, plate], "dae_files": [{"geometry": geometry, "zip": "car.zip", "dae_path": "car.dae"}]})
    assert scene.plate_winding == {4: (True, False)}
    renderer.upload_scene(scene)
    renderer.set_visible({"plate"})
    pixels = np.full((64, 64, 4), (255, 0, 0, 255), np.uint8)
    pixels[:, :16] = (0, 0, 255, 255)
    pixels[:, 45:52, 3] = 0
    key = decoded_texture_cache().store_pixels(pixels)
    material = {"source_zip": "car.zip", "dae_member": "car.dae", "nodes": ["node"], "material": "paint",
                "key": key, "plate_side": "rear", "cutoff": .5, "translucent": False,
                "recipe": {"material": {"doubleSided": "0"}}}
    for needed in renderer.textures.set_materials([material]):
        assert renderer.textures.upload(needed)
    renderer.textures.rebuild()
    for stock in (True, False):
        front = {**CAMERA, "show_textures": True, "show_stock": stock}
        back = {**front, "yaw": np.pi}
        image = np.asarray(renderer.render(200, 200, **front))
        assert image[100, 70, 0] > 220 and image[100, 70, 2] < 20
        assert renderer.pick(100, 100, width=200, height=200, **front) is None
        image = np.asarray(renderer.render(200, 200, **back))
        assert image[100, 100, 2] > 220 and image[100, 100, 0] < 20
        assert renderer.pick(100, 100, width=200, height=200, **back) == "plate"

    # 2026-11-25: A double-sided stock material exposes the backing through
    # the hole in its print, including when both views reuse the same pixels.
    assert not renderer.textures.set_materials([{**material, "stock_recipe": {"material": {"doubleSided": True}}}])
    assert renderer.pick(100, 100, width=200, height=200, **CAMERA, show_textures=True, show_stock=True) == "plate"
    assert renderer.pick(100, 100, width=200, height=200, **CAMERA, show_textures=True) is None


def test_pending_correction_is_grey_without_rebinding_or_releasing_maps(textured_renderer, monkeypatch):
    from unittest.mock import Mock

    renderer, upload = textured_renderer
    upload(np.full((16, 16, 4), (255, 0, 0, 255), np.uint8))
    original = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True))
    resident, buffers = dict(renderer.textures.resident), renderer.textures.ibo.read()
    rebuild = Mock(wraps=renderer.textures.rebuild)
    monkeypatch.setattr(renderer.textures, "rebuild", rebuild)
    renderer.textures.set_pending_meshes(None)
    grey = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True))
    assert np.ptp(grey[100, 100, :3]) <= 1
    assert grey[100, 100, 0] > 100
    assert original[100, 100, 0] > original[100, 100, 1] + 150
    assert renderer.pick(100, 100, width=200, height=200, **CAMERA, show_textures=True) == "panel"
    renderer.textures.set_pending_meshes(())
    np.testing.assert_array_equal(original, np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)))
    assert renderer.textures.resident == resident
    assert renderer.textures.ibo.read() == buffers
    rebuild.assert_not_called()


def test_pending_mesh_does_not_grey_other_meshes_sharing_its_texture(textured_renderer):
    from dataclasses import replace

    renderer, upload = textured_renderer
    scene = replace(renderer.scene,
                    groups={"panel": [(0, 1, 0, 4)], "other": [(1, 2, 0, 4)]},
                    surfaces=(Surface("car.zip", "car.dae", "panel", "paint", "paint", 0, 1, "panel"),
                              Surface("car.zip", "car.dae", "panel", "paint", "paint", 1, 2, "other")))
    renderer.upload_scene(scene)
    renderer.set_visible(None)
    upload(np.full((16, 16, 4), (255, 0, 0, 255), np.uint8))
    resident = dict(renderer.textures.resident)
    renderer.textures.set_pending_meshes({"panel"})
    image = np.asarray(renderer.render(200, 200, **CAMERA, show_stock=True, show_textures=True))
    assert np.ptp(image[125, 125, :3]) <= 1
    assert image[75, 75, 0] > image[75, 75, 1] + 150
    assert renderer.textures.resident == resident
    renderer.textures.set_pending_meshes(None)
    renderer.textures.set_pending_meshes(())
    assert renderer.textures.pending_count == 0
    assert renderer.textures.resident == resident


def test_corrected_pixels_switch_live_and_original_and_skip_keep_source(textured_renderer):
    from beamxp.preview_texture_renderer import decoded_texture_cache

    renderer, upload = textured_renderer
    pixels = np.full((16, 16, 4), (255, 0, 0, 255), np.uint8)
    upload(pixels)
    original = np.asarray(renderer.render(200, 200, **CAMERA, show_stock=True, show_textures=True))
    source = renderer.textures.materials[0]
    corrected_key = decoded_texture_cache().store_pixels(np.full_like(pixels, (0, 255, 0, 255)))
    material = {**source, "key": corrected_key, "stock_key": source["key"], "uncorrected_key": source["key"]}
    for key in renderer.textures.set_materials([material]):
        assert renderer.textures.upload(key)
    renderer.textures.rebuild()
    corrected = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True))
    assert corrected[100, 100, 1] > corrected[100, 100, 0] + 150
    np.testing.assert_array_equal(original, np.asarray(renderer.render(200, 200, **CAMERA, show_stock=True, show_textures=True)))
    renderer.textures.scene.modes["panel"] = "skip"
    renderer.textures.set_materials([material])
    skipped = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True))
    assert skipped[100, 100, 0] > skipped[100, 100, 1] + 150


def test_unchecked_shared_panel_draws_resident_source_on_immediate_skip(textured_renderer):
    from dataclasses import replace
    from types import SimpleNamespace

    from beamxp.preview_texture_renderer import decoded_texture_cache

    renderer, upload = textured_renderer
    scene = renderer.scene
    scene.uvs1 = scene.uvs.copy()
    scene.normals_converted = scene.normals_stock = np.tile(np.float32([0, -1, 0]), (len(scene.verts_stock), 1))
    renderer.upload_scene(scene)
    upload(np.full((16, 16, 4), (255, 0, 0, 255), np.uint8))
    scene.texture_payload = {'texture_correction_meshes': []}
    scene.corrected_geometry_meshes = {'panel'}
    source = renderer.textures.materials[0]
    green = decoded_texture_cache().store_pixels(np.full((16, 16, 4), (0, 255, 0, 255), np.uint8))
    materials = [{**source, 'key': green, 'stock_key': source['key'], 'uncorrected_key': source['key']}]
    for key in renderer.textures.set_materials(materials):
        assert renderer.textures.upload(key)
    renderer.textures.rebuild()
    mirrored = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    assert mirrored[100, 100, 1] > mirrored[100, 100, 0] + 150

    def bind(maps, *, pending):
        assert pending and not renderer.textures.set_materials(maps)

    viewer = SimpleNamespace(scene=scene, renderer=renderer, _texture_materials=materials,
                             set_texture_materials=bind, request_render=lambda: None)
    edited = replace(scene, modes={'panel': 'skip'}, verts_converted=scene.verts_stock.copy())
    edited.immediate_pose_meshes = edited.pose_source_texture_meshes = frozenset({'panel'})
    assert preview.MeshPreview.update_scene_pose(viewer, edited)
    skipped = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    assert skipped[100, 100, 0] > skipped[100, 100, 1] + 150


@pytest.mark.parametrize('instance_name', ['other', 'other#1'])
def test_unchecked_mirror_keeps_source_when_sharing_corrected_atlas(textured_renderer, instance_name):
    from dataclasses import replace

    from beamxp.preview_texture_renderer import decoded_texture_cache

    renderer, upload = textured_renderer
    scene = replace(renderer.scene,
                    verts_converted=renderer.scene.verts_stock.copy(),
                    groups={'panel': [(0, 1, 0, 4)], instance_name: [(1, 2, 0, 4)]},
                    modes={'panel': 'mirror', instance_name: 'mirror'},
                    alias_to_mesh={instance_name: 'other'},
                    texture_payload={'texture_correction_meshes': ['other']},
                    surfaces=(Surface('car.zip', 'car.dae', 'panel', 'paint', 'paint', 0, 1, 'panel'),
                              Surface('car.zip', 'car.dae', 'panel', 'paint', 'paint', 1, 2, instance_name)))
    renderer.upload_scene(scene)
    renderer.set_visible(None)
    upload(np.full((16, 16, 4), (255, 0, 0, 255), np.uint8))
    source = renderer.textures.materials[0]
    key = decoded_texture_cache().store_pixels(np.full((16, 16, 4), (0, 255, 0, 255), np.uint8))
    material = {**source, 'key': key, 'stock_key': source['key'], 'uncorrected_key': source['key']}
    for needed in renderer.textures.set_materials([material]):
        assert renderer.textures.upload(needed)
    renderer.textures.rebuild()
    picture = np.asarray(renderer.render(200, 200, **CAMERA, show_stock=True, show_textures=True)).astype(int)
    assert picture[125, 125, 0] > picture[125, 125, 1] + 150
    assert picture[75, 75, 0] > picture[75, 75, 1] + 150
    picture = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    assert picture[125, 125, 0] > picture[125, 125, 1] + 150
    assert picture[75, 75, 1] > picture[75, 75, 0] + 150
    scene.texture_payload['texture_correction_meshes'] = []
    renderer.textures.set_materials([material])
    picture = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    assert picture[75, 75, 0] > picture[75, 75, 1] + 150
    # 2026-11-15: Exported atlas-dependent pieces still use matching maps.
    scene.corrected_geometry_meshes = ['other']
    for needed in renderer.textures.set_materials([material]):
        assert renderer.textures.upload(needed)
    renderer.textures.rebuild()
    picture = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    assert picture[75, 75, 1] > picture[75, 75, 0] + 150


def test_livery_uses_uv1_while_opacity_and_picking_use_uv0(textured_renderer):
    from beamxp.preview_layers import layer_plan
    from beamxp.preview_texture_renderer import decoded_texture_cache

    renderer, _ = textured_renderer
    scene = renderer.scene
    scene.uvs1 = scene.uvs.copy()
    scene.uvs1[:, 0] = 1 - scene.uvs1[:, 0]
    renderer.upload_scene(scene)
    renderer.set_visible(None)
    cache = decoded_texture_cache()
    pixels = np.full((32, 32, 4), (255, 0, 0, 255), np.uint8)
    pixels[:, 16:] = [0, 255, 0, 255]
    mask = np.full_like(pixels, 255)
    mask[8:24, 8:24, 0] = 0
    key, mask_key = cache.store_pixels(pixels), cache.store_pixels(mask)
    plan = layer_plan({"material": {"version": 1.5, "alphaTest": True, "Stages": [
        {"baseColorMap": "base", "diffuseMapUseUV": 1, "opacityMap": "mask"}]},
        "maps": {"base": {"key": key}, "mask": {"key": mask_key}}})
    material = {"source_zip": "car.zip", "dae_member": "car.dae", "nodes": ["panel"], "material": "paint",
                "key": key, "layers": plan, "stock_layers": plan, "cutoff": .5, "translucent": False}
    for needed in renderer.textures.set_materials([material]):
        assert renderer.textures.upload(needed)
    renderer.textures.rebuild()
    picture = np.asarray(renderer.render(200, 200, **CAMERA, show_stock=True, show_textures=True))
    assert int(picture[60, 60, 1]) > int(picture[60, 60, 0]) + 150
    assert int(picture[60, 140, 0]) > int(picture[60, 140, 1]) + 150
    assert renderer.pick(100, 100, width=200, height=200, **CAMERA, show_stock=True, show_textures=True) is None
    assert renderer.pick(60, 60, width=200, height=200, **CAMERA, show_stock=True, show_textures=True) == "panel"


def test_gpu_budget_reduces_resolution_without_dropping_either_view(textured_renderer, monkeypatch):
    from beamxp import preview_texture_renderer

    renderer, upload = textured_renderer
    original = np.full((32, 32, 4), (255, 0, 0, 255), np.uint8)
    upload(original)
    material = renderer.textures.materials[0]
    corrected_key = preview_texture_renderer.decoded_texture_cache().store_pixels(np.full_like(original, (0, 255, 0, 255)))
    monkeypatch.setattr(preview_texture_renderer, "GPU_BYTES", 3000)
    material = {**material, "key": corrected_key, "stock_key": material["key"], "size": (32, 32)}
    for key in renderer.textures.set_materials([material]):
        assert renderer.textures.upload(key)
    renderer.textures.rebuild()
    assert renderer.textures.bytes <= 3000
    assert {texture.size for texture, _ in renderer.textures.resident.values()} == {(16, 16)}
    for stock, channel in ((True, 0), (False, 1)):
        picture = np.asarray(renderer.render(200, 200, **CAMERA, show_stock=stock, show_textures=True))
        assert picture[100, 100, channel] > 150
