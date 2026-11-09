"""2026-11-07: Transform edits retain GPU resources and update only changed bindings."""

import copy
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
from test_textured_preview import CAMERA
from test_textured_preview import textured_renderer as _textured_renderer

from beamxp import preview_texture_renderer

textured_renderer = _textured_renderer


def test_placement_edit_retains_gpu_buffers_textures_and_matches_fresh_upload(textured_renderer):
    renderer, upload = textured_renderer
    scene = copy.deepcopy(renderer.scene)
    scene.uvs1 = scene.uvs.copy()
    scene.normals_stock = scene.normals_converted = np.tile(np.array([0, -1, 0], np.float32), (4, 1))
    renderer.upload_scene(scene)
    renderer.set_visible(None)
    upload(np.full((16, 16, 4), (255, 0, 0, 255), np.uint8))
    materials = renderer.textures.materials
    buffers = renderer._vbo_conv, renderer._vbo_uv, renderer._ibo, renderer._vbo_pickid
    resident = dict(renderer.textures.resident)
    edited = copy.deepcopy(scene)
    edited.verts_converted[:, 0] += .2
    renderer.upload_scene(edited)
    assert buffers == (renderer._vbo_conv, renderer._vbo_uv, renderer._ibo, renderer._vbo_pickid)
    assert renderer.textures.set_materials(materials) == []
    renderer.set_visible(None)
    assert resident == dict(renderer.textures.resident)
    incremental = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True))
    # 2026-11-07: Re-uploading the same scene deliberately uses the full path.
    renderer.upload_scene(edited)
    renderer.set_visible(None)
    assert renderer.textures.set_materials(materials) == []
    fresh = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True))
    np.testing.assert_array_equal(incremental, fresh)


def test_correction_transition_keeps_other_mesh_bindings_and_gpu_maps(textured_renderer, monkeypatch):
    renderer, upload = textured_renderer
    upload(np.full((16, 16, 4), (255, 0, 0, 255), np.uint8))
    source = renderer.textures.materials[0]
    cache = preview_texture_renderer.decoded_texture_cache()
    corrected_key = cache.store_pixels(np.full((16, 16, 4), (0, 255, 0, 255), np.uint8))
    other_key = cache.store_pixels(np.full((16, 16, 4), (0, 0, 255, 255), np.uint8))
    scene = renderer.scene
    scene.surfaces += (replace(scene.surfaces[0], node="other", mesh="other"),)
    scene.modes["other"] = "mirror"
    materials = [{**source, "key": corrected_key, "stock_key": source["key"], "uncorrected_key": source["key"]},
                 {**source, "nodes": ["other"], "key": other_key}]
    for key in renderer.textures.set_materials(materials):
        assert renderer.textures.upload(key)
    renderer.textures.rebuild()
    other_binding = renderer.textures.matches[1][1]
    other_texture = renderer.textures.resident[other_key]
    scene.modes["panel"] = "translate"
    assert renderer.textures.set_materials(materials) == []
    assert renderer.textures.matches[0][1]["key"] == source["key"]
    assert renderer.textures.matches[1][1] is other_binding
    assert renderer.textures.resident[other_key] == other_texture
    rebuild = Mock(wraps=renderer.textures.rebuild)
    monkeypatch.setattr(renderer.textures, "rebuild", rebuild)
    scene.modes["panel"] = "skip"
    assert renderer.textures.set_materials(materials) == []
    rebuild.assert_not_called()
    scene.modes["panel"] = "mirror"
    assert renderer.textures.set_materials(materials) == [corrected_key]
    assert renderer.textures.matches[1][1] is other_binding
    assert renderer.textures.resident[other_key] == other_texture


def test_in_place_material_edit_invalidates_binding(textured_renderer):
    renderer, upload = textured_renderer
    upload(np.full((16, 16, 4), 255, np.uint8))
    materials = renderer.textures.materials
    materials[0]["size"] = (64, 64)
    renderer.textures.set_materials(materials)
    assert renderer.textures.allocations[materials[0]["key"]].size == (64, 64)
