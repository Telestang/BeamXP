"""2026-11-08: Stable scene edits write only changed GPU rows, with fresh-render parity."""

import weakref
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from beamxp import mesh_preview
from beamxp.core.texture_cache import DecodedTextureCache
from beamxp.preview_surfaces import Surface

FIELDS = {"verts_converted": "_vbo_conv", "verts_stock": "_vbo_stock", "color_ids": "_vbo_color",
          "uvs": "_vbo_uv", "uvs1": "_vbo_uv1", "normals_converted": "_vbo_normal_conv",
          "normals_stock": "_vbo_normal_stock"}
CAMERA = {"target": (0, 0, 1), "yaw": 0, "pitch": 0, "distance": 3.2}


class RecordingBuffer:
    def __init__(self, buffer):
        self.buffer = buffer
        self.writes = []

    def write(self, data, offset=0):
        self.writes.append((offset, len(data)))
        self.buffer.write(data, offset=offset)

    def __getattr__(self, name):
        return getattr(self.buffer, name)


@pytest.fixture
def pair_renderer(tmp_path, monkeypatch):
    from beamxp import preview_texture_renderer

    cache = DecodedTextureCache(tmp_path / "pixels")
    monkeypatch.setattr(preview_texture_renderer, "decoded_texture_cache", lambda: cache)
    quad = np.array([[-.25, 0, .65], [.25, 0, .65], [.25, 0, 1.35], [-.25, 0, 1.35]], np.float32)
    vertices = np.vstack((quad - [.6, 0, 0], quad + [.6, 0, 0])).astype(np.float32)
    uv = np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (2, 1)).astype(np.float32)
    normals = np.tile([0, -1, 0], (8, 1)).astype(np.float32)
    scene = mesh_preview.SceneData(
        vertices, vertices.copy(), np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], np.int32),
        np.zeros(8, np.float32), {"left": [(0, 2, 0, 4)], "right": [(2, 4, 4, 8)]},
        {"left": "skip", "right": "skip"}, uvs=uv, uvs1=uv.copy(),
        normals_converted=normals, normals_stock=normals.copy(), pick_names=["left", "right"],
        surfaces=(Surface("car.zip", "car.dae", "left", "paint", "paint", 0, 2, "left"),
                  Surface("car.zip", "car.dae", "right", "paint", "paint", 2, 4, "right")))
    renderer = mesh_preview.create_renderer()
    renderer.upload_scene(scene)
    renderer.set_visible(None)
    pixels = np.full((16, 16, 4), (240, 30, 20, 255), np.uint8)
    pixels[:, 8:] = (20, 220, 30, 255)
    key = cache.store_pixels(pixels)
    materials = [{"source_zip": "car.zip", "dae_member": "car.dae", "nodes": ["left", "right"],
                  "material": "paint", "key": key, "cutoff": .5, "translucent": False}]
    for texture in renderer.textures.set_materials(materials):
        assert renderer.textures.upload(texture)
    renderer.textures.rebuild()
    yield renderer, scene, materials
    renderer.ctx.release()


def edited_scene(base):
    arrays = {field: getattr(base, field).copy() for field in FIELDS}
    arrays["verts_converted"][4:] += (.18, .07, 0)
    arrays["verts_stock"][4:, 2] += .03
    arrays["color_ids"][4:] = 1
    arrays["uvs"][4:, 0] = 1 - arrays["uvs"][4:, 0]
    arrays["uvs1"][4:, 1] = 1 - arrays["uvs1"][4:, 1]
    arrays["normals_converted"][4:] = (.5, -.866, 0)
    arrays["normals_stock"][4:] = (0, -.866, .5)
    return replace(base, **arrays, modes={"left": "skip", "right": "mirror"})


@pytest.mark.parametrize("hint", ["exact", "stale", "invalid", "absent"])
def test_subranges_match_full_upload_and_picking(pair_renderer, monkeypatch, hint):
    renderer, base, materials = pair_renderer
    scene = edited_scene(base)
    if hint != "absent":
        other = replace(base)
        scene.incremental_base = weakref.ref(other if hint == "stale" else base)
        scene.incremental_ranges = {field: ((4, 9 if hint == "invalid" else 8),) for field in FIELDS}
        if hint == "stale":
            scene.incremental_ranges = {"verts_converted": ((7, 8),)}
        scene.incremental_meshes = {"right"}
    if hint == "exact":
        monkeypatch.setattr(renderer, "_different_ranges", Mock(side_effect=AssertionError("compared complete arrays")))
    buffers = {field: RecordingBuffer(getattr(renderer, name)) for field, name in FIELDS.items()}
    for field, name in FIELDS.items():
        setattr(renderer, name, buffers[field])
    vao, resident = renderer._vao_conv, dict(renderer.textures.resident)
    renderer.upload_scene(scene)
    assert renderer._vao_conv is vao
    for field, name in FIELDS.items():
        stride = getattr(scene, field).dtype.itemsize * int(np.prod(getattr(scene, field).shape[1:]))
        assert getattr(renderer, name) is buffers[field]
        assert buffers[field].writes == [(4 * stride, 4 * stride)]
        assert buffers[field].read() == getattr(scene, field).tobytes()
    assert renderer.textures.resident == resident
    renderer.textures.set_materials(materials)

    def inspect():
        # 2026-12-12: The forecourt can vary by one colour level between identical
        # frames. Use the plain background for byte-exact mesh upload comparisons.
        view = dict(CAMERA, show_dealership=False)
        images = [np.asarray(renderer.render(240, 160, **view, show_stock=stock, show_textures=textures))
                  for stock in (False, True) for textures in (False, True)]
        picks = [renderer.pick(x, 80, width=240, height=160, **view, show_stock=stock, show_textures=True)
                 for stock in (False, True) for x in (65, 80, 160, 180)]
        return images, picks

    actual, picks = inspect()
    renderer.scene = None
    renderer.upload_scene(scene)
    renderer.set_visible(None)
    assert renderer.textures.set_materials(materials) == []
    expected, fresh_picks = inspect()
    assert picks == fresh_picks and "left" in picks and "right" in picks
    for image, reference in zip(actual, expected):
        np.testing.assert_array_equal(image, reference)


def test_sparse_changes_have_bounded_write_ranges():
    before = np.zeros((10000, 3), np.float32)
    after = before.copy()
    after[::2, 0] = 1
    ranges = mesh_preview.GLRenderer._different_ranges(before, after)
    assert len(ranges) <= 64
    copied = before.copy()
    for start, end in ranges:
        copied[start:end] = after[start:end]
    np.testing.assert_array_equal(copied, after)


def test_translation_hint_does_not_write_stock_uv_colour_or_normal_buffers(pair_renderer):
    renderer, base, _materials = pair_renderer
    positions = base.verts_converted.copy()
    positions[4:, 0] += .2
    scene = replace(base, verts_converted=positions)
    scene.incremental_base = weakref.ref(base)
    scene.incremental_ranges = {"verts_converted": ((4, 8),)}
    scene.incremental_meshes = {"right"}
    buffers = {field: RecordingBuffer(getattr(renderer, name)) for field, name in FIELDS.items()}
    for field, name in FIELDS.items():
        setattr(renderer, name, buffers[field])
    renderer.upload_scene(scene)
    assert buffers["verts_converted"].writes == [(48, 48)]
    assert all(not buffer.writes for field, buffer in buffers.items() if field != "verts_converted")


def test_topology_change_keeps_full_upload_fallback_and_pending_grey(pair_renderer):
    renderer, base, materials = pair_renderer
    scene = replace(base, triangles=base.triangles[:, [0, 2, 1]].copy())
    renderer.textures.set_pending_meshes(None)
    vao, positions, resident = renderer._vao_conv, renderer._vbo_conv, dict(renderer.textures.resident)
    renderer.upload_scene(scene)
    assert renderer._vao_conv is not vao and renderer._vbo_conv is not positions
    assert renderer.textures.pending_meshes is None
    assert renderer.textures.resident == resident
    renderer.set_visible(None)
    assert renderer.textures.set_materials(materials) == []
    grey = np.asarray(renderer.render(240, 160, **CAMERA, show_textures=True))
    assert np.ptp(grey[80, 80, :3]) <= 1
    assert renderer.pick(80, 80, width=240, height=160, **CAMERA, show_textures=True) == "left"


def test_incremental_upload_preserves_grey_mask_and_untouched_material_batches(pair_renderer):
    renderer, base, materials = pair_renderer
    scene = edited_scene(base)
    scene.incremental_base = weakref.ref(base)
    scene.incremental_ranges = {field: ((4, 8),) for field in FIELDS}
    scene.incremental_meshes = {"right"}
    renderer.textures.set_pending_meshes(None)
    vao, resident, indices = renderer._vao_conv, dict(renderer.textures.resident), renderer.textures.ibo.read()
    renderer.upload_scene(scene)
    assert renderer._vao_conv is vao
    assert renderer.textures.set_materials(materials) == []
    assert renderer.textures.pending_meshes is None
    assert renderer.textures.resident == resident and renderer.textures.ibo.read() == indices
    grey = np.asarray(renderer.render(240, 160, **CAMERA, show_textures=True))
    assert np.ptp(grey[80, 80, :3]) <= 1


def test_flag_updates_retain_aliases_and_do_not_repeat_on_scene_edit(pair_renderer):
    renderer, base, _materials = pair_renderer
    base.groups["right_alias"] = base.groups["right"]
    selected = RecordingBuffer(renderer._vbo_selected)
    dimmed = RecordingBuffer(renderer._vbo_dimmed)
    renderer._vbo_selected, renderer._vbo_dimmed = selected, dimmed
    renderer.set_selection({"right", "right_alias"})
    renderer.set_dimmed({"right", "right_alias"})
    renderer.set_selection({"right_alias"})
    renderer.set_dimmed({"right_alias"})
    assert selected.writes == dimmed.writes == [(16, 16), (16, 16)]
    np.testing.assert_array_equal(np.frombuffer(selected.read(), np.float32), [0, 0, 0, 0, 1, 1, 1, 1])
    scene = edited_scene(base)
    renderer.upload_scene(scene)
    renderer.set_selection({"right_alias"})
    renderer.set_dimmed({"right_alias"})
    assert len(selected.writes) == len(dimmed.writes) == 2
    renderer.set_selection(set())
    renderer.set_dimmed(set())
    assert not np.frombuffer(selected.read(), np.float32).any()
    assert not np.frombuffer(dimmed.read(), np.float32).any()
