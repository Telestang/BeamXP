"""2026-11-07: Off-thread pixel preparation, bounded transfers and real GL parity."""

from concurrent.futures import CancelledError
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from test_preview_lighting import draw, material
from test_textured_preview import CAMERA
from test_textured_preview import textured_renderer as _textured_renderer

from beamxp import mesh_preview, preview_texture_renderer, preview_texture_uploads
from beamxp.preview_map_specs import MAP_SPECS
from beamxp.preview_texture_budget import TextureAllocation
from beamxp.preview_texture_uploads import (
    TextureUploadPreparation,
    UploadRequest,
    prepare_chunks,
)

textured_renderer = _textured_renderer


def next_ready(worker):
    with worker._condition:
        assert worker._condition.wait_for(lambda: bool(worker._ready), timeout=5)
    return worker.pop()


def test_completed_upload_distinguishes_unavailable_surfaces_from_work_in_progress():
    viewer = Mock(show_textures=True, _texture_upload_generation=0, _texture_upload_preparer=None,
                  _correction_status="ready", scene=SimpleNamespace(surfaces=("glass", "plate")))
    textures = viewer.renderer.textures
    textures.matches = [("glass", {"key": "pixels"})]
    textures.resident = {"pixels": object()}
    textures.reduced_maps = 0
    textures.set_materials.return_value = []
    mesh_preview.MeshPreview.set_texture_materials(viewer, ())
    assert not viewer._texture_uploading
    assert "1/2 surfaces (1 unavailable)" in viewer.texture_status_var.set.call_args.args[0]


def test_pixel_chunks_preserve_resampling_and_compact_channels(monkeypatch):
    monkeypatch.setattr(preview_texture_uploads, "CHUNK_BYTES", 20)
    pixels = np.arange(15 * 11 * 4, dtype=np.uint8).reshape(15, 11, 4)
    request = UploadRequest("linear:normal", TextureAllocation(7, 9, components=2), ("normal",))
    chunks = list(prepare_chunks(request, SimpleNamespace(cached_pixels=lambda _key: pixels), Event()))
    expected = Image.fromarray(pixels)
    expected.thumbnail((7, 9), Image.Resampling.LANCZOS)
    assert b"".join(chunk.pixels for chunk in chunks) == np.asarray(expected)[:, :, :2].tobytes()
    assert max(len(chunk.pixels) for chunk in chunks) <= 20
    assert sum(chunk.final for chunk in chunks) == 1
    assert chunks[-1].final


def test_cancel_between_chunks_stops_without_reading_next_layer(monkeypatch):
    monkeypatch.setattr(preview_texture_uploads, "CHUNK_BYTES", 16)
    cache = Mock(cached_pixels=Mock(return_value=np.full((8, 4, 4), 255, np.uint8)))
    cancelled = Event()
    chunks = prepare_chunks(UploadRequest("array", TextureAllocation(4, 8, depth=2), ("a", "b"), True),
                            cache, cancelled)
    next(chunks)
    cancelled.set()
    with pytest.raises(CancelledError):
        next(chunks)
    cache.cached_pixels.assert_called_once_with("a")


def test_worker_discards_blocked_old_generation_and_reads_off_caller_thread():
    entered, release = Event(), Event()
    caller = get_ident()
    reads = []

    def pixels(key):
        assert get_ident() != caller
        reads.append(key)
        if key == "old":
            entered.set()
            assert release.wait(5)
        return np.zeros((2, 2, 4), np.uint8)

    worker = TextureUploadPreparation(lambda: SimpleNamespace(cached_pixels=pixels))
    try:
        worker.submit(1, [UploadRequest("old", TextureAllocation(2, 2), ("old",))])
        assert entered.wait(5)
        worker.submit(2, [UploadRequest("new", TextureAllocation(2, 2), ("new",))])
        release.set()
        generation, kind, chunk = next_ready(worker)
        assert (generation, kind, chunk.request.key) == (2, "pixels", "new")
        assert next_ready(worker) == (2, "done", None)
        assert reads == ["old", "new"]
    finally:
        release.set()
        worker.close()


def test_worker_has_two_chunk_backpressure_and_close_unblocks_it(monkeypatch):
    monkeypatch.setattr(preview_texture_uploads, "CHUNK_BYTES", 16)
    worker = TextureUploadPreparation(lambda: SimpleNamespace(cached_pixels=lambda _key: np.zeros((20, 4, 4), np.uint8)))
    worker.submit(1, [UploadRequest("map", TextureAllocation(4, 20), ("map",))])
    with worker._condition:
        assert worker._condition.wait_for(lambda: len(worker._ready) == 2, timeout=5)
        assert worker._active is not None
    worker.close()
    worker._thread.join(timeout=5)
    assert not worker._thread.is_alive()
    assert worker.pop() is None


@pytest.mark.parametrize("array", [False, True])
def test_actual_viewer_streams_pixels_without_blocking_tk_and_preserves_gl_output(textured_renderer, monkeypatch, array):
    renderer, _ = textured_renderer
    if array:
        images, stages = {}, []
        for index in range(4):
            stage = {"opacityFactor": .5, "baseColorFactor": [.3, .4, .5, 1]}
            for channel in (0, 1, 3, 4, 5, 6):
                name = f"map{index}_{channel}"
                stage[MAP_SPECS[channel][0][0]] = name
                images[name] = [170 + index * 3 + channel] * 3 + [255]
            stages.append(stage)
        descriptor = material(stages[0], images, Stages=stages, activeLayers=4)
    else:
        descriptor = material({"baseColorMap": "base", "normalMap": "normal", "roughnessMap": "rough"},
                              {"base": [80, 110, 140, 255], "normal": [128, 128, 255, 255], "rough": [100, 0, 0, 255]})
    expected = draw(renderer, [descriptor])
    renderer.textures.set_materials([])
    cache = preview_texture_renderer.decoded_texture_cache()
    main_thread = get_ident()
    original = cache.cached_pixels
    entered, release = Event(), Event()

    def read_pixels(key):
        assert get_ident() != main_thread, "Disk/image work returned to Tk"
        entered.set()
        assert release.wait(5)
        return original(key)

    monkeypatch.setattr(cache, "cached_pixels", read_pixels)
    worker = TextureUploadPreparation(lambda: cache)
    callbacks = []
    viewer = mesh_preview.MeshPreview.__new__(mesh_preview.MeshPreview)
    viewer.renderer, viewer.scene = renderer, renderer.scene
    viewer.frame = SimpleNamespace(after=lambda _delay, callback: callbacks.append(callback))
    viewer._texture_upload_preparer = worker
    viewer._texture_upload_generation = 0
    viewer.show_textures = True
    viewer._correction_status = "ready"
    viewer.on_texture_activity = viewer.on_texture_progress = None
    viewer.texture_status_var = Mock()
    viewer.request_render = Mock()
    try:
        viewer.set_texture_correction_pending(None)
        viewer.set_texture_materials([descriptor])
        assert viewer._texture_uploading and callbacks
        assert renderer.textures.pending_meshes is None
        assert entered.wait(5)
        assert not renderer.textures.resident
        release.set()
        while viewer._texture_uploading:
            assert renderer.textures.pending_meshes is None
            with worker._condition:
                assert worker._condition.wait_for(lambda: bool(worker._ready), timeout=5)
            callbacks.pop(0)()
        renderer.textures.rebuild()
        assert renderer.textures.pending_meshes == frozenset()
        actual = np.asarray(renderer.render(200, 200, **CAMERA, show_stock=True, show_textures=True))
        # 2026-12-12: Repeated GPU renders can differ by one 8-bit colour level.
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1)
        assert renderer.ctx.error == "GL_NO_ERROR"
        assert not renderer.textures._pending_uploads
    finally:
        release.set()
        worker.close()


def test_cancelled_partial_gpu_upload_is_released_and_never_becomes_resident(textured_renderer, monkeypatch):
    renderer, _ = textured_renderer
    source = material({"baseColorMap": "base"}, {"base": [80, 110, 140, 255]})
    key = renderer.textures.set_materials([source])[0]
    monkeypatch.setattr(preview_texture_uploads, "CHUNK_BYTES", 64)
    chunks = prepare_chunks(renderer.textures.upload_request(key), preview_texture_renderer.decoded_texture_cache(), Event())
    assert not renderer.textures.upload_chunk(next(chunks))
    assert key in renderer.textures._pending_uploads and key not in renderer.textures.resident
    renderer.textures.cancel_uploads()
    assert not renderer.textures._pending_uploads and key not in renderer.textures.resident
    assert not renderer.textures.upload_chunk(next(chunks))


@pytest.mark.parametrize("pending", [None, frozenset(), frozenset({"panel"})])
def test_whole_grey_upload_defers_intermediate_batch_rebuilds_and_draws(textured_renderer, monkeypatch, pending):
    renderer, _ = textured_renderer
    cache = preview_texture_renderer.decoded_texture_cache()
    converted = cache.store_pixels(np.full((16, 16, 4), (255, 0, 0, 255), np.uint8))
    stock = cache.store_pixels(np.full((16, 16, 4), (0, 255, 0, 255), np.uint8))
    descriptor = {"source_zip": "car.zip", "dae_member": "car.dae", "nodes": ["panel"],
                  "material": "paint", "key": converted, "stock_key": stock,
                  "cutoff": .5, "translucent": False}
    callbacks, ready = [], []
    worker = SimpleNamespace(submit=Mock(), cancel=Mock(), pop=lambda: ready.pop(0) if ready else None)
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(mesh_preview, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    viewer = mesh_preview.MeshPreview.__new__(mesh_preview.MeshPreview)
    viewer.renderer, viewer.scene = renderer, renderer.scene
    viewer.frame = SimpleNamespace(after=lambda _delay, callback: callbacks.append(callback))
    viewer._texture_upload_preparer = worker
    viewer._texture_upload_generation = 0
    viewer.show_textures = True
    viewer._correction_status = "ready"
    viewer.on_texture_activity = viewer.on_texture_progress = None
    viewer.texture_status_var = Mock()
    viewer.request_render = Mock()
    viewer.set_texture_correction_pending(pending)
    viewer.set_texture_materials([descriptor])
    rebuild = Mock(wraps=renderer.textures.rebuild)
    monkeypatch.setattr(renderer.textures, "rebuild", rebuild)
    viewer.request_render.reset_mock()
    generation, requests = worker.submit.call_args.args
    assert len(requests) == 2
    for index, request in enumerate(requests):
        clock.now += .2
        ready.extend((generation, "pixels", chunk) for chunk in prepare_chunks(request, cache, Event()))
        callbacks.pop(0)()
        if index == 0:
            assert viewer._texture_uploading
            assert rebuild.call_count == (0 if pending is None else 1)
            assert viewer.request_render.call_count == (0 if pending is None else 1)
    assert not viewer._texture_uploading
    assert renderer.textures.pending_meshes == frozenset()
    # 2026-11-08: Selective masking also rebuilds when clearing its triangle mask.
    assert rebuild.call_count == (1 if pending is None else 3 if pending else 2)
    converted_image = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    stock_image = np.asarray(renderer.render(200, 200, **CAMERA, show_stock=True, show_textures=True)).astype(int)
    assert converted_image[100, 100, 0] > converted_image[100, 100, 1] + 150
    assert stock_image[100, 100, 1] > stock_image[100, 100, 0] + 150
