"""2026-10-27: Live corrections reuse production pixels and preserve placement."""

from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from beamxp import corrected_preview, mesh_preview
from beamxp.corrected_preview_scene import apply_corrections
from beamxp.hand_drive_ui.texture_preparation import TexturePreparationMixin
from beamxp.texture_preparation import TextureSource
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import GeometryInstance


def test_pixel_sink_matches_the_exact_pixels_sent_to_export_encoder(tmp_path, monkeypatch):
    part = rhd.DaePart(key="dash", label="dash", node_id="dash", node_name="dash", matrix=np.eye(4),
                       instances=(GeometryInstance("dash-mesh"),))
    member = "vehicles/car/screen.png"
    binding = rhd.MaterialTextureLayerBinding(
        dae_material="screen", material_key="screen", materials_member="vehicles/car/main.materials.json",
        texture_reference=member, texture_member=member, stage_key="baseColorMap", kind="colour")
    source = tmp_path / "screen.png"
    original = np.full((16, 16, 4), (0, 0, 0, 255), np.uint8)
    original[3:9, 3:5, :3] = 255
    Image.fromarray(original).save(source)
    masks = rhd.DomainMasks(mirror=np.ones((16, 16), bool), rigid=np.zeros((16, 16), bool),
                            conflict_coverage=0, mirrored_triangles=2, rigid_triangles=0, parts_analysed=1)
    monkeypatch.setattr(rhd, "scoped_parts_using_material", lambda *_: [(part, binding)])
    monkeypatch.setattr(rhd, "material_symbols_for_binding", lambda *_: ("screen",))
    monkeypatch.setattr(rhd, "extract_archive_member", lambda *_: source)
    monkeypatch.setattr(rhd, "normal_maps_for_layer_bindings", lambda *_: ())
    monkeypatch.setattr(rhd, "detect_flip_regions_by_uv_island", lambda *_a, **_k:
                        rhd.RegionDetection(source="colour", detected=1, regions=[(2, 2, 10, 10)], rotations=[None]))
    encoded, preview = [], []

    def encode(_path, pixels, *_args, **_kwargs):
        encoded.append(pixels.copy())
        return {"codec": "bc7", "levels": 1, "bytes": 16}

    monkeypatch.setattr(rhd, "_timed_write_dds", encode)
    config = replace(rhd.DEFAULT_RHD_CONFIG, write_debug_overlays=False, write_preview_png=False)
    kwargs = {"config": config, "part_scope": [part], "masks": masks, "log": lambda *_: None}
    export = rhd.build_rhd_texture(SimpleNamespace(materials=[]), SimpleNamespace(), member, tmp_path, **kwargs)
    live = rhd.build_rhd_texture(SimpleNamespace(materials=[]), SimpleNamespace(), member, tmp_path,
                                 pixel_sink=lambda _member, _parts, _layers, pixels: preview.append(pixels.copy()), **kwargs)
    assert len(encoded) == len(preview) == 1
    assert np.any(preview[0] != original)
    np.testing.assert_array_equal(preview[0], encoded[0])
    assert live.island_flips == export.island_flips and live.in_place_flips == export.in_place_flips
    assert live.dds_path is None and live.png_path is None


@pytest.mark.parametrize("keep_translation", [False, True])
def test_corrected_geometry_uses_the_existing_placement_once(tmp_path, monkeypatch, keep_translation):
    vertices = np.array([[0., 0, 1], [1, 0, 1], [0, 0, 2]], np.float32)
    triangles = np.array([[0, 1, 2]], np.int32)
    node = np.eye(4)
    node[:3, 3] = (2, 3, 4)
    source = mesh_preview.DaeGeometry(geoms={"g": (vertices, triangles)}, nodes={"panel": [(node, "g")]},
                                      node_matrices={"panel": node}, uvs={}, symbols={}, node_bindings={"panel": [{}]})
    # 2026-10-27: Export pieces contain reflected, authored-world coordinates.
    mirrored = vertices + node[:3, 3]
    mirrored[:, 0] *= -1
    generated = replace(source, geoms={"g": (mirrored, triangles)}, nodes={"carrier": [(np.eye(4), "g")]},
                        node_matrices={"carrier": np.eye(4)}, node_bindings={"carrier": [{}]})
    monkeypatch.setattr(mesh_preview, "load_dae_geometry", lambda path, *_: source if path.name == "source.dae" else generated)
    placement = np.diag([-1., 1., 1., 1.])
    placement[:3, 3] = (10, 20, 30)
    payload = {"dae_files": [{"path": "source.dae", "zip": "car.zip", "dae_path": "car.dae"}], "instances": [
        {"dae": 0, "node": "panel", "mesh": "panel", "mode": "mirror", "kind": "flex",
         "keep_node_translation": keep_translation, "matrix": placement.reshape(-1).tolist(),
         "stock_matrix": np.eye(4).reshape(-1).tolist()}]}
    scene = mesh_preview.build_scene(payload)
    scene.texture_payload = payload
    bundle = {"source": {"source_zip": "car.zip", "dae_member": "car.dae"}, "directory": str(tmp_path),
              "materials": [], "geometry": [{"names": ["panel"], "path": "generated.dae", "nodes": ["carrier"]}]}
    corrected, _ = apply_corrections(scene, [], [bundle])
    assert corrected.corrected_geometry_meshes == ['panel']
    np.testing.assert_array_equal(corrected.verts_converted[3:], scene.verts_converted)
    np.testing.assert_array_equal(corrected.verts_stock[:3], scene.verts_stock)
    assert corrected.pick_names == ["panel", "panel"]
    assert len(corrected.groups["panel"]) == 2


def test_request_uses_only_selected_corrections_and_whole_prop_domains():
    instances = [{"dae": 0, "node": node, "mode": mode, "kind": kind}
                 for node, mode, kind in [("dash", "mirror", "flex"), ("knob", "mirror", "prop"),
                                           ("shared", "mirror", "prop"), ("shared", "mirror", "flex"),
                                           ("door", "mirrorStructural", "flex")]]
    scene = SimpleNamespace(texture_payload={"dae_files": [{"zip": "car.zip", "dae_path": "car.dae"}], "instances": instances},
                            texture_sources=(TextureSource("car.zip", "car.dae", ("dash", "knob", "shared", "door"), ("dash",)),),
                            texture_uv_scope={})
    job, = corrected_preview.request_jobs(scene)
    assert set(job["dependencies"]) == {"dash", "knob", "shared"}
    assert "knob" in job["forced"] and "shared" not in job["forced"]
    assert job['adoptable_props'] == ['knob']
    assert job["source"]["glyph_nodes"] == ("dash",)


def test_new_scene_invalidates_results_and_progress_does_not_restart_uploads():
    app = TexturePreparationMixin()
    app.context, app.worker_running, app.viewer = object(), False, Mock()
    app._texture_preparer = Mock()
    source = TextureSource("source.zip", "car.dae", ("dash",))
    app._schedule_texture_preparation(SimpleNamespace(texture_sources=(source,)))
    previous = app._texture_preparation_key
    app._schedule_texture_preparation(SimpleNamespace(texture_sources=(source,)))
    current = app._texture_preparation_key
    app.viewer.set_correction_status.reset_mock()
    assert previous != current
    app._handle_texture_preparation_done((previous, {"scene": object(), "errors": ()}, None))
    app.viewer.show_scene.assert_not_called()
    progress = {"progress_only": True, "correction_job": 0, "correction_jobs": 2,
                "correction_progress": {"phase": "detect_surgery_glyphs", "current": 2, "total": 5}}
    app._handle_texture_preparation_done((previous, progress, None))
    app.viewer.set_correction_status.assert_not_called()
    app._handle_texture_preparation_done((current, progress, None))
    app.viewer.set_correction_status.assert_called_once_with("Mesh file 1/2 · Glyph detection — 2/5 material groups checked")
    app.viewer.set_texture_materials.assert_not_called()


def test_source_pixels_are_reused_when_a_previously_uncorrected_part_is_enabled(tmp_path, monkeypatch):
    import zipfile
    from collections import OrderedDict

    from beamxp import hand_drive_core as core
    from beamxp import preview_reuse
    from beamxp.core import constants

    monkeypatch.setattr(constants, "USER_DATA_DIR", tmp_path / "cache-home")
    path = tmp_path / "car.zip"
    with zipfile.ZipFile(path, "w"):
        pass
    context = object()
    source = TextureSource(str(path), "car.dae", ("dash",))
    off = SimpleNamespace(texture_sources=(source,), texture_payload={"instances": []}, texture_uv_scope={})
    on = replace(source, glyph_nodes=("dash",))
    corrected_scene = SimpleNamespace(texture_sources=(on,), texture_payload={"instances": []}, texture_uv_scope={})
    prepare = Mock(return_value={"render_materials": (), "errors": ()})
    monkeypatch.setattr(corrected_preview, "_SOURCE_RESULT", None)
    monkeypatch.setattr(core, "texture_correction_asset_archives", lambda _: [])
    monkeypatch.setattr(corrected_preview, "prepare_preview_textures", prepare)
    bundle = Mock(return_value={})
    monkeypatch.setattr(corrected_preview, "correction_bundle", bundle)
    monkeypatch.setattr("beamxp.corrected_preview_scene.apply_corrections", lambda *args: (corrected_scene, ()))
    corrected_preview.prepare_textured_scene(context, off, Event())
    statuses = []
    result = corrected_preview.prepare_textured_scene(context, corrected_scene, Event(), on_correction_progress=statuses.append)
    assert [status['correction_progress']['phase'] for status in statuses] == ['prepare_bundle', 'apply_corrections']
    assert prepare.call_args.kwargs['on_materials'] is None
    prepare.assert_called_once()
    assert prepare.call_args.kwargs["prepare_glyphs"] is False
    assert prepare.call_args.kwargs["warm_correction_maps"] is False
    bundle.assert_called_once()
    assert result["scene"] is corrected_scene
    # 2026-12-01: A geometry algorithm update retires the ready correction
    # while the already-resolved source materials remain usable after restart.
    monkeypatch.setattr(corrected_preview, "PREVIEW_VERSION", corrected_preview.PREVIEW_VERSION + 1)
    monkeypatch.setattr(corrected_preview, "_SOURCE_RESULT", None)
    monkeypatch.setattr(preview_reuse, "_SOURCES", OrderedDict())
    corrected_preview.prepare_textured_scene(context, corrected_scene, Event())
    prepare.assert_called_once()
    assert bundle.call_count == 2


def _waiting_worker(_job, _assets, destination, connection):
    import time
    from pathlib import Path

    (Path(destination) / "partial.dae").write_text("incomplete")
    connection.send(("progress", "working"))
    while True:
        time.sleep(.1)


def test_cancelling_a_live_worker_removes_its_partial_bundle(tmp_path, monkeypatch):
    import multiprocessing
    import zipfile
    from concurrent.futures import CancelledError

    from beamxp.core import constants

    path = tmp_path / "car.zip"
    with zipfile.ZipFile(path, "w"):
        pass
    monkeypatch.setattr(constants, "USER_DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(corrected_preview, "_worker", _waiting_worker)
    cancelled = Event()
    before = {child.pid for child in multiprocessing.active_children()}
    with pytest.raises(CancelledError):
        corrected_preview.correction_bundle({"source": {"source_zip": str(path)}}, [], cancelled,
                                             lambda _: cancelled.set())
    assert not list((constants.USER_DATA_DIR / "cache/corrected_preview").iterdir())
    assert {child.pid for child in multiprocessing.active_children()} <= before


def _completed_worker(_job, _assets, destination, connection):
    import json
    from pathlib import Path

    (Path(destination) / "manifest.json").write_text(json.dumps({"version": corrected_preview.PREVIEW_VERSION,
                                                               "materials": [], "geometry": []}))
    connection.send(("done", None))
    connection.close()


def test_completed_worker_closes_pipe_and_warm_hit_does_not_spawn(tmp_path, monkeypatch):
    import zipfile

    from beamxp.core import constants

    path = tmp_path / "car.zip"
    with zipfile.ZipFile(path, "w"):
        pass
    monkeypatch.setattr(constants, "USER_DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(corrected_preview, "_worker", _completed_worker)
    job = {"source": {"source_zip": str(path)}}
    result = corrected_preview.correction_bundle(job, [], Event())
    monkeypatch.setattr(corrected_preview.multiprocessing, "get_context", Mock(side_effect=AssertionError("spawned")))
    assert corrected_preview.correction_bundle(job, [], Event()) == result
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("replaced.txt", "new source")
    with pytest.raises(AssertionError, match="spawned"):
        corrected_preview.correction_bundle(job, [], Event())


def test_bundle_pruning_preserves_readers_and_unpublished_results(tmp_path, monkeypatch):
    from mesh_segmentation_transform.prepared_correction import preparation_lock

    root = tmp_path / "corrected_preview"
    locked, idle, pending = (root / name for name in ("a" * 64, "b" * 64, "pending_work"))
    for directory in (locked, idle, pending):
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text("{}")
    monkeypatch.setattr(corrected_preview, "CACHE_BYTES", 0)
    with preparation_lock(root.parent / "correction_locks", locked.name):
        corrected_preview._prune(root, None)
    assert locked.is_dir()
    assert pending.is_dir()
    assert not idle.exists()


def test_bundle_restores_evicted_display_pixels_and_rejects_corrupt_geometry(tmp_path, monkeypatch):
    import hashlib
    import json

    from beamxp.core.texture_cache import DecodedTextureCache

    cache = DecodedTextureCache(tmp_path / "cache")
    monkeypatch.setattr(corrected_preview, "decoded_texture_cache", lambda: cache)
    pixels = np.full((16, 16, 4), (0, 255, 0, 255), np.uint8)
    key = cache.store_pixels(pixels)
    np.savez(tmp_path / f"{key}.npz", rgba=pixels)
    geometry = tmp_path / "mesh.dae"
    geometry.write_bytes(b"<COLLADA/>")
    manifest = {"version": corrected_preview.PREVIEW_VERSION, "materials": [{"key": key}],
                "geometry": [{"path": geometry.name, "sha256": hashlib.sha256(geometry.read_bytes()).hexdigest()}]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    cache.clear_memory()
    (cache.directory / f"{key}.npz").unlink()
    corrected_preview._load_bundle(tmp_path)
    np.testing.assert_array_equal(cache.cached_pixels(key), pixels)
    geometry.write_bytes(b"broken")
    with pytest.raises(ValueError, match="damaged corrected geometry"):
        corrected_preview._load_bundle(tmp_path)


@pytest.fixture(scope='module')
def preview_root():
    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    yield root
    root.destroy()


def test_tk_forecourt_load_and_camera_across_render_modes(preview_root):
    import time

    viewer = mesh_preview.MeshPreview(preview_root)
    try:
        viewer.reset_view()

        def switch(mode):
            viewer.render_state_var.set(mode)
            viewer._set_render_state()

        assert viewer.renderer.dealership is None
        switch("Ignition off")
        assert viewer.pitch == mesh_preview.FORECOURT_PITCH
        switch("Untextured")
        assert viewer.pitch == mesh_preview.DEFAULT_PITCH
        switch("Ignition off")
        deadline = time.monotonic() + 5
        while viewer.renderer.dealership is None and time.monotonic() < deadline:
            preview_root.update()
        dealership = viewer.renderer.dealership
        assert dealership is not None
        viewer.pitch = -.8
        switch("Untextured")
        switch("Ignition off")
        assert viewer.pitch == -.8 and viewer.renderer.dealership is dealership
    finally:
        viewer.destroy()


def test_tk_completion_uploads_both_variants_without_resetting_camera(tmp_path, monkeypatch, preview_root):
    import time
    from tkinter import ttk

    from beamxp.core.texture_cache import DecodedTextureCache
    from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
    from beamxp.preview_surfaces import Surface

    root = preview_root
    errors = []
    root.report_callback_exception = lambda *error: errors.append(error)
    cache = DecodedTextureCache(tmp_path / "pixels")
    monkeypatch.setattr("beamxp.preview_texture_renderer.decoded_texture_cache", lambda: cache)
    original = cache.store_pixels(np.full((16, 16, 4), (255, 0, 0, 255), np.uint8))
    corrected = cache.store_pixels(np.full((16, 16, 4), (0, 255, 0, 255), np.uint8))
    vertices = np.array([[0., 0, 1], [1, 0, 1], [0, 0, 2]], np.float32)
    scene = mesh_preview.SceneData(vertices, vertices.copy(), np.array([[0, 1, 2]], np.int32),
                                   np.zeros(3, np.float32), {"panel": [(0, 1, 0, 3)]}, {"panel": "mirror"},
                                   uvs=np.array([[0, 0], [1, 0], [0, 1]], np.float32),
                                   surfaces=(Surface("car.zip", "car.dae", "panel", "paint", "paint", 0, 1, "panel"),))
    viewer = mesh_preview.MeshPreview(root)
    try:
        bind = Mock(wraps=viewer.set_texture_materials)
        monkeypatch.setattr(viewer, "set_texture_materials", bind)
        viewer.show_scene(scene)
        bind.assert_called_once()
        viewer.yaw, viewer.pitch, viewer.distance = 1.2, .3, 4.0
        viewer.render_state_var.set("Ignition off")
        viewer._set_render_state()
        class ProgressHarness(TexturePreparationMixin, BuildAndPreviewMixin):
            pass

        app = ProgressHarness()
        app.context, app.viewer = object(), viewer
        app.worker_running = False
        app.busy_progress = ttk.Progressbar(root)
        app.after, app.after_cancel = root.after, root.after_cancel
        app._texture_preparer = Mock()
        app._begin_preview_update("next config")
        assert app._texture_progress_running and not app.worker_running
        assert not app.busy_progress.winfo_manager()
        app._mesh_scene_snapshot = lambda: "next config"
        app.mesh_scene_seq = 1
        scene.texture_sources = (TextureSource("car.zip", "car.dae", ("panel",)),)
        app._schedule_texture_preparation(scene)
        assert not app._preview_geometry_pending
        assert viewer.renderer.textures.pending_meshes is None
        bind.reset_mock()
        app._handle_texture_preparation_done((app._texture_preparation_key,
            {"progress_only": True, "progress_fraction": .35}, None))
        app._handle_texture_preparation_done((app._texture_preparation_key,
            {"progress_only": True, "correction_job": 0, "correction_jobs": 1,
             "correction_progress": {"phase": "correct_textures", "current": 1, "total": 2}}, None))
        app._handle_texture_preparation_done((app._texture_preparation_key,
            {"pending": True, "scene": scene, "render_materials": (), "errors": ()}, None))
        bind.assert_not_called()
        assert viewer.renderer.textures.pending_meshes is None
        assert not app.busy_progress.winfo_manager()
        app._refresh_preview_dependent_part_cells = Mock()
        app._refresh_viewer = lambda **_: viewer.set_visible_ids({"panel"})
        result = {"scene": scene, "errors": (), "correction_status": "Texture corrections ready",
                  "render_materials": [{"source_zip": "car.zip", "dae_member": "car.dae", "nodes": ["panel"],
                                        "material": "paint", "key": corrected, "stock_key": original,
                                        "cutoff": .5, "translucent": False}]}
        bind.reset_mock()
        gpu_bind = Mock(wraps=viewer.renderer.textures.set_materials)
        monkeypatch.setattr(viewer.renderer.textures, "set_materials", gpu_bind)
        app._handle_texture_preparation_done((app._texture_preparation_key, result, None))
        bind.assert_called_once()
        gpu_bind.assert_called_once()
        assert viewer.renderer.textures.pending_meshes is None
        deadline = time.monotonic() + 3
        while (len(viewer.renderer.textures.resident) < 2 or "surfaces" not in viewer.texture_status_var.get()) and time.monotonic() < deadline:
            root.update()
        assert len(viewer.renderer.textures.resident) == 2
        assert (viewer.yaw, viewer.pitch, viewer.distance) == (1.2, .3, 4.)
        assert "Texture corrections ready" in viewer.texture_status_var.get()
        assert not app._texture_progress_running
        assert viewer.renderer.textures.pending_meshes == frozenset()
        assert not app.busy_progress.winfo_manager()
        assert not errors

        # 2026-11-07: A later geometry completion can carry the same prepared
        # maps. It must retain residency and remain textured with one binding.
        grey = Mock(wraps=viewer.set_texture_correction_pending)
        monkeypatch.setattr(viewer, "set_texture_correction_pending", grey)
        app._begin_preview_update("ready scene")
        app._mesh_scene_snapshot = lambda: "ready scene"
        app.mesh_scene_seq = 2
        ready_scene = replace(scene)
        ready_scene.texture_sources = scene.texture_sources
        ready_scene.prepared_texture_result = {key: value for key, value in result.items() if key != "scene"}
        app.viewer_supports_scene = True
        app.mesh_scene_reset_pending = False
        app._exhaust_scene_ready = Mock()
        app._schedule_pending_mesh_scene = Mock()
        bind.reset_mock()
        gpu_bind.reset_mock()
        resident = dict(viewer.renderer.textures.resident)
        app._handle_mesh_scene_done((2, "ready scene", SimpleNamespace(result=lambda: ready_scene)))
        bind.assert_called_once()
        gpu_bind.assert_called_once()
        assert viewer.renderer.textures.resident == resident
        assert (viewer.yaw, viewer.pitch, viewer.distance) == (1.2, .3, 4.)
        assert not app._texture_progress_running
        assert all(call.args == ((),) for call in grey.call_args_list)
        assert not app.busy_progress.winfo_manager()

        # 2026-11-15: A delayed GPU completion belongs to the previous edit;
        # it cannot clear a newer edit's selective waiting mask.
        new_key = cache.store_pixels(np.full((32, 32, 4), (0, 0, 255, 255), np.uint8))
        newer = [{**result['render_materials'][0], 'key': new_key}]
        viewer.set_texture_materials(newer)
        viewer.set_texture_pending(True)
        viewer.set_texture_correction_pending({'panel'})
        deadline = time.monotonic() + 3
        while viewer._texture_uploading and time.monotonic() < deadline:
            root.update()
        assert not viewer._texture_uploading
        assert viewer.renderer.textures.pending_meshes == {'panel'}

        # 2026-11-08: Untextured previews and scenes with no texture sources
        # likewise leave the foreground loading bar unmapped.
        viewer.render_state_var.set("Untextured")
        viewer._set_render_state()
        app._begin_preview_update("geometry only")
        app._schedule_texture_preparation(SimpleNamespace(texture_sources=()))
        assert not app._texture_progress_running
        assert not app.busy_progress.winfo_manager()
    finally:
        viewer.destroy()


def test_tk_warm_edit_rebinds_retained_textures_and_only_greys_edited_mesh(tmp_path, monkeypatch, preview_root):
    import copy
    import json
    import time

    from beamxp.core.texture_cache import DecodedTextureCache
    from beamxp.preview_surfaces import Surface

    root = preview_root
    viewer = mesh_preview.MeshPreview(root)
    cache = DecodedTextureCache(tmp_path / 'pixels')
    monkeypatch.setattr('beamxp.preview_texture_renderer.decoded_texture_cache', lambda: cache)
    try:
        vertices = np.array([[-.5, 0, .5], [.5, 0, .5], [.5, 0, 1.5], [-.5, 0, 1.5]], np.float32)
        raw = {'dae_files': [{'zip': 'car.zip', 'dae_path': 'car.dae'}], 'instances': [
            {'dae': 0, 'mesh': mesh, 'node': 'panel', 'mode': 'mirror'} for mesh in ('panel', 'other')],
            'texture_correction_meshes': ['panel', 'other']}
        scene = mesh_preview.SceneData(
            vertices, vertices.copy(), np.array([[0, 1, 2], [0, 2, 3]], np.int32), np.zeros(4, np.float32),
            {'panel': [(0, 1, 0, 4)], 'other': [(1, 2, 0, 4)]}, {'panel': 'mirror', 'other': 'mirror'},
            uvs=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32), texture_payload=raw,
            surfaces=(Surface('car.zip', 'car.dae', 'panel', 'paint', 'paint', 0, 1, 'panel'),
                      Surface('car.zip', 'car.dae', 'panel', 'paint', 'paint', 1, 2, 'other')))
        source = cache.store_pixels(np.full((16, 16, 4), (255, 0, 0, 255), np.uint8))
        corrected = cache.store_pixels(np.full((16, 16, 4), (0, 255, 0, 255), np.uint8))
        materials = [{'source_zip': 'car.zip', 'dae_member': 'car.dae', 'nodes': ['panel'], 'material': 'paint',
                      'key': corrected, 'stock_key': source, 'uncorrected_key': source, 'cutoff': .5, 'translucent': False}]
        viewer.show_scene(scene)
        viewer.render_state_var.set('Ignition off')
        viewer._set_render_state()
        viewer.set_texture_materials(materials)
        deadline = time.monotonic() + 3
        while viewer._texture_uploading and time.monotonic() < deadline:
            root.update()
        assert not viewer._texture_uploading
        app = TexturePreparationMixin()
        app.context, app.viewer, app.worker_running = object(), viewer, False
        before = json.dumps({'conversion': {'parts': {'panel': {'mode': 'mirror', 'textureCorrection': True}}}})
        after = json.dumps({'conversion': {'parts': {'panel': {'mode': 'mirror', 'textureCorrection': False}}}})
        app._preview_update_key = (id(app.context), before)
        app._begin_preview_update(after)
        assert viewer.renderer.textures.pending_meshes == {'panel'}
        interim = replace(scene, texture_payload=copy.deepcopy(raw))
        interim.texture_payload['texture_correction_meshes'] = ['other']
        interim.retained_texture_materials = materials
        app._show_texture_transition(interim)
        assert viewer.renderer.textures.pending_meshes == {'panel'}
        assert viewer.renderer.textures.pending_count == 3
        assert sum(batch[4] for batch in viewer.renderer.textures.batches) == 3
        assert {key for key in viewer.renderer.textures.resident} == {source, corrected}
        image = np.asarray(viewer.renderer.render(200, 200, target=(0, 0, 1), yaw=0, pitch=0,
                                                  distance=2, show_textures=True)).astype(int)
        assert np.ptp(image[125, 125, :3]) <= 1
        assert image[75, 75, 1] > image[75, 75, 0] + 150
        assert viewer._texture_pending
        interim.prepared_texture_result = {'render_materials': materials}
        app._show_texture_transition(interim, partial=True)
        assert viewer.renderer.textures.pending_count == 0
        assert sum(batch[4] for batch in viewer.renderer.textures.batches) == 6
        assert not viewer._texture_pending
        # 2026-11-15: A second edit keeps the first hidden if its final pixels
        # have completed on the CPU but are still arriving on the GPU.
        viewer.set_texture_correction_pending({'panel'})
        viewer._texture_uploading = True
        app._preview_pending_meshes = frozenset()
        last = json.dumps({'conversion': {'parts': {
            'panel': {'mode': 'mirror', 'textureCorrection': False}, 'other': {'mode': 'skip'}}}})
        app._begin_preview_update(last)
        assert viewer.renderer.textures.pending_meshes == {'panel', 'other'}
        viewer._texture_uploading = False
    finally:
        viewer.destroy()
