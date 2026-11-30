"""2026-11-19: The first visible edit never waits for correction analysis."""

import json
from concurrent.futures import Future
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_preview_pose import fixture, rebuilt_pose, snapshot, trigger_fixture

from beamxp import hand_drive_core as core
from beamxp import mesh_preview
from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.hand_drive_ui.texture_preparation import TexturePreparationMixin
from beamxp.preview_pose import needs_preparation
from beamxp.preview_pose_draft import draft_scene, source_spans


def corrected_scene(split):
    raw = rebuilt_pose(fixture(kind='flex' if split else 'prop'), snapshot('mirror', offsets={'textureCorrection': True}))
    rendered = {**raw.texture_payload, 'instances': []}
    for row in raw.texture_payload['instances']:
        if row['mesh'] != 'part':
            rendered['instances'].append(row)
            continue
        matrix = np.asarray(row['matrix']).reshape(4, 4).copy()
        matrix = matrix @ np.array([[1, 0, 0, .1], [0, 0, -1, .2], [0, 1, 0, -.3], [0, 0, 0, 1.]])
        matrix = matrix.reshape(-1).tolist()
        if split:
            rendered['instances'].append({**row, 'view': 'stock'})
        rendered['instances'].append({**row, 'matrix': matrix,
            **({'stock_matrix': matrix, 'view': 'converted'} if split else {})})
    scene = mesh_preview.build_scene(rendered)
    scene.texture_payload = raw.texture_payload
    scene.pose_instances = rendered['instances']
    scene.corrected_geometry_meshes = ('part',)
    scene.preview_snapshot = raw.preview_snapshot
    return scene, raw


@pytest.mark.parametrize('inactive', [False, True])
@pytest.mark.parametrize('mode', ['mirror', 'translate'])
def test_texture_corrected_choice_moves_before_analysis(monkeypatch, inactive, mode):
    before = fixture(inactive=inactive, offsets={'textureCorrection': True})
    encoded = snapshot(mode, inactive=inactive, offsets={'textureCorrection': True, 'translateOffsetY': .2})
    expected = rebuilt_pose(before, encoded)
    for name in ('full_vehicle_preview_payload', 'auto_delta_magnitude'):
        monkeypatch.setattr(core, name, Mock(side_effect=AssertionError('No source or geometry analysis on Tk')))
    monkeypatch.setattr(mesh_preview, 'build_scene', Mock(side_effect=AssertionError('No scene build before first frame')))
    changed = draft_scene(core, SimpleNamespace(), before, encoded)
    assert changed is not None and needs_preparation(core, json.loads(encoded)['conversion'], changed)
    np.testing.assert_allclose(changed.verts_converted, expected.verts_converted, atol=1e-6)
    assert changed.texture_payload['physical_preparation_pending']
    assert changed.uvs is before.uvs and changed.triangles is before.triangles


@pytest.mark.parametrize('split', [False, True])
def test_corrected_shapes_switch_to_transformed_source_and_repeat_without_drift(split):
    scene, raw = corrected_scene(split)
    current = scene
    for _ in range(4):
        for mode in ('skip', 'translate', 'mirror'):
            encoded = snapshot(mode, offsets={'textureCorrection': True, 'translateOffsetY': .3})
            expected = rebuilt_pose(raw, encoded)
            changed = draft_scene(core, SimpleNamespace(), current, encoded)
            assert changed is not None
            for row in raw.texture_payload['instances']:
                if row['mesh'] != 'part': continue
                ((_name, (start, end)), hidden), = source_spans(scene)[('part', row['instance_ref'])]
                a, b = expected.groups[row['instance_ref']][0][2:]
                np.testing.assert_allclose(changed.verts_converted[start:end], expected.verts_converted[a:b], atol=1e-6)
                for _hidden_name, (lo, hi) in hidden:
                    assert np.all(changed.verts_converted[lo:hi] == changed.verts_converted[lo])
            assert changed.pose_raw_basis is scene
            np.testing.assert_array_equal(changed.verts_stock, scene.verts_stock)
            assert changed.uvs is scene.uvs and changed.triangles is scene.triangles
            current = changed
    assert needs_preparation(core, {}, current)


def app_for(scene, encoded, pending):
    viewer = SimpleNamespace(scene=scene, set_correction_status=Mock(), set_texture_correction_pending=Mock(),
                             set_texture_pending=Mock(), show_scene=Mock())
    def update(value):
        viewer.scene = value
        return True
    viewer.update_scene_pose = update
    context = SimpleNamespace()
    scene.preview_identity = (id(context), 'base', ())
    app = SimpleNamespace(context=context, viewer=viewer, viewer_supports_scene=True,
        variant_detection_complete=True, conversion=json.loads(encoded)['conversion'],
        _mesh_scene_snapshot=lambda: encoded, _ensure_trigger_data=lambda: True,
        mesh_scene_hash=scene.preview_snapshot, mesh_scene_seq=10, mesh_scene_running=True, mesh_scene_after=None,
        _mesh_scene_cancel=Event(), _preview_update_key=(id(context), scene.preview_snapshot),
        _preview_pending_meshes=pending, worker_running=False, _set_texture_activity=Mock(),
        _start_mesh_scene=Mock(), _schedule_texture_preparation=Mock())
    app._begin_preview_update = lambda value: TexturePreparationMixin._begin_preview_update(app, value)
    return app


def test_unchecked_panel_returns_to_textured_source_while_correction_is_pending():
    scene, _ = corrected_scene(True)
    scene.preview_snapshot = snapshot('mirror')
    encoded = snapshot('skip')
    app = app_for(scene, encoded, {'part', 'dashboard'})
    app.viewer._texture_materials = ('resident source map',)
    BuildAndPreviewMixin._schedule_mesh_scene(app, immediate=True)
    assert app.viewer.scene.pose_source_texture_meshes == {'part'}
    assert app._preview_pending_meshes == {'dashboard'}
    app.viewer.set_texture_correction_pending.assert_called_once_with({'dashboard'})


@pytest.mark.parametrize('pending', [None, frozenset(), {'part'}])
def test_scheduler_shows_first_pass_while_previous_worker_and_textures_are_blocked(pending):
    scene, _raw = corrected_scene(True)
    encoded = snapshot('translate', offsets={'textureCorrection': True})
    app = app_for(scene, encoded, pending)
    BuildAndPreviewMixin._schedule_mesh_scene(app, immediate=True)
    shown = app.viewer.scene
    assert shown is not scene and shown.preview_snapshot == encoded
    assert shown.pose_raw_meshes == {'part'}
    assert app._mesh_scene_cancel.is_set() and app.mesh_scene_pending
    app._start_mesh_scene.assert_not_called()
    app._schedule_texture_preparation.assert_not_called()
    assert app._preview_geometry_pending
    assert app._preview_pending_meshes is None or 'part' in app._preview_pending_meshes
    # 2026-11-19: Another edit must be visible while cancellation is pending.
    app.conversion['parts']['part']['mode'] = 'skip'
    latest = snapshot('skip', offsets={'textureCorrection': True})
    app._mesh_scene_snapshot = lambda: latest
    BuildAndPreviewMixin._schedule_mesh_scene(app, immediate=True)
    assert app.viewer.scene.preview_snapshot == latest
    assert app.viewer.scene.pose_raw_basis is scene


def test_latest_completed_scene_replaces_draft_but_stale_completion_cannot():
    scene, raw = corrected_scene(True)
    encoded = snapshot('translate', offsets={'textureCorrection': True})
    app = app_for(scene, encoded, {'part'})
    BuildAndPreviewMixin._schedule_mesh_scene(app, immediate=True)
    draft = app.viewer.scene
    future = Future()
    completed = rebuilt_pose(raw, encoded)
    future.set_result(completed)
    BuildAndPreviewMixin._handle_mesh_scene_done(app, (9, scene.preview_snapshot, future))
    app.viewer.show_scene.assert_not_called()
    assert app.viewer.scene is draft
    app.mesh_scene_reset_pending = False
    app._exhaust_scene_ready = app._refresh_preview_dependent_part_cells = app._refresh_viewer = Mock()
    app._schedule_pending_mesh_scene = Mock()
    app._show_texture_transition = lambda value: setattr(app.viewer, 'scene', value)
    BuildAndPreviewMixin._handle_mesh_scene_done(app, (10, encoded, future))
    assert app.viewer.scene is completed and not hasattr(completed, 'pose_raw_meshes')
    app._schedule_texture_preparation.assert_called_once_with(completed)


def test_source_or_config_change_never_reuses_unrelated_stock_geometry():
    scene = fixture(offsets={'textureCorrection': True})
    after = json.loads(snapshot('mirror', offsets={'textureCorrection': True}))
    after['config'] = 'other'
    assert draft_scene(core, SimpleNamespace(), scene, json.dumps(after)) is None
    after['config'] = 'base'
    after['conversion']['parts']['part'].update(mode='mirrorStructural', mirrorSource='twin')
    assert draft_scene(core, SimpleNamespace(), scene, json.dumps(after)) is None


def test_mixed_mesh_and_trigger_selection_moves_together_before_correction():
    scene = trigger_fixture()
    before = json.loads(scene.preview_snapshot)
    before['conversion']['parts']['part']['textureCorrection'] = True
    scene.preview_snapshot = json.dumps(before)
    before['conversion']['parts']['part']['mode'] = 'mirror'
    before['conversion']['triggers'][0]['mode'] = 'mirror'
    changed = draft_scene(core, SimpleNamespace(), scene, json.dumps(before))
    assert changed is not None and changed.immediate_pose_triggers
    box = changed.texture_payload['trigger_boxes'][0]
    np.testing.assert_allclose(box['vertices'], np.asarray(box['vertices_stock']) * [-1, 1, 1])


def test_unresolved_trigger_does_not_delay_the_mesh_first_pass():
    scene = trigger_fixture()
    before = json.loads(scene.preview_snapshot)
    before['conversion']['parts']['part']['textureCorrection'] = True
    scene.preview_snapshot = json.dumps(before)
    before['conversion']['parts']['part']['mode'] = 'mirror'
    before['conversion']['triggers'][0].update(mode='follow', host='unknown')
    changed = draft_scene(core, SimpleNamespace(), scene, json.dumps(before))
    assert changed is not None and changed.pose_raw_meshes == {'part'}
    assert needs_preparation(core, before['conversion'], changed)


def test_direct_pose_cannot_clear_pending_corrections_from_an_earlier_edit():
    scene = fixture(offsets={'textureCorrection': True})
    encoded = snapshot('translate', offsets={'textureCorrection': True})
    app = app_for(scene, encoded, {'part'})
    BuildAndPreviewMixin._schedule_mesh_scene(app, immediate=True)
    assert app.viewer.scene.preview_snapshot == encoded
    assert app._preview_pending_meshes == {'part'}


def test_corrected_draft_updates_real_gpu_buffers_without_reloading_textures():
    scene, _raw = corrected_scene(True)
    renderer = mesh_preview.create_renderer()
    try:
        renderer.upload_scene(scene)
        renderer.set_visible(None)
        buffers = renderer._vbo_conv, renderer._vbo_uv, renderer._ibo
        changed = draft_scene(core, SimpleNamespace(), scene, snapshot('translate', offsets={'textureCorrection': True}))
        assert renderer._update_scene_buffers(changed)
        assert (renderer._vbo_conv, renderer._vbo_uv, renderer._ibo) == buffers
        assert renderer._vbo_conv.read() == changed.verts_converted.tobytes()
        assert renderer._vbo_uv.read() == scene.uvs.tobytes()
        renderer.textures.set_pending_meshes({'part'})
        camera = {'target': (0., -1., 1.), 'yaw': 20, 'pitch': 15, 'distance': 9.}
        actual = np.asarray(renderer.render(300, 180, show_textures=True, **camera))
        renderer.scene = None
        renderer.upload_scene(changed)
        renderer.set_visible(None)
        expected = np.asarray(renderer.render(300, 180, show_textures=True, **camera))
        np.testing.assert_array_equal(actual, expected)
    finally:
        renderer.ctx.release()
