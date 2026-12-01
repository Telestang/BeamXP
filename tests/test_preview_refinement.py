"""2026-11-24: Source materials, corrected layouts and physical completion can finish independently."""

from concurrent.futures import Future
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.hand_drive_ui.texture_preparation import TexturePreparationMixin
from beamxp.hand_drive_ui.worker_handlers import WorkerHandlersMixin
from beamxp.preview_refinement import prepare_scene
from beamxp.texture_preparation import LatestTexturePreparation


def test_mesh_planning_status_stops_at_layout_handoff_or_a_new_edit():
    app = WorkerHandlersMixin()
    app.viewer = Mock()
    app.mesh_scene_seq = 7
    app.mesh_scene_running = True
    app._preview_update_key = (1, 'edit')
    event = (7, app._preview_update_key, 'Resolving mesh and texture dependencies')
    app._handle_worker_message('mesh_scene_stage', event)
    app.viewer.set_correction_status.assert_called_once_with(event[2])
    app._texture_layout_seq = 7
    app._handle_worker_message('mesh_scene_stage', event)
    app._texture_layout_seq = None
    app._preview_update_key = (1, 'new edit')
    app._handle_worker_message('mesh_scene_stage', event)
    assert app.viewer.set_correction_status.call_count == 1


@pytest.mark.parametrize('accepted', [False, True])
def test_textureable_layout_precedes_physical_decision(monkeypatch, accepted):
    inputs = SimpleNamespace(generated_variant_targets={'trim': 'rhd'})
    conversion = {'parts': {'panel': {'mode': 'mirror'}, 'left': {'mode': 'mirrorStructural'}},
                  'fixJbeamStructures': True}
    published = []
    build = Mock(side_effect=lambda **options: SimpleNamespace(options=options))

    def resolve(*_args, before_fallback):
        before_fallback(inputs)
        assert published[0].options['visual_inputs'] is inputs
        resolved = SimpleNamespace(structural_fallbacks=('left',)) if accepted else inputs
        return resolved, {}

    monkeypatch.setattr('beamxp.prepared_build.prepare_inputs', resolve)
    result = prepare_scene(core, object(), conversion, 'trim', build, published.append, lambda: None)
    assert len(published) == 1
    if accepted:
        assert result.options == {}
        assert build.call_count == 2
    else:
        assert result is published[0]
        assert build.call_count == 1


@pytest.mark.parametrize('routed', [False, True])
def test_warm_build_inputs_still_publish_before_pipe_resolution(monkeypatch, routed):
    inputs = SimpleNamespace(generated_variant_targets={'trim': 'rhd'})
    monkeypatch.setattr('beamxp.prepared_build.prepare_inputs', lambda *_a, **_k: (inputs, {}))
    published = []
    base = {'instances': [{'mesh': 'pipe'}], 'dae_files': [{'path': 'source'}],
            'physical_preparation_pending': True, 'texture_correction_jobs': ['shared']}
    def build(**options):
        return SimpleNamespace(texture_payload=options.get('resolved_payload', base))
    def pipe(_core, _ctx, _recipe, payload, _check):
        assert len(published) == 1
        payload['exhaust_status'] = 'ready'
        if routed:
            payload['instances'][0]['view'] = 'stock'
            payload['instances'].append({'mesh': 'pipe', 'view': 'converted'})
        return payload
    monkeypatch.setattr('beamxp.exhaust.service.apply_preview', pipe)
    finished = prepare_scene(core, object(), {'exhaustReroute': {'enabled': True, 'mesh': 'pipe'}},
                             'trim', build, published.append, lambda: None)
    assert (finished is not published[0]) == routed
    assert finished.texture_payload['exhaust_status'] == 'ready'
    assert finished.texture_payload['texture_correction_jobs'] == ['shared']
    assert not finished.texture_payload.get('physical_preparation_pending')
    assert base['instances'] == [{'mesh': 'pipe'}]


def test_running_source_decode_is_adopted_and_uses_new_layout_mask():
    started, release = Event(), Event()
    results = Queue()
    source = SimpleNamespace(source_preview=True)
    current = SimpleNamespace(source_material_pending={'new reflector'})

    def prepare(_context, scene, cancelled):
        if scene is source:
            started.set()
            assert release.wait(4) and not cancelled.is_set()
            return {'source_material_pending': {'old reflector'}, 'render_materials': ('source',)}
        return 'final'

    worker = LatestTexturePreparation(lambda *args: results.put(args), prepare)
    context = object()
    try:
        worker.submit('first', context, source, source_key='matching materials')
        assert started.wait(4)
        worker.submit('next', context, current, source_key='matching materials', reuse_key='shared jobs')
        release.set()
        assert results.get(timeout=4) == ('next', {'source_material_pending': {'new reflector'},
                                                  'render_materials': ('source',)}, None)
        assert results.get(timeout=4) == ('next', 'final', None)
    finally:
        release.set()
        worker.close()
        worker._thread.join(timeout=4)


def test_validated_layout_keeps_corrected_scene_and_pending_gpu_upload():
    class App(TexturePreparationMixin, BuildAndPreviewMixin):
        pass
    app = App()
    app.context = object()
    app.viewer = Mock()
    scene = SimpleNamespace(texture_sources=('source',), texture_layout_preview=True,
                            validated_exhaust={'exhaust_status': 'ready'},
                            texture_payload={'physical_preparation_pending': True})
    corrected = SimpleNamespace(texture_payload=scene.texture_payload)
    app.viewer.scene = corrected
    app.mesh_scene_seq = 7
    app.mesh_scene_running = app.viewer_supports_scene = True
    app.mesh_scene_reset_pending = app.mesh_scene_pending = False
    app._mesh_scene_snapshot = lambda: 'requested'
    app._texture_preparation_key = id(app.context), scene.texture_sources, id(scene), 2
    app._refresh_preview_dependent_part_cells = app._refresh_viewer = app._exhaust_scene_ready = Mock()
    app._schedule_texture_preparation = Mock()
    done = Future()
    done.set_result(scene)
    app._handle_mesh_scene_done((7, 'requested', done))
    assert app.viewer.scene is corrected
    assert corrected.texture_payload == {'exhaust_status': 'ready'}
    app._schedule_texture_preparation.assert_not_called()
    app.viewer.show_scene.assert_not_called()
    app.viewer.set_texture_materials.assert_not_called()


def test_source_maps_only_reach_the_requested_unfinished_layout():
    app = TexturePreparationMixin()
    app.viewer = Mock()
    app.context = object()
    old = id(app.context), ('source',), 1, 1
    current = id(app.context), ('source',), 2, 2
    app._texture_preparation_key = current
    source = {'source_material_identity': 'paint and nodes', 'source_material_pending': {'mirrored dash'},
              'render_materials': ('source maps',)}
    app._handle_texture_preparation_done((old, source, None))
    app.viewer.set_texture_materials.assert_not_called()
    app._handle_texture_preparation_done((current, source, None))
    app.viewer.set_texture_materials.assert_called_once_with(('source maps',), pending=True)
    app.viewer.set_texture_correction_pending.assert_called_once_with({'mirrored dash'})
    assert app._texture_preparation_key == current


def test_new_unchecked_mesh_during_atlas_work_finishes_pixels_then_publishes_latest_scene():
    entered, release = Event(), Event()
    output = Queue()
    first = SimpleNamespace(texture_geometry_edit_key='same pixel inputs')
    latest = SimpleNamespace(texture_geometry_edit_key='same pixel inputs')

    def prepare(_, scene, cancelled):
        if scene is first:
            entered.set()
            assert release.wait(3) and not cancelled.is_set()
        return scene

    worker = LatestTexturePreparation(lambda *item: output.put(item), prepare)
    context = object()
    try:
        worker.submit(1, context, first, reuse_key='move')
        assert entered.wait(3)
        worker.submit(2, context, latest, reuse_key='mirror')
        release.set()
        assert output.get(timeout=3) == (2, latest, None)
        assert output.empty()
    finally:
        release.set()
        worker.close()
        worker._thread.join(3)


def test_source_decode_finishing_between_edit_and_layout_keeps_panel_textured():
    app = TexturePreparationMixin()
    app.viewer = Mock()
    app.context = object()
    app._texture_preparation_key = None
    app._preview_update_key = (id(app.context), 'new pose')
    app._preview_source_pose_meshes = {'panel'}
    app.viewer.scene = SimpleNamespace(preview_snapshot='new pose', source_material_identity='same source',
                                       source_material_pending={'panel', 'dash'})
    app._handle_texture_preparation_done(((id(app.context), (), 1, 1), {
        'source_material_identity': 'same source', 'source_material_pending': {'old'},
        'render_materials': ('source maps',)}, None))
    app.viewer.set_texture_materials.assert_called_once_with(('source maps',), pending=True)
    app.viewer.set_texture_correction_pending.assert_called_once_with({'dash'})
