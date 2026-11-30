"""2026-11-15: Immediate visual edits remain separate from completed physical checks."""

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.preview_edit import eligible, recipe, retain_pipes


def request(mode='mirror'):
    return {'kind': 'scene', 'config': 'trim', 'inactive': False, 'extra_meshes': (), 'trigger_actions': {},
            'conversion': {'parts': {'cab': {'mode': mode}}, 'fixJbeamStructures': True}}


def test_plain_mirror_skip_edits_include_default_and_viewer_only_settings():
    from beamxp import hand_drive_core as core
    old, new = request(), request('skip')
    new['conversion']['parts']['cab'].update(mirrorSource=None, includeChildren=False, viewerSolo=True)
    assert eligible((old, {}), new)
    assert eligible((new, {}), old)
    new['conversion']['parts'].pop('cab')
    assert eligible((old, {}), new)
    assert eligible((old, {}), old)
    assert not eligible(None, new)
    new['conversion']['parts']['cab'] = {**core.default_part_setting('cab'), 'mode': 'mirror'}
    old['conversion']['parts'].pop('cab')
    assert eligible((old, {}), new)


@pytest.mark.parametrize('change', ['config', 'inactive', 'pipe', 'replacement', 'source', 'children', 'tolerance'])
def test_dependent_settings_require_full_preparation(change):
    old, new = request(), request('skip')
    part = new['conversion']['parts']['cab']
    if change == 'config': new['config'] = 'other'
    elif change == 'inactive': new['inactive'] = True
    elif change == 'replacement': part['mode'] = 'replaceSource'
    elif change == 'source': part['mirrorSource'] = 'twin'
    elif change == 'children': part['includeChildren'] = True
    elif change == 'tolerance': new['conversion']['structureSymmetryTolerancePercent'] = 10
    elif change == 'pipe':
        for r in (old, new): r['conversion']['exhaustReroute'] = {'enabled': True, 'pipes': [{'mesh': 'cab'}]}
    assert not eligible((old, {}), new)


def test_optional_selection_and_trigger_predictions_do_not_block_visual_feedback():
    old, new = request(), request('skip')
    new.update(extra_meshes=('optional',), trigger_actions={'door': 'skip'})
    assert eligible((old, {}), new)


def test_mesh_edit_can_reuse_geometry_worker_baseline_after_material_only_plate_edit():
    old, new = request(), request('skip')
    for item in (old, new):
        item['conversion']['variants'] = {'trim': {}}
    new['conversion'].update(defaultRegistration='NEW 42', plate={'mode': 'set', 'setId': 'design'})
    new['conversion']['variants']['trim']['registration'] = 'TRIM 7'
    assert eligible((old, {}), new)
    new['conversion']['variants']['trim']['rearPlate'] = 'none'
    assert not eligible((old, {}), new)


@pytest.mark.parametrize('mode', ['translate', 'mirrorPosition', 'mirror'])
def test_movement_and_per_axis_offsets_can_update_while_checks_are_pending(mode):
    old, new = request('skip'), request(mode)
    new['conversion']['parts']['cab'].update(translateOffset=.3, translateOffsetY=-.2, translateOffsetZ=.1)
    assert eligible((old, {}), new)
    old = copy.deepcopy(new)
    new['conversion']['parts']['cab']['translateOffsetY'] = .5
    assert eligible((old, {}), new)


def test_previous_fallback_cannot_override_new_explicit_mode():
    conversion = {'parts': {'left': {'mode': 'mirrorStructural'}, 'right': {'mode': 'skip'}}}
    updated, fallbacks = recipe(conversion, {'structural_fallbacks': ['left', 'right']})
    assert fallbacks == ('left',)
    assert updated['parts']['left']['mode'] == 'mirror'
    assert updated['parts']['right']['mode'] == 'skip'
    assert conversion['parts']['left']['mode'] == 'mirrorStructural'


def test_pipe_display_retains_completed_geometry_but_never_claims_checks_ready():
    previous = {'dae_files': [{'path': 'pipe.dae'}], 'instances': [
        {'mesh': 'pipe', 'view': 'converted', 'preview_mode': 'exhaustReroute', 'dae': 0, 'matrix': [1]}]}
    before = copy.deepcopy(previous)
    payload = {'dae_files': [{'path': 'source.dae'}], 'instances': [{'mesh': 'pipe', 'dae': 0}]}
    retain_pipes(payload, previous)
    assert previous == before
    assert payload['instances'][0]['view'] == 'stock'
    assert payload['instances'][1]['dae'] == 1
    assert payload['dae_files'][1] == previous['dae_files'][0]
    assert payload['physical_preparation_pending']
    assert 'exhaust_status' not in payload and 'exhaust_report' not in payload


def app():
    return SimpleNamespace(mesh_scene_seq=2, mesh_scene_running=True, mesh_scene_hash='current',
                           _mesh_scene_snapshot=lambda: 'current', viewer_supports_scene=True,
                           viewer=SimpleNamespace(show_scene=Mock(), set_correction_status=Mock()),
                           _refresh_viewer=Mock(), _schedule_jbeam_preview=Mock(), _schedule_texture_preparation=Mock())


def test_early_display_does_not_finish_the_job_or_publish_diagnostics():
    ui = app(); scene = object()
    BuildAndPreviewMixin._handle_mesh_scene_partial(ui, (2, 'current', scene))
    ui.viewer.show_scene.assert_called_once_with(scene, reset_view=False, apply_filters=False, apply_materials=False)
    assert ui.mesh_scene_running and ui.mesh_scene_hash == 'current'
    ui._schedule_jbeam_preview.assert_not_called()
    ui._schedule_texture_preparation.assert_not_called()
    assert 'checking JBeam' in ui.viewer.set_correction_status.call_args.args[0]


@pytest.mark.parametrize('state', ['sequence', 'snapshot', 'finished', 'loading', 'closing'])
def test_obsolete_intermediate_scene_cannot_replace_latest_display(state):
    ui = app()
    seq, snapshot = 2, 'current'
    if state == 'sequence': seq = 1
    elif state == 'snapshot': snapshot = 'old'
    elif state == 'finished': ui.mesh_scene_running = False
    elif state == 'loading': ui.model_load_busy = True
    elif state == 'closing': ui._closing = True
    BuildAndPreviewMixin._handle_mesh_scene_partial(ui, (seq, snapshot, object()))
    ui.viewer.show_scene.assert_not_called()


def test_initial_source_scene_fits_once_while_recommendation_analysis_continues():
    ui = app()
    ui.model_load_busy, ui._vehicle_analysis_seq = True, 1
    ui.mesh_scene_reset_pending = True
    scene = SimpleNamespace(source_preview=True, texture_payload={})
    BuildAndPreviewMixin._handle_mesh_scene_partial(ui, (2, 'current', scene))
    ui._refresh_viewer.assert_called_once_with(reset=True)
    assert not ui.mesh_scene_reset_pending and ui.mesh_scene_running
    assert scene.preview_snapshot == 'current'
    ui._refresh_viewer.reset_mock()
    ui._exhaust_scene_ready = Mock()
    ui._refresh_preview_dependent_part_cells = Mock()
    ui._schedule_pending_mesh_scene = Mock()
    finished = SimpleNamespace(texture_payload={})
    BuildAndPreviewMixin._handle_mesh_scene_done(ui, (2, 'current', SimpleNamespace(result=lambda: finished)))
    ui._refresh_viewer.assert_called_once_with(reset=False)
    assert not ui.mesh_scene_running


def test_source_scene_never_displays_old_corrected_maps():
    from beamxp.hand_drive_ui.texture_preparation import TexturePreparationMixin
    ui = app()
    ui.viewer.set_texture_correction_pending = Mock()
    scene = SimpleNamespace(source_preview=True)
    TexturePreparationMixin._show_texture_transition(ui, scene, partial=True)
    ui.viewer.show_scene.assert_called_once()
    ui.viewer.set_texture_correction_pending.assert_called_once_with(None)
    assert scene.pending_texture_meshes is None
