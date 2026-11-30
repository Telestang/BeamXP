"""2026-11-15: Modal suggestion review stays asynchronous, cancellable and revision-bound."""

import copy
import gc
import queue
import tkinter as tk
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui import jbeam_suggestions as ui
from beamxp.hand_drive_ui.workflow_tasks import cancel_vehicle_metadata


class App(ui.JbeamSuggestionsMixin, tk.Tk):
    def __init__(self):
        super().__init__()
        self.attributes('-alpha', 0)
        self.context = SimpleNamespace()
        self.conversion = {'parts': {'mesh': {'mode': core.MODE_SKIP, 'viewerVisible': False}}}
        self.worker_running = False
        self.worker_queue = queue.Queue()
        self.preview_output_var = tk.StringVar(self, 'Standard')
        self.status_var = tk.StringVar(self)
        self._mesh_scene_config = Mock(return_value='standard')
        self._commit_config_inputs = Mock()
        self._place_modal_on_app_monitor = Mock()
        self._part_display_name = lambda mesh: mesh
        self._refresh_part_transform_cells = Mock()
        self._schedule_mesh_scene = Mock()
        self._schedule_config_autosave = Mock()


@pytest.fixture
def app(monkeypatch):
    from beamxp import preview_process
    gc.collect()
    app = App()
    worker = Mock()
    worker.submit.return_value = Future()
    monkeypatch.setattr(preview_process, 'service', lambda _: worker)
    monkeypatch.setattr(ui, 'inactive_preview_selected', lambda _: False)
    app.worker = worker
    yield app
    app._close_jbeam_suggestions()
    app.destroy()
    gc.collect()


def result():
    return {'changes': [{'mesh': 'mesh', 'before': core.MODE_SKIP, 'mode': core.MODE_MIRROR,
                          'translateOffset': None, 'deltaX': 0}],
            'affected': ['host'], 'remaining': ['mesh'], 'introduced': ['mesh'], 'partial': True,
            'message': 'Immediate blocker resolved; other checks remain.'}


def complete(app):
    state = app._jbeam_suggestions
    state.request.future.set_result(result())
    kind, payload = app.worker_queue.get_nowait()
    assert kind == 'jbeam_suggestions_done'
    app._handle_jbeam_suggestions_done(payload)
    return state


def test_open_returns_before_analysis_and_only_apply_changes_settings(app):
    original = copy.deepcopy(app.conversion)
    app._open_jbeam_suggestions()
    state = app._jbeam_suggestions
    app.update()
    assert state.dialog.grab_current() == state.dialog
    assert not state.request.future.done()
    assert str(state.apply['state']) == 'disabled'
    callback = app.worker.submit.call_args.kwargs['on_progress']
    callback('Checking the companion…')
    kind, payload = app.worker_queue.get_nowait()
    assert kind == 'jbeam_suggestions_progress'
    app._handle_jbeam_suggestions_progress(payload)
    assert state.status.get() == 'Checking the companion…'
    complete(app)
    assert app.conversion == original
    assert str(state.apply['state']) == 'normal'
    assert 'newly reported' in state.status.get()
    assert len(state.tree.get_children()) == 1
    app._apply_jbeam_suggestions()
    assert app.conversion['parts']['mesh']['mode'] == core.MODE_MIRROR
    assert app.conversion['parts']['mesh']['viewerVisible'] is False
    app._schedule_mesh_scene.assert_called_once_with(immediate=True)
    app._schedule_config_autosave.assert_called_once()
    assert app._jbeam_suggestions is None


def test_vehicle_switch_cancels_work_and_discards_late_results(app):
    app._open_jbeam_suggestions()
    state = app._jbeam_suggestions
    state.request.future.set_running_or_notify_cancel()
    original = copy.deepcopy(app.conversion)
    cancel_vehicle_metadata(app)
    assert state.request.cancelled.is_set() and app._jbeam_suggestions is None
    state.request.future.set_result(result())
    app._handle_jbeam_suggestions_done(app.worker_queue.get_nowait()[1])
    assert app.conversion == original


def test_stale_completion_disables_apply_and_explains_recheck(app):
    app._open_jbeam_suggestions()
    app.conversion['parts']['mesh']['mode'] = core.MODE_TRANSLATE
    state = complete(app)
    assert str(state.apply['state']) == 'disabled'
    assert 'configuration changed' in state.status.get()
    app._apply_jbeam_suggestions()
    assert app.conversion['parts']['mesh']['mode'] == core.MODE_TRANSLATE


def test_stale_apply_cannot_overwrite_a_later_edit(app):
    app._open_jbeam_suggestions()
    complete(app)
    app.conversion['parts']['mesh']['mode'] = core.MODE_TRANSLATE
    app._apply_jbeam_suggestions()
    assert app.conversion['parts']['mesh']['mode'] == core.MODE_TRANSLATE
    assert 'configuration changed' in app._jbeam_suggestions.status.get()


def test_initial_analysis_lock_prevents_starting_suggestions(app):
    app.model_load_busy = True
    app._open_jbeam_suggestions()
    app.worker.submit.assert_not_called()


def test_error_stays_visible_without_enabling_apply(app):
    app._open_jbeam_suggestions()
    state = app._jbeam_suggestions
    state.request.future.set_exception(ValueError('unresolved source'))
    app._handle_jbeam_suggestions_done(app.worker_queue.get_nowait()[1])
    assert 'unresolved source' in state.status.get()
    assert str(state.apply['state']) == 'disabled'
