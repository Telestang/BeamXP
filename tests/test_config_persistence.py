"""2026-11-14: Completed recommendations and committed edits survive a restart."""

import json
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from beamxp import hand_drive_core as core
from beamxp.core.files import atomic_write_text_file
from beamxp.hand_drive_ui import config_persistence as persistence
from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.hand_drive_ui.config_persistence import ConfigPersistenceMixin
from beamxp.hand_drive_ui.vehicle_workflow import VehicleWorkflowMixin
from tests.test_progressive_vehicle_loading import presentation_app


class App(ConfigPersistenceMixin):
    def __init__(self):
        self.context = SimpleNamespace(vehicle_id="car")
        self.conversion = {"parts": {"dash": {"mode": "Skip"}}}
        self._config_autosave_ready = True
        self.callbacks = {}
        self._counter = 0
        self.worker_queue = Queue()
        self.autosave_var = Mock()
        self.status_var = Mock()
        self.withdraw = Mock()
        self.deiconify = Mock()
        self._on_close = Mock()
        self._show_error = Mock()

    def after(self, delay, callback):
        self._counter += 1
        self.callbacks[self._counter] = callback
        return self._counter

    def after_cancel(self, identifier):
        self.callbacks.pop(identifier, None)

    def drain(self):
        callbacks, self.callbacks = self.callbacks, {}
        for callback in callbacks.values():
            callback()


def test_debounce_captures_last_edit_and_selection_only_refresh_does_not_write(monkeypatch):
    app = App()
    future = Future()
    save = Mock(return_value=future)
    monkeypatch.setattr(persistence, "submit", save)
    app._schedule_config_autosave()
    app.conversion["parts"]["dash"]["mode"] = core.MODE_MIRROR
    app._schedule_config_autosave()
    assert len(app.callbacks) == 1 and not save.called
    app.drain()
    assert save.call_args.args[3] == app.conversion
    assert save.call_args.args[3] is not app.conversion
    app._schedule_config_autosave()
    app.drain()
    assert save.call_count == 1
    future.set_result(Path("conversion.json"))
    app._flush_config_autosave()
    assert save.call_count == 1
    app.conversion["parts"]["dash"]["viewerVisible"] = False
    app._schedule_config_autosave()
    app.drain()
    assert save.call_count == 2


def test_real_file_queue_orders_private_snapshots(monkeypatch):
    app = App()
    started, release = Event(), Event()
    snapshots = []

    def save(context, snapshot):
        started.set()
        assert release.wait(3)
        snapshots.append(deepcopy(snapshot))
        snapshot["normalised"] = True
        return Path("conversion.json")

    monkeypatch.setattr(core, "save_conversion", save)
    try:
        first = app._flush_config_autosave()
        assert started.wait(3)
        app.conversion["parts"]["dash"]["mode"] = core.MODE_TRANSLATE
        second = app._flush_config_autosave()
        release.set()
        first.result(3)
        second.result(3)
    finally:
        release.set()
        app._file_executor.shutdown(wait=True)
    assert [row["parts"]["dash"]["mode"] for row in snapshots] == ["Skip", core.MODE_TRANSLATE]
    assert "normalised" not in app.conversion


@pytest.mark.parametrize("state", ["loading", "analysing", "incomplete", "closing"])
def test_partial_analysis_or_shutdown_never_schedules_a_save(monkeypatch, state):
    app = App()
    setattr(app, {"loading": "model_load_busy", "analysing": "_vehicle_analysis_seq",
                  "incomplete": "_config_autosave_ready", "closing": "_closing"}[state],
            {"loading": True, "analysing": 4, "incomplete": False, "closing": True}[state])
    save = Mock()
    monkeypatch.setattr(persistence, "submit", save)
    app._schedule_config_autosave()
    assert not app.callbacks
    save.assert_not_called()


def test_analysis_stages_save_only_after_final_adoption():
    app, payload = presentation_app()
    with patch("beamxp.hand_drive_ui.vehicle_workflow.save_settings"):
        VehicleWorkflowMixin._handle_vehicle_load_ready(app, payload)
        assert app._config_autosave_ready is False
        app._activate_config_autosave.assert_not_called()
        assert "Analysing" in app.analysis_var.set.call_args.args[0]
        VehicleWorkflowMixin._handle_vehicle_load_recommendations(app, (7, [], None))
        app._activate_config_autosave.assert_not_called()
        assert "optional" in app.analysis_var.set.call_args.args[0]
        VehicleWorkflowMixin._handle_vehicle_load_success(app, payload)
    app._activate_config_autosave.assert_called_once()


def test_switch_flushes_pending_edit_and_retains_recovery_state(monkeypatch):
    app = App()
    future = Future()
    monkeypatch.setattr(persistence, "submit", Mock(return_value=future))
    app._schedule_config_autosave()
    assert app._prepare_config_switch() is future
    assert app._config_autosave_ready is False
    app.model_load_busy = True
    assert app._prepare_config_switch() is future
    app.model_load_busy = False
    app._restore_config_autosave()
    assert app._config_autosave_ready is True and len(app.callbacks) == 1


@pytest.mark.parametrize("action", ["switch", "close", "manual", "build"])
def test_text_edits_commit_before_final_snapshot(monkeypatch, action):
    app = App()
    app._tree_entry_commit = lambda: app.conversion["parts"]["dash"].update(translateOffset=0.6)
    app.manual_delta_entry = object()
    app._commit_delta_from_ui = lambda: app.conversion.update(delta={"manual": True, "magnitude": 0.8})
    app.structure_tolerance_spin = object()
    app.default_registration_entry = object()
    app.default_registration_var = Mock()
    app.default_registration_var.get.return_value = "  BX 42  "
    app._refresh_variants = app._update_detail = Mock()
    app._commit_default_registration = lambda: VehicleWorkflowMixin._commit_default_registration(app)
    app._structure_tolerance_changed = lambda: app.conversion.update(structureSymmetryTolerancePercent=3.0)
    future = Future()
    future.set_result(Path("conversion.json"))
    save = Mock(return_value=future)
    monkeypatch.setattr(persistence, "submit", save)
    if action == "switch":
        app._prepare_config_switch()
    elif action == "close":
        assert not app._wait_for_config_save_before_close()
    elif action == "manual":
        app._flush_config_autosave(manual=True)
    else:
        app._save_config_before_build()
    saved = save.call_args.args[3]
    assert saved["parts"]["dash"]["translateOffset"] == 0.6
    assert saved["delta"]["magnitude"] == 0.8
    assert saved["structureSymmetryTolerancePercent"] == 3.0
    assert saved["defaultRegistration"] == "BX 42"


def test_load_worker_does_not_read_config_until_last_write_succeeds():
    app = Mock(vehicle_load_seq=2, _closing=False)
    pending, entered = Future(), Event()

    def load(*args, **kwargs):
        entered.set()
        raise RuntimeError("stop after barrier")

    with patch.object(core, "load_vehicle_context", side_effect=load), ThreadPoolExecutor(1) as executor:
        worker = executor.submit(VehicleWorkflowMixin._vehicle_load_worker, app, Path("car.zip"), "car", False, 2, None, pending)
        assert not entered.wait(.05)
        pending.set_result(Path("conversion.json"))
        worker.result(3)
    assert entered.is_set()


def test_failed_last_write_prevents_reopening_stale_config():
    app = Mock(vehicle_load_seq=2, _closing=False)
    failed = Future()
    failed.set_exception(OSError("disk full"))
    with patch.object(core, "load_vehicle_context") as load:
        VehicleWorkflowMixin._vehicle_load_worker(app, Path("car.zip"), "car", False, 2, None, failed)
    load.assert_not_called()
    assert app.worker_queue.put.call_args.args[0][0] == "vehicle_load_error"


@pytest.mark.parametrize("failure", [False, True])
def test_close_waits_without_blocking_tk_and_retains_edits_if_save_fails(monkeypatch, failure):
    app = App()
    future = Future()
    monkeypatch.setattr(persistence, "submit", Mock(return_value=future))
    assert app._wait_for_config_save_before_close()
    app.withdraw.assert_called_once()
    app.drain()
    assert len(app.callbacks) == 1
    app._on_close.assert_not_called()
    if failure:
        future.set_exception(OSError("disk full"))
    else:
        future.set_result(Path("conversion.json"))
    app.drain()
    assert not app._config_close_waiting
    assert app.deiconify.called == failure
    assert app._show_error.called == failure
    assert app._on_close.called != failure


def test_failed_save_retries_and_stale_completions_do_not_replace_current_status(monkeypatch):
    app = App()
    first, second = Future(), Future()
    save = Mock(side_effect=[first, second])
    monkeypatch.setattr(persistence, "submit", save)
    app._flush_config_autosave()
    old_metadata = save.call_args.kwargs["metadata"]
    first.set_exception(OSError("disk full"))
    app._handle_config_autosaved((old_metadata, first))
    assert "not saved" in app.autosave_var.set.call_args.args[0]
    app.conversion["parts"]["dash"]["mode"] = core.MODE_TRANSLATE
    app._flush_config_autosave()
    app.autosave_var.reset_mock()
    app._handle_config_autosaved((old_metadata, first))
    app.autosave_var.set.assert_not_called()
    second.set_result(Path("conversion.json"))
    app._handle_config_autosaved((save.call_args.kwargs["metadata"], second))
    assert "saved automatically" in app.autosave_var.set.call_args.args[0]
    app.context = object()
    app.autosave_var.reset_mock()
    app._handle_config_autosaved((old_metadata, first))
    app.autosave_var.set.assert_not_called()


def test_atomic_save_failure_keeps_previous_file_and_cleans_temporary(tmp_path):
    path = tmp_path / "conversion.json"
    path.write_text("original")
    with patch("beamxp.core.files.os.replace", side_effect=OSError("denied")), pytest.raises(OSError):
        atomic_write_text_file(path, "replacement")
    assert path.read_text() == "original"
    assert list(tmp_path.iterdir()) == [path]
    atomic_write_text_file(path, "replacement")
    assert path.read_text() == "replacement"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("save_project", [True, False])
def test_completed_build_preserves_live_edits_when_ui_owns_saves(tmp_path, save_project):
    from tests.test_plate_xp import PlateXpTests

    context = PlateXpTests._context(SimpleNamespace(root=tmp_path))
    snapshot = core.base_conversion_config(context)
    core.set_variant_build_mode(snapshot["variants"]["base"], core.BUILD_ORIGINAL)
    snapshot["variants"]["base"]["registration"] = "BUILD"
    live = deepcopy(snapshot)
    live["variants"]["base"]["registration"] = "NEW EDIT"
    core.save_conversion(context, live)
    files = {name: (context.project_dir / name).read_bytes() for name in ("conversion.json", "plates.json")}
    result = core.build_batch(context, snapshot, write_zip=False, save_project_config=save_project)
    pc = json.loads((result.unpacked_dir / "vehicles/test/base_plates.pc").read_text())
    assert pc["licenseName"] == "BUILD"
    loaded, exists = core.load_or_create_conversion(context)
    assert exists
    assert loaded["variants"]["base"]["registration"] == ("BUILD" if save_project else "NEW EDIT")
    if not save_project:
        assert files == {name: (context.project_dir / name).read_bytes() for name in files}


def test_explicit_build_saves_current_recipe_and_enables_subsequent_autosave(monkeypatch):
    app = App()
    app._config_autosave_ready = False
    save = Mock(return_value=Future())
    monkeypatch.setattr(persistence, "submit", save)
    app._save_config_before_build()
    assert app._config_autosave_ready
    saved = save.call_args.args[3]
    app.conversion["parts"]["dash"]["mode"] = core.MODE_TRANSLATE
    app._schedule_config_autosave()
    app.drain()
    assert saved["parts"]["dash"]["mode"] == "Skip"
    assert save.call_args.args[3]["parts"]["dash"]["mode"] == core.MODE_TRANSLATE


def test_blender_build_leaves_project_saves_to_the_ui_queue(tmp_path):
    app, job = Mock(), Mock()
    context = SimpleNamespace(project_dir=tmp_path)
    with patch.object(core, "output_config_sources", return_value={"out": "base"}), patch.object(
            core, "build_batch", side_effect=RuntimeError("stop before Blender")) as build:
        BuildAndPreviewMixin._blender_preview_worker(app, context, {}, Path("blender.exe"), "out", None, job)
    assert build.call_args.kwargs["save_project_config"] is False
