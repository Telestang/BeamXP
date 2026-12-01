"""2026-11-08: Tk yields while process owners release handles before exit."""

from concurrent.futures import Future
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

from beamxp.hand_drive_ui.windowing import WindowingMixin


class App(WindowingMixin):
    def __init__(self):
        self.prepared = False
        self.uploading = True
        self.callbacks = []
        self._conversion_preparation_shutdown_complete = lambda: self.prepared
        self._close_conversion_preparation = Mock()
        self._texture_preparer = SimpleNamespace(close=Mock(), _thread=SimpleNamespace(is_alive=lambda: self.uploading))
        self.part_resolver = Mock()
        self.part_table_builder = Mock()
        self.variant_detector = Mock()
        self.viewer = Mock()
        self.withdraw = Mock()
        self.destroy = Mock()
        self._close_tree_combo_editor = Mock()

    def after(self, delay, callback):
        assert delay == 25
        self.callbacks.append(callback)

    def tick(self):
        self.callbacks.pop(0)()


def test_close_hides_immediately_and_yields_until_all_process_owners_finish():
    app = App()
    viewer = app.viewer
    app._on_close()
    app.withdraw.assert_called_once_with()
    viewer.destroy.assert_called_once_with()
    app._close_conversion_preparation.assert_called_once_with()
    app._texture_preparer.close.assert_called_once_with()
    app.part_resolver.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
    app.destroy.assert_not_called()
    app._on_close()
    app._texture_preparer.close.assert_called_once_with()
    assert len(app.callbacks) == 1
    app.prepared = True
    app.tick()
    app.destroy.assert_not_called()
    app.uploading = False
    app.tick()
    app.destroy.assert_called_once_with()
    assert not app.callbacks


def test_idle_close_destroys_without_delayed_poll_and_cancels_old_ui_callbacks():
    app = App()
    app.prepared = True
    app.uploading = False
    app.tk = SimpleNamespace(call=Mock(return_value=("after#1", "after#2")), splitlist=lambda value: value)
    app.after_cancel = Mock()
    app._on_close()
    assert [call.args[0] for call in app.after_cancel.call_args_list] == ["after#1", "after#2"]
    app.destroy.assert_called_once_with()
    assert not app.callbacks


def test_close_waits_for_vehicle_load_to_release_its_processes():
    app = App()
    app.prepared = True
    app.uploading = False
    loading = True
    app._vehicle_load_threads = [SimpleNamespace(is_alive=lambda: loading)]
    app._on_close()
    app.destroy.assert_not_called()
    loading = False
    app.tick()
    app.destroy.assert_called_once_with()


def test_close_yields_until_focused_preview_process_has_released_handles():
    app = App()
    app.prepared, app.uploading = True, False
    worker = app._focused_preview_process = SimpleNamespace(close=Mock(), closed=Event())
    app._on_close()
    worker.close.assert_called_once_with()
    assert app._focused_preview_process is None
    app.destroy.assert_not_called()
    worker.closed.set()
    app.tick()
    app.destroy.assert_called_once_with()


def test_close_waits_for_recommendation_worker_to_release_optional_fitments():
    app = App()
    app.prepared, app.uploading = True, False
    active = Future()
    app._recommendation_jobs = [active]
    app._recommendation_executor = Mock()
    app._on_close()
    app._recommendation_executor.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
    app.destroy.assert_not_called()
    active.set_result(None)
    app.tick()
    app.destroy.assert_called_once_with()
