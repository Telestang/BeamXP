"""2026-09-15: Trigger preparation never blocks Tk or publishes stale ownership."""
import queue
import threading
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

from beamxp.hand_drive_ui.recommendations_ui import RecommendationsUIMixin
from beamxp.hand_drive_ui.triggers_workflow import TriggersWorkflowMixin
from beamxp.recommendation_progress import cancel_check, report
from tests.test_mesh_scene_staleness import Harness as SceneHarness


class DeferredExecutor:
    def __init__(self):
        self.jobs = []

    def submit(self, function, *args):
        future = Future()
        self.jobs.append((function, args, future))
        return future

    def finish(self, index=0):
        function, args, future = self.jobs[index]

        def run():
            try:
                future.set_result(function(*args))
            except Exception as exc:
                future.set_exception(exc)
        thread = threading.Thread(target=run, name="test-trigger-worker")
        thread.start()
        thread.join()


class Harness(TriggersWorkflowMixin):
    def __init__(self):
        self.context = object()
        self.configs = ("road",)
        self.conversion = {}
        self.trigger_owner_cache = None
        self._trigger_box_cache = None
        self.trigger_data_running = False
        self.trigger_data_seq = 0
        self.recommendation_seq = 1
        self.part_resolver = DeferredExecutor()
        self.worker_queue = queue.Queue()
        self._refresh_triggers_if_needed = Mock()
        self._refresh_viewer = Mock()
        self._schedule_mesh_scene = Mock()
        self.status_var = Mock()

    def _selected_variant_names(self):
        return self.configs

    def finish(self, index=0):
        self.part_resolver.finish(index)
        kind, payload = self.worker_queue.get_nowait()
        assert kind == "trigger_data_done"
        self._handle_trigger_data_done(payload)


class TriggerBackgroundTests(unittest.TestCase):
    def setUp(self):
        self.app = Harness()
        self.modes = {}
        patcher = patch("beamxp.hand_drive_ui.triggers_workflow.core.active_part_modes",
                        side_effect=lambda conversion: dict(self.modes))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_scan_runs_off_thread_once_and_ui_applies_current_manual_choice(self):
        box = {"key": ("switch", (0, 0, 0)), "ref": "node", "trigger": "switch"}
        threads = []

        def prepare(*args):
            threads.append(threading.current_thread().name)
            return [box], ([], {"node": ("mirror",)}, []), None
        self.app._prepare_trigger_data = prepare
        self.assertEqual(self.app._trigger_rows(), [])
        self.assertIsNone(self.app._trigger_auto_owners())
        self.assertEqual(threads, [])
        self.assertEqual(len(self.app.part_resolver.jobs), 1)
        self.app.conversion = {"triggers": [{"id": "switch", "at": [0, 0, 0], "mode": "skip"}]}
        self.app.finish()
        self.assertEqual(threads, ["test-trigger-worker"])
        self.assertEqual(self.app._trigger_actions(), {box["key"]: "skip"})
        self.assertEqual(self.app._trigger_rows()[0]["auto_action"], "mirror")
        self.assertEqual(len(self.app.part_resolver.jobs), 1)
        self.app._schedule_mesh_scene.assert_called_once_with(immediate=True)

    def test_changed_selection_modes_vehicle_or_invalidation_discards_old_result(self):
        for change in ("configs", "modes", "vehicle", "invalidate"):
            with self.subTest(change=change):
                self.app = Harness()
                self.modes = {}
                box = {"key": ("switch", (0, 0, 0)), "trigger": "switch"}
                self.app._prepare_trigger_data = Mock(return_value=([box], ([], {}, []), None))
                self.app._ensure_trigger_data()
                if change == "configs":
                    self.app.configs = ("race",)
                elif change == "modes":
                    self.modes["dash"] = "mirror"
                elif change == "vehicle":
                    self.app.context = object()
                    self.app._invalidate_trigger_cache()
                else:
                    self.app._invalidate_trigger_cache()
                self.assertFalse(self.app._ensure_trigger_data())
                self.assertEqual(len(self.app.part_resolver.jobs), 1)
                self.app.finish()
                self.assertIsNone(self.app.trigger_owner_cache)
                self.app._refresh_triggers_if_needed.assert_not_called()
                self.assertEqual(len(self.app.part_resolver.jobs), 2)
                self.app.finish(1)
                self.assertTrue(self.app._ensure_trigger_data())
                self.app._schedule_mesh_scene.assert_called_once_with(immediate=True)

    def test_box_scan_is_reused_for_mode_only_change(self):
        boxes = [{"key": ("switch", (0, 0, 0)), "trigger": "switch"}]
        prepare = Mock(return_value=(boxes, ([], {}, []), None))
        self.app._prepare_trigger_data = prepare
        self.app._ensure_trigger_data()
        self.app.finish()
        self.modes["dash"] = "mirror"
        self.app._ensure_trigger_data()
        self.app.finish(1)
        self.assertIs(prepare.call_args.args[-1], boxes)

    def test_unexpected_failure_releases_preview_without_retry_loop(self):
        self.app._prepare_trigger_data = Mock(side_effect=RuntimeError("scan failed"))
        self.app._ensure_trigger_data()
        self.app.finish()
        self.assertTrue(self.app._ensure_trigger_data())
        self.assertEqual(self.app._trigger_rows(), [])
        self.app.status_var.set.assert_called_once()
        self.app._schedule_mesh_scene.assert_called_once_with(immediate=True)

    def test_preview_dispatches_source_and_defers_trigger_actions(self):
        from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin

        app = SceneHarness()
        app._ensure_trigger_data = lambda: False
        app.conversion = {}
        app._selected_extra_preview_ids = list
        app._trigger_actions = Mock(side_effect=AssertionError("trigger data still pending"))
        with patch("beamxp.preview_process.service") as service:
            BuildAndPreviewMixin._start_mesh_scene(app)
        pending = service.return_value.submit.call_args.kwargs["trigger_actions_ready"]
        self.assertEqual(app._preview_trigger_actions, (app.snapshot, pending))
        self.assertFalse(pending.done())
        self.app._mesh_scene_snapshot = lambda: app.snapshot
        self.app._preview_trigger_actions = app._preview_trigger_actions
        self.app._prepare_trigger_data = Mock(return_value=([], ([], {}, []), None))
        self.app._ensure_trigger_data()
        self.app.finish()
        self.assertEqual(pending.result(timeout=1), {})

    def test_recommendations_collect_boxes_without_a_matching_table_scan(self):
        boxes = [{"trigger": "switch"}]
        self.app._collect_trigger_boxes = Mock(return_value=boxes)
        with patch("beamxp.hand_drive_ui.recommendations_ui.build_mode_recommendations", return_value=[]) as build:
            RecommendationsUIMixin._recommendations_worker(self.app, 1, self.app.context, [], ("road",), None)
        self.app._collect_trigger_boxes.assert_called_once_with(self.app.context, ("road",))
        self.assertIs(build.call_args.args[-1], boxes)

    def test_review_shares_pending_table_scan_without_reading_trigger_rows_twice(self):
        app = self.app
        boxes = [{"trigger": "switch"}]
        app._prepare_trigger_data = Mock(return_value=(boxes, ([], {}, []), None))
        app._collect_trigger_boxes = Mock(side_effect=AssertionError("duplicate source scan"))
        app._ensure_trigger_data()
        scope, pending = app._trigger_data_future
        self.assertEqual(scope, (id(app.context), ("road",)))
        with patch("beamxp.hand_drive_ui.recommendations_ui.build_mode_recommendations", return_value=[]) as build:
            worker = threading.Thread(target=RecommendationsUIMixin._recommendations_worker,
                                      args=(app, 1, app.context, [], ("road",), None, pending))
            worker.start()
            try:
                self.assertEqual(app.worker_queue.get(timeout=2)[0], "recommendations_progress")
                build.assert_not_called()
            finally:
                app.part_resolver.finish()
                worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        self.assertIs(build.call_args.args[-1], boxes)
        app._collect_trigger_boxes.assert_not_called()

    def test_close_then_reopen_serializes_workers_and_cancels_only_the_closed_dialog(self):
        class Review(RecommendationsUIMixin, Harness):
            pass

        app = Review()
        app.context = SimpleNamespace(_recommendation_cancel_check=Mock())
        app.recommendation_modal = Mock()
        app.recommendation_tree = Mock()
        app._tree_sort, app._tree_heading_text = {}, {}
        entered, release = threading.Event(), threading.Event()
        ran = []

        def build(context, object_ids, *_):
            ran.append(object_ids)
            if object_ids == ["old"]:
                entered.set()
                if not release.wait(timeout=5):
                    raise AssertionError("test did not release first scan")
                cancel_check(context)()
            report("Fitted meshes complete")
            return object_ids

        with patch("beamxp.hand_drive_ui.recommendations_ui.build_mode_recommendations", side_effect=build):
            app._start_recommendation_scan(1, app.context, ["old"], (), [])
            try:
                self.assertTrue(entered.wait(timeout=2))
                app._close_recommendations_modal()
                # The Tk thread and the Triggers worker retain the vehicle-level callback.
                cancel_check(app.context)()
                app.context._recommendation_cancel_check.assert_called_once()
                app.recommendation_seq += 1
                app._start_recommendation_scan(3, app.context, ["new"], (), [])
                self.assertEqual(ran, [["old"]])
            finally:
                release.set()
                app._recommendation_executor.shutdown()
        self.assertEqual(ran, [["old"], ["new"]])
        events = list(app.worker_queue.queue)
        self.assertEqual([kind for kind, _ in events if kind == "recommendations_error"], [])
        self.assertEqual([payload for kind, payload in events if kind == "recommendations_success"],
                         [(3, app.context, ["new"])])
        self.assertIn(("recommendations_progress", (3, "Fitted meshes complete")), events)


if __name__ == "__main__":
    unittest.main()
