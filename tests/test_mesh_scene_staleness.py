"""A preview build that never reaches the screen must not be recorded as shown.

``mesh_scene_hash`` is written when a build is dispatched, so a second edit
arriving mid-build does not queue an identical rebuild. If that build's result
is then dropped, the hash was left claiming the screen shows a state it never
showed -- and because the snapshot covers the part selection as well as the
conversion, the window can return to that state and be refused a rebuild for
good. That is how an Equivalent Parts row set at the wrong moment stayed out
of the preview until the app was restarted.
"""

from __future__ import annotations

import unittest
from concurrent.futures import CancelledError
from types import SimpleNamespace
from unittest.mock import Mock

from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.hand_drive_ui.texture_preparation import TexturePreparationMixin
from beamxp.hand_drive_ui.variant_workflow import VariantWorkflowMixin


def test_viewer_only_part_entries_do_not_invalidate_geometry_snapshot():
    app = SimpleNamespace(
        conversion={"parts": {"dash": {"mode": "mirror"}}},
        _mesh_scene_config=lambda: "trim", _selected_preview_output_name=lambda: "trim_rhd",
        _selected_extra_preview_ids=list,
    )
    before = BuildAndPreviewMixin._mesh_scene_snapshot(app)
    app.conversion["parts"].update(empty={}, hidden={"viewerVisible": False}, solo={"viewerSolo": True})
    assert BuildAndPreviewMixin._mesh_scene_snapshot(app) == before
    assert app.conversion["parts"]["hidden"] == {"viewerVisible": False}
    app.conversion["parts"]["hidden"]["mode"] = "mirror"
    assert BuildAndPreviewMixin._mesh_scene_snapshot(app) != before


class FakeFuture:
    def __init__(self, scene: object = "scene", error: Exception | None = None) -> None:
        self._scene = scene
        self._error = error

    def result(self) -> object:
        if self._error is not None:
            raise self._error
        return self._scene


class FakeViewer:
    supports_scene = True

    def __init__(self) -> None:
        self.shown: list[object] = []
        self.messages: list[str] = []

    def show_scene(self, scene, **_options) -> None:
        self.shown.append(scene)

    def set_message(self, message: str) -> None:
        self.messages.append(message)


class Harness(BuildAndPreviewMixin):
    """The scene scheduler over a stubbed dispatch, so builds are countable."""

    def __init__(self, snapshot: str = "A") -> None:
        self.context = object()
        self.viewer = FakeViewer()
        self.viewer_supports_scene = True
        self.variant_detection_complete = True
        self.snapshot = snapshot
        self.mesh_scene_hash = None
        self.mesh_scene_seq = 0
        self.mesh_scene_running = False
        self.mesh_scene_pending = False
        self.mesh_scene_after = None
        self.mesh_scene_reset_pending = False
        self.dispatched: list[str] = []

    # The snapshot is the thing under test; make it settable.
    def _mesh_scene_snapshot(self) -> str:
        return self.snapshot

    def _mesh_scene_config(self) -> str:
        return "trim"

    def _ensure_trigger_data(self) -> bool:
        return True

    def _start_mesh_scene(self) -> None:
        """Stands in for the real dispatch, keeping its bookkeeping exactly."""
        self.mesh_scene_after = None
        snapshot = self._mesh_scene_snapshot()
        if snapshot == self.mesh_scene_hash:
            return
        self.mesh_scene_hash = snapshot
        self.mesh_scene_seq += 1
        self.mesh_scene_running = True
        self.dispatched.append(snapshot)

    def _refresh_preview_dependent_part_cells(self) -> None: ...
    def _refresh_viewer(self, *, reset: bool = False) -> None: ...
    # 2026-11-04: The scene completion path also notifies the exhaust picker;
    # this scheduler harness has no picker state to update.
    def _exhaust_scene_ready(self, _scene) -> None: ...

    def complete(self, snapshot: str, *, error: Exception | None = None) -> None:
        self._handle_mesh_scene_done(
            (self.mesh_scene_seq, snapshot, FakeFuture(error=error))
        )


class MeshSceneStalenessTests(unittest.TestCase):
    def test_cancelled_scene_does_not_restart_while_replacement_vehicle_loads(self):
        app = Harness("old vehicle")
        app._schedule_mesh_scene(immediate=True)
        app.model_load_busy = True
        app._vehicle_analysis_seq = None
        app.complete("old vehicle", error=RuntimeError("cancelled"))
        self.assertFalse(app.mesh_scene_running)
        self.assertEqual(app.dispatched, ["old vehicle"])
        app.mesh_scene_after = 'old idle callback'
        BuildAndPreviewMixin._start_mesh_scene(app)
        self.assertIsNone(app.mesh_scene_after)
        self.assertEqual(app.dispatched, ["old vehicle"])
        app.snapshot = 'new vehicle'
        app._vehicle_analysis_seq = 2
        app._schedule_mesh_scene(immediate=True)
        self.assertEqual(app.dispatched, ['old vehicle', 'new vehicle'])

    def test_old_vehicle_completion_cannot_discard_new_vehicle_work(self):
        for error in (None, RuntimeError("cancelled old vehicle")):
            with self.subTest(error=error):
                app = Harness("new vehicle")
                app._schedule_mesh_scene(immediate=True)
                app._handle_mesh_scene_done((app.mesh_scene_seq - 1, "old vehicle", FakeFuture(error=error)))
                self.assertTrue(app.mesh_scene_running)
                self.assertEqual(app.mesh_scene_hash, "new vehicle")
                self.assertEqual(app.dispatched, ["new vehicle"])
                self.assertEqual(app.viewer.messages, [])
                app.complete("new vehicle")
                self.assertEqual(app.viewer.shown, ["scene"])

    def test_unchanged_scene_resumes_textures_cancelled_by_a_foreground_build(self):
        app = Harness("A")
        app.mesh_scene_hash = "A"
        app.viewer.scene = "existing geometry"
        app._texture_preparation_key = None
        app._schedule_texture_preparation = Mock()
        app.worker_running = True
        app._schedule_mesh_scene(immediate=True)
        app._schedule_texture_preparation.assert_not_called()
        app.worker_running = False
        app._schedule_mesh_scene(immediate=True)
        app._schedule_texture_preparation.assert_called_once_with("existing geometry")
        self.assertEqual(app.dispatched, [])

    def test_config_selection_invalidates_textures_without_progress_while_a_scene_is_running(self):
        class ProgressHarness(TexturePreparationMixin, Harness):
            pass

        app = ProgressHarness("B")
        app.worker_running = False
        app.mesh_scene_running, app.mesh_scene_hash = True, "A"
        app.busy_progress = Mock()
        app._reset_progress, app._advance_progress = Mock(), Mock()
        app._cancel_progress_ease, app._cancel_progress_hide = Mock(), Mock()
        app._texture_preparer = Mock()
        old = app._texture_preparation_key = (id(app.context), "old texture request")
        app._remember_preview_output = Mock()
        app.preview_output_var = Mock(get=lambda: "trim")
        app._refresh_box_preview, app._invalidate_slot_usage, app._refresh_parts = Mock(), Mock(), Mock()
        VariantWorkflowMixin._preview_output_selected(app)
        self.assertTrue(app._texture_progress_running)
        self.assertFalse(app.busy_progress.mock_calls)
        app._reset_progress.assert_not_called()
        app._advance_progress.assert_not_called()
        self.assertTrue(app._preview_geometry_pending)
        self.assertTrue(app.mesh_scene_pending)
        self.assertIsNone(app._texture_preparation_key)
        app._handle_texture_preparation_done((old, {"scene": "obsolete", "errors": ()}, None))
        self.assertEqual(app.viewer.shown, [])
        # 2026-10-27: Returning to the in-flight config changes the request
        # identity too, so a later B selection cannot reuse B's cancelled work.
        app.snapshot = "A"
        app._schedule_mesh_scene(immediate=True)
        self.assertEqual(app._preview_update_key, (id(app.context), "A"))
        app.snapshot = "B"
        app._schedule_mesh_scene(immediate=True)
        self.assertEqual(app._preview_update_key, (id(app.context), "B"))

    def test_detection_settles_trim_before_the_first_build_including_failure(self):
        for error in (None, RuntimeError("detection failed")):
            with self.subTest(error=error):
                app = Harness("provisional trim")
                app.variant_detection_complete = False
                app.variant_detection_running = True
                app.variant_detection_pending = False
                app.variant_detection_seq = 1
                app._variant_detection_signature = lambda: ()
                app._refresh_variants = lambda app=app: setattr(app, "snapshot", "final trim")
                app.status_var = Mock()
                app._schedule_mesh_scene(immediate=True)
                app._schedule_mesh_scene()
                self.assertEqual(app.dispatched, [])
                VariantWorkflowMixin._handle_variant_hands_done(
                    app, (1, app.context, (), FakeFuture({"trim": "LHD"}, error)))
                self.assertEqual(app.dispatched, ["final trim"])
                self.assertTrue(app.variant_detection_complete)
                app.complete("final trim")
                app._schedule_mesh_scene(immediate=True)
                self.assertEqual(app.dispatched, ["final trim"])

    def test_queued_idle_build_waits_when_detection_was_invalidated(self):
        app = Harness()
        app.variant_detection_complete = False
        app.mesh_scene_after = "queued callback"
        BuildAndPreviewMixin._start_mesh_scene(app)
        self.assertIsNone(app.mesh_scene_after)
        self.assertIsNone(app.mesh_scene_hash)
        self.assertFalse(app.mesh_scene_running)

    def test_an_applied_build_is_recorded_and_not_repeated(self) -> None:
        app = Harness("A")
        # 2026-10-26: Texture work must start only after geometry is displayed.
        app._schedule_texture_preparation = Mock(
            side_effect=lambda _scene: self.assertEqual(app.viewer.shown, ["scene"]))
        app._schedule_mesh_scene(immediate=True)
        app.complete("A")
        self.assertEqual(app.dispatched, ["A"])
        self.assertEqual(app.viewer.shown, ["scene"])
        app._schedule_texture_preparation.assert_called_once_with("scene")
        app._schedule_mesh_scene(immediate=True)
        self.assertEqual(app.dispatched, ["A"])  # nothing changed, no rebuild

    def test_a_state_the_screen_never_showed_is_rebuilt_when_asked_again(self) -> None:
        # The reported bug, in sequence: a build for B is dispatched, the
        # window moves to C mid-build without a request landing, B comes back
        # and is dropped -- and then the window returns to B. Before the fix
        # the hash still read B here, so the rebuild was skipped as a no-op
        # and the preview kept showing whatever was on screen before.
        app = Harness("B")
        app._schedule_mesh_scene(immediate=True)
        self.assertEqual(app.dispatched, ["B"])
        app.snapshot = "C"
        app.complete("B")
        self.assertEqual(app.viewer.shown, [], "a superseded build must not be shown")

        app.snapshot = "B"
        app._schedule_mesh_scene(immediate=True)
        # Whatever is in flight, the window must converge on B: run the queue
        # out and check the screen ends up showing a build made for B.
        for _ in range(4):
            if not app.mesh_scene_running:
                break
            app.complete(app.dispatched[-1])
        self.assertEqual(app.dispatched[-1], "B")
        self.assertEqual(app.viewer.shown, ["scene"])
        self.assertEqual(app.mesh_scene_hash, "B")

    def test_a_dropped_build_immediately_rebuilds_for_what_is_wanted_now(self) -> None:
        app = Harness("B")
        app._schedule_mesh_scene(immediate=True)
        app.snapshot = "C"
        app.complete("B")
        self.assertEqual(app.dispatched, ["B", "C"])

    def test_a_failed_build_can_be_retried(self) -> None:
        # A hash left behind by a build that raised would refuse the retry.
        app = Harness("A")
        app._cancel_texture_preparation = Mock()
        app._schedule_mesh_scene(immediate=True)
        app.complete("A", error=RuntimeError("boom"))
        self.assertEqual(app.viewer.messages[-1], "preview failed: boom")
        self.assertFalse(app.mesh_scene_running)
        self.assertEqual(app.dispatched, ["A"])
        app._cancel_texture_preparation.assert_called_once_with()
        app._schedule_mesh_scene(immediate=True)
        self.assertEqual(app.dispatched, ["A", "A"])

    def test_cancelled_build_can_resume_when_selection_returns_before_completion(self):
        app = Harness("A")
        app._schedule_mesh_scene(immediate=True)
        app.snapshot = "B"
        app._schedule_mesh_scene()
        app.snapshot = "A"
        app._schedule_mesh_scene()
        app.complete("A", error=CancelledError())
        self.assertEqual(app.dispatched, ["A", "A"])
        self.assertFalse(app.viewer.messages)
        app.complete("A")
        self.assertEqual(app.viewer.shown, ["scene"])

    def test_an_edit_arriving_mid_build_still_rebuilds_afterwards(self) -> None:
        # The path that already worked, which the fix must not disturb.
        app = Harness("A")
        app._schedule_mesh_scene(immediate=True)
        app.snapshot = "B"
        app._schedule_mesh_scene()  # running, so this only marks it pending
        self.assertTrue(app.mesh_scene_pending)
        app.complete("A")
        self.assertEqual(app.dispatched, ["A", "B"])

    def test_the_box_viewer_fallback_does_not_spin(self) -> None:
        # With no scene-capable viewer nothing can be applied, so a discard
        # must not turn into an endless redispatch.
        app = Harness("A")
        app._schedule_mesh_scene(immediate=True)
        app.viewer_supports_scene = False
        app.complete("A")
        self.assertEqual(app.dispatched, ["A"])
        self.assertIsNone(app.mesh_scene_hash)


if __name__ == "__main__":
    unittest.main()
