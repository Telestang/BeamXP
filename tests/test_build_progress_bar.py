"""How the busy bar moves while a build runs.

It used to move back and forth. Four separate reasons, all of them fixed
here and each with a test below:

* every one of the eight stages set the bar's maximum to its own step count
  and its value to its own position, so the bar filled and snapped back to
  empty eight times over a build;
* inside the texture stage two phases counted different things -- textures
  for the UV masks, groups for the corrections -- and drove the bar in turn;
* a stage that reported no counts flipped the bar to indeterminate, and every
  message during it called ``start`` again and reset the block to the left
  edge, which twitched rather than swept;
* the corrections were reported when the consuming loop reached them rather
  than when they finished, so twenty-five of twenty-eight arrived in the same
  instant and the bar crossed a tenth of its width between two frames.

Timings quoted here were measured off recorded lc500 builds, not guessed.
"""

from __future__ import annotations

import tkinter as tk
import unittest
from itertools import pairwise
from tkinter import ttk
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

from beamxp.hand_drive_ui.build_and_preview import (
    PROGRESS_RESOLUTION,
    BuildAndPreviewMixin,
)
from beamxp.hand_drive_ui.windowing import WindowingMixin
from beamxp.hand_drive_ui.worker_handlers import STAGE_WEIGHTS, WorkerHandlersMixin


class FakeBar:
    def __init__(self) -> None:
        self.mode = "indeterminate"
        self.maximum = 100
        self.value = 0
        self.starts = 0
        self.stops = 0
        self.shown = True

    def configure(self, **kwargs) -> None:
        self.mode = kwargs.get("mode", self.mode)
        self.maximum = kwargs.get("maximum", self.maximum)
        if "value" in kwargs:
            self.value = kwargs["value"]

    def start(self, _interval: int = 50) -> None:
        self.starts += 1

    def stop(self) -> None:
        self.stops += 1

    def grid(self) -> None:
        self.shown = True

    def grid_remove(self) -> None:
        self.shown = False

    @property
    def fraction(self) -> float:
        return self.value / self.maximum if self.maximum else 0.0


def test_build_continues_after_adopted_preparation_without_stalling():
    app = FakeApp()
    app._advance_progress(.25)
    targets = []
    for stage in range(1, 9):
        app._handle_build_progress({"stage": stage, "stage_total": 8, "current": 1, "total": 1,
                                    "progress_start": .25})
        targets.append(app._progress_target)
    assert targets[0] > .25
    assert all(after > before for before, after in pairwise(targets))
    assert targets[-1] == 1


def test_sticker_notice_and_skipped_stages_reach_both_progress_callbacks(tmp_path, monkeypatch):
    from beamxp import hand_drive_core as core
    from beamxp import rear_window_sticker
    from tests.test_plate_xp import PlateXpTests

    context = PlateXpTests._context(SimpleNamespace(root=tmp_path))
    conversion = core.base_conversion_config(context)
    core.set_variant_build_mode(conversion["variants"]["base"], core.BUILD_ORIGINAL)
    conversion["variants"]["base"]["registration"] = "TEST"
    monkeypatch.setattr(rear_window_sticker, "apply_to_build", lambda *_: {
        "enabled": True, "placed": [], "skipped": [{"config": "base", "reason": "No rear glass"}]})
    events, labels = [], []
    core.build_batch(context, conversion, write_zip=False, progress=labels.append, progress_events=events.append)
    assert list(dict.fromkeys(event["stage"] for event in events)) == list(range(1, 9))
    assert [f"Stage {e['stage']}/8 — {e['message']}" for e in events] == labels
    assert "Stage 7/8 — Sticker skipped for base: No rear glass" in labels


def test_overlapping_mesh_and_glyph_work_advances_only_completed_shares():
    from mesh_segmentation_transform.preparation_progress import (
        combined_preparation_progress,
    )

    app = FakeApp()
    events = []

    def receive(event):
        events.append(event)
        app._handle_build_progress({"stage": 5, "stage_total": 8, **event})

    progress = combined_preparation_progress(receive)
    for phase, current in (("prepare_surgery_masks", 2), ("detect_surgery_glyphs", 1),
                           ("sweep_parts", 1), ("detect_surgery_glyphs", 2), ("sweep_parts", 2)):
        progress({"phase": phase, "current": current, "total": 2, "event": "progress"})
    fractions = [event["stage_fraction"] for event in events]
    assert fractions == sorted(fractions)
    assert all(a < b for a, b in pairwise(fractions))
    assert abs(fractions[0] - .04) < 1e-9
    assert abs(fractions[-1] - .64) < 1e-9
    assert abs(app._progress_target - (.1 + .8 * .64)) < 1e-9


class FakeApp(BuildAndPreviewMixin, WorkerHandlersMixin):
    """The two mixins that own the bar, with Tk's timer loop stood in for."""

    worker_running = False
    preview_output_to_config: ClassVar[dict[str, str]] = {}

    def __init__(self) -> None:
        self.busy_progress = FakeBar()
        self.timers: dict[str, object] = {}
        self.cancelled: list[str] = []
        self._handle = 0
        self.status = ""
        self.status_var = SimpleNamespace(set=lambda value: setattr(self, "status", value))

    def after(self, _ms, callback):
        self._handle += 1
        handle = f"after{self._handle}"
        self.timers[handle] = callback
        return handle

    def after_cancel(self, handle) -> None:
        self.cancelled.append(handle)
        self.timers.pop(handle, None)

    def _refresh_vehicle_control_state(self) -> None:
        pass

    # -- helpers --
    def tick(self, times: int = 1) -> None:
        """Run the pending easing callback, as Tk's timer loop would."""
        for _ in range(times):
            if not self.timers:
                return
            handle = next(iter(self.timers))
            callback = self.timers.pop(handle)
            callback()

    def settle(self, limit: int = 400) -> None:
        for _ in range(limit):
            if not self.timers:
                return
            self.tick()

    def progress(self, stage: int, phase: str, current=None, total=None) -> None:
        self._handle_build_progress({
            "stage": stage,
            "stage_total": len(STAGE_WEIGHTS),
            "phase": phase,
            "message": phase,
            "current": current,
            "total": total,
        })


class ProgressDirectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = FakeApp()
        self.app._set_busy(True)

    def test_the_bar_never_goes_backwards_across_stages(self) -> None:
        seen = []
        for stage in range(1, len(STAGE_WEIGHTS) + 1):
            for current in (0, 1):
                self.app.progress(stage, f"phase{stage}", current=current, total=1)
                self.app.settle()
                seen.append(self.app.busy_progress.fraction)
        self.assertEqual(seen, sorted(seen))
        self.assertAlmostEqual(seen[-1], 1.0, places=3)

    def test_a_stage_reporting_nothing_leaves_the_bar_where_it_was(self) -> None:
        self.app.progress(4, "generate_daes", current=1, total=1)
        self.app.settle()
        before = self.app.busy_progress.fraction
        self.app.progress(5, "texture_correction")
        self.app.settle()
        self.assertEqual(self.app.busy_progress.fraction, before)
        self.assertEqual(self.app.busy_progress.mode, "determinate")

    def test_the_two_texture_phases_hand_over_instead_of_fighting(self) -> None:
        """Masks count 34 textures, corrections count 28 groups. Given the
        whole stage each would run it end to end and the next would rewind."""
        self.app.progress(5, "build_domain_masks", current=34, total=34)
        self.app.settle()
        after_masks = self.app.busy_progress.fraction
        self.app.progress(5, "correct_textures", current=1, total=28)
        self.app.settle()
        self.assertGreaterEqual(self.app.busy_progress.fraction, after_masks)
        self.app.progress(5, "correct_textures", current=28, total=28)
        self.app.settle()
        self.assertGreater(self.app.busy_progress.fraction, after_masks)

    def test_preparation_detection_and_export_each_advance_the_bar(self) -> None:
        # 2026-10-22: check requested fractions before the monotonic clamp;
        # otherwise a whole-stage detection fraction hides all later work.
        phases = (
            "resolve_materials", "sweep_parts", "prepare_surgery_masks",
            "detect_surgery_glyphs", "qualify_surgery", "build_domain_masks",
            "correct_textures", "write_blender_preview_assets",
            "export_part_dae", "write_preview_report",
        )
        with patch.object(self.app, "_advance_progress", wraps=self.app._advance_progress) as advance:
            for phase in phases:
                for current in (0, 1, 2):
                    self.app.progress(5, phase, current=current, total=2)
        requested = [call.args[0] for call in advance.call_args_list]
        self.assertEqual(requested, sorted(requested))
        for index, phase in enumerate(phases):
            begin, middle, end = requested[index * 3:index * 3 + 3]
            self.assertLess(begin, middle, phase)
            self.assertLess(middle, end, phase)
        self.assertAlmostEqual(requested[0], 0.10)
        self.assertAlmostEqual(requested[-1], 0.90)

    def test_uncounted_phase_end_finishes_only_its_own_slice(self) -> None:
        for phase in ("resolve_materials", "detect_surgery_glyphs"):
            self.app._handle_build_progress({
                "stage": 5, "stage_total": 8, "phase": phase, "event": "begin",
                "current": 0, "total": 0,
            })
            before = self.app._progress_target
            self.app._handle_build_progress({
                "stage": 5, "stage_total": 8, "phase": phase, "event": "end",
                "current": 0, "total": 0,
            })
            self.assertGreater(self.app._progress_target, before)
            self.assertLess(self.app._progress_target, 0.90)

    def test_detection_status_has_group_count_and_workers(self) -> None:
        self.app._handle_build_progress({
            "stage": 5, "stage_total": 8, "phase": "detect_surgery_glyphs",
            "current": 2, "total": 7, "workers": 4,
        })
        self.assertIn("2/7 material groups checked", self.app.status)
        self.assertIn("4 workers", self.app.status)


class StageWeightTests(unittest.TestCase):
    def test_texture_correction_owns_most_of_the_bar(self) -> None:
        """It is 86% of a measured build; eight equal stages gave it an
        eighth, and the bar barely moved for most of a run."""
        app = FakeApp()
        app._set_busy(True)
        app.progress(4, "generate_daes", current=1, total=1)
        app.settle()
        before = app.busy_progress.fraction
        app.progress(5, "correct_textures", current=28, total=28)
        app.settle()
        self.assertGreater(app.busy_progress.fraction - before, 0.5)

    def test_an_unexpected_stage_count_falls_back_to_equal_shares(self) -> None:
        app = FakeApp()
        app._set_busy(True)
        app._handle_build_progress({
            "stage": 1, "stage_total": 4, "phase": "x", "current": 1, "total": 1,
        })
        app.settle()
        self.assertAlmostEqual(app.busy_progress.fraction, 0.25, places=3)


class EasingTests(unittest.TestCase):
    def test_a_large_jump_is_walked_rather_than_taken_in_one_frame(self) -> None:
        app = FakeApp()
        app._set_busy(True)
        app.progress(5, "correct_textures", current=28, total=28)
        first = app.busy_progress.fraction
        app.tick()
        second = app.busy_progress.fraction
        self.assertLess(second, 0.5)
        self.assertGreater(second, first)
        app.settle()
        self.assertGreater(app.busy_progress.fraction, 0.5)

    def test_the_walk_stops_when_it_arrives(self) -> None:
        app = FakeApp()
        app._set_busy(True)
        app.progress(2, "prepare_output", current=1, total=1)
        app.settle()
        self.assertEqual(app.timers, {})

    def test_going_idle_cancels_the_walk(self) -> None:
        app = FakeApp()
        app._set_busy(True)
        app.progress(5, "correct_textures", current=28, total=28)
        self.assertTrue(app.timers)
        app._set_busy(False)
        self.assertEqual(app.timers, {})
        self.assertFalse(app.busy_progress.shown)


class SweepTests(unittest.TestCase):
    def test_the_sweep_is_started_once_however_often_it_is_asked_for(self) -> None:
        """Restarting it, and resetting the value to zero, dragged the block
        back to the left edge on every message."""
        app = FakeApp()
        app._set_busy(True)
        self.assertEqual(app.busy_progress.starts, 1)
        for _ in range(5):
            app._sweep_progress()
        self.assertEqual(app.busy_progress.starts, 1)

    def test_a_job_with_no_stages_keeps_sweeping(self) -> None:
        """A vehicle load and a Blender preview count nothing."""
        app = FakeApp()
        app._set_busy(True)
        app._handle_build_progress({"stage": 0, "stage_total": 0, "message": "..."})
        self.assertEqual(app.busy_progress.mode, "indeterminate")
        self.assertEqual(app.busy_progress.starts, 1)

    def test_the_first_counted_stage_takes_the_bar_off_the_sweep(self) -> None:
        app = FakeApp()
        app._set_busy(True)
        app.progress(1, "build_plan", current=0, total=1)
        app.settle()
        self.assertEqual(app.busy_progress.mode, "determinate")
        self.assertEqual(app.busy_progress.maximum, PROGRESS_RESOLUTION)


class BuildFillLifecycleTests(unittest.TestCase):
    def test_build_starts_empty_without_starting_the_moving_indicator(self) -> None:
        app = FakeApp()
        app.context = object()
        app.conversion = {}
        app._commit_delta_from_ui = lambda: None
        app._save_app_settings_from_ui = lambda: None
        with patch("beamxp.hand_drive_ui.build_and_preview.threading.Thread"):
            app._start_build(install=False)
        self.assertEqual(app.status, "Stage 1/8 — Preparing build plan...")
        self.assertEqual(app.busy_progress.mode, "determinate")
        self.assertEqual(app.busy_progress.fraction, 0.0)
        self.assertEqual(app.busy_progress.starts, 0)
        self.assertTrue(app.busy_progress.shown)

    def test_uncounted_messages_cannot_replace_the_build_fill_with_a_sweep(self) -> None:
        app = FakeApp()
        app._set_busy(True, determinate=True)
        app.progress(5, "detect_surgery_glyphs", 1, 2)
        app.settle()
        fraction = app.busy_progress.fraction
        app._handle_build_progress({"message": "Working..."})
        self.assertEqual(app.busy_progress.mode, "determinate")
        self.assertEqual(app.busy_progress.fraction, fraction)
        self.assertEqual(app.busy_progress.starts, 0)

    def test_success_draws_full_before_hiding_even_with_easing_pending(self) -> None:
        app = FakeApp()
        app._refresh_all = lambda: None
        app._set_busy(True, determinate=True)
        app.progress(8, "package", 1, 1)
        self.assertLess(app.busy_progress.fraction, 1.0)
        app._handle_worker_message("build_success", SimpleNamespace(
            plate_summary={}, installed_plates_zip=None, installed_zip=None,
            package_zip="built.zip", generated_configs=["config"],
        ))
        self.assertFalse(app.worker_running)
        self.assertTrue(app.busy_progress.shown)
        self.assertEqual(app.busy_progress.fraction, 1.0)
        app.tick()
        self.assertFalse(app.busy_progress.shown)

    def test_next_build_cancels_the_old_hide_and_starts_empty(self) -> None:
        app = FakeApp()
        app._set_busy(True, determinate=True)
        app._set_busy(False, complete=True)
        old_hide = app._progress_hide_after
        app._set_busy(True, determinate=True)
        app.settle()
        self.assertIn(old_hide, app.cancelled)
        self.assertTrue(app.busy_progress.shown)
        self.assertEqual(app.busy_progress.fraction, 0.0)

    def test_failure_hides_without_showing_a_successful_full_bar(self) -> None:
        app = FakeApp()
        app._refresh_all = lambda: None
        app._show_error = lambda *_args: None
        app._set_busy(True, determinate=True)
        app.progress(5, "detect_surgery_glyphs", 1, 2)
        app._handle_worker_message("error", RuntimeError("build failed"))
        self.assertFalse(app.busy_progress.shown)
        self.assertLess(app.busy_progress.fraction, 1.0)
        self.assertFalse(app.timers)

    def test_foreground_completion_hides_while_silent_preview_is_active(self) -> None:
        app = FakeApp()
        app._texture_progress_running = True
        app._hide_progress()
        self.assertFalse(app.busy_progress.shown)

    def test_real_widget_fill_keeps_its_left_edge_and_reaches_the_right_edge(self) -> None:
        # 2026-10-22: inspect Tk's drawn element bounds, since numeric values
        # alone do not establish whether the user sees a fill or a moving block.
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        root.withdraw()
        root.attributes("-alpha", 0)
        root.geometry("600x60+0+0")
        WindowingMixin._configure_theme(root)
        app = FakeApp()
        bar = app.busy_progress = ttk.Progressbar(root, mode="indeterminate", length=580)
        bar.grid(padx=10, pady=10)
        root.deiconify()
        root.update()
        app._set_busy(True, determinate=True)
        root.update_idletasks()
        starts, ends = [], []
        for fraction in (0.2, 0.5, 1.0):
            app._advance_progress(fraction)
            app.settle()
            root.update_idletasks()
            pixels = [x for x in range(bar.winfo_width())
                      if "pbar" in bar.identify(x, bar.winfo_height() // 2)]
            self.assertTrue(pixels)
            starts.append(min(pixels))
            ends.append(max(pixels))
        self.assertEqual(starts, [starts[0]] * 3)
        self.assertLessEqual(starts[0], 2)
        self.assertLess(ends[0], ends[1])
        self.assertLess(ends[1], ends[2])
        self.assertGreaterEqual(ends[2], bar.winfo_width() - 3)


if __name__ == "__main__":
    unittest.main()
