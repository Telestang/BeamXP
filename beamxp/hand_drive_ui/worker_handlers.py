from __future__ import annotations

from concurrent.futures import CancelledError

from beamxp.build_progress import progress_detail, stage_label, work_counts

from .shared import *

# What share of the bar each build stage gets, in order. Eight equal stages
# was the obvious reading and a badly wrong one: measured over two recorded
# lc500 builds, texture correction is 86% of the wall clock and the other
# seven stages share the rest, so an even bar sat between 50% and 61% for
# ninety of a hundred and ten seconds and then jumped to the end.
#
# 2026-09-07: measured, not guessed -- 1.0 / 0.0 / 5.8 / 1.7 / 85.7 / 4.0 /
# 0.8 / 0.9 percent, one trim, with and without packaging. Rounded, and stage
# eight given more than it took here because that build zipped one small trim
# and an install copies far more. A build that skips texture correction skips
# most of the bar in one move, which the easing turns into a glide and which
# is the truth: the work really was not done.
STAGE_WEIGHTS: tuple[int, ...] = (1, 1, 6, 2, 80, 4, 1, 5)


def _stage_span(stage: int, stage_total: int) -> tuple[float, float]:
    """The (start, end) of one stage's share of the whole bar."""
    weights = STAGE_WEIGHTS if stage_total == len(STAGE_WEIGHTS) else (1,) * stage_total
    total = sum(weights) or 1
    return sum(weights[: stage - 1]) / total, sum(weights[:stage]) / total


# 2026-10-22: detection now runs before final masks and correction. Each
# sequential phase needs its own slice; treating detection as a whole stage
# either hides its work or fills the bar before correction even starts.
# The Percheron replay (4 workers, 142 s) spent 52 s on symmetry, 4 s preparing
# masks, 37 s detecting, 19 s on final masks and 27 s correcting. Rounded
# shares reserve a little room for material resolution and final output.
STAGE_PHASE_SPANS: dict[tuple[int, str], tuple[float, float]] = {
    # 2026-11-09: Direct builds prepare independent physical plans before
    # finalizing generated names/config files in the same stage.
    (3, "prepare_jbeam"): (0.0, 0.8),
    (3, "write_generated_configs"): (0.8, 1.0),
    (5, "resolve_materials"): (0.00, 0.01),
    (5, "sweep_parts"): (0.01, 0.36),
    (5, "prepare_surgery_masks"): (0.36, 0.39),
    (5, "detect_surgery_glyphs"): (0.39, 0.64),
    (5, "qualify_surgery"): (0.64, 0.65),
    (5, "build_domain_masks"): (0.65, 0.78),
    (5, "correct_textures"): (0.78, 0.94),
    (5, "write_blender_preview_assets"): (0.94, 0.95),
    (5, "export_part_dae"): (0.95, 0.99),
    (5, "write_preview_report"): (0.99, 1.00),
}


class WorkerHandlersMixin:
    """Dispatch and completion handling for background worker messages."""

    def _handle_worker_message(self, kind: str, payload: object) -> None:
        job = None
        if kind == "foreground_event":
            job, kind, payload = payload
            # 2026-11-07: Changing sources starts a new loading session before
            # context is replaced. Old work still finishes its captured output,
            # but cannot release that session's busy state or change its UI.
            if not job.current(self):
                if (kind in {"build_success", "build_test_finished", "build_cancelled", "preview_success", "error"}
                        and getattr(self, "_foreground_job", None) is job and not job.finished):
                    self._foreground_job = None
                return
            if job.cancelled.is_set() and kind in {"status", "build_progress"}:
                return
            if kind == "build_committing":
                self._refresh_build_button()
                return
        if kind == "config_autosaved":
            self._handle_config_autosaved(payload)
            return
        if kind in {"settings_saved", "config_saved"}:
            self._handle_file_task_done(kind, payload)
            return
        if kind == "config_import_done":
            self._handle_config_import_done(payload)
            return
        if kind in {"vehicle_catalog_done", "model_preview_done", "variant_plates_done", "optional_parts_done",
                    "jbeam_preview_done", "jbeam_suggestions_done", "jbeam_suggestions_progress",
                    "box_preview_done", "variant_position_done", "plate_preview_done", "plate_export_done",
                    "plate_designs_done", "plate_saved"}:
            getattr(self, f"_handle_{kind}")(payload)
            return
        if kind == "parts_success":
            self._handle_parts_success(payload)
            return
        if kind == "vehicle_load_progress":
            self._handle_vehicle_load_progress(payload)
            return
        if kind == "vehicle_load_ready":
            self._handle_vehicle_load_ready(payload)
            return
        if kind == "vehicle_load_recommendations":
            self._handle_vehicle_load_recommendations(payload)
            return
        if kind == "vehicle_load_success":
            self._handle_vehicle_load_success(payload)
            return
        if kind == "vehicle_load_error":
            self._handle_vehicle_load_error(payload)
            return
        if kind == "inventory_scan_done":
            self._handle_inventory_scan_done(payload)
            return
        if kind == "inventory_scan_error":
            self._handle_inventory_scan_error(payload)
            return
        if kind == "recommendations_success":
            self._handle_recommendations_success(payload)
            return
        if kind == "recommendations_progress":
            seq, message = payload
            if seq == self.recommendation_seq and self.recommendation_modal is not None:
                self.recommendation_status_var.set(message)
            return
        if kind == "recommendations_error":
            self._handle_recommendations_error(payload)
            return
        if kind == "mesh_scene_done":
            self._handle_mesh_scene_done(payload)
            return
        if kind == 'mesh_scene_partial':
            self._handle_mesh_scene_partial(payload)
            return
        if kind == 'mesh_scene_stage':
            seq, update, message = payload
            if (seq == self.mesh_scene_seq and self.mesh_scene_running
                    and update == getattr(self, '_preview_update_key', None)
                    and seq != getattr(self, '_texture_layout_seq', None) and self.viewer is not None):
                self.viewer.set_correction_status(message)
            return
        if kind == "texture_preparation_done":
            self._handle_texture_preparation_done(payload)
            return
        if kind == "conversion_preparation_done":
            self._handle_conversion_preparation_done(payload)
            return
        if kind == "trigger_data_done":
            self._handle_trigger_data_done(payload)
            return
        if kind == "part_table_success":
            self._handle_part_table_success(payload)
            return
        if kind == "part_table_progress":
            self._handle_part_table_progress(payload)
            return
        if kind == "variant_hands_done":
            self._handle_variant_hands_done(payload)
            return
        if kind == "build_progress":
            self._handle_build_progress(payload)
            return
        if kind == "status":
            self.status_var.set(str(payload))
            return

        if job is not None:
            job.finished = True
            self._foreground_preparation_key = None
        self._set_busy(False, complete=kind in {"build_success", "build_test_finished"})
        if kind in {"build_success", "build_test_finished"}:
            test_note = ""
            if kind == "build_test_finished":
                payload, output, launch_error = payload
                if launch_error:
                    test_note = " · Gridmap test could not start"
                    self._show_error("Mod installed · test could not start", launch_error)
                else:
                    test_note = f" · Gridmap test launched for {output}"
            result: core.BuildResult = payload
            plate_note = ""
            plates = result.plate_summary or {}
            if plates.get("configsUpdated"):
                plate_note = f"; plates on {plates['configsUpdated']} config(s)"
                warnings = plates.get("warnings") or []
                if warnings:
                    plate_note += f" ({len(warnings)} plate warning(s), see conversion.json)"
            if result.installed_plates_zip:
                action = "refreshed" if plates.get("libraryModInstalled", True) else "unchanged"
                plate_note += f"; plate library mod {action} ({plates.get('libraryModDesigns', 0)} design(s))"
            if result.installed_zip:
                self.status_var.set(
                    f"Built and installed {result.installed_zip}; "
                    f"{len(result.generated_configs)} config(s){plate_note}{test_note}"
                )
            else:
                self.status_var.set(
                    f"Built {result.package_zip}; {len(result.generated_configs)} config(s){plate_note}"
                )
            concerns = getattr(result, "structure_concerns", None)
            if concerns:
                self.after_idle(lambda: self._show_structure_concerns(concerns)
                                if job is None or job.current(self, allow_finished=True) else None)
        elif kind == "build_cancelled":
            self.status_var.set("Build cancelled")
        elif kind == "preview_success":
            self.status_var.set(f"Blender preview launched: {payload}")
        else:
            self._show_error("Operation failed", str(payload))
            self.status_var.set("Operation failed")
        self._refresh_all()

    def _show_structure_concerns(self, summary: dict[str, object]) -> None:
        """2026-11-04: Open the grouped build review, with text as a fallback."""
        from beamxp.jbeam_structure_report import structure_summary_text
        path = Path(str(summary.get("htmlPath") or summary.get("path") or ""))
        if not path.is_file():
            path = Path(str(summary.get("path") or ""))
        dialog = tk.Toplevel(self)
        dialog.title("Build review")
        dialog.transient(self)
        dialog.resizable(False, False)
        text = structure_summary_text(summary)
        ttk.Label(dialog, text=text, justify="left", wraplength=560).grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(12, 8))

        def open_report() -> None:
            try:
                os.startfile(path)  # type: ignore[attr-defined]
            except (AttributeError, OSError) as exc:
                self._show_error("Could not open report", f"{path}\n{exc}", parent=dialog)

        report_button = ttk.Button(dialog, text="Open report", command=open_report)
        report_button.grid(row=1, column=0, sticky="ew", padx=(12, 4), pady=(0, 12))
        if not path.is_file():
            report_button.configure(state="disabled")
        ttk.Button(dialog, text="Close", command=dialog.destroy).grid(
            row=1, column=1, sticky="ew", padx=(4, 12), pady=(0, 12)
        )

    def _handle_build_progress(self, payload: object) -> None:
        """Show a build stage, and place it on the bar as part of the whole run.

        The bar reads the stage number, not the stage's own counts: eight
        stages each driving the bar from empty to full meant eight sweeps and
        seven snaps back to the start.
        """
        if not isinstance(payload, dict):
            return
        try:
            stage = int(payload.get("stage") or 0)
            stage_total = int(payload.get("stage_total") or 0)
        except (TypeError, ValueError):
            return
        phase = str(payload.get("phase") or "")
        current, total = work_counts(payload)
        self.status_var.set(stage_label(stage, progress_detail(payload, current, total), stage_total))
        if not hasattr(self, "busy_progress"):
            return
        if stage <= 0 or stage_total <= 0:
            self._sweep_progress()
            return
        # Where this stage has got to. A stage that reports nothing
        # contributes its own start, which the monotonic clamp then reads as
        # "stay put"; a phase with a slice of the stage reports inside it.
        within = 0.0
        if current is not None and total is not None and total > 0:
            within = max(0.0, min(1.0, current / total))
        elif (stage, phase) in STAGE_PHASE_SPANS and payload.get("event") == "end":
            # 2026-10-22: uncounted phases (and empty detection sets) finish
            # their own slice, without claiming the rest of texture export.
            within = 1.0
        phase_start, phase_end = STAGE_PHASE_SPANS.get((stage, phase), (0.0, 1.0))
        within = phase_start + within * (phase_end - phase_start)
        # 2026-11-12: Geometry and glyph detection can complete out of order.
        # Their exporter supplies the sum of completed work across both phases.
        if stage == 5 and "stage_fraction" in payload:
            within = max(0.0, min(1.0, float(payload["stage_fraction"])))
        stage_start, stage_end = _stage_span(stage, stage_total)
        fraction = stage_start + within * (stage_end - stage_start)
        start = float(payload.get("progress_start", 0.0))
        self._advance_progress(start + fraction * (1.0 - start))

    def _clear_part_loading_status(self) -> None:
        # 2026-11-08: Counts live in the compact footer detail. Clear only our
        # loading message so completion cannot erase a newer action/error.
        status = self.status_var.get()
        if status == "Preparing part table..." or status.startswith("Resolving used parts for "):
            pending = getattr(self, "_vehicle_analysis_seq", None) == getattr(self, "vehicle_load_seq", -1)
            self.status_var.set(self._vehicle_analysis_status if pending else "")

    def _handle_parts_success(self, payload: object) -> None:
        seq, context, reset_view, _selected, future = payload
        self.part_refresh_running = False
        should_apply = seq == self.part_refresh_seq and context is self.context
        try:
            result = future.result()
        except Exception as exc:
            if should_apply:
                self.resolved_part_ids = []
                self._refresh_parts(reset_view=reset_view)
                self.status_var.set(f"Part resolver failed: {exc}")
            self._schedule_pending_parts_refresh()
            return
        if not should_apply:
            self._schedule_pending_parts_refresh()
            return
        self.resolved_part_ids = result
        self._invalidate_slot_usage()
        self._refresh_parts(reset_view=reset_view)
        self._refresh_detail()
        if self.part_table_snapshot_key == self._part_table_snapshot_key():
            self._clear_part_loading_status()
        self._schedule_pending_parts_refresh()

    def _handle_part_table_progress(self, payload: object) -> None:
        seq, context, key, snapshot = payload
        if (getattr(self, "_closing", False) is True or seq != self.part_table_seq
                or context is not self.context or key != self._part_table_snapshot_key()):
            return
        self.part_table_snapshot_key = key
        self.part_table_snapshot = snapshot
        self._refresh_parts(reset_view=self.part_table_pending_reset)
        self._refresh_detail()

    def _handle_part_table_success(self, payload: object) -> None:
        seq, context, key, future = payload
        self.part_table_running = False
        self.part_table_requested_key = None
        should_apply = (
            seq == self.part_table_seq
            and context is self.context
            and key == self._part_table_snapshot_key()
        )
        try:
            snapshot = future.result()
        except Exception as exc:
            if should_apply and not isinstance(exc, CancelledError):
                self.status_var.set(f"Part table refresh failed: {exc}")
            else:
                self.part_table_pending = True
            self._schedule_pending_part_table_snapshot()
            return
        if not should_apply:
            # 2026-09-06: The key can change without a pending request (for
            # example when detected hands refresh the preview config choices).
            # A rejected result must arrange a table for the current state.
            self.part_table_pending = True
            self._schedule_pending_part_table_snapshot()
            return
        self.part_table_snapshot_key = key
        self.part_table_snapshot = snapshot
        reset_view = self.part_table_pending_reset
        self.part_table_pending_reset = False
        self._refresh_parts(reset_view=reset_view)
        self._refresh_detail()
        self._clear_part_loading_status()
        self._schedule_pending_part_table_snapshot()

    def _schedule_pending_parts_refresh(self) -> None:
        if not self.part_refresh_pending:
            return
        reset_view = self.part_refresh_pending_reset
        self.part_refresh_pending = False
        self.part_refresh_pending_reset = False
        self._schedule_parts_refresh(reset_view=reset_view)
