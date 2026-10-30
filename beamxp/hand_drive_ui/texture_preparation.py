"""2026-10-26: Warm textures after scene upload, independently of Tk rendering."""

from beamxp.corrected_preview import prepare_textured_scene
from beamxp.texture_preparation import LatestTexturePreparation

from .build_and_preview import PROGRESS_COMPLETE_HOLD_MS, PROGRESS_RESOLUTION
from .worker_handlers import STAGE_PHASE_SPANS


class TexturePreparationMixin:
    def _begin_preview_update(self, snapshot):
        if self.worker_running:
            return
        identity = (id(self.context), snapshot)
        if getattr(self, "_preview_update_key", None) == identity:
            return
        # 2026-10-27: Config changes invalidate old texture completions when
        # requested, including time waiting for a previous scene to finish.
        self._cancel_texture_preparation()
        self._preview_update_key = identity
        self._preview_geometry_pending = True
        self._set_texture_activity(True)
        self._advance_progress(.01)
        if (viewer := getattr(self, "viewer", None)) is not None and hasattr(viewer, "set_texture_pending"):
            viewer.on_texture_activity = self._set_texture_activity
            viewer.on_texture_progress = self._set_texture_upload_progress
            viewer.set_texture_pending(True)
            viewer.set_correction_status("Preparing preview")

    def _schedule_texture_preparation(self, scene):
        sources = getattr(scene, "texture_sources", ())
        if not sources or self.context is None:
            self._cancel_texture_preparation()
            return
        if self.worker_running:
            return
        identity = (id(self.context), sources, id(scene))
        current = getattr(self, "_texture_preparation_key", None)
        if current is not None and current[:3] == identity:
            return
        ready = getattr(scene, "prepared_texture_result", None)
        if ready is None and getattr(self, "_texture_preparer", None) is None:
            self._texture_preparer = LatestTexturePreparation(
                lambda key, result, error: self.worker_queue.put(
                    ("texture_preparation_done", (key, result, error))),
                prepare=prepare_textured_scene,
                progressive=True,
            )
        # 2026-10-26: A queued completion from a cancelled request must not
        # replace a newer attempt, even when both resolve the same sources.
        self._texture_preparation_generation = getattr(self, "_texture_preparation_generation", 0) + 1
        key = (*identity, self._texture_preparation_generation)
        self._texture_preparation_key = key
        self.texture_preparation_result = None
        self._preview_geometry_pending = False
        viewer = getattr(self, "viewer", None)
        if viewer is not None and hasattr(viewer, "set_texture_pending"):
            viewer.on_texture_activity = self._set_texture_activity
            viewer.on_texture_progress = self._set_texture_upload_progress
            viewer.set_texture_pending(True)
        else:
            self._set_texture_activity(True)
        if ready is not None:
            # 2026-10-27: Geometry edits already reused textures on the scene
            # worker. Complete this generation without starting texture work.
            # Consume once: resuming after a later build must recheck validity.
            del scene.prepared_texture_result
            self._handle_texture_preparation_done((key, ready, None))
        else:
            self._texture_preparer.submit(key, self.context, scene)

    def _cancel_texture_preparation(self):
        self._preview_update_key = None
        self._preview_geometry_pending = False
        if getattr(self, "_texture_preparer", None) is not None:
            self._texture_preparer.cancel()
        self._texture_preparation_key = None
        self.texture_preparation_result = None
        self._texture_progress_complete = False
        viewer = getattr(self, "viewer", None)
        if viewer is not None and hasattr(viewer, "set_texture_pending"):
            viewer.set_texture_pending(False)
        self._set_texture_activity(False)

    def _set_texture_activity(self, active):
        # 2026-10-27: Texture work shares the existing bar without disabling
        # editing. A foreground load/build owns it until worker_running clears.
        if getattr(self, "worker_running", False):
            self._texture_progress_running = False
            return
        active = active or getattr(self, "_preview_geometry_pending", False)
        bar = getattr(self, "busy_progress", None)
        if bar is None or active == getattr(self, "_texture_progress_running", False):
            return
        self._texture_progress_running = active
        if active:
            self._reset_progress()
            self._texture_progress_complete = False
            bar.grid()
            self._advance_progress(0.)
        else:
            self._cancel_progress_ease()
            self._cancel_progress_hide()
            bar.stop()
            self._progress_sweeping = False
            if getattr(self, "_texture_progress_complete", False):
                # 2026-10-27: Let completed uploads reach full before hiding,
                # using the same short completion hold as foreground builds.
                self._progress_fraction = self._progress_target = 1.
                bar.configure(mode="determinate", maximum=PROGRESS_RESOLUTION, value=PROGRESS_RESOLUTION)
                self._progress_hide_after = self.after(PROGRESS_COMPLETE_HOLD_MS, self._hide_progress)
            else:
                bar.grid_remove()

    def _set_texture_progress(self, fraction):
        if not getattr(self, "worker_running", False) and getattr(self, "_texture_progress_running", False):
            self._texture_progress_complete = fraction >= 1.
            # 2026-10-27: Geometry occupies the first 15%; texture progress
            # continues the same request instead of resetting at scene upload.
            self._advance_progress(.15 + .85 * fraction)

    def _set_texture_upload_progress(self, fraction):
        if not getattr(self, "_preview_geometry_pending", False):
            self._set_texture_progress(.9 + .1 * fraction)

    def _handle_texture_preparation_done(self, payload):
        key, result, error = payload
        if key != getattr(self, "_texture_preparation_key", None) or key[0] != id(self.context):
            return
        viewer = getattr(self, "viewer", None)
        if result and "progress_fraction" in result:
            self._set_texture_progress(result["progress_fraction"])
        if result and "correction_progress" in result:
            event = result["correction_progress"]
            span = STAGE_PHASE_SPANS.get((5, event.get("phase")))
            if span is not None:
                within = (event.get("current", 0) / event["total"] if event.get("total")
                          else float(event.get("event") == "end"))
                within = span[0] + (span[1] - span[0]) * max(0., min(1., within))
                self._set_texture_progress(.35 + .5 * (result["correction_job"] + .95 * within) / result["correction_jobs"])
        if (viewer is not None and hasattr(viewer, "set_correction_status")
                and (error or not (result or {}).get("progress_only") or "correction_status" in (result or {}))):
            viewer.set_correction_status("Correction failed: " + error if error else
                                         (result or {}).get("correction_status", "Preparing textures") +
                                         (" · Some game-driven effects unavailable" if (result or {}).get("warnings") else ""))
        if result and result.get("progress_only"):
            return
        # 2026-10-27: The viewer keeps activity alive through GPU uploads;
        # failures release it, while stale completions cannot touch the bar.
        self.texture_preparation_result = result
        if result and result.get("scene") is not None and viewer is not None:
            viewer.show_scene(result["scene"], reset_view=False, apply_filters=False)
            self._refresh_preview_dependent_part_cells()
            self._refresh_viewer(reset=False)
        if (result and (viewer := getattr(self, "viewer", None)) is not None
                and (apply_materials := getattr(viewer, "set_texture_materials", None))):
            apply_materials(result.get("render_materials", ()), pending=result.get("pending", False))
        if error:
            import sys

            print(f"[BeamXP textures] preparation failed: {error}", file=sys.stderr)
            self._texture_preparation_key = None
            self._texture_progress_complete = False
            if viewer is not None and hasattr(viewer, "set_texture_pending"):
                viewer.set_texture_pending(False)
            self._set_texture_activity(False)
        elif result and result["errors"]:
            import sys

            print(f"[BeamXP textures] {len(result['errors'])} texture(s) could not be prepared: "
                  + "; ".join(result["errors"][:3]), file=sys.stderr)
