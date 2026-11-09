"""2026-10-26: Warm textures after scene upload, independently of Tk rendering."""

from beamxp.corrected_preview import prepare_textured_scene
from beamxp.texture_preparation import LatestTexturePreparation


class TexturePreparationMixin:
    def _begin_preview_update(self, snapshot):
        if self.worker_running:
            return
        identity = (id(self.context), snapshot)
        if getattr(self, "_preview_update_key", None) == identity:
            return
        # 2026-11-08: Detach stale presentation immediately, but wait for the
        # resolved scene's texture inputs before cancelling useful work. A
        # placement edit can finish the same corrections and reuse them.
        self._texture_preparation_key = None
        self.texture_preparation_result = None
        self._preview_update_key = identity
        self._preview_geometry_pending = True
        self._set_texture_activity(True)
        if (viewer := getattr(self, "viewer", None)) is not None and hasattr(viewer, "set_texture_pending"):
            viewer.on_texture_activity = self._set_texture_activity
            viewer.set_texture_pending(True)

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
                # 2026-11-08: Keep the preview grey until correction finishes;
                # intermediate materials and progress only cause UI churn.
                progressive=False,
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
            if viewer is not None:
                if grey := getattr(viewer, "set_texture_correction_pending", None):
                    grey(None)
                viewer.set_correction_status("Preparing textures")
            self._texture_preparer.submit(
                key, self.context, scene, reuse_key=getattr(scene, "texture_work_identity", None),
            )

    def _cancel_texture_preparation(self, *, cancel_work=True):
        self._preview_update_key = None
        self._preview_geometry_pending = False
        # 2026-11-07: Build detaches presentation but lets identical shared
        # correction jobs finish, so the exporter can join their cache lock.
        if cancel_work and getattr(self, "_texture_preparer", None) is not None:
            self._texture_preparer.cancel()
        self._texture_preparation_key = None
        self.texture_preparation_result = None
        viewer = getattr(self, "viewer", None)
        if viewer is not None and hasattr(viewer, "set_texture_pending"):
            viewer.set_texture_pending(False)
        self._set_texture_activity(False)

    def _set_texture_activity(self, active):
        # 2026-11-08: Background previews never map or animate the foreground
        # loading bar: its grid row changes the preview's available height.
        self._texture_progress_running = bool(
            not getattr(self, "worker_running", False)
            and (active or getattr(self, "_preview_geometry_pending", False)))

    def _handle_texture_preparation_done(self, payload):
        key, result, error = payload
        if key != getattr(self, "_texture_preparation_key", None) or key[0] != id(self.context):
            return
        # 2026-11-08: Do not bind partial originals/corrections or draw progress
        # from an older progressive request. Only final materials reach the GPU.
        if result and (result.get("progress_only") or result.get("pending")):
            return
        viewer = getattr(self, "viewer", None)
        if viewer is not None and hasattr(viewer, "set_correction_status"):
            viewer.set_correction_status("Correction failed: " + error if error else
                                         (result or {}).get("correction_status", "Preparing textures") +
                                         (" · Some game-driven effects unavailable" if (result or {}).get("warnings") else ""))
        # 2026-11-08: The viewer keeps pending grey presentation through GPU
        # uploads; stale completions cannot replace the current scene.
        self.texture_preparation_result = result
        if result and result.get("scene") is not None and viewer is not None:
            viewer.show_scene(result["scene"], reset_view=False, apply_filters=False, apply_materials=False)
            self._refresh_preview_dependent_part_cells()
            self._refresh_viewer(reset=False)
        if (result and (viewer := getattr(self, "viewer", None)) is not None
                and (apply_materials := getattr(viewer, "set_texture_materials", None))):
            apply_materials(result.get("render_materials", ()), pending=result.get("pending", False))
        if error:
            import sys

            print(f"[BeamXP textures] preparation failed: {error}", file=sys.stderr)
            self._texture_preparation_key = None
            if viewer is not None and hasattr(viewer, "set_texture_pending"):
                viewer.set_texture_pending(False)
            self._set_texture_activity(False)
        elif result and result["errors"]:
            import sys

            print(f"[BeamXP textures] {len(result['errors'])} texture(s) could not be prepared: "
                  + "; ".join(result["errors"][:3]), file=sys.stderr)
