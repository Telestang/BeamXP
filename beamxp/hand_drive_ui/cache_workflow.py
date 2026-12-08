"""Coordinate cache removal with the loaded vehicle and its background workers."""

import time
from concurrent.futures import Future
from contextlib import ExitStack

from beamxp.core.cache_management import SHARED_KEY
from beamxp.core.constants import PROJECTS_DIR
from beamxp.core.files import project_dir_for
from beamxp.preview_process import close as close_preview

from .cache_manager import open_cache_manager
from .config_persistence import configuration_locked
from .shared import NO_VEHICLE_LOADED
from .workflow_tasks import cancel_vehicle_metadata


class CacheWorkflowMixin:
    def _open_cache_manager(self):
        if self._cache_modal is not None:
            self._cache_modal.lift()
            return
        if self.worker_running or configuration_locked(self):
            return
        labels = {project_dir_for(source, vehicle).name: label
                  for label, (source, vehicle) in self.model_entries.items()}
        self._cache_modal = open_cache_manager(
            self, self._cache_manager_closed, labels=labels,
            deletion_note=lambda keys: ("BeamXP will save and close the current vehicle first."
                                        if self._cache_uses_current(keys) else ""),
            prepare_clear=self._prepare_cache_clear, on_clear_done=self._finish_cache_clear,
        )

    def _cache_uses_current(self, keys):
        return self.context is not None and (
            SHARED_KEY in keys or self.context.project_dir in {PROJECTS_DIR / key for key in keys})

    def _cache_manager_closed(self):
        self._cache_modal = None
        pending = getattr(self, "_pending_cache_vehicle", None)
        self._pending_cache_vehicle = None
        if getattr(self, "_close_after_cache_manager", False):
            self._close_after_cache_manager = False
            self._on_close()
        else:
            if pending:
                self._load_source_zip(*pending)
            if getattr(self, "_folder_setup_after_cache", False):
                self._folder_setup_after_cache = False
                self.after_idle(self._maybe_prompt_for_folders)

    def _finish_cache_clear(self):
        guard = getattr(self, "_cache_clear_guard", None)
        self._cache_clear_guard = None
        if guard is not None:
            guard.close()

    def _prepare_cache_clear(self, keys):
        if self.worker_running or configuration_locked(self):
            raise RuntimeError("Wait for the current vehicle operation to finish.")
        with ExitStack() as guard:
            guard.enter_context(self._cache_session.maintenance())
            shared = SHARED_KEY in keys
            projects = {PROJECTS_DIR / key for key in keys if key != SHARED_KEY}
            pending = getattr(self, "_pending_cache_vehicle", None)
            if pending and (shared or (pending[1] and project_dir_for(*pending) in projects)):
                self._pending_cache_vehicle = None
            unload = self._cache_uses_current(keys)
            saved = self._flush_config_autosave(manual=True) if unload else None
            self._cache_clear_guard = active_guard = guard.pop_all()
        if not (unload or shared or projects.intersection(self._cache_session_projects)):
            return None

        ready = Future()

        def finish_preparation():
            try:
                if (not self._cache_modal or self._cache_modal.closing
                        or self._cache_clear_guard is not active_guard):
                    ready.cancel()
                    return
                if saved is not None:
                    if not saved.done():
                        self.after(25, finish_preparation)
                        return
                    saved.result()
                if unload:
                    self._unload_for_cache_clear()
                ready.set_result(self._cache_workers_busy(None if shared else projects, unload))
            except Exception as exc:
                ready.set_exception(exc)

        self.after_idle(finish_preparation)

        def wait_for_workers(check):
            while not ready.done():
                check()
                time.sleep(.025)
            busy = ready.result()
            while busy():
                check()
                time.sleep(.025)
            if shared:
                from beamxp.core.texture_cache import decoded_texture_cache

                decoded_texture_cache().clear_memory()
        return wait_for_workers

    def _cache_workers_busy(self, projects, unloaded):
        # 2026-12-05: Snapshot on Tk. The disk worker only polls thread-safe completion signals.
        futures = (*getattr(self, "_workflow_futures", ()), *getattr(self, "_recommendation_jobs", ()))
        previews = tuple(getattr(self, "_closing_preview_processes", ()))
        threads = (*getattr(self, "_vehicle_load_threads", ()), *getattr(self, "_build_threads", ()),
                   *getattr(self, "_closing_cache_texture_threads", ()))
        services = tuple(getattr(self, "_conversion_preparation_services", ()))
        texture = getattr(self, "_texture_preparer", None)

        def busy():
            return (any(not future.done() for future in futures)
                    or any(t.is_alive() for t in threads)
                    or any(not p.closed.is_set() for p in previews)
                    or any(not s.closed if unloaded else s.working_on_projects(projects) for s in services)
                    or (texture is not None and texture.working_on_projects(projects)))
        return busy

    def _unload_for_cache_clear(self):
        self._cancel_config_autosave()
        self._config_autosave_ready = False
        self.vehicle_load_seq += 1
        cancel_vehicle_metadata(self)
        self._cancel_jbeam_preview()
        self._close_conversion_preparation()
        self._cancel_texture_preparation()
        if texture := getattr(self, "_texture_preparer", None):
            texture.close()
            threads = [t for t in getattr(self, "_closing_cache_texture_threads", ()) if t.is_alive()]
            self._closing_cache_texture_threads = [*threads, texture._thread]
            self._texture_preparer = None
        if cancelled := getattr(self, "_mesh_scene_cancel", None):
            cancelled.set()
        close_preview(self)
        self._reset_vehicle_ui_state()
        self.context = self.source_zip = None
        self.conversion = {}
        self.mesh_scene_running = self.mesh_scene_pending = False
        self._replace_viewer()
        self.last_model_label = ""
        self.vehicle_var.set("")
        self._show_model_preview("")
        self.source_var.set(NO_VEHICLE_LOADED)
        self.analysis_var.set("")
        self.autosave_var.set("")
        self.detail_var.set("")
        self.steering_ref_var.set("No mesh selected")
        self.plate_choice_var.set("Off")
        self.auto_delta_var.set("")
        self._refresh_preview_outputs()
        self._refresh_vehicle_control_state()
        self.status_var.set("Vehicle closed. Select a model to reopen it.")
