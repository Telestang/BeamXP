"""2026-11-14: Save completed project decisions and subsequent committed edits."""

import json
from concurrent.futures import Future

from .file_tasks import submit
from .shared import core


def configuration_locked(app):
    """2026-11-14: Keep inspection available while initial configuration is owned by analysis."""
    return (getattr(app, "model_load_busy", False) is True
            or isinstance(getattr(app, "_vehicle_analysis_seq", None), int))


class ConfigPersistenceMixin:
    def _commit_config_inputs(self):
        # 2026-11-14: Closing or switching can destroy a focused text editor
        # before Tk delivers FocusOut. Commit its current value before saving.
        if self.context is None or configuration_locked(self):
            return
        if commit := getattr(self, "_tree_entry_commit", None):
            commit()
        if hasattr(self, "manual_delta_entry"):
            self._commit_delta_from_ui()
        if hasattr(self, "default_registration_entry"):
            self._commit_default_registration()
        if hasattr(self, "structure_tolerance_spin"):
            self._structure_tolerance_changed()

    def _cancel_config_autosave(self):
        callback = getattr(self, "_config_autosave_after", None)
        if callback is not None:
            self.after_cancel(callback)
            self._config_autosave_after = None

    def _schedule_config_autosave(self):
        if (getattr(self, "_closing", False) or self.context is None
                or not getattr(self, "_config_autosave_ready", False)
                or configuration_locked(self)):
            return
        self._cancel_config_autosave()
        # 2026-11-14: One snapshot after a burst of edits; selection-only
        # refreshes compare equal and do not issue another filesystem write.
        self._config_autosave_after = self.after(300, self._flush_config_autosave)

    def _flush_config_autosave(self, *, manual=False):
        if manual:
            self._commit_config_inputs()
        self._cancel_config_autosave()
        previous = getattr(self, "_config_save_future", None)
        if (self.context is None or configuration_locked(self)
                or (not manual and not getattr(self, "_config_autosave_ready", False))):
            return previous
        signature = (id(self.context), json.dumps(self.conversion, sort_keys=True, default=str))
        if (not manual and signature == getattr(self, "_config_save_signature", None)
                and isinstance(previous, Future)
                and (not previous.done() or previous.exception() is None)):
            return previous
        snapshot = json.loads(signature[1])
        self._config_save_signature = signature
        self._config_save_future = submit(
            self, core.save_conversion, self.context, snapshot, kind="config_autosaved",
            metadata=(self.context, signature, manual),
        )
        if hasattr(self, "autosave_var"):
            self.autosave_var.set("Saving config…")
        return self._config_save_future

    def _prepare_config_switch(self):
        self._commit_config_inputs()
        future = self._flush_config_autosave()
        ready = getattr(self, "_config_autosave_ready", False)
        if ready or getattr(self, "_config_autosave_previous", None) is None:
            self._config_autosave_previous = (self.context, ready)
        self._config_autosave_ready = False
        if hasattr(self, "autosave_var"):
            self.autosave_var.set("")
        return future

    def _restore_config_autosave(self):
        previous = getattr(self, "_config_autosave_previous", None)
        self._config_autosave_previous = None
        if previous is not None and previous[0] is self.context:
            self._config_autosave_ready = previous[1]
            self._schedule_config_autosave()

    def _activate_config_autosave(self):
        self._config_autosave_previous = None
        self._config_autosave_ready = True
        self._schedule_config_autosave()

    def _save_config_before_build(self):
        if not configuration_locked(self):
            self._commit_config_inputs()
            self._config_autosave_ready = True
            self._flush_config_autosave()

    def _handle_config_autosaved(self, payload):
        (context, signature, manual), future = payload
        try:
            path = future.result()
        except Exception as exc:
            if context is self.context and signature == getattr(self, "_config_save_signature", None):
                if hasattr(self, "autosave_var"):
                    self.autosave_var.set("Config not saved — retry with Save Config")
                self.status_var.set(f"Could not save {context.vehicle_id} config: {exc}")
            return
        if context is self.context and signature == getattr(self, "_config_save_signature", None):
            if manual:
                self._config_autosave_ready = True
            if hasattr(self, "autosave_var"):
                self.autosave_var.set("Config saved automatically" if not manual else "Config saved")
            if manual:
                self.status_var.set(f"Saved config: {path}")

    def _wait_for_config_save_before_close(self):
        """2026-11-14: Keep Tk alive for the last write, and retain edits if it fails."""
        if getattr(self, "_config_close_waiting", False):
            return True
        self._commit_config_inputs()
        future = self._flush_config_autosave()
        if not isinstance(future, Future):
            return False
        if future.done() and future.exception() is None:
            return False
        self._config_close_waiting = True
        self.withdraw()

        def finish():
            if not future.done():
                self.after(25, finish)
                return
            self._config_close_waiting = False
            try:
                future.result()
            except Exception as exc:
                self.deiconify()
                self._show_error("Config not saved", f"The window remains open so your edits are retained.\n\n{exc}")
                return
            self._on_close()

        self.after(25, finish)
        return True
