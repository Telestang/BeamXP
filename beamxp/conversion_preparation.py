"""2026-11-07: Prepare private conversion artifacts independently of Tk and packaging."""

import json
import logging
from concurrent.futures import CancelledError, Future
from copy import deepcopy
from dataclasses import dataclass, field
from threading import Condition, Event, Thread


def snapshot_key(context, conversion):
    # 2026-11-08: Hash a read-only projection, not a deep copy of every setting.
    # The worker takes its private copy only when a new revision is dispatched.
    snapshot = dict(conversion)
    if "parts" in snapshot:
        snapshot["parts"] = {
            mesh: {key: value for key, value in settings.items() if key not in {"viewerVisible", "viewerSolo"}}
            if isinstance(settings, dict) else settings
            for mesh, settings in snapshot["parts"].items()
        }
    return id(context), json.dumps(snapshot, sort_keys=True, default=str)


def prepare_conversion(context, conversion, cancelled, progress):
    from beamxp import hand_drive_core as core
    from beamxp.build_preparation import prepare_build_inputs
    from beamxp.jbeam_preparation import prepare_jbeam_revision

    def check():
        if cancelled.is_set():
            raise CancelledError()

    check()
    inputs = prepare_build_inputs(core, context, conversion)
    check()
    result = {"configs": len(inputs.variant_targets), "textureJobs": 0}
    if conversion.get("fixJbeamStructures") is True:
        progress("Preparing JBeam corrections")
        prepare_jbeam_revision(core, context, conversion, inputs=inputs,
                               cancel_check=check, progress=progress)
    check()
    if inputs.generated_variant_targets and inputs.texture_correction_source_ids:
        from beamxp.steering_columns import references_for_configs

        progress("Preparing texture corrections")
        report = core.export_texture_correction_artifacts(
            context, context.project_dir / "prepared_conversion" / "textures",
            inputs.texture_correction_source_ids,
            shared_atlas_dependency_targets=inputs.shared_atlas_dependency_targets,
            force_mirrored_dependency_ids=inputs.force_mirrored_dependency_ids,
            whole_mesh_mirror_ids=inputs.whole_mesh_mirror_ids,
            uv_flipped_materials=core.display_texture_flip_scope(context),
            steering_columns=references_for_configs(core, context, conversion, inputs.generated_variant_targets),
            prepare_only=True, progress=progress, check=check,
        )
        result.update(textureJobs=len(report.get("jobs", ())), textureFailures=len(report.get("failures", ())))
    check()
    return result


@dataclass
class _Request:
    key: tuple
    context: object
    conversion: dict
    notification_key: object = None
    future: Future = field(default_factory=Future)
    cancelled: Event = field(default_factory=Event)


class ConversionPreparer:
    """2026-11-07: One latest revision, joinable by Build without blocking Tk."""

    def __init__(self, completed=None, prepare=None):
        from beamxp.preparation_process import ProcessPreparation

        self._completed = completed
        self._process_preparer = ProcessPreparation(prepare_conversion) if prepare is None else None
        self._prepare = prepare or self._process_preparer
        self._condition = Condition()
        self._current = self._pending = self._active = None
        self._closed = False
        self._thread = Thread(target=self._run, name="beamxp-conversion", daemon=True)
        self._thread.start()

    def submit(self, context, conversion, *, refresh=False, notification_key=None):
        key = snapshot_key(context, conversion)
        with self._condition:
            if self._closed:
                raise RuntimeError("Conversion preparation is closed")
            previous = self._current
            if (previous is not None and previous.key == key and not previous.cancelled.is_set()
                    and not previous.future.cancelled()):
                if not previous.future.done():
                    previous.notification_key = notification_key
                    return previous.future
                if not refresh and previous.future.exception() is None:
                    return previous.future
            snapshot = deepcopy(conversion)
            self.cancel()
            self._current = self._pending = _Request(key, context, snapshot, notification_key)
            self._condition.notify()
            return self._current.future

    def cancel(self):
        with self._condition:
            for request in (self._active, self._pending):
                if request is not None:
                    request.cancelled.set()
                    request.future.cancel()
            self._pending = self._current = None

    def close(self):
        with self._condition:
            self._closed = True
            self.cancel()
            self._condition.notify()

    @property
    def closed(self):
        # 2026-11-08: Cancellation is only the start of shutdown. The worker
        # owns its child process handles until its final close has returned;
        # Tk can poll this without joining or racing multiprocessing's atexit.
        return self._closed and not self._thread.is_alive()

    def _publish(self, request, result, error=None):
        with self._condition:
            if (self._completed is not None and not self._closed
                    and request is self._current and not request.cancelled.is_set()):
                try:
                    key = request.key if request.notification_key is None else request.notification_key
                    self._completed(key, result, error)
                except Exception:
                    logging.getLogger(__name__).exception("Conversion preparation notification failed")

    def _run(self):
        try:
            self._run_requests()
        finally:
            if self._process_preparer is not None:
                self._process_preparer.close()

    def _run_requests(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                request = self._active = self._pending
                self._pending = None
                if not request.future.set_running_or_notify_cancel():
                    self._active = None
                    continue
            result, error = None, None
            try:
                result = self._prepare(
                    request.context, request.conversion, request.cancelled,
                    lambda message, request=request: self._publish(request, {"progress": str(message)}),
                )
                with self._condition:
                    if request.cancelled.is_set():
                        raise CancelledError()
                    request.future.set_result(result)
            except Exception as exc:
                error = exc
                request.future.set_exception(exc)
            finally:
                with self._condition:
                    self._active = None
                self._publish(request, result, error)
