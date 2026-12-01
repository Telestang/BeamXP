"""2026-11-07: Debounce conversion preparation; Build adopts the latest revision."""

from threading import Lock
from weakref import WeakSet

from beamxp.build_progress import progress_detail, stage_label, work_counts
from beamxp.conversion_preparation import ConversionPreparer, snapshot_key

# 2026-11-09: Reserve a foreground slice for adopted JBeam preparation. Build
# stages use the remainder, so their first event never stalls behind this bar.
PREPARATION_PROGRESS_SHARE = 0.25


class _PreparationLeases:
    """2026-11-07: Foreground work owns its service until completion or shutdown."""

    def __init__(self):
        self.lock = Lock()
        self.services = set()
        self.futures = {}

    def adopt(self, service, future, queue, notification_key):
        with self.lock:
            self.services.add(service)
            self.futures[future] = service

        def settled(completed):
            result, error = None, None
            try:
                result = completed.result()
            except Exception as exc:
                error = exc
            # 2026-11-07: Future callbacks run before ConversionPreparer's own
            # final publish. Closing here suppresses that publish, so deliver
            # its result ourselves without consulting mutable UI/Tk state.
            queue.put(("conversion_preparation_done", (notification_key, result, error)))
            with self.lock:
                close = service in self.services
                self.services.discard(service)
                self.futures.pop(future, None)
            if close:
                service.close()

        future.add_done_callback(settled)

    def cancel(self, future):
        with self.lock:
            service = self.futures.get(future)
        if service is not None:
            service.close()

    def close(self):
        with self.lock:
            services = tuple(self.services)
            self.services.clear()
            self.futures.clear()
        for service in services:
            service.close()


class ConversionPreparationMixin:
    def _retain_conversion_service(self, service):
        # 2026-11-08: A settled Build lease drops its service before the
        # service thread closes its process. Weak references track that final
        # cleanup without retaining completed source graphs or recipes.
        services = getattr(self, "_conversion_preparation_services", None)
        if services is None:
            services = self._conversion_preparation_services = WeakSet()
        services.add(service)
        return service

    def _conversion_preparation_service(self):
        if getattr(self, "_conversion_preparer", None) is None:
            self._conversion_preparer = ConversionPreparer(
                lambda key, result, error: self.worker_queue.put(
                    ("conversion_preparation_done", (key, result, error))),
            )
        return self._retain_conversion_service(self._conversion_preparer)

    def _cancel_conversion_debounce(self):
        callback = getattr(self, "_conversion_preparation_after", None)
        if callback is not None:
            self.after_cancel(callback)
            self._conversion_preparation_after = None

    def _cancel_conversion_preparation(self, *, replacing=None):
        self._cancel_conversion_debounce()
        self._conversion_preparation_generation = getattr(self, "_conversion_preparation_generation", 0) + 1
        if getattr(self, "_conversion_preparer", None) is not None:
            if replacing is None:
                self._conversion_preparer.cancel()
            else:
                self._conversion_preparer.cancel(replacing=replacing)
        self._conversion_preparation_key = None
        self._foreground_preparation_key = None
        self._conversion_preparation_result = None

    def _close_conversion_preparation(self):
        self._cancel_conversion_preparation()
        service, self._conversion_preparer = getattr(self, "_conversion_preparer", None), None
        if service is not None:
            self._retain_conversion_service(service)
            service.close()
        if leases := getattr(self, "_conversion_preparation_leases", None):
            leases.close()
        for service in tuple(getattr(self, "_conversion_preparation_services", ())):
            if not service.closed:
                service.close()

    def _conversion_preparation_shutdown_complete(self):
        return all(service.closed for service in tuple(getattr(self, "_conversion_preparation_services", ())))

    def _schedule_conversion_preparation(self):
        if save := getattr(self, "_schedule_config_autosave", None):
            save()
        if (self.context is None or self.worker_running
                or not self.variant_detection_complete):
            return
        key = snapshot_key(self.context, self.conversion)
        if key == getattr(self, "_conversion_preparation_key", None):
            return
        self._cancel_conversion_preparation(replacing=(self.context, self.conversion))
        self._conversion_preparation_key = key
        # 2026-11-07: Table and scene edits remain immediate; expensive shared
        # preparation starts only after the user's latest edits have settled.
        self._conversion_preparation_after = self.after(600, self._start_conversion_preparation)

    def _start_conversion_preparation(self):
        self._conversion_preparation_after = None
        if (self.context is None or self.worker_running
                or not self.variant_detection_complete):
            self._conversion_preparation_key = None
            return
        # 2026-12-01: The scene can finish before its active material/geometry
        # corrections. Give those workers priority over speculative all-config
        # JBeam and texture work. An explicit Build bypasses this delay.
        if (getattr(self, "mesh_scene_running", False) or getattr(self, "mesh_scene_pending", False)
                or getattr(self, "part_table_running", False) or getattr(self, "mesh_scene_after", None)
                or getattr(getattr(self, "_texture_preparer", None), "busy", False)):
            self._conversion_preparation_after = self.after(150, self._start_conversion_preparation)
            return
        self._conversion_preparation_key = snapshot_key(self.context, self.conversion)
        self._conversion_preparation_service().submit(
            self.context, self.conversion, notification_key=self._conversion_notification_key(),
        )

    def _conversion_notification_key(self):
        return getattr(self, "_conversion_preparation_generation", 0), self._conversion_preparation_key

    def _adopt_conversion_preparation(self, context, conversion):
        self._cancel_conversion_debounce()
        key = snapshot_key(context, conversion)
        self._conversion_preparation_generation = getattr(self, "_conversion_preparation_generation", 0) + 1
        self._conversion_preparation_key = self._foreground_preparation_key = key
        # 2026-11-07: A completed result revalidates its exact artifact keys;
        # an in-flight matching revision is joined without cancellation.
        service = self._conversion_preparation_service()
        notification_key = self._conversion_notification_key()
        future = service.submit(
            context, conversion, refresh=True, notification_key=notification_key,
        )
        # 2026-11-07: A later source load or edit may cancel speculative work,
        # but cannot cancel a Future an already-requested export is waiting on.
        self._conversion_preparer = None
        leases = getattr(self, "_conversion_preparation_leases", None)
        if leases is None:
            leases = self._conversion_preparation_leases = _PreparationLeases()
        leases.adopt(service, future, self.worker_queue, notification_key)
        return future

    def _handle_conversion_preparation_done(self, payload):
        notification_key, result, error = payload
        generation, key = notification_key
        # 2026-11-07: A queued completion from an earlier A in an A/B/A edit
        # sequence must not end progress for the new identical snapshot.
        if (generation != getattr(self, "_conversion_preparation_generation", 0)
                or key != getattr(self, "_conversion_preparation_key", None) or key[0] != id(self.context)):
            return
        if result is not None and "progress" in result:
            if key == getattr(self, "_foreground_preparation_key", None):
                job = getattr(self, "_foreground_job", None)
                if job is not None and (not job.current(self) or job.cancelled.is_set()):
                    return
                building = job is not None and job.cancellable
                progress = result["progress"]
                message = progress
                if isinstance(progress, dict):
                    message = (progress_detail(progress, *work_counts(progress)) if building
                               else progress.get("message", "Preparing corrections..."))
                    if "preparation_fraction" in progress:
                        self._advance_progress(PREPARATION_PROGRESS_SHARE * progress["preparation_fraction"])
                    elif progress.get("phase") == "prepare_jbeam" and progress.get("total"):
                        self._advance_progress(PREPARATION_PROGRESS_SHARE * progress["current"] / progress["total"])
                self.status_var.set(stage_label(1, message) if building else message)
            return
        if generation == getattr(self, "_conversion_preparation_completed_generation", None):
            return
        # 2026-11-07: A very fast service may publish just before its adoption
        # callback is attached. Consume the service/callback result only once.
        self._conversion_preparation_completed_generation = generation
        if error is None and key == getattr(self, "_foreground_preparation_key", None):
            self._advance_progress(PREPARATION_PROGRESS_SHARE)
        self._foreground_preparation_key = None
        self._conversion_preparation_result = result
        if error is not None and not self.worker_running:
            # 2026-11-07: Partial edits can temporarily be invalid. The build
            # retries the current snapshot and reports failures normally.
            import sys

            print(f"[BeamXP preparation] {error}", file=sys.stderr)
