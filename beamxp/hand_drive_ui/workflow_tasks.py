"""2026-11-07: Latest background requests for catalogue, thumbnails and UI metadata."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Event
from weakref import WeakSet


@dataclass
class Request:
    key: object
    cancelled: Event = field(default_factory=Event)
    future: object = None

    def check(self):
        if self.cancelled.is_set():
            raise CancelledError()


def track_cache_task(app, future):
    # 2026-12-05: Cancelled or superseded work can still hold cache files until it returns.
    if not hasattr(app, "_workflow_futures"):
        app._workflow_futures = WeakSet()
    app._workflow_futures.add(future)


def submit(app, kind, key, work, *args, thumbnail=False):
    requests = getattr(app, "_workflow_requests", None)
    if requests is None:
        app._workflow_requests = requests = {}
    old = requests.get(kind)
    if old is not None:
        if (old.key == key and not old.cancelled.is_set() and old.future is not None
                and (not old.future.done() or (not old.future.cancelled() and old.future.exception() is None))):
            return old
        old.cancelled.set()
        if old.future is not None:
            old.future.cancel()
    name = "_thumbnail_executor" if thumbnail else "_workflow_executor"
    executor = getattr(app, name, None)
    if executor is None:
        executor = ThreadPoolExecutor(max_workers=1 if thumbnail else 2, thread_name_prefix="beamxp-ui-data")
        setattr(app, name, executor)
    request = requests[kind] = Request(key)

    def run():
        request.check()
        result = work(request.check, *args)
        request.check()
        return result

    request.future = executor.submit(run)
    track_cache_task(app, request.future)
    request.future.add_done_callback(lambda future: app.worker_queue.put((kind, (request, future))))
    return request


def current(app, kind, request):
    return getattr(app, "_workflow_requests", {}).get(kind) is request and not request.cancelled.is_set()


def cancel_vehicle_metadata(app):
    if close_suggestions := getattr(app, '_close_jbeam_suggestions', None):
        close_suggestions()
    for kind in ("vehicle_catalog_done", "variant_position_done", "box_preview_done", "variant_plates_done",
                 "optional_parts_done", "plate_designs_done", "jbeam_preview_done"):
        request = getattr(app, "_workflow_requests", {}).pop(kind, None)
        if request is not None:
            request.cancelled.set()
            if request.future is not None:
                request.future.cancel()


def close(app):
    for request in getattr(app, "_workflow_requests", {}).values():
        request.cancelled.set()
        if request.future is not None:
            request.future.cancel()
    for name in ("_workflow_executor", "_thumbnail_executor", "_plate_export_executor"):
        executor = getattr(app, name, None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
