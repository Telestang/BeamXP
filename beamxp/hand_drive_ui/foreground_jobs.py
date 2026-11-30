"""2026-11-07: Build work outlives its view; its UI messages cannot."""

from concurrent.futures import CancelledError, TimeoutError
from dataclasses import dataclass, field
from threading import Event, Lock


@dataclass(eq=False)
class ForegroundJob:
    context: object
    load_sequence: int
    finished: bool = False
    cancellable: bool = False
    cancelled: Event = field(default_factory=Event)
    committing: bool = False
    preparation: object = None
    lock: Lock = field(default_factory=Lock, repr=False)

    def cancel(self):
        with self.lock:
            if self.finished or self.committing or not self.cancellable:
                return False
            self.cancelled.set()
            return True

    def check(self):
        if self.cancelled.is_set():
            raise CancelledError()

    def commit_install(self):
        # 2026-11-14: Accept Cancel until publication starts, then finish the
        # atomic file replacements without reporting an installed build aborted.
        with self.lock:
            self.check()
            self.committing = True

    def wait_preparation(self, future):
        while True:
            self.check()
            try:
                return future.result(timeout=.05)
            except TimeoutError:
                if future.done():
                    return future.result()

    def current(self, app, *, allow_finished=False):
        return (getattr(app, "_foreground_job", None) is self
                and app.context is self.context
                and getattr(app, "vehicle_load_seq", 0) == self.load_sequence
                and (allow_finished or not self.finished))

    def publish(self, queue, kind, payload):
        queue.put(("foreground_event", (self, kind, payload)))


def begin(app, context, *, cancellable=False, preparation=None):
    job = ForegroundJob(context, getattr(app, "vehicle_load_seq", 0),
                        cancellable=cancellable, preparation=preparation)
    app._foreground_job = job
    return job
