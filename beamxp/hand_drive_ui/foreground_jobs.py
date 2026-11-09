"""2026-11-07: Build work outlives its view; its UI messages cannot."""

from dataclasses import dataclass


@dataclass(eq=False)
class ForegroundJob:
    context: object
    load_sequence: int
    finished: bool = False

    def current(self, app, *, allow_finished=False):
        return (getattr(app, "_foreground_job", None) is self
                and app.context is self.context
                and getattr(app, "vehicle_load_seq", 0) == self.load_sequence
                and (allow_finished or not self.finished))

    def publish(self, queue, kind, payload):
        queue.put(("foreground_event", (self, kind, payload)))


def begin(app, context):
    job = ForegroundJob(context, getattr(app, "vehicle_load_seq", 0))
    app._foreground_job = job
    return job
