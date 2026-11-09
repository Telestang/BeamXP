"""2026-11-07: Ordered settings/config writes without filesystem waits on Tk."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from .shared import core


def submit(app, work, *args, kind="settings_saved", metadata=None):
    executor = getattr(app, "_file_executor", None)
    if executor is None:
        app._file_executor = executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="beamxp-files")
    future = executor.submit(work, *args)
    future.add_done_callback(lambda completed: app.worker_queue.put((kind, (metadata, completed))))
    return future


def save_settings(app):
    return submit(app, core.save_app_settings, deepcopy(app.settings))


def close(app):
    if (executor := getattr(app, "_file_executor", None)) is not None:
        # 2026-11-07: Explicit Save requests and the last settings snapshot
        # finish in order even when the window closes immediately afterward.
        executor.shutdown(wait=False)
