"""2026-12-01: Per-run callbacks for recommendation work on shared vehicle contexts."""

from contextlib import contextmanager
from contextvars import ContextVar

_callbacks = ContextVar("recommendation_callbacks", default=None)


def _no_check():
    pass


def cancel_check(context):
    callbacks = _callbacks.get()
    if callbacks is not None:
        return callbacks[0]
    return getattr(context, "_recommendation_cancel_check", _no_check)


def report(message):
    callbacks = _callbacks.get()
    if callbacks is not None:
        callbacks[1](message)


@contextmanager
def recommendation_run(check, progress):
    token = _callbacks.set((check, progress))
    try:
        yield
    finally:
        _callbacks.reset(token)
