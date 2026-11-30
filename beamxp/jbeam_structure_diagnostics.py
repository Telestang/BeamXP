"""2026-11-14: Optional, thread-local evidence for rejected physical proposals."""

from contextlib import contextmanager
from contextvars import ContextVar

_collector = ContextVar('jbeam_preview_diagnostics', default=None)
_check = ContextVar('jbeam_preview_cancel', default=None)


class Rejection(str):
    def __new__(cls, message, nodes=(), rows=()):
        value = super().__new__(cls, message)
        value.nodes = tuple(sorted(set(nodes)))
        value.rows = tuple(dict.fromkeys(tuple(getattr(row, 'key', row)) for row in rows))
        return value


def reject(message, *, nodes=(), rows=()):
    # 2026-11-14: Ordinary build/preparation callers retain their original
    # string results. Diagnostics never change a validator's acceptance.
    if _collector.get() is None:
        return message
    return Rejection(message, nodes, rows)


@contextmanager
def collect(check=None):
    evidence = []
    token = _collector.set(evidence)
    check_token = _check.set(check)
    try:
        yield evidence
    finally:
        _collector.reset(token)
        _check.reset(check_token)


def checkpoint():
    check = _check.get()
    if check is not None:
        check()


def current_attempts():
    """2026-11-17: Read recorded proposals for the final visual-only assessment."""
    return tuple(_collector.get() or ())


def record(nodes, names, transform, reason, *, targets=None, meshes=()):
    collector = _collector.get()
    if collector is None:
        return
    checkpoint()
    targets = targets or {n: (transform[0] * nodes[n].position[0] + transform[1],
                             *nodes[n].position[1:]) for n in names if n in nodes}
    collector.append({'targets': dict(targets), 'nodes': list(getattr(reason, 'nodes', ())),
                      'rows': list(getattr(reason, 'rows', ())), 'reason': str(reason),
                      'meshes': list(meshes)})
