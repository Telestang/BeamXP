"""2026-11-15: Register disposable worker directories before writing large files."""

import shutil
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_notify = ContextVar('beamxp_temporary_work', default=None)
PREFIX = 'beamxp-transient-'


@contextmanager
def report_temporary_work(connection):
    token = _notify.set(lambda path: connection.send(('temporary_directory', str(path))))
    try:
        yield
    finally:
        _notify.reset(token)


@contextmanager
def temporary_directory(*, dir=None):
    with tempfile.TemporaryDirectory(prefix=PREFIX, dir=dir) as temporary:
        path = Path(temporary).resolve()
        if notify := _notify.get():
            notify(path)
        yield path


def clean(directories):
    for path, parent in directories:
        path, parent = Path(path), Path(parent)
        # 2026-11-15: Only explicitly registered, uniquely created directories
        # belong to this worker. Never traverse a redirected path or sweep a
        # project/cache tree after a force-stopped child.
        if (not path.name.startswith(PREFIX) or path.is_symlink()
                or path.resolve() != parent/path.name or path.parent.resolve() != parent):
            continue
        try:
            shutil.rmtree(path)
        except FileNotFoundError:
            pass
