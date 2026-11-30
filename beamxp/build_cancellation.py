"""2026-11-14: Remove only output paths owned by an aborted build."""

import shutil
from concurrent.futures import CancelledError
from contextlib import contextmanager
from pathlib import Path

from beamxp.core.files import fs_path


@contextmanager
def cancelled_outputs(project):
    root = Path(project).resolve()
    owned = []
    try:
        yield owned
    except CancelledError:
        for path in reversed(owned):
            path = Path(path)
            resolved = path.resolve()
            if resolved == root or not resolved.is_relative_to(root):
                raise OSError(f"Build cleanup path escaped its project: {path}")
            if path.is_dir():
                shutil.rmtree(fs_path(path))
            elif path.exists():
                path.unlink()
        raise
